//! A small app that tries WackCore against a real provider.
//!
//! ```text
//! cargo lab chat                 a conversation, with what each reply used
//! cargo lab cache                later turns read the prompt cache
//! cargo lab tools                a tool call, its answer and the reply
//! cargo lab effort               every reasoning level the model lists is accepted
//! cargo lab compact              a conversation outgrows a tiny context and still remembers
//! cargo lab models claude haiku  search the catalogue, which works offline
//! cargo lab models --refresh     read models.dev again first
//! cargo lab all                  the four checks, one after another
//! ```
//!
//! The key comes from `OPENROUTER_API_KEY`, in the environment or in `.env` at the top of the
//! repository, which Git ignores. It is never printed. `--model`, `--effort`, `--url` and
//! `--format` try something else, such as a server on this computer:
//!
//! ```text
//! cargo lab chat --url http://localhost:11434/v1 --model qwen3
//! ```
//!
//! Each check costs real tokens, so nothing here runs with the tests. They are short, and the
//! default model is a cheap one.

mod chat;
mod checks;
mod models;

use std::path::PathBuf;

use wackcore::{AppIdentity, Effort, HttpProvider, LlmError, Request, Usage, WireFormat, providers::url::is_local_url};

const OPENROUTER: &str = "https://openrouter.ai/api/v1";
const MODEL: &str = "anthropic/claude-haiku-5.5";
const COMMANDS: &str = "Commands: chat, cache, tools, effort, compact, models [words], all.
Options: --model <id>, --effort <level>, --url <address>, --format <wire format>, --refresh.";

pub type Outcome = Result<(), String>;

/// What every command works with.
pub struct Lab {
    pub app: AppIdentity,
    pub provider: HttpProvider,
    pub url: String,
    pub model: String,
    pub effort: Option<Effort>,
}

impl Lab {
    pub fn request(&self) -> Request {
        // Without a known conversation to continue, a provider that routes by id needs a new one.
        Request::new(&self.model).effort(self.effort).session(format!("lab-{}", nonce()))
    }
}

struct Args {
    command: String,
    words: Vec<String>,
    model: String,
    effort: Option<Effort>,
    url: String,
    format: WireFormat,
    refresh: bool,
}

fn args() -> Result<Args, String> {
    let mut args = Args {
        command: String::new(),
        words: Vec::new(),
        model: MODEL.into(),
        effort: None,
        url: OPENROUTER.into(),
        format: WireFormat::OpenaiChat,
        refresh: false,
    };
    let mut given = std::env::args().skip(1);
    while let Some(arg) = given.next() {
        let mut value = || given.next().ok_or(format!("{arg} needs a value."));
        match arg.as_str() {
            "--model" => args.model = value()?,
            "--url" => args.url = value()?,
            "--effort" => {
                let level = value()?;
                args.effort = Some(Effort::parse(&level).ok_or(format!("There is no reasoning level called {level}."))?);
            }
            "--format" => {
                let format = value()?;
                args.format = serde_json::from_value(format.clone().into()).map_err(|_| format!("There is no wire format called {format}."))?;
            }
            "--refresh" => args.refresh = true,
            flag if flag.starts_with("--") => return Err(format!("There is no option called {flag}.\n\n{COMMANDS}")),
            _ if args.command.is_empty() => args.command = arg,
            _ => args.words.push(arg),
        }
    }
    Ok(args)
}

pub fn repository() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The key from the environment or `.env`.
fn key() -> Option<String> {
    const NAME: &str = "OPENROUTER_API_KEY";
    let file = std::fs::read_to_string(repository().join(".env")).unwrap_or_default();
    std::env::var(NAME)
        .ok()
        .or_else(|| {
            let line = file.lines().find_map(|line| line.trim().trim_start_matches("export ").strip_prefix(NAME)?.trim_start().strip_prefix('='))?;
            Some(line.trim().trim_matches(['"', '\'']).to_string())
        })
        .filter(|key| !key.trim().is_empty())
}

/// Something no earlier run has sent, so a cache can't already hold it.
pub fn nonce() -> u128 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |since| since.as_nanos())
}

/// A reply's counts in words. The share read from the cache is what a follow-up saves on.
pub fn counts(usage: Option<Usage>) -> String {
    let Some(usage) = usage else { return "the provider sent no counts".into() };
    let read = usage.context_tokens();
    let share = (usage.cache_read * 100).checked_div(read).unwrap_or(0);
    format!("{read} tokens in ({share}% from the cache, {} written to it), {} out", usage.cache_write, usage.output)
}

pub fn said(error: LlmError) -> String {
    format!("{} ({:?})", error.message, error.kind)
}

async fn run() -> Outcome {
    let args = args()?;
    let app = AppIdentity::new("WackCore Lab", env!("CARGO_PKG_VERSION"));
    if args.command == "models" {
        return models::run(&app, &args.words.join(" "), &args.url, args.refresh).await;
    }
    if !["chat", "cache", "tools", "effort", "compact", "all"].contains(&args.command.as_str()) {
        return Err(COMMANDS.into());
    }
    // The key belongs to OpenRouter, so it goes nowhere else.
    let key = if args.url == OPENROUTER {
        key().ok_or("Put OPENROUTER_API_KEY=… in .env at the top of the repository first.")?
    } else if is_local_url(&args.url) {
        String::new()
    } else {
        return Err("The lab has a key for OpenRouter only. Another address has to be on this computer.".into());
    };
    let provider = HttpProvider::new(&app, args.format, &args.url, &key)?;
    let lab = Lab { app, provider, url: args.url, model: args.model, effort: args.effort };
    match args.command.as_str() {
        "chat" => chat::run(&lab).await,
        "cache" => checks::cache(&lab).await,
        "tools" => checks::tools(&lab).await,
        "effort" => checks::effort(&lab).await,
        "compact" => checks::compact(&lab).await,
        _ => {
            let mut failed = Vec::new();
            for (name, outcome) in [
                ("cache", checks::cache(&lab).await),
                ("tools", checks::tools(&lab).await),
                ("effort", checks::effort(&lab).await),
                ("compact", checks::compact(&lab).await),
            ] {
                if let Err(error) = outcome {
                    failed.push(format!("{name}: {error}"));
                }
            }
            if failed.is_empty() { Ok(()) } else { Err(failed.join("\n")) }
        }
    }
}

#[tokio::main]
async fn main() {
    if let Err(error) = run().await {
        eprintln!("\n{error}");
        std::process::exit(1);
    }
}
