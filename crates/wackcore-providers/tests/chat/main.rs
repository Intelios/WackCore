//! What a chat sends and reads through `Provider::answer`, for every format and the models whose
//! rules differ.
//!
//! These are apart from `../recordings`, which hold `Provider::stream` to what WackCode has always
//! sent and never change by accident. Here too a changed byte early in a request throws away
//! every open chat's prompt cache, so read the diff before committing one:
//!
//! ```text
//! WACKCORE_RECORD=1 cargo test -p wackcore-providers --test chat
//! ```
//!
//! Nothing reaches the internet (`../recordings/server.rs`).

mod connection;
mod replies;
mod requests;
#[path = "../recordings/server.rs"]
mod server;

use std::path::PathBuf;

use wackcore_providers::{AppIdentity, HttpProvider, WireFormat};

pub fn folder() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/chat")
}

pub fn provider(format: WireFormat, base_url: &str) -> HttpProvider {
    let app = AppIdentity::new("Tale Spinner", "1.0.0").connections_in("Settings › Connections").site("https://tales.example");
    HttpProvider::new(&app, format, base_url, "sk-test").unwrap()
}

pub fn file(format: WireFormat) -> &'static str {
    match format {
        WireFormat::AnthropicMessages => "anthropic-messages",
        WireFormat::OpenaiResponses => "openai-responses",
        WireFormat::OpenaiChat => "openai-chat",
        WireFormat::GoogleGenerativeAi => "google-generative-ai",
        WireFormat::MistralConversations => "mistral-conversations",
    }
}

/// One test, because the proxy every request goes through is this process's.
#[test]
fn chats_are_sent_and_read_as_recorded() {
    let server = server::Server::prepare();
    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let recordings = runtime.block_on(async {
        server.start().await;
        let mut recordings = requests::record(&server).await;
        recordings.extend(replies::record(&server).await);
        connection::check(&server).await;
        recordings
    });

    let recording = std::env::var_os("WACKCORE_RECORD").is_some();
    let mut wrong = Vec::new();
    for (name, text) in &recordings {
        let path = folder().join(name);
        if recording {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, text).unwrap();
            continue;
        }
        let recorded = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{name}: {error}"));
        if recorded != *text {
            let line = recorded.lines().zip(text.lines()).take_while(|(before, now)| before == now).count();
            let around = |text: &str| text.lines().skip(line.saturating_sub(3)).take(8).collect::<Vec<_>>().join("\n    ");
            wrong.push(format!("{name}, line {}:\n  recorded:\n    {}\n  now:\n    {}", line + 1, around(&recorded), around(text)));
        }
    }
    assert!(wrong.is_empty(), "{} recordings differ:\n\n{}", wrong.len(), wrong.join("\n\n"));
}
