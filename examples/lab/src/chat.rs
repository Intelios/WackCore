//! A conversation in the terminal, compacted when it outgrows the model.

use std::io::{BufRead, Write};

use wackcore::{
    Delta, Message, Usage,
    agent::{Compactor, compaction::{context_tokens, summary_message}},
    providers::RetryNotice,
    stream_with_retry,
};

use crate::{Lab, Outcome, counts, models, said};

pub fn retrying(notice: RetryNotice) {
    println!("{} Trying again in {:.0?}.", notice.reason, notice.wait);
}

/// Prints a reply as it arrives, with its reasoning dimmed.
pub fn show(delta: Delta) {
    match delta {
        Delta::Text(text) => print!("{text}"),
        Delta::Thinking(text) => print!("\x1b[2m{text}\x1b[0m"),
        Delta::ToolStart { name, .. } => println!("[calls {name}]"),
        Delta::ToolInput { .. } => {}
    }
    let _ = std::io::stdout().flush();
}

pub async fn run(lab: &Lab) -> Outcome {
    let window = models::newest().lookup(&lab.model, &lab.url).and_then(|found| found.listing.context).unwrap_or(128_000);
    let compactor = Compactor::new(&lab.model, window, "Summarise the conversation: what was asked, what was settled and anything still open.");
    println!("Talking to {} ({window} tokens of context). An empty line ends the chat.", lab.model);

    let mut summary: Option<String> = None;
    let mut messages: Vec<Message> = Vec::new();
    let mut counted: Option<(Usage, usize)> = None;
    let chat = lab.request().system("You are good company. Keep replies short.");
    for line in std::io::stdin().lock().lines() {
        let line = line.map_err(|error| error.to_string())?;
        if line.trim().is_empty() {
            break;
        }
        messages.push(Message::user(line));
        if compactor.due(context_tokens(counted, &messages))
            && let Some(done) = compactor.compact(&lab.provider, summary.as_deref(), &messages, &retrying).await.map_err(said)?
        {
            messages.drain(..done.kept_from);
            summary = Some(done.summary);
            println!("{}", if done.cut_off { "[compacted, but the end of the summary is missing]" } else { "[compacted]" });
        }
        let request = chat.clone().messages(summary.as_deref().map(summary_message)).messages(messages.iter().cloned());
        match stream_with_retry(&lab.provider, &request, &show, &retrying).await {
            Ok(reply) => {
                messages.push(reply.message);
                counted = reply.usage.map(|usage| (usage, messages.len()));
                println!("\n\x1b[2m{}\x1b[0m", counts(reply.usage));
            }
            Err(error) => {
                // The question can be asked again, so it doesn't stay in the conversation.
                messages.pop();
                println!("\n{}", said(error));
            }
        }
    }
    Ok(())
}
