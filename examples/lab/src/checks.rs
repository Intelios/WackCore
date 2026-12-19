//! One check for each thing an app counts on. Each says what it found and fails when the provider
//! didn't do what WackCore promised.

use serde_json::json;
use wackcore::{
    Block, Message, Request, Response, StopReason, ToolDef, Usage,
    agent::{Compactor, compaction::{context_tokens, summary_message}},
    catalog,
    effort as effort_for, stream_with_retry,
};

use crate::{Lab, Outcome, chat::retrying, counts, models, nonce, said};

async fn ask(lab: &Lab, request: &Request) -> Result<Response, String> {
    stream_with_retry(&lab.provider, request, &|_| {}, &retrying).await.map_err(said)
}

fn begin(name: &str, lab: &Lab) {
    println!("\n{name} with {}", lab.model);
}

/// A long system prompt no one has sent before, then three turns of one conversation.
pub async fn cache(lab: &Lab) -> Outcome {
    begin("Prompt cache", lab);
    let rules: String = (1..=400).map(|rule| format!("Rule {rule}: a guest who asks about room {} is told it faces the {}.\n", rule * 7, ["garden", "harbour", "square"][rule % 3])).collect();
    let mut chat = lab.request().system(format!("You run hotel {}. Answer in one short sentence.\n{rules}", nonce()));
    let mut reads = Vec::new();
    for question in ["What does room 14 face?", "And room 21?", "And room 28?"] {
        chat.messages.push(Message::user(question));
        let reply = ask(lab, &chat).await?;
        println!("  {question} {} — {}", reply.message.text().trim(), counts(reply.usage));
        let usage = reply.usage.ok_or("The provider sent no counts, so nothing can be said about its cache.")?;
        reads.push((usage.cache_read, usage.context_tokens()));
        chat.messages.push(reply.message);
    }
    // The first turn can't have been cached. Providers without explicit marks may also miss one
    // follow-up, so the best of the two counts.
    let best = reads[1..].iter().map(|(read, all)| read * 100 / (*all).max(1)).max().unwrap_or(0);
    if best < 50 {
        return Err(format!("The best follow-up read only {best}% of its prompt from the cache."));
    }
    println!("  ✓ a follow-up read {best}% of its prompt from the cache");
    Ok(())
}

/// A number only the tool knows has to come back in the answer, after a failed call too.
pub async fn tools(lab: &Lab) -> Outcome {
    begin("Tool call", lab);
    let secret = 1_000 + nonce() / 1_000 % 9_000;
    let mut chat = lab
        .request()
        .system("Use the tools you have. If one fails, try it once more.")
        .tool(ToolDef::new(
            "read_meter",
            "Reads a meter and returns its value.",
            json!({"type": "object", "properties": {"meter": {"type": "string", "enum": ["north", "south"]}}, "required": ["meter"]}),
        ))
        .message(Message::user("What does the north meter say? Give me the number."));
    let mut calls = 0;
    for _ in 0..6 {
        let reply = ask(lab, &chat).await?;
        let answers: Vec<Block> = reply
            .message
            .tool_uses()
            .map(|(id, name, input)| {
                calls += 1;
                println!("  calls {name} {input}");
                match (calls, input["meter"].as_str()) {
                    (1, _) => Block::error(id, "The meter did not answer."),
                    (_, Some("north")) => Block::result(id, secret.to_string()),
                    _ => Block::error(id, "There is no such meter."),
                }
            })
            .collect();
        let text = reply.message.text();
        chat.messages.push(reply.message);
        if reply.stop == StopReason::ToolUse {
            chat.messages.push(Message::tool_results(answers));
            continue;
        }
        println!("  {}", text.trim());
        if calls < 2 {
            return Err(format!("It was told the first call failed and made {calls} in all."));
        }
        return if text.replace(',', "").contains(&secret.to_string()) {
            println!("  ✓ it recovered from a failed call and passed on what the tool said");
            Ok(())
        } else {
            Err(format!("The tool said {secret}, which isn't in the answer."))
        };
    }
    Err("It was still calling tools after six turns.".into())
}

/// Each level the catalogue lists for the model, and no level at all.
pub async fn effort(lab: &Lab) -> Outcome {
    begin("Reasoning levels", lab);
    let found = models::newest().lookup(&lab.model, &lab.url).ok_or(format!("The catalogue doesn't know {}.", lab.model))?;
    let levels = found.listing.efforts.unwrap_or_default();
    if levels.is_empty() {
        println!("  the catalogue lists no levels for it, so only the default is tried");
    }
    let mut refused = Vec::new();
    let mut off_still_reasons = false;
    for level in std::iter::once(None).chain(levels.into_iter().map(Some)) {
        let name = level.map_or("default".to_string(), |level| format!("{level:?}").to_lowercase());
        let request = lab.request().effort(level.and_then(effort_for)).message(Message::user("A bat and a ball cost 1.10 together. The bat costs 1 more than the ball. What does the ball cost?"));
        match ask(lab, &request).await {
            Ok(reply) => {
                let thought: usize = reply.message.content.iter().map(|block| if let Block::Thinking { text, .. } = block { text.len() } else { 0 }).sum();
                println!("  {name:<8} {} — showed {thought} characters of reasoning", counts(reply.usage));
                off_still_reasons |= level == Some(catalog::Level::Off) && thought > 0;
            }
            Err(error) => {
                println!("  {name:<8} refused: {error}");
                refused.push(name);
            }
        }
    }
    if !refused.is_empty() {
        return Err(format!("Refused: {}.", refused.join(", ")));
    }
    println!("  ✓ every level was accepted");
    if off_still_reasons {
        println!("  ! it reasons even when off: off only leaves the setting out, and this model reasons by default");
    }
    Ok(())
}

/// A context so small that the first thing said has to be summarised away, then asked for.
pub async fn compact(lab: &Lab) -> Outcome {
    begin("Compaction", lab);
    let compactor = Compactor {
        user: "Mara".into(),
        assistant: "The innkeeper".into(),
        ..Compactor::new(&lab.model, 2_000, "Write the story so far as short notes: who everyone is, what they own or owe, and every promise still open. Keep names and numbers exactly.")
    };
    let chat = lab.request().system("You are an innkeeper in a quiet story. Reply in two or three sentences.");
    let mut lines = vec![
        "My name is Mara. I've left my grey horse Thistle in your stable, and I owe you 37 silver for it.".to_string(),
        "Tell me about the village.".to_string(),
        "Who else is staying here?".to_string(),
    ];
    let weather = "The rain has not let up since the mill, and the road behind me is mud to the axles. ".repeat(20);
    lines.extend(["I sit by the fire.", "I ask for bread.", "I look out of the window."].map(|line| format!("{weather}{line}")));

    let mut summary: Option<String> = None;
    let mut messages: Vec<Message> = Vec::new();
    let mut counted: Option<(Usage, usize)> = None;
    let mut compactions = 0;
    let question = "Before I go: what is my horse called, and how much do I owe you?";
    for line in lines.iter().map(String::as_str).chain([question]) {
        messages.push(Message::user(line));
        let used = context_tokens(counted, &messages);
        if compactor.due(used)
            && let Some(done) = compactor.compact(&lab.provider, summary.as_deref(), &messages, &retrying).await.map_err(said)?
        {
            compactions += 1;
            if done.cut_off {
                return Err("The summary was cut off before its end.".into());
            }
            println!("  at {used} tokens, {} of {} messages became: {}", done.kept_from, messages.len(), done.summary.replace('\n', " "));
            messages.drain(..done.kept_from);
            summary = Some(done.summary);
        }
        let request = chat.clone().messages(summary.as_deref().map(summary_message)).messages(messages.iter().cloned());
        let reply = ask(lab, &request).await?;
        messages.push(reply.message);
        counted = reply.usage.map(|usage| (usage, messages.len()));
    }
    let answer = messages.last().map(Message::text).unwrap_or_default();
    println!("  {question} {}", answer.trim());
    if compactions == 0 {
        return Err("The conversation never outgrew its context.".into());
    }
    if messages.iter().rev().skip(1).any(|message| message.text().contains("Thistle") && message.text().contains("37 silver for it")) {
        return Err("The first message was never compacted, so this proves nothing.".into());
    }
    if !(answer.contains("Thistle") && (answer.contains("37") || answer.to_lowercase().contains("thirty-seven"))) {
        return Err("What was said before the compaction was forgotten.".into());
    }
    println!("  ✓ it still knew after being compacted ({compactions}×)");
    Ok(())
}
