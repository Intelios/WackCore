//! What replies are read as through `Provider::answer`: every stream recorded for
//! `Provider::stream`, and the ones that only a chat reads closely, here in `streams/`.

use std::sync::{Arc, Mutex};

use wackcore_providers::{Answer, Arrivals, Delta, Details, Extras, LlmError, Message, Provider, Request, WireFormat};

use crate::{
    file, folder, provider,
    server::{Reply, Server},
};

const FORMATS: [(WireFormat, &str, &str); 5] = [
    (WireFormat::AnthropicMessages, "https://api.anthropic.com", "claude-opus-5-5"),
    (WireFormat::OpenaiResponses, "https://api.openai.com/v1", "gpt-6.2-sol"),
    (WireFormat::OpenaiChat, "https://openrouter.ai/api/v1", "anthropic/claude-sonnet-5.5"),
    (WireFormat::GoogleGenerativeAi, "https://generativelanguage.googleapis.com/v1beta", "gemini-3-pro"),
    (WireFormat::MistralConversations, "https://api.mistral.ai", "mistral-large-4"),
];

/// Writes down everything that arrives. Pieces of the same kind are joined, since where one ends
/// depends on the network.
#[derive(Default)]
pub struct Diary {
    pub deltas: Mutex<Vec<Delta>>,
    pub details: Mutex<Vec<Details>>,
}

impl Arrivals for Diary {
    fn delta(&self, delta: Delta) {
        let mut deltas = self.deltas.lock().unwrap();
        match (deltas.last_mut(), &delta) {
            (Some(Delta::Text(text)), Delta::Text(more)) | (Some(Delta::Thinking(text)), Delta::Thinking(more)) => text.push_str(more),
            _ => deltas.push(delta),
        }
    }

    fn details(&self, details: &Details) {
        self.details.lock().unwrap().push(details.clone());
    }
}

pub fn describe(diary: &Diary, outcome: &Result<Answer, LlmError>) -> String {
    let mut text = String::new();
    for delta in diary.deltas.lock().unwrap().iter() {
        text.push_str(&format!("{delta:?}\n"));
    }
    match outcome {
        Ok(Answer { response, others, details }) => {
            assert_eq!(response.usage, details.usage);
            if let Some(last) = diary.details.lock().unwrap().last() {
                assert_eq!(last, details, "the last news is all of it");
            }
            text.push_str(&format!("-> {:?}\n{details:#?}\n{}\n", response.stop, serde_json::to_string_pretty(&response.message).unwrap()));
            for other in others {
                assert_eq!(other.usage, None);
                text.push_str(&format!("another -> {:?}\n{}\n", other.stop, serde_json::to_string_pretty(&other.message).unwrap()));
            }
        }
        Err(LlmError { kind, message, .. }) => {
            text.push_str(&format!("-> {kind:?}: {message}\nknown by then: {:#?}\n", diary.details.lock().unwrap().last()));
        }
    }
    text
}

fn streams(format: WireFormat) -> Vec<(String, Vec<u8>)> {
    let mut found = Vec::new();
    for place in [folder().join("../recordings/streams"), folder().join("streams")] {
        let Ok(files) = std::fs::read_dir(place.join(file(format))) else { continue };
        for path in files.map(|file| file.unwrap().path()) {
            found.push((path.file_stem().unwrap().to_str().unwrap().to_string(), std::fs::read(&path).unwrap()));
        }
    }
    found.sort();
    found
}

/// Ids made up for a server that sent none are random. They become `made-up-1`, `made-up-2`… in
/// the order they appear.
fn steady_ids(text: &str) -> String {
    let mut seen: Vec<String> = Vec::new();
    let mut lines = Vec::new();
    for line in text.lines() {
        let mut line = line.to_string();
        for mark in ["id\": \"", "id: \""] {
            let Some(at) = line.find(mark).map(|at| at + mark.len()) else { continue };
            let id = line[at..].split('"').next().unwrap().to_string();
            let number = seen.iter().position(|known| *known == id).unwrap_or_else(|| {
                seen.push(id.clone());
                seen.len() - 1
            });
            line = line.replace(&id, &format!("made-up-{}", number + 1));
        }
        lines.push(line);
    }
    lines.join("\n") + "\n"
}

pub async fn record(server: &Server) -> Vec<(String, String)> {
    let mut files = Vec::new();
    for (format, base, model) in FORMATS {
        let provider = Arc::new(provider(format, base));
        let request = Request::new(model).message(Message::user("hi"));
        let read = async |reply: Reply| {
            server.script(vec![reply]);
            let diary = Diary::default();
            let outcome = provider.answer(&request, &Extras::default(), &diary).await;
            server.take();
            describe(&diary, &outcome)
        };
        let mut text = String::new();
        for (name, body) in streams(format) {
            let steady = |text: String| if name.contains("without-ids") { steady_ids(&text) } else { text };
            let whole = steady(read(Reply::stream(body.clone())).await);
            for chunk in [1, 7, 64] {
                let split = steady(read(Reply { chunk, ..Reply::stream(body.clone()) }).await);
                assert_eq!(split, whole, "{name} in pieces of {chunk}");
            }
            text.push_str(&format!("=== {name}\n{whole}\n"));
        }
        files.push((format!("replies/{}.txt", file(format)), text));
    }
    files
}
