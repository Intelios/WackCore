//! Mistral's native Chat Completions format (`/v1/chat/completions`).
//!
//! Mistral models (Large 4, Magistral, Devstral) differ from generic OpenAI Chat Completions in
//! three key ways:
//! - `delta.content` streams typed content chunks (`{ type: "thinking", thinking: [{ type: "text",
//!   text }] }` and `{ type: "text", text }`) in addition to plain strings.
//! - Every `tool_call_id` must be exactly 9 ASCII alphanumeric characters (`[a-zA-Z0-9]{9}`). Foreign
//!   IDs (from switching models mid-chat) are deterministically mapped to 9-char alphanumeric IDs
//!   consistently across assistant `tool_calls` and `tool` messages.
//! - `stream_options` is omitted (Mistral emits usage natively on the final chunk).

use std::collections::{BTreeMap, HashMap, HashSet};

use serde_json::{Map, Value, json};

use crate::{
    Answer, Block, Delta, DeltaSink, Details, Effort, Extras, LlmError, Message, Request, Response, Role, StopReason, Usage, WireFormat,
    anthropic::tool_input,
    chat::{self, decode_typed_content},
    compat::Compat,
    error::ErrorKind,
    layout::{Layout, Speaker},
    model::{format_tool_error, synthetic_call_id},
};

pub fn body(request: &Request) -> Value {
    let mut body = Map::new();
    body.insert("model".into(), json!(request.model));
    body.insert("stream".into(), json!(true));
    if let Some(max) = request.output_cap(request.max_output_tokens) {
        body.insert("max_tokens".into(), json!(max));
    }
    if let Some(effort) = request.effort {
        let level = match effort {
            Effort::Minimal | Effort::Low => "low",
            Effort::Medium => "medium",
            Effort::High | Effort::Xhigh | Effort::Max => "high",
        };
        body.insert("reasoning_effort".into(), json!(level));
    }

    let (mut ids, mut call_names) = (ids(request), HashMap::new());
    let mut messages = Vec::new();
    let system: Vec<&str> = request.system.iter().map(|part| part.text.as_str()).collect();
    if !system.is_empty() {
        messages.push(json!({ "role": "system", "content": system.join("\n\n") }));
    }
    for message in &request.messages {
        push_message(message, &mut ids, &mut call_names, &mut messages);
    }
    body.insert("messages".into(), Value::Array(messages));

    let tools = chat::tools(request);
    if !tools.is_empty() {
        body.insert("tools".into(), Value::Array(tools));
    }
    Value::Object(body)
}

/// What a chat sends: [`body`] with everything [`Extras`] asks for that Mistral takes.
pub fn answer_body(request: &Request, extras: &Extras, compat: &Compat) -> Value {
    let layout = Layout::new(request, extras, WireFormat::MistralConversations, compat.places);
    let mut body = Map::new();
    body.insert("model".into(), json!(request.model));
    body.insert("stream".into(), json!(true));
    if let Some(max) = request.output_cap(request.max_output_tokens) {
        body.insert("max_tokens".into(), json!(max));
    }
    chat::put_sampling(request, extras, compat, "random_seed", &mut body);
    let effort = if extras.thinking.off { Some("none") } else { request.effort.map(Effort::as_str) };
    if let Some(effort) = effort {
        body.insert("reasoning_effort".into(), json!(effort));
    }

    let (mut ids, mut call_names) = (ids(request), HashMap::new());
    let mut messages = Vec::new();
    let system: Vec<&str> = request.system.iter().map(|part| part.text.as_str()).filter(|text| !text.is_empty()).collect();
    if !system.is_empty() {
        messages.push(json!({ "role": "system", "content": system.join("\n\n") }));
    }
    for turn in &layout.turns {
        match turn.speaker {
            Speaker::System => messages.push(json!({ "role": "system", "content": turn.message.text() })),
            Speaker::User | Speaker::Assistant => push_message(&turn.message, &mut ids, &mut call_names, &mut messages),
        }
    }
    // Without this Mistral refuses to end on the assistant's words rather than go on from them.
    if let Some(last) = messages.last_mut().filter(|last| last["role"] == "assistant") {
        last["prefix"] = json!(true);
    }
    body.insert("messages".into(), Value::Array(messages));

    let tools = chat::tools(request);
    if !tools.is_empty() {
        body.insert("tools".into(), Value::Array(tools));
    }
    Value::Object(body)
}

/// The ids that every call in the conversation is sent under.
fn ids(request: &Request) -> ToolIdMap {
    let mut ids = ToolIdMap::default();
    for message in &request.messages {
        for (id, ..) in message.tool_uses() {
            ids.normalize(id);
        }
    }
    ids
}

/// `call_names` holds the tools of the calls so far, by their ids. Another provider may use an id
/// again for a later call, and a result answers the latest one before it.
fn push_message<'a>(
    message: &'a Message,
    ids: &mut ToolIdMap,
    call_names: &mut HashMap<&'a str, &'a str>,
    out: &mut Vec<Value>,
) {
    call_names.extend(message.tool_uses().map(|(id, name, _)| (id, name)));
    match message.role {
        Role::Assistant => {
            let text = message.text();
            let thinking: Vec<&str> = message
                .content
                .iter()
                .filter_map(|block| match block {
                    Block::Opaque { format: WireFormat::MistralConversations, value }
                        if value["type"] == "thinking" =>
                    {
                        value["text"].as_str().filter(|s| !s.is_empty())
                    }
                    _ => None,
                })
                .collect();
            let calls: Vec<Value> = message
                .tool_uses()
                .map(|(id, name, input)| {
                    let arguments = if input.is_object() { input.to_string() } else { "{}".to_string() };
                    json!({
                        "id": ids.normalize(id),
                        "type": "function",
                        "function": { "name": name, "arguments": arguments },
                    })
                })
                .collect();
            if text.is_empty() && calls.is_empty() && thinking.is_empty() {
                return;
            }
            let content = if !thinking.is_empty() {
                let mut chunks = vec![json!({
                    "type": "thinking",
                    "thinking": [{ "type": "text", "text": thinking.join("\n\n") }],
                })];
                if !text.is_empty() {
                    chunks.push(json!({ "type": "text", "text": text }));
                }
                Value::Array(chunks)
            } else {
                json!(text)
            };
            let mut entry = json!({ "role": "assistant", "content": content });
            if !calls.is_empty() {
                entry["tool_calls"] = Value::Array(calls);
            }
            out.push(entry);
        }
        Role::User => {
            let mut parts = Vec::new();
            for block in &message.content {
                match block {
                    Block::ToolResult { tool_use_id, content, is_error, images } => {
                        let content = if *is_error { format_tool_error(content) } else { content.clone() };
                        let mut tool_msg = json!({
                            "role": "tool",
                            "tool_call_id": ids.normalize(tool_use_id),
                            "content": content,
                        });
                        if let Some(name) = call_names.get(tool_use_id.as_str()) {
                            tool_msg["name"] = json!(name);
                        }
                        out.push(tool_msg);
                        for image in images {
                            let what = image.label.as_deref().map(|label| format!(" ({label})")).unwrap_or_default();
                            parts.push(json!({
                                "type": "text",
                                "text": format!("The image returned by tool call {tool_use_id}{what}:"),
                            }));
                            parts.push(json!({ "type": "image_url", "image_url": { "url": image.data_url() } }));
                        }
                    }
                    Block::Text { text } if !text.is_empty() => parts.push(json!({ "type": "text", "text": text })),
                    Block::Image { media_type, data, .. } => parts.push(json!({
                        "type": "image_url",
                        "image_url": { "url": format!("data:{media_type};base64,{data}") },
                    })),
                    _ => {}
                }
            }
            match parts.as_slice() {
                [] => {}
                [only] if only["type"] == "text" => out.push(json!({ "role": "user", "content": only["text"] })),
                _ => out.push(json!({ "role": "user", "content": parts })),
            }
        }
    }
}

/// Deterministic, collision-free mapping from arbitrary tool call ids to Mistral's required
/// 9-character `[0-9a-zA-Z]{9}` format.
#[derive(Default)]
struct ToolIdMap {
    mapped: HashMap<String, String>,
    used: HashSet<String>,
}

impl ToolIdMap {
    fn normalize(&mut self, raw: &str) -> String {
        if let Some(existing) = self.mapped.get(raw) {
            return existing.clone();
        }
        let candidate = if is_valid_mistral_id(raw) && !self.used.contains(raw) {
            raw.to_string()
        } else {
            let mut salt = 0u64;
            loop {
                let id = hash_base62_9(raw, salt);
                if !self.used.contains(&id) {
                    break id;
                }
                salt += 1;
            }
        };
        self.used.insert(candidate.clone());
        self.mapped.insert(raw.to_string(), candidate.clone());
        candidate
    }
}

fn is_valid_mistral_id(id: &str) -> bool {
    id.len() == 9 && id.bytes().all(|b| b.is_ascii_alphanumeric())
}

fn hash_base62_9(input: &str, salt: u64) -> String {
    const ALPHABET: &[u8; 62] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    let mut hash: u64 = 0xcbf29ce484222325 ^ salt.wrapping_mul(0x9e3779b97f4a7c15);
    for byte in input.bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    let mut out = String::with_capacity(9);
    let mut value = hash;
    for _ in 0..9 {
        out.push(ALPHABET[(value % 62) as usize] as char);
        value /= 62;
        if value == 0 {
            hash = hash.rotate_left(13).wrapping_mul(0x100000001b3);
            value = hash;
        }
    }
    out
}

#[derive(Default)]
struct Call {
    /// As the server has it, which may be another call's too.
    sent_id: String,
    id: String,
    name: String,
    arguments: String,
    announced: bool,
}

#[derive(Default)]
pub struct Decoder {
    text: String,
    thinking: String,
    calls: BTreeMap<u64, Call>,
    finish: Option<String>,
    usage: Option<Usage>,
    details: Details,
}

impl Decoder {
    pub fn event(&mut self, data: &Value, deltas: DeltaSink<'_>) -> Result<(), LlmError> {
        if let Some(error) = data.get("error").filter(|error| !error.is_null()) {
            let code = crate::error::json_error_code(&error["type"])
                .or_else(|| crate::error::json_error_code(&error["code"]))
                .unwrap_or_default();
            return Err(LlmError::from_stream(&code, error["message"].as_str().unwrap_or_default()));
        }
        if let Some(usage) = data.get("usage").filter(|usage| usage.is_object()) {
            let prompt = usage["prompt_tokens"].as_u64().unwrap_or(0);
            let cached = usage["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0);
            self.usage = Some(Usage {
                input: prompt.saturating_sub(cached),
                output: usage["completion_tokens"].as_u64().unwrap_or(0),
                cache_read: cached,
                cache_write: 0,
            });
            self.details.usage = self.usage;
            self.details.cache_reported |= usage["prompt_tokens_details"]["cached_tokens"].is_u64();
            self.details.reasoning_tokens = usage["completion_tokens_details"]["reasoning_tokens"].as_u64();
        }
        for (kept, key) in [(&mut self.details.id, "id"), (&mut self.details.model, "model")] {
            if let Some(value) = data[key].as_str().filter(|value| !value.is_empty()) {
                *kept = Some(value.to_string());
            }
        }
        let choice = &data["choices"][0];
        if let Some(finish) = choice["finish_reason"].as_str() {
            self.finish = Some(finish.to_string());
            self.details.stop = self.finish.clone();
        }
        let delta = &choice["delta"];
        if let Some(piece) = delta["content"].as_str().filter(|piece| !piece.is_empty()) {
            self.text.push_str(piece);
            deltas(Delta::Text(piece.to_string()));
        } else if let Some(parts) = delta["content"].as_array() {
            decode_typed_content(parts, &mut self.text, &mut self.thinking, deltas);
        }
        for key in ["reasoning_content", "reasoning"] {
            if let Some(piece) = delta[key].as_str().filter(|piece| !piece.is_empty()) {
                self.thinking.push_str(piece);
                deltas(Delta::Thinking(piece.to_string()));
            }
        }
        for call in delta["tool_calls"].as_array().into_iter().flatten() {
            let slot = crate::model::call_slot(&self.calls, call, |entry| entry.sent_id.as_str());
            if let Some(id) = call["id"].as_str().filter(|id| !id.is_empty())
                && self.calls.get(&slot).is_none_or(|entry| entry.sent_id != id)
            {
                let others = self.calls.iter().filter(|(other, _)| **other != slot).map(|(_, call)| call.id.as_str());
                let own = crate::model::own_call_id(id, others);
                let entry = self.calls.entry(slot).or_default();
                (entry.sent_id, entry.id) = (id.to_string(), own);
            }
            let entry = self.calls.entry(slot).or_default();
            if let Some(name) = call["function"]["name"].as_str().filter(|name| !name.is_empty()) {
                crate::model::merge_name(&mut entry.name, name);
            }
            if !entry.announced && !entry.id.is_empty() && !entry.name.is_empty() {
                entry.announced = true;
                deltas(Delta::ToolStart { id: entry.id.clone(), name: entry.name.clone() });
            }
            if let Some(piece) = call["function"]["arguments"].as_str().filter(|piece| !piece.is_empty()) {
                entry.arguments.push_str(piece);
                if entry.announced {
                    deltas(Delta::ToolInput { id: entry.id.clone(), json: piece.to_string() });
                }
            }
        }
        Ok(())
    }

    pub fn details(&self) -> &Details {
        &self.details
    }

    /// [`Decoder::finish`] with everything else the provider said.
    pub fn answer(mut self) -> Result<Answer, LlmError> {
        let details = std::mem::take(&mut self.details);
        if details.stop.as_deref() == Some("error") {
            return Err(LlmError::new(ErrorKind::Unavailable, "The provider hit an error partway through the reply."));
        }
        Ok(Answer { response: self.finish()?, others: Vec::new(), details })
    }

    pub fn finish(self) -> Result<Response, LlmError> {
        let Some(finish) = self.finish else {
            return Err(LlmError::new(ErrorKind::Network, "The provider's reply ended before it was complete."));
        };
        let mut content = Vec::new();
        if !self.thinking.is_empty() {
            content.push(Block::Thinking { text: self.thinking.clone(), signature: None });
            content.push(Block::Opaque {
                format: WireFormat::MistralConversations,
                value: json!({ "type": "thinking", "text": self.thinking }),
            });
        }
        if !self.text.is_empty() {
            content.push(Block::Text { text: self.text });
        }
        let mut called = false;
        for call in self.calls.into_values() {
            // The reply ended before it said what it was calling. Sent back, no server would take that.
            if call.name.is_empty() {
                continue;
            }
            called = true;
            let id = if call.id.is_empty() { hash_base62_9(&synthetic_call_id(), 0) } else { call.id };
            content.push(Block::ToolUse { id, name: call.name, input: tool_input(&call.arguments) });
        }
        let stop = match finish.as_str() {
            "stop" => StopReason::EndTurn,
            "length" | "model_length" => StopReason::MaxTokens,
            "content_filter" => StopReason::Refusal,
            other => StopReason::Other(other.to_string()),
        };
        let stop = stop.having_called(called);
        Ok(Response { message: Message { role: Role::Assistant, content }, stop, usage: self.usage })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SystemPart, testing};

    #[test]
    fn decodes_typed_thinking_and_text_chunks_and_replays_them() {
        let stream = r#"data: {"choices":[{"delta":{"content":[{"type":"thinking","thinking":[{"type":"text","text":"Think first."}]}]}}]}

data: {"choices":[{"delta":{"content":[{"type":"text","text":"Checking."}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"AbCdEf123","function":{"name":"read","arguments":"{\"path\":\"a.rs\"}"}}]}}]}

data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":50,"completion_tokens":14}}

data: [DONE]

"#;
        let collected = testing::Collected::default();
        let mut decoder = Decoder::default();
        for event in testing::events(stream) {
            decoder.event(&event, &|delta| collected.push(delta)).unwrap();
        }
        let response = decoder.finish().unwrap();
        assert_eq!(response.stop, StopReason::ToolUse);
        assert_eq!(collected.text(), "Checking.");
        assert_eq!(response.usage, Some(Usage { input: 50, output: 14, cache_read: 0, cache_write: 0 }));

        let next = Request {
            model: "mistral-large-latest".into(),
            system: vec![SystemPart { text: "System.".into() }],
            messages: vec![
                Message::user("go"),
                response.message,
                Message {
                    role: Role::User,
                    content: vec![Block::ToolResult {
                        tool_use_id: "AbCdEf123".into(),
                        content: "boom".into(),
                        is_error: true,
                        images: vec![],
                    }],
                },
            ],
            tools: vec![],
            max_output_tokens: Some(200),
            output_limit: None,
            effort: Some(Effort::High),
            session_id: None,
        };
        let built = body(&next);
        assert!(built.get("stream_options").is_none());
        assert_eq!(built["reasoning_effort"], "high");
        assert_eq!(built["max_tokens"], 200);
        let assistant = &built["messages"][2];
        assert_eq!(
            assistant["content"],
            json!([
                { "type": "thinking", "thinking": [{ "type": "text", "text": "Think first." }] },
                { "type": "text", "text": "Checking." }
            ])
        );
        assert_eq!(assistant["tool_calls"][0]["id"], "AbCdEf123");
        let tool = &built["messages"][3];
        assert_eq!(tool["role"], "tool");
        assert_eq!(tool["tool_call_id"], "AbCdEf123");
        assert_eq!(tool["name"], "read");
        assert_eq!(tool["content"], "[Tool error]\nboom");
    }

    #[test]
    fn normalizes_foreign_tool_ids_consistently_to_nine_alphanumeric_chars() {
        let request = Request {
            model: "devstral-3".into(),
            system: vec![],
            messages: vec![
                Message {
                    role: Role::Assistant,
                    content: vec![
                        Block::ToolUse { id: "toolu_01ABCDEF1234567890".into(), name: "read".into(), input: json!({}) },
                        Block::ToolUse { id: "toolu_01ABCDEF1234567891".into(), name: "ls".into(), input: json!({}) },
                    ],
                },
                Message {
                    role: Role::User,
                    content: vec![
                        Block::ToolResult { tool_use_id: "toolu_01ABCDEF1234567890".into(), content: "a".into(), is_error: false, images: vec![] },
                        Block::ToolResult { tool_use_id: "toolu_01ABCDEF1234567891".into(), content: "b".into(), is_error: false, images: vec![] },
                    ],
                },
            ],
            tools: vec![],
            max_output_tokens: None,
            output_limit: None,
            effort: None,
            session_id: None,
        };
        let built = body(&request);
        let id1 = built["messages"][0]["tool_calls"][0]["id"].as_str().unwrap();
        let id2 = built["messages"][0]["tool_calls"][1]["id"].as_str().unwrap();
        assert!(is_valid_mistral_id(id1), "{id1}");
        assert!(is_valid_mistral_id(id2), "{id2}");
        assert_ne!(id1, id2);
        assert_eq!(built["messages"][1]["tool_call_id"], id1);
        assert_eq!(built["messages"][2]["tool_call_id"], id2);
    }

    #[test]
    fn a_reply_that_was_cut_off_or_declined_says_so_whatever_it_called() {
        let ends = |call: Value, reason: &str| {
            let mut decoder = Decoder::default();
            decoder.event(&json!({ "choices": [{ "delta": { "tool_calls": [call] }, "finish_reason": reason }] }), &|_| {}).unwrap();
            decoder.finish().unwrap()
        };
        let call = json!({ "index": 0, "id": "AbCdEf123", "function": { "name": "edit", "arguments": "{\"text\": \"She wa" } });
        for (reason, stop) in [
            ("length", StopReason::MaxTokens),
            ("model_length", StopReason::MaxTokens),
            ("content_filter", StopReason::Refusal),
            ("tool_calls", StopReason::ToolUse),
            ("stop", StopReason::ToolUse),
        ] {
            assert_eq!(ends(call.clone(), reason).stop, stop, "{reason}");
        }
        let nameless = ends(json!({ "index": 0, "id": "AbCdEf123", "function": { "arguments": "" } }), "length");
        assert_eq!((nameless.message.content.len(), nameless.stop), (0, StopReason::MaxTokens), "it never became a call");
    }

    #[test]
    fn a_result_is_named_after_its_own_call_when_a_later_one_has_the_same_id() {
        let turn = |tool: &str| {
            [
                Message {
                    role: Role::Assistant,
                    content: vec![Block::ToolUse { id: "functions.edit:0".into(), name: tool.into(), input: json!({}) }],
                },
                Message::tool_results([Block::result("functions.edit:0", "Done.")]),
            ]
        };
        let request = Request::new("mistral-large-4").message(Message::user("Go.")).messages(turn("edit")).messages(turn("read"));
        let compat = Compat::resolve(WireFormat::MistralConversations, "https://api.mistral.ai", &request.model);
        for sent in [body(&request), answer_body(&request, &Extras::default(), &compat)] {
            assert_eq!([&sent["messages"][2]["name"], &sent["messages"][4]["name"]], ["edit", "read"]);
        }
    }

    /// Some servers give every call of a reply the same id, and no result could be told from another then.
    #[test]
    fn two_calls_of_a_reply_never_share_an_id() {
        let stream = r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call","function":{"name":"read","arguments":"{\"path\":"}},{"index":1,"id":"call","function":{"name":"ls","arguments":"{\"path\":"}}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call","function":{"arguments":"\"a.rs\"}"}},{"index":1,"id":"call","function":{"arguments":"\"src\"}"}}]}}]}

data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}

data: [DONE]

"#;
        let collected = testing::Collected::default();
        let mut decoder = Decoder::default();
        for event in testing::events(stream) {
            decoder.event(&event, &|delta| collected.push(delta)).unwrap();
        }
        let response = decoder.finish().unwrap();
        let calls: Vec<_> = response.message.tool_uses().map(|(id, name, input)| (id, name, input["path"].as_str())).collect();
        assert_eq!(calls, [("call", "read", Some("a.rs")), ("call_2", "ls", Some("src"))]);
        let deltas = collected.0.lock().unwrap();
        let started: Vec<_> = deltas.iter().filter_map(|delta| if let Delta::ToolStart { id, name } = delta { Some((id.as_str(), name.as_str())) } else { None }).collect();
        assert_eq!(started, [("call", "read"), ("call_2", "ls")]);
        let written = |of: &str| -> String {
            deltas.iter().filter_map(|delta| if let Delta::ToolInput { id, json } = delta { (id == of).then_some(json.as_str()) } else { None }).collect()
        };
        assert!(written("call").contains("a.rs") && written("call_2").contains("src"));
    }
}
