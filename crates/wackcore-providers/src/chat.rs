//! Chat Completions, as spoken by OpenAI and most compatible servers.
//!
//! Optional fields (`stream_options`, `max_completion_tokens` vs `max_tokens`, `prompt_cache_key`,
//! `reasoning_content` replay, and Google `extra_content` replay on tool calls) are gated through
//! [`Compat`] so strict endpoints (Vertex, OpenAI, vLLM) never receive fields they reject while
//! interleaved-thinking models (Gemini, DeepSeek, Kimi, GLM, Qwen) keep their state across turns.

use std::collections::{BTreeMap, HashMap};

use serde_json::{Map, Value, json};

use crate::{
    Block, Delta, DeltaSink, Effort, LlmError, Message, Request, Response, Role, StopReason, Usage, WireFormat,
    anthropic::tool_input,
    compat::{Compat, MaxTokensField},
    error::ErrorKind,
    model::{format_tool_error, synthetic_call_id},
};

pub fn body(request: &Request, compat: &Compat) -> Value {
    let mut body = Map::new();
    body.insert("model".into(), json!(request.model));
    body.insert("stream".into(), json!(true));
    if compat.supports_stream_options {
        body.insert("stream_options".into(), json!({ "include_usage": true }));
    }
    if let Some(max) = request.output_cap(request.max_output_tokens) {
        let key = match compat.max_tokens_field {
            MaxTokensField::MaxCompletionTokens => "max_completion_tokens",
            MaxTokensField::MaxTokens => "max_tokens",
        };
        body.insert(key.into(), json!(max));
    }
    if compat.supports_reasoning_effort
        && let Some(effort) = request.effort
    {
        let level = match effort {
            Effort::Minimal => "minimal",
            Effort::Low => "low",
            Effort::Medium => "medium",
            Effort::High | Effort::Xhigh | Effort::Max => "high",
        };
        body.insert("reasoning_effort".into(), json!(level));
    }
    if compat.supports_prompt_cache_key
        && let Some(session_id) = request.session_id.as_deref().filter(|id| !id.is_empty())
    {
        body.insert("prompt_cache_key".into(), json!(session_id));
    }

    let mut messages = Vec::new();
    let system: Vec<&str> = request.system.iter().map(|part| part.text.as_str()).collect();
    if !system.is_empty() {
        messages.push(json!({ "role": "system", "content": system.join("\n\n") }));
    }
    for message in &request.messages {
        push_message(message, compat, &mut messages);
    }
    body.insert("messages".into(), Value::Array(messages));

    let tools: Vec<Value> = request
        .tools
        .iter()
        .map(|tool| {
            json!({
                "type": "function",
                "function": { "name": tool.name, "description": tool.description, "parameters": tool.input_schema },
            })
        })
        .collect();
    if !tools.is_empty() {
        body.insert("tools".into(), Value::Array(tools));
    }
    if compat.chat_anthropic_cache_control {
        mark_cache_breakpoints(&mut body);
    }
    Value::Object(body)
}

/// Anthropic's three prompt-cache breakpoints, as OpenRouter passes them through to Claude: the
/// system prompt, the last tool, and the last text of the latest message. Each turn then reads
/// everything before its newest message from the cache instead of paying for it again.
fn mark_cache_breakpoints(body: &mut Map<String, Value>) {
    let ephemeral = json!({ "type": "ephemeral" });
    if let Some(Value::Array(messages)) = body.get_mut("messages") {
        if let Some(system) = messages.iter_mut().find(|message| message["role"] == "system") {
            mark_last_text(system, &ephemeral);
        }
        for message in messages.iter_mut().rev() {
            if matches!(message["role"].as_str(), Some("user" | "assistant" | "tool")) && mark_last_text(message, &ephemeral) {
                break;
            }
        }
    }
    if let Some(Value::Array(tools)) = body.get_mut("tools")
        && let Some(Value::Object(last)) = tools.last_mut()
    {
        last.insert("cache_control".into(), ephemeral);
    }
}

/// Puts `cache_control` on `message`'s last text, turning plain string content into one text
/// part to carry it. False when the message has no text to mark (an assistant's bare tool calls).
fn mark_last_text(message: &mut Value, cache_control: &Value) -> bool {
    match &mut message["content"] {
        Value::String(text) if !text.is_empty() => {
            let text = std::mem::take(text);
            message["content"] = json!([{ "type": "text", "text": text, "cache_control": cache_control }]);
            true
        }
        Value::Array(parts) => match parts.iter_mut().rev().find(|part| part["type"] == "text") {
            Some(part) => {
                part["cache_control"] = cache_control.clone();
                true
            }
            None => false,
        },
        _ => false,
    }
}

fn push_message(message: &Message, compat: &Compat, out: &mut Vec<Value>) {
    match message.role {
        Role::Assistant => {
            let text = message.text();
            let mut extra_by_call: HashMap<&str, &Value> = HashMap::new();
            let mut opaque_reasoning: Option<(&str, &str)> = None;
            for block in &message.content {
                if let Block::Opaque { format: WireFormat::OpenaiChat, value } = block {
                    match value["type"].as_str() {
                        Some("tool_call_extra_content") => {
                            if let (Some(call_id), Some(extra)) =
                                (value["call_id"].as_str(), value.get("extra_content").filter(|v| !v.is_null()))
                            {
                                extra_by_call.insert(call_id, extra);
                            }
                        }
                        Some("reasoning") => {
                            if let (Some(field), Some(reasoning)) =
                                (value["field"].as_str(), value["text"].as_str().filter(|s| !s.is_empty()))
                            {
                                opaque_reasoning = Some((field, reasoning));
                            }
                        }
                        _ => {}
                    }
                }
            }

            let reasoning: Option<(String, String)> = if compat.replay_reasoning_content {
                if let Some((field, reasoning)) = opaque_reasoning {
                    Some((field.to_string(), reasoning.to_string()))
                } else if let Some(default_field) = compat.default_reasoning_field {
                    let parts: Vec<&str> = message
                        .content
                        .iter()
                        .filter_map(|block| match block {
                            Block::Thinking { text, .. } if !text.is_empty() => Some(text.as_str()),
                            _ => None,
                        })
                        .collect();
                    (!parts.is_empty()).then(|| (default_field.to_string(), parts.join("\n\n")))
                } else {
                    None
                }
            } else {
                None
            };

            let calls: Vec<Value> = message
                .tool_uses()
                .map(|(id, name, input)| {
                    let arguments = if input.is_object() { input.to_string() } else { "{}".to_string() };
                    let mut call =
                        json!({ "id": id, "type": "function", "function": { "name": name, "arguments": arguments } });
                    if compat.replay_tool_call_extra_content
                        && let Some(extra) = extra_by_call.get(id)
                    {
                        call["extra_content"] = (*extra).clone();
                    }
                    call
                })
                .collect();
            if text.is_empty() && calls.is_empty() && reasoning.is_none() {
                return;
            }
            let mut entry = json!({ "role": "assistant", "content": if text.is_empty() { Value::Null } else { json!(text) } });
            if let Some((field, reasoning)) = reasoning {
                entry[field] = json!(reasoning);
            }
            if !calls.is_empty() {
                entry["tool_calls"] = Value::Array(calls);
            }
            out.push(entry);
        }
        Role::User => {
            // Tool results are their own messages here and must come straight after the call.
            // They hold text only, so a result's pictures follow in the user message after the
            // last of them (nothing may come between two tool messages), each labelled with the
            // call it answers and what it is (a file's path), ahead of any words the user sent
            // mid-run: a model given only call ids mixes up a batch's pictures.
            let mut parts = Vec::new();
            for block in &message.content {
                match block {
                    Block::ToolResult { tool_use_id, content, is_error, images } => {
                        let content = if *is_error { format_tool_error(content) } else { content.clone() };
                        out.push(json!({ "role": "tool", "tool_call_id": tool_use_id, "content": content }));
                        for image in images {
                            let what = image.label.as_deref().map(|label| format!(" ({label})")).unwrap_or_default();
                            parts.push(json!({ "type": "text", "text": format!("The image returned by tool call {tool_use_id}{what}:") }));
                            parts.push(image_url(&image.data_url()));
                        }
                    }
                    Block::Text { text } if !text.is_empty() => parts.push(json!({ "type": "text", "text": text })),
                    Block::Image { media_type, data, .. } => parts.push(image_url(&format!("data:{media_type};base64,{data}"))),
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

fn image_url(url: &str) -> Value {
    json!({ "type": "image_url", "image_url": { "url": url } })
}

/// Extracts text and thinking pieces out of typed content chunk arrays (as Mistral Large 4 and
/// Magistral emit in `delta.content`), shared with `mistral.rs`.
pub(crate) fn decode_typed_content(
    parts: &[Value],
    text: &mut String,
    thinking: &mut String,
    deltas: DeltaSink<'_>,
) {
    for part in parts {
        match part["type"].as_str().unwrap_or_default() {
            "text" => {
                if let Some(piece) = part["text"].as_str().filter(|piece| !piece.is_empty()) {
                    text.push_str(piece);
                    deltas(Delta::Text(piece.to_string()));
                }
            }
            "thinking" => {
                if let Some(piece) = part["thinking"].as_str().filter(|piece| !piece.is_empty()) {
                    thinking.push_str(piece);
                    deltas(Delta::Thinking(piece.to_string()));
                } else if let Some(inner) = part["thinking"].as_array() {
                    for chunk in inner {
                        if let Some(piece) = chunk["text"].as_str().filter(|piece| !piece.is_empty()) {
                            thinking.push_str(piece);
                            deltas(Delta::Thinking(piece.to_string()));
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

#[derive(Default)]
struct Call {
    id: String,
    name: String,
    arguments: String,
    extra_content: Option<Value>,
    announced: bool,
}

#[derive(Default)]
pub struct Decoder {
    text: String,
    thinking: String,
    reasoning_field: Option<String>,
    calls: BTreeMap<u64, Call>,
    finish: Option<String>,
    usage: Option<Usage>,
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
            // Reads: OpenAI and OpenRouter `prompt_tokens_details.cached_tokens`, DeepSeek
            // `prompt_cache_hit_tokens`, Kimi a top-level `cached_tokens`. Writes: OpenRouter's
            // `cache_write_tokens` (Claude). Both are part of `prompt_tokens`.
            let cached = usage["prompt_tokens_details"]["cached_tokens"]
                .as_u64()
                .or_else(|| usage["prompt_cache_hit_tokens"].as_u64())
                .or_else(|| usage["cached_tokens"].as_u64())
                .unwrap_or(0);
            let written = usage["prompt_tokens_details"]["cache_write_tokens"].as_u64().unwrap_or(0);
            self.usage = Some(Usage {
                input: prompt.saturating_sub(cached).saturating_sub(written),
                output: usage["completion_tokens"].as_u64().unwrap_or(0),
                cache_read: cached,
                cache_write: written,
            });
        }
        let choice = &data["choices"][0];
        if let Some(finish) = choice["finish_reason"].as_str() {
            self.finish = Some(finish.to_string());
        }
        let delta = &choice["delta"];
        if let Some(piece) = delta["content"].as_str().filter(|piece| !piece.is_empty()) {
            self.text.push_str(piece);
            deltas(Delta::Text(piece.to_string()));
        } else if let Some(parts) = delta["content"].as_array() {
            decode_typed_content(parts, &mut self.text, &mut self.thinking, deltas);
        }
        // Servers disagree on the name of the reasoning field; remember which one arrived so
        // interleaved-thinking models receive it back under the same name.
        for key in ["reasoning_content", "reasoning", "reasoning_text"] {
            if let Some(piece) = delta[key].as_str().filter(|piece| !piece.is_empty()) {
                self.reasoning_field.get_or_insert_with(|| key.to_string());
                self.thinking.push_str(piece);
                deltas(Delta::Thinking(piece.to_string()));
            }
        }
        for call in delta["tool_calls"].as_array().into_iter().flatten() {
            let slot = crate::model::call_slot(&self.calls, call, |entry| entry.id.as_str());
            let entry = self.calls.entry(slot).or_default();
            if let Some(id) = call["id"].as_str().filter(|id| !id.is_empty()) {
                entry.id = id.to_string();
            }
            if let Some(extra) = call.get("extra_content").filter(|extra| !extra.is_null()) {
                entry.extra_content = Some(extra.clone());
            }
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

    pub fn finish(self) -> Result<Response, LlmError> {
        let Some(finish) = self.finish else {
            return Err(LlmError::new(ErrorKind::Network, "The provider's reply ended before it was complete."));
        };
        let mut content = Vec::new();
        if !self.thinking.is_empty() {
            content.push(Block::Thinking { text: self.thinking.clone(), signature: None });
            if let Some(field) = self.reasoning_field {
                content.push(Block::Opaque {
                    format: WireFormat::OpenaiChat,
                    value: json!({ "type": "reasoning", "field": field, "text": self.thinking }),
                });
            }
        }
        if !self.text.is_empty() {
            content.push(Block::Text { text: self.text });
        }
        let mut called = false;
        for (_index, call) in self.calls {
            called = true;
            // Some servers send no call id; the pairing with its result still needs a unique one.
            let id = if call.id.is_empty() { synthetic_call_id() } else { call.id };
            content.push(Block::ToolUse { id: id.clone(), name: call.name, input: tool_input(&call.arguments) });
            if let Some(extra) = call.extra_content {
                content.push(Block::Opaque {
                    format: WireFormat::OpenaiChat,
                    value: json!({ "type": "tool_call_extra_content", "call_id": id, "extra_content": extra }),
                });
            }
        }
        let stop = match finish.as_str() {
            _ if called => StopReason::ToolUse,
            "stop" => StopReason::EndTurn,
            "length" => StopReason::MaxTokens,
            "content_filter" => StopReason::Refusal,
            other => StopReason::Other(other.to_string()),
        };
        Ok(Response { message: Message { role: Role::Assistant, content }, stop, usage: self.usage })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SystemPart, ToolDef, testing};

    fn compat(url: &str, model: &str) -> Compat {
        Compat::resolve(WireFormat::OpenaiChat, url, model)
    }

    #[test]
    fn claude_through_openrouter_marks_three_cache_breakpoints_and_nothing_else_does() {
        let request = Request {
            model: "anthropic/claude-sonnet-5.5".into(),
            system: vec![SystemPart { text: "Be brief.".into() }],
            messages: vec![
                Message::user("look"),
                Message {
                    role: Role::Assistant,
                    content: vec![Block::ToolUse { id: "c1".into(), name: "ls".into(), input: json!({}) }],
                },
                Message {
                    role: Role::User,
                    content: vec![Block::ToolResult { tool_use_id: "c1".into(), content: "a.rs".into(), is_error: false, images: vec![] }],
                },
            ],
            tools: vec![
                ToolDef { name: "ls".into(), description: "Lists".into(), input_schema: json!({}), deferred: false },
                ToolDef { name: "read".into(), description: "Reads".into(), input_schema: json!({}), deferred: false },
            ],
            max_output_tokens: None,
            output_limit: None,
            effort: None,
            session_id: None,
        };
        let marked = body(&request, &compat("https://openrouter.ai/api/v1", &request.model));
        let ephemeral = json!({ "type": "ephemeral" });
        let messages = marked["messages"].as_array().unwrap();
        assert_eq!(messages[0]["content"], json!([{ "type": "text", "text": "Be brief.", "cache_control": ephemeral }]));
        assert_eq!(messages[1]["content"], "look");
        assert_eq!(messages[3]["role"], "tool");
        assert_eq!(messages[3]["content"], json!([{ "type": "text", "text": "a.rs", "cache_control": ephemeral }]));
        assert!(marked["tools"][0].get("cache_control").is_none());
        assert_eq!(marked["tools"][1]["cache_control"], ephemeral);
        assert_eq!(marked.to_string().matches("cache_control").count(), 3);

        for (url, model) in [("https://openrouter.ai/api/v1", "openai/gpt-5"), ("https://proxy.example/v1", "anthropic/claude-sonnet-5.5")] {
            assert!(!body(&request, &compat(url, model)).to_string().contains("cache_control"), "{url} {model}");
        }
    }

    #[test]
    fn body_orders_tool_results_before_user_text() {
        let request = Request {
            model: "m".into(),
            system: vec![SystemPart { text: "A".into() }, SystemPart { text: "B".into() }],
            messages: vec![
                Message::user("go"),
                Message {
                    role: Role::Assistant,
                    content: vec![Block::ToolUse { id: "c1".into(), name: "ls".into(), input: json!({"path": "."}) }],
                },
                Message {
                    role: Role::User,
                    content: vec![
                        Block::ToolResult { tool_use_id: "c1".into(), content: "a.rs".into(), is_error: false, images: vec![] },
                        Block::Text { text: "also check b".into() },
                    ],
                },
            ],
            tools: vec![ToolDef { name: "ls".into(), description: "Lists".into(), input_schema: json!({}), deferred: false }],
            max_output_tokens: Some(100),
            output_limit: None,
            effort: None,
            session_id: Some("chat-1".into()),
        };
        let other = compat("https://proxy.example/v1", "m");
        let openai = compat("https://api.openai.com/v1", "m");
        let built = body(&request, &other);
        let messages = built["messages"].as_array().unwrap();
        assert_eq!(messages[0]["content"], "A\n\nB");
        assert_eq!(messages[2]["tool_calls"][0]["function"]["arguments"], "{\"path\":\".\"}");
        assert_eq!(messages[3]["role"], "tool");
        assert_eq!(messages[4]["content"], "also check b");
        assert_eq!(built["max_tokens"], 100);
        assert!(built.get("prompt_cache_key").is_none());

        let openai_body = body(&request, &openai);
        assert!(openai_body.get("max_completion_tokens").is_some());
        assert_eq!(openai_body["prompt_cache_key"], "chat-1");

        let capped = Request { output_limit: Some(64), ..request.clone() };
        assert_eq!(body(&capped, &other)["max_tokens"], 64);
        let limit_only = Request { max_output_tokens: None, output_limit: Some(64), ..request };
        assert!(body(&limit_only, &other).get("max_tokens").is_none(), "a limit alone is never sent");
    }

    #[test]
    fn vertex_omits_stream_options_and_frames_tool_errors() {
        let vertex = "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/p/locations/us-central1/endpoints/openapi";
        let request = Request {
            model: "google/gemini-3-pro".into(),
            system: vec![],
            messages: vec![Message {
                role: Role::User,
                content: vec![Block::ToolResult { tool_use_id: "c1".into(), content: "permission denied".into(), is_error: true, images: vec![] }],
            }],
            tools: vec![],
            max_output_tokens: None,
            output_limit: None,
            effort: None,
            session_id: Some("chat-1".into()),
        };
        let built = body(&request, &compat(vertex, &request.model));
        assert!(built.get("stream_options").is_none());
        assert!(built.get("prompt_cache_key").is_none());
        assert_eq!(built["messages"][0]["content"], "[Tool error]\npermission denied");
    }

    #[test]
    fn captures_and_replays_google_extra_content_on_tool_calls() {
        let stream = r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"extra_content":{"google":{"thought_signature":"Sig=="}}}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"grep","arguments":"{}"}},{"index":1,"id":"call_2","type":"function","function":{"name":"read","arguments":"{}"}}]}}]}

data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}

data: [DONE]

"#;
        let mut decoder = Decoder::default();
        for event in testing::events(stream) {
            decoder.event(&event, &|_| {}).unwrap();
        }
        let response = decoder.finish().unwrap();

        let next = Request {
            model: "gemini-3-pro".into(),
            system: vec![],
            messages: vec![
                Message::user("check"),
                response.message,
                Message {
                    role: Role::User,
                    content: vec![
                        Block::ToolResult { tool_use_id: "call_1".into(), content: "ok".into(), is_error: false, images: vec![] },
                        Block::ToolResult { tool_use_id: "call_2".into(), content: "ok".into(), is_error: false, images: vec![] },
                    ],
                },
            ],
            tools: vec![],
            max_output_tokens: None,
            output_limit: None,
            effort: None,
            session_id: None,
        };
        let vertex = "https://aiplatform.googleapis.com/v1beta1/projects/p/locations/global/endpoints/openapi";
        let built = body(&next, &compat(vertex, "gemini-3-pro"));
        let calls = built["messages"][1]["tool_calls"].as_array().unwrap();
        assert_eq!(calls[0]["extra_content"], json!({"google": {"thought_signature": "Sig=="}}));
        assert!(calls[1].get("extra_content").is_none());

        // Switching to api.openai.com or a non-Gemini OpenAI-compat server drops extra_content.
        let openai = body(&next, &compat("https://api.openai.com/v1", "gpt-5"));
        assert!(openai["messages"][1]["tool_calls"][0].get("extra_content").is_none());
        let deepseek = body(&next, &compat("https://api.deepseek.com/v1", "deepseek-reasoner"));
        assert!(deepseek["messages"][1]["tool_calls"][0].get("extra_content").is_none());
    }

    #[test]
    fn replays_reasoning_content_for_interleaved_models_and_omits_for_strict_hosts() {
        let mut decoder = Decoder::default();
        for event in testing::events(STREAM) {
            decoder.event(&event, &|_| {}).unwrap();
        }
        let response = decoder.finish().unwrap();
        let next = Request {
            model: "deepseek-reasoner".into(),
            system: vec![],
            messages: vec![Message::user("go"), response.message],
            tools: vec![],
            max_output_tokens: None,
            output_limit: None,
            effort: None,
            session_id: None,
        };
        let deepseek = body(&next, &compat("https://api.deepseek.com/v1", "deepseek-reasoner"));
        assert_eq!(deepseek["messages"][1]["reasoning_content"], "Think.");

        let openai = body(&next, &compat("https://api.openai.com/v1", "gpt-5"));
        assert!(openai["messages"][1].get("reasoning_content").is_none());

        let gemini = body(&next, &compat("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-3-pro"));
        assert!(gemini["messages"][1].get("reasoning_content").is_none());
    }

    #[test]
    fn decodes_typed_content_chunks_and_deepseek_cache_hits() {
        let stream = r#"data: {"choices":[{"delta":{"content":[{"type":"thinking","thinking":[{"type":"text","text":"Step 1."}]},{"type":"text","text":"Answer."}]}}]}

data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":12,"prompt_cache_hit_tokens":80}}

data: [DONE]

"#;
        let collected = testing::Collected::default();
        let mut decoder = Decoder::default();
        for event in testing::events(stream) {
            decoder.event(&event, &|delta| collected.push(delta)).unwrap();
        }
        let response = decoder.finish().unwrap();
        assert_eq!(collected.text(), "Answer.");
        assert_eq!(response.usage, Some(Usage { input: 20, output: 12, cache_read: 80, cache_write: 0 }));
        assert_eq!(response.message.content[0], Block::Thinking { text: "Step 1.".into(), signature: None });
        assert_eq!(response.message.content[1], Block::Text { text: "Answer.".into() });
    }

    #[test]
    fn tool_result_images_follow_every_tool_message_and_precede_the_users_words() {
        let image = |data: &str| crate::Image::new("image/png", data);
        let request = Request {
            model: "m".into(),
            system: vec![],
            messages: vec![
                Message {
                    role: Role::Assistant,
                    content: vec![
                        Block::ToolUse { id: "c1".into(), name: "shot".into(), input: json!({}) },
                        Block::ToolUse { id: "c2".into(), name: "shot".into(), input: json!({}) },
                    ],
                },
                Message {
                    role: Role::User,
                    content: vec![
                        Block::ToolResult { tool_use_id: "c1".into(), content: "One.".into(), is_error: false, images: vec![image("AA")] },
                        Block::ToolResult { tool_use_id: "c2".into(), content: "Two.".into(), is_error: false, images: vec![image("BB").labelled("b.png"), image("CC")] },
                        Block::Text { text: "and hurry".into() },
                    ],
                },
            ],
            tools: vec![],
            max_output_tokens: None,
            output_limit: None,
            effort: None,
            session_id: None,
        };
        let built = body(&request, &compat("https://api.openai.com/v1", "m"));
        let messages = built["messages"].as_array().unwrap();
        let roles: Vec<_> = messages.iter().map(|message| message["role"].as_str().unwrap()).collect();
        assert_eq!(roles, ["assistant", "tool", "tool", "user"]);
        assert_eq!(messages[1]["content"], "One.");
        let parts = messages[3]["content"].as_array().unwrap();
        let kinds: Vec<_> = parts.iter().map(|part| part["type"].as_str().unwrap()).collect();
        assert_eq!(kinds, ["text", "image_url", "text", "image_url", "text", "image_url", "text"]);
        assert_eq!(parts[0]["text"], "The image returned by tool call c1:");
        assert_eq!(parts[1]["image_url"]["url"], "data:image/png;base64,AA");
        assert_eq!(parts[2]["text"], "The image returned by tool call c2 (b.png):");
        assert_eq!(parts[4]["text"], "The image returned by tool call c2:");
        assert_eq!(parts[6]["text"], "and hurry");
    }

    const STREAM: &str = r#"data: {"choices":[{"delta":{"role":"assistant","reasoning_content":"Think."}}]}

data: {"choices":[{"delta":{"content":"On it."}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_a","function":{"name":"read","arguments":""}}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"path\":\"a.rs\"}"}},{"index":1,"id":"call_b","function":{"name":"ls","arguments":"{}"}}]}}]}

data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}

data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":60}}}

data: [DONE]

"#;

    #[test]
    fn decodes_parallel_tool_calls_and_usage() {
        let collected = testing::Collected::default();
        let mut decoder = Decoder::default();
        for event in testing::events(STREAM) {
            decoder.event(&event, &|delta| collected.push(delta)).unwrap();
        }
        let response = decoder.finish().unwrap();
        assert_eq!(response.stop, StopReason::ToolUse);
        assert_eq!(response.usage, Some(Usage { input: 40, output: 20, cache_read: 60, cache_write: 0 }));
        let calls: Vec<_> = response.message.tool_uses().collect();
        assert_eq!(calls, vec![("call_a", "read", &json!({"path": "a.rs"})), ("call_b", "ls", &json!({}))]);
        assert_eq!(collected.text(), "On it.");
    }

    #[test]
    fn usage_counts_cache_writes_and_every_cached_spelling() {
        let usage = |raw: Value| {
            let mut decoder = Decoder::default();
            decoder.event(&json!({ "choices": [{ "delta": { "content": "x" }, "finish_reason": "stop" }] }), &|_| {}).unwrap();
            decoder.event(&json!({ "choices": [], "usage": raw }), &|_| {}).unwrap();
            decoder.finish().unwrap().usage.unwrap()
        };
        let openrouter = usage(json!({
            "prompt_tokens": 1000, "completion_tokens": 5,
            "prompt_tokens_details": { "cached_tokens": 600, "cache_write_tokens": 300 }
        }));
        assert_eq!(openrouter, Usage { input: 100, output: 5, cache_read: 600, cache_write: 300 });
        let kimi = usage(json!({ "prompt_tokens": 100, "completion_tokens": 5, "cached_tokens": 80 }));
        assert_eq!(kimi, Usage { input: 20, output: 5, cache_read: 80, cache_write: 0 });
    }

    /// Two parallel calls from a server that leaves out `index` and sends the name with every
    /// piece of a call.
    const UNINDEXED: &str = r#"data: {"choices":[{"delta":{"tool_calls":[{"id":"call_a","function":{"name":"read","arguments":"{\"path\":"}}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"id":"call_a","function":{"name":"read","arguments":"\"a.rs\"}"}}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"id":"call_b","function":{"name":"ls","arguments":"{"}}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"}"}}]}}]}

data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}

"#;

    #[test]
    fn calls_without_an_index_or_with_a_repeated_name_stay_apart_and_whole() {
        let mut decoder = Decoder::default();
        for event in testing::events(UNINDEXED) {
            decoder.event(&event, &|_| {}).unwrap();
        }
        let response = decoder.finish().unwrap();
        let calls: Vec<_> = response.message.tool_uses().collect();
        assert_eq!(calls, vec![("call_a", "read", &json!({"path": "a.rs"})), ("call_b", "ls", &json!({}))]);
    }

    #[test]
    fn a_name_is_merged_however_the_server_streams_it() {
        let merged = |pieces: &[&str]| {
            let mut name = String::new();
            for piece in pieces {
                crate::model::merge_name(&mut name, piece);
            }
            name
        };
        assert_eq!(merged(&["read"]), "read");
        assert_eq!(merged(&["read", "read", "read"]), "read");
        assert_eq!(merged(&["r", "re", "read"]), "read");
        assert_eq!(merged(&["web_", "fetch"]), "web_fetch");
    }
}
