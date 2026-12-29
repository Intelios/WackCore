//! Anthropic's Messages API (`anthropic-version: 2026-10-21` on first-party adaptive models,
//! `2023-06-01` on older budget-thinking models and third-party proxies).
//!
//! Reasoning adapts automatically between adaptive thinking (Claude 4.6+, 5.x) and budget-based
//! thinking (Claude 3.7, 4, 4.1, 4.5, and non-Claude proxies). Sampling parameters are only sent
//! when an app asks for them ([`answer_body`]) and the model still has them: modern API versions
//! reject them and extended thinking forbids non-default temperature.

use serde_json::{Map, Value, json};

use crate::{
    Answer, Block, Delta, DeltaSink, Details, Effort, Extras, Keep, LlmError, Message, Request, Response, Role, StopReason,
    Usage, WireFormat,
    compat::{AnthropicThinking, Compat},
    error::ErrorKind,
    extras::number,
    generations::{Claude, Off},
    layout::{Layout, Speaker},
};

pub const VERSION_MODERN: &str = "2026-10-21";
pub const VERSION_COMPAT: &str = "2023-06-01";
const DEFAULT_MAX_TOKENS: u32 = 32_000;
const MIN_BUDGET_TOKENS: u32 = 1_024;
const SEARCH_TOOL: &str = "tool_search_tool_bm25_20251119";
/// Said by the person when a conversation opens with the assistant, a greeting for one. The first
/// message has to be theirs. SillyTavern uses the same words.
pub(crate) const FIRST_WORDS: &str = "Let's get started.";

/// Builds the request. `compat.anthropic_first_party` is true for Anthropic's own endpoint, which
/// gets the newer request fields (automatic caching, eager tool input, tool search). A proxy or
/// another host speaking this format gets only fields that have been part of it for years, since
/// an unknown field is usually refused outright.
pub fn body(request: &Request, compat: &Compat) -> Value {
    let first_party = compat.anthropic_first_party;
    let mut body = Map::new();
    body.insert("model".into(), json!(request.model));
    // The API needs a cap; a model that writes less than the default would refuse it.
    let mut max_tokens = request
        .output_cap(Some(request.max_output_tokens.unwrap_or(DEFAULT_MAX_TOKENS)))
        .unwrap_or(DEFAULT_MAX_TOKENS);
    body.insert("stream".into(), json!(true));
    let cache = json!({ "type": "ephemeral" });
    if first_party {
        // The provider places the cache breakpoint on the last cacheable block itself.
        body.insert("cache_control".into(), cache.clone());
    }

    let mut system: Vec<Value> =
        request.system.iter().map(|part| json!({ "type": "text", "text": part.text })).collect();
    if !first_party && let Some(last) = system.last_mut() {
        last["cache_control"] = cache.clone();
    }
    if !system.is_empty() {
        body.insert("system".into(), Value::Array(system));
    }

    let tools = tools(request, first_party);
    if !tools.is_empty() {
        body.insert("tools".into(), Value::Array(tools));
    }

    if let Some(effort) = request.effort {
        match compat.anthropic_thinking {
            AnthropicThinking::Adaptive => {
                // Messages has no minimal effort: its lowest is low.
                let effort = if effort == Effort::Minimal { Effort::Low } else { effort };
                let thinking = if compat.anthropic_summarized_display {
                    json!({ "type": "adaptive", "display": "summarized" })
                } else {
                    json!({ "type": "adaptive" })
                };
                body.insert("thinking".into(), thinking);
                body.insert("output_config".into(), json!({ "effort": effort.as_str() }));
            }
            AnthropicThinking::Budget => {
                if let Some(budget) = budget_within(budget_for(effort), request, &mut max_tokens) {
                    body.insert("thinking".into(), json!({ "type": "enabled", "budget_tokens": budget }));
                }
            }
        }
    }
    body.insert("max_tokens".into(), json!(max_tokens));

    // Calls made by another provider may carry ids this one refuses (`ids.rs`).
    let mut ids = crate::ids::CallIds::default();
    let mut messages: Vec<Value> = request.messages.iter().filter_map(|item| message(item, &mut ids)).collect();
    // Marks the end of the conversation so far, which the next request will share.
    if !first_party
        && let Some(block) = messages.last_mut().and_then(|message| message["content"].as_array_mut()).and_then(|content| content.last_mut())
    {
        block["cache_control"] = cache;
    }
    body.insert("messages".into(), Value::Array(messages));
    Value::Object(body)
}

fn tools(request: &Request, first_party: bool) -> Vec<Value> {
    let mut tools = Vec::new();
    let mut any_deferred = false;
    for tool in &request.tools {
        let mut entry = json!({ "name": tool.name, "description": tool.description, "input_schema": tool.input_schema });
        if first_party {
            // Large inputs (a whole file) stream as they are written instead of arriving in one
            // burst. The price is that the input is no longer validated for us: see `tool_input`.
            entry["eager_input_streaming"] = json!(true);
            if tool.deferred {
                entry["defer_loading"] = json!(true);
                any_deferred = true;
            }
        }
        tools.push(entry);
    }
    if any_deferred {
        tools.push(json!({ "type": SEARCH_TOOL, "name": "tool_search_tool_bm25" }));
    }
    tools
}

/// `target` made to fit under the reply's cap, which covers the reasoning too. `None` when there
/// is no room to reason at all.
fn budget_within(target: u32, request: &Request, max_tokens: &mut u32) -> Option<u32> {
    // Small explicit caps (e.g. titles) still need max_tokens > budget_tokens when
    // the model requires reasoning; raise up to the model's output ceiling.
    if let Some(asked) = request.max_output_tokens
        && *max_tokens <= MIN_BUDGET_TOKENS
    {
        *max_tokens = request.output_cap(Some(target.saturating_add(asked))).unwrap_or(target.saturating_add(asked));
    }
    (*max_tokens > MIN_BUDGET_TOKENS)
        .then(|| target.min(max_tokens.saturating_sub(MIN_BUDGET_TOKENS)).max(MIN_BUDGET_TOKENS))
}

/// The version for [`answer_body`]. The newer one refuses temperature and its kin on every
/// model, and Claude 4.6 still takes them on the older one.
pub fn answer_version(compat: &Compat) -> &'static str {
    let without_samplers = compat.claude.is_some_and(|claude| !claude.takes_samplers());
    if compat.anthropic_first_party && without_samplers { VERSION_MODERN } else { VERSION_COMPAT }
}

/// What a chat sends: [`body`] with everything [`Extras`] asks for that this model takes.
pub fn answer_body(request: &Request, extras: &Extras, compat: &Compat) -> Value {
    let first_party = compat.anthropic_first_party;
    let mut layout = Layout::new(request, extras, WireFormat::AnthropicMessages, compat.places);
    layout.say_something();
    let (opening, turns) = layout.turns.split_at(layout.opening);

    let mut body = Map::new();
    body.insert("model".into(), json!(request.model));
    // This format has to be given a number. An app that asks for no cap gets all the model can write.
    let mut max_tokens =
        request.output_cap(request.max_output_tokens).or(request.output_limit).unwrap_or(DEFAULT_MAX_TOKENS);
    body.insert("stream".into(), json!(true));

    let words = |text: &str| json!({ "type": "text", "text": text });
    let mut system: Vec<Value> =
        request.system.iter().filter(|part| !part.text.trim().is_empty()).map(|part| words(&part.text)).collect();
    if let (Some(keep), Some(last)) = (layout.system, system.last_mut()) {
        last["cache_control"] = keep.mark();
    }
    for turn in opening {
        let mut block = words(&turn.message.text());
        if let Some(keep) = turn.keep {
            block["cache_control"] = keep.mark();
        }
        system.push(block);
    }

    // Calls made by another provider may carry ids this one refuses (`ids.rs`).
    let mut ids = crate::ids::CallIds::default();
    let mut messages: Vec<Value> = Vec::new();
    for turn in turns {
        let said = turn.message.content.iter().filter(|block| !matches!(block, Block::Text { text } if text.trim().is_empty()));
        let mut content: Vec<Value> = said.filter_map(|item| block(item, &mut ids)).collect();
        if let Some(keep) = turn.keep {
            mark(&mut content, keep);
        }
        let role = match turn.speaker {
            Speaker::System => "system",
            Speaker::User => "user",
            Speaker::Assistant => "assistant",
        };
        if messages.is_empty() && role != "user" {
            messages.push(json!({ "role": "user", "content": [words(FIRST_WORDS)] }));
        }
        messages.push(json!({ "role": role, "content": content }));
    }
    // A reply started for the model may not end in space.
    if let Some(last) = messages.last_mut().filter(|last| last["role"] == "assistant")
        && let Some(block) = last["content"].as_array_mut().and_then(|content| content.last_mut())
        && let Some(text) = block["text"].as_str().map(|text| text.trim_end().to_string())
    {
        block["text"] = json!(text);
    }

    if !system.is_empty() {
        body.insert("system".into(), Value::Array(system));
    }
    let tools = tools(request, first_party);
    if !tools.is_empty() {
        body.insert("tools".into(), Value::Array(tools));
    }

    let sampling = extras.fitting(request, compat);
    for (key, value) in [("temperature", sampling.temperature), ("top_p", sampling.top_p)] {
        if let Some(value) = value.and_then(number) {
            body.insert(key.into(), value);
        }
    }
    if let Some(top_k) = sampling.top_k {
        body.insert("top_k".into(), json!(top_k));
    }
    let stop: Vec<&String> = sampling.stop.iter().filter(|text| !text.trim().is_empty()).collect();
    if !stop.is_empty() {
        body.insert("stop_sequences".into(), json!(stop));
    }

    let (thinking, effort) = thinking(request, extras, compat, &mut max_tokens);
    if let Some(thinking) = thinking {
        body.insert("thinking".into(), thinking);
    }
    if let Some(effort) = effort {
        body.insert("output_config".into(), json!({ "effort": effort }));
    }
    body.insert("max_tokens".into(), json!(max_tokens));
    body.insert("messages".into(), Value::Array(messages));
    Value::Object(body)
}

/// Marks the end of a message for the cache. A thought can't carry a mark.
fn mark(content: &mut [Value], keep: Keep) {
    let carries = |block: &&mut Value| !matches!(block["type"].as_str(), Some("thinking" | "redacted_thinking"));
    if let Some(last) = content.iter_mut().rev().find(carries) {
        last["cache_control"] = keep.mark();
    }
}

/// The `thinking` field and the effort beside it.
fn thinking(request: &Request, extras: &Extras, compat: &Compat, max_tokens: &mut u32) -> (Option<Value>, Option<&'static str>) {
    let asked = extras.thinking;
    if asked.off {
        return match compat.claude.map(Claude::off) {
            Some(Off::Unasked) => (None, None),
            Some(Off::Disabled) | None => (Some(json!({ "type": "disabled" })), None),
            Some(Off::BetweenTools) => (Some(json!({ "type": "between_tools" })), None),
            Some(Off::Never) => (None, Some("low")),
        };
    }
    let adaptive = match compat.claude {
        Some(claude) => claude.takes_effort(),
        None => compat.anthropic_thinking == AnthropicThinking::Adaptive,
    };
    if !adaptive {
        let target = asked.budget.or(request.effort.map(budget_for));
        let budget = target.and_then(|target| budget_within(target, request, max_tokens));
        return (budget.map(|budget| json!({ "type": "enabled", "budget_tokens": budget })), None);
    }
    // With no level it thinks as it would by itself, and only a model that does has thoughts to show.
    let unasked = compat.claude.is_some_and(Claude::thinks_unasked);
    if request.effort.is_none() && !(unasked && asked.shown.is_some()) {
        return (None, None);
    }
    let mut thinking = json!({ "type": "adaptive" });
    if let Some(shown) = asked.shown.filter(|_| compat.claude.is_some()) {
        thinking["display"] = json!(if shown { "summarized" } else { "omitted" });
    }
    // Messages has no minimal effort: its lowest is low.
    let effort = request.effort.map(|effort| if effort == Effort::Minimal { "low" } else { effort.as_str() });
    (Some(thinking), effort)
}

fn budget_for(effort: Effort) -> u32 {
    match effort {
        Effort::Minimal => 1_024,
        Effort::Low => 2_048,
        Effort::Medium => 8_192,
        Effort::High => 16_384,
        Effort::Xhigh | Effort::Max => 24_576,
    }
}

fn message(message: &Message, ids: &mut crate::ids::CallIds) -> Option<Value> {
    let content: Vec<Value> = message.content.iter().filter_map(|item| block(item, ids)).collect();
    if content.is_empty() {
        return None;
    }
    let role = match message.role {
        Role::User => "user",
        Role::Assistant => "assistant",
    };
    Some(json!({ "role": role, "content": content }))
}

fn block(block: &Block, ids: &mut crate::ids::CallIds) -> Option<Value> {
    Some(match block {
        Block::Text { text } if text.is_empty() => return None,
        Block::Text { text } => json!({ "type": "text", "text": text }),
        Block::Thinking { text, signature: Some(signature) } => {
            json!({ "type": "thinking", "thinking": text, "signature": signature })
        }
        Block::Thinking { signature: None, .. } => return None,
        Block::ToolUse { id, name, input } => {
            let input = if input.is_object() { input.clone() } else { json!({}) };
            json!({ "type": "tool_use", "id": ids.call(id), "name": name, "input": input })
        }
        Block::ToolResult { tool_use_id, content, is_error, images } if images.is_empty() => {
            json!({ "type": "tool_result", "tool_use_id": ids.result(tool_use_id), "content": content, "is_error": is_error })
        }
        // Pictures go inside the result, after its text, so the model reads them as the tool's.
        Block::ToolResult { tool_use_id, content, is_error, images } => {
            let mut parts = Vec::new();
            if !content.is_empty() {
                parts.push(json!({ "type": "text", "text": content }));
            }
            parts.extend(images.iter().map(|image| image_block(&image.media_type, &image.data)));
            json!({ "type": "tool_result", "tool_use_id": ids.result(tool_use_id), "content": parts, "is_error": is_error })
        }
        Block::Image { media_type, data, .. } => image_block(media_type, data),
        Block::Opaque { format: WireFormat::AnthropicMessages, value } => value.clone(),
        Block::Opaque { .. } => return None,
    })
}

fn image_block(media_type: &str, data: &str) -> Value {
    json!({ "type": "image", "source": { "type": "base64", "media_type": media_type, "data": data } })
}

enum Partial {
    Text(String),
    Thinking { text: String, signature: Option<String> },
    ToolUse { id: String, name: String, json: String },
    /// A block we do not model, kept whole. `json` collects its input when it streams one.
    Other { value: Value, json: String },
}

#[derive(Default)]
pub struct Decoder {
    blocks: Vec<Option<Partial>>,
    stop: Option<String>,
    usage: Option<Usage>,
    details: Details,
}

impl Decoder {
    pub fn event(&mut self, data: &Value, deltas: DeltaSink<'_>) -> Result<(), LlmError> {
        match data["type"].as_str().unwrap_or_default() {
            "message_start" => {
                let message = &data["message"];
                self.details.id = message["id"].as_str().map(str::to_string);
                self.details.model = message["model"].as_str().map(str::to_string);
                self.read_usage(&message["usage"]);
            }
            "content_block_start" => {
                let index = data["index"].as_u64().unwrap_or(0) as usize;
                let start = &data["content_block"];
                let partial = match start["type"].as_str().unwrap_or_default() {
                    "text" => Partial::Text(text(&start["text"])),
                    "thinking" => Partial::Thinking {
                        text: text(&start["thinking"]),
                        signature: start["signature"].as_str().filter(|s| !s.is_empty()).map(str::to_string),
                    },
                    "tool_use" => {
                        let others = self.blocks.iter().flatten().filter_map(|block| match block {
                            Partial::ToolUse { id, .. } => Some(id.as_str()),
                            _ => None,
                        });
                        let id = crate::model::own_call_id(&text(&start["id"]), others);
                        let name = text(&start["name"]);
                        deltas(Delta::ToolStart { id: id.clone(), name: name.clone() });
                        Partial::ToolUse { id, name, json: String::new() }
                    }
                    _ => Partial::Other { value: start.clone(), json: String::new() },
                };
                if self.blocks.len() <= index {
                    self.blocks.resize_with(index + 1, || None);
                }
                self.blocks[index] = Some(partial);
            }
            "content_block_delta" => {
                let index = data["index"].as_u64().unwrap_or(0) as usize;
                let delta = &data["delta"];
                let Some(Some(partial)) = self.blocks.get_mut(index) else {
                    return Ok(());
                };
                match (delta["type"].as_str().unwrap_or_default(), partial) {
                    ("text_delta", Partial::Text(buffer)) => {
                        let piece = text(&delta["text"]);
                        if !piece.is_empty() {
                            buffer.push_str(&piece);
                            deltas(Delta::Text(piece));
                        }
                    }
                    ("thinking_delta", Partial::Thinking { text: buffer, .. }) => {
                        let piece = text(&delta["thinking"]);
                        if !piece.is_empty() {
                            buffer.push_str(&piece);
                            deltas(Delta::Thinking(piece));
                        }
                    }
                    ("signature_delta", Partial::Thinking { signature, .. }) => {
                        signature.get_or_insert_with(String::new).push_str(&text(&delta["signature"]));
                    }
                    ("input_json_delta", Partial::ToolUse { id, json, .. }) => {
                        let piece = text(&delta["partial_json"]);
                        json.push_str(&piece);
                        deltas(Delta::ToolInput { id: id.clone(), json: piece });
                    }
                    ("input_json_delta", Partial::Other { json, .. }) => json.push_str(&text(&delta["partial_json"])),
                    _ => {}
                }
            }
            "message_delta" => {
                if let Some(stop) = data["delta"]["stop_reason"].as_str() {
                    self.stop = Some(stop.to_string());
                    self.details.stop = self.stop.clone();
                }
                self.read_usage(&data["usage"]);
            }
            "error" => {
                let error = &data["error"];
                let code = crate::error::json_error_code(&error["type"])
                    .or_else(|| crate::error::json_error_code(&error["code"]))
                    .unwrap_or_default();
                return Err(LlmError::from_stream(&code, error["message"].as_str().unwrap_or_default()));
            }
            _ => {}
        }
        Ok(())
    }

    /// Later events repeat earlier counts and add the output, so each field keeps its latest value.
    fn read_usage(&mut self, usage: &Value) {
        if !usage.is_object() {
            return;
        }
        let current = self.usage.get_or_insert_with(Usage::default);
        let set = |field: &mut u64, key: &str| {
            if let Some(count) = usage[key].as_u64() {
                *field = count;
            }
        };
        set(&mut current.input, "input_tokens");
        set(&mut current.output, "output_tokens");
        set(&mut current.cache_read, "cache_read_input_tokens");
        set(&mut current.cache_write, "cache_creation_input_tokens");
        let details = &mut self.details;
        details.usage = self.usage;
        details.cache_reported |= usage["cache_read_input_tokens"].is_u64();
        if let Some(tokens) = usage["cache_creation"]["ephemeral_1h_input_tokens"].as_u64() {
            details.cache_write_hour = tokens;
        }
        if let Some(tokens) = usage["output_tokens_details"]["thinking_tokens"].as_u64() {
            details.reasoning_tokens = Some(tokens);
        }
    }

    pub fn details(&self) -> &Details {
        &self.details
    }

    /// [`Decoder::finish`] with everything else the provider said.
    pub fn answer(mut self) -> Result<Answer, LlmError> {
        let details = std::mem::take(&mut self.details);
        let mut response = self.finish()?;
        // Cut short all the same, by the end of the model's window rather than the reply's cap.
        if details.stop.as_deref() == Some("model_context_window_exceeded") {
            response.stop = StopReason::MaxTokens;
        }
        Ok(Answer { response, others: Vec::new(), details })
    }

    pub fn finish(self) -> Result<Response, LlmError> {
        let Some(stop) = self.stop else {
            return Err(LlmError::new(ErrorKind::Network, "The provider's reply ended before it was complete."));
        };
        let mut content = Vec::new();
        for partial in self.blocks.into_iter().flatten() {
            match partial {
                Partial::Text(text) if text.is_empty() => {}
                Partial::Text(text) => content.push(Block::Text { text }),
                Partial::Thinking { text, signature } => {
                    if !text.is_empty() || signature.is_some() {
                        content.push(Block::Thinking { text, signature });
                    }
                }
                Partial::ToolUse { id, name, json } => {
                    content.push(Block::ToolUse { id, name, input: tool_input(&json) });
                }
                Partial::Other { mut value, json } => {
                    if !json.is_empty() {
                        value["input"] = tool_input(&json);
                    }
                    content.push(Block::Opaque { format: WireFormat::AnthropicMessages, value });
                }
            }
        }
        let stop = match stop.as_str() {
            "end_turn" | "stop_sequence" => StopReason::EndTurn,
            "tool_use" => StopReason::ToolUse,
            "max_tokens" => StopReason::MaxTokens,
            "refusal" => StopReason::Refusal,
            other => StopReason::Other(other.to_string()),
        };
        Ok(Response { message: Message { role: Role::Assistant, content }, stop, usage: self.usage })
    }
}

/// Parses a tool's streamed input. With eager streaming the provider no longer checks it, so a
/// reply cut short leaves broken JSON: that comes back as the raw string for the caller to refuse.
///
/// What models commonly get wrong is mended first, without ever completing what is missing:
/// raw control characters and invalid escapes inside strings ([`repair_json`], a regex's `\d`
/// written unescaped), and an object sent as a JSON string of itself.
pub(crate) fn tool_input(json: &str) -> Value {
    if json.trim().is_empty() {
        return json!({});
    }
    let parse = |text: &str| match serde_json::from_str::<Value>(text) {
        Ok(Value::String(inner)) => serde_json::from_str::<Value>(&inner).ok().filter(Value::is_object),
        Ok(value) => Some(value).filter(Value::is_object),
        Err(_) => None,
    };
    parse(json).or_else(|| parse(&repair_json(json))).unwrap_or_else(|| Value::String(json.to_string()))
}

/// Mends JSON whose strings hold what JSON forbids: a raw control character (a newline typed
/// into a string) is escaped, and a backslash before a character that cannot be escaped is
/// doubled. Nothing outside strings changes, and nothing is added at the end, so JSON cut short
/// stays broken.
pub(crate) fn repair_json(json: &str) -> String {
    let mut out = String::with_capacity(json.len() + 16);
    let mut in_string = false;
    let mut chars = json.chars().peekable();
    while let Some(ch) = chars.next() {
        if !in_string {
            out.push(ch);
            in_string = ch == '"';
            continue;
        }
        match ch {
            '"' => {
                out.push(ch);
                in_string = false;
            }
            '\\' => match chars.peek().copied() {
                Some(next @ ('"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't')) => {
                    out.push('\\');
                    out.push(next);
                    chars.next();
                }
                Some('u') => {
                    let digits: String = chars.clone().skip(1).take(4).collect();
                    if digits.len() == 4 && digits.chars().all(|digit| digit.is_ascii_hexdigit()) {
                        out.push_str("\\u");
                        out.push_str(&digits);
                        for _ in 0..5 {
                            chars.next();
                        }
                    } else {
                        out.push_str("\\\\");
                    }
                }
                _ => out.push_str("\\\\"),
            },
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            control if (control as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", control as u32)),
            other => out.push(other),
        }
    }
    out
}

fn text(value: &Value) -> String {
    value.as_str().unwrap_or_default().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SystemPart, ToolDef, testing};

    fn request() -> Request {
        Request {
            model: "claude-opus-5-5".into(),
            system: vec![SystemPart { text: "Be brief.".into() }],
            messages: vec![Message::user("hi")],
            tools: vec![
                ToolDef { name: "read".into(), description: "Reads".into(), input_schema: json!({"type": "object"}), deferred: false },
                ToolDef { name: "browser".into(), description: "Browses".into(), input_schema: json!({"type": "object"}), deferred: true },
            ],
            max_output_tokens: None,
            output_limit: None,
            effort: Some(Effort::High),
            session_id: None,
        }
    }

    fn first_party(model: &str) -> Compat {
        Compat::resolve(WireFormat::AnthropicMessages, "https://api.anthropic.com", model)
    }

    fn proxy(model: &str) -> Compat {
        Compat::resolve(WireFormat::AnthropicMessages, "https://proxy.example", model)
    }

    /// A chat asks for no cap, and this format can't be sent without a number.
    #[test]
    fn a_chat_that_asks_for_no_cap_gets_all_the_model_can_write() {
        let compat = first_party("claude-opus-5-5");
        let most = |request: Request| answer_body(&request, &Extras::default(), &compat)["max_tokens"].clone();
        assert_eq!(most(Request { output_limit: Some(128_000), ..request() }), 128_000);
        assert_eq!(most(Request { output_limit: Some(128_000), max_output_tokens: Some(900), ..request() }), 900);
        assert_eq!(most(request()), DEFAULT_MAX_TOKENS, "for a model nobody knows");
    }

    #[test]
    fn the_cap_is_the_default_unless_the_model_writes_less() {
        let compat = first_party("claude-opus-5-5");
        assert_eq!(body(&request(), &compat)["max_tokens"], DEFAULT_MAX_TOKENS);
        let small = Request { output_limit: Some(8_192), ..request() };
        assert_eq!(body(&small, &compat)["max_tokens"], 8_192);
        let large = Request { output_limit: Some(128_000), ..request() };
        assert_eq!(body(&large, &compat)["max_tokens"], DEFAULT_MAX_TOKENS);
        let compaction = Request { max_output_tokens: Some(8_000), output_limit: Some(4_096), ..request() };
        assert_eq!(body(&compaction, &compat)["max_tokens"], 4_096);
    }

    #[test]
    fn body_defers_tools_only_with_native_search() {
        let native = body(&request(), &first_party("claude-opus-5-5"));
        assert_eq!(native["tools"][1]["defer_loading"], true);
        assert_eq!(native["tools"][2]["type"], SEARCH_TOOL);
        assert_eq!(native["thinking"], json!({ "type": "adaptive", "display": "summarized" }));
        assert_eq!(native["output_config"]["effort"], "high");
        assert!(native.get("temperature").is_none());

        assert_eq!(native["tools"][0]["eager_input_streaming"], true);
        assert_eq!(native["cache_control"]["type"], "ephemeral");
        assert!(native["system"][0].get("cache_control").is_none());

        // Another host gets explicit cache marks, no newer fields, and no `display` knob.
        let plain = body(&request(), &proxy("claude-opus-5-5"));
        assert!(plain["tools"][1].get("defer_loading").is_none());
        assert!(plain["tools"][0].get("eager_input_streaming").is_none());
        assert_eq!(plain["tools"].as_array().unwrap().len(), 2);
        assert!(plain.get("cache_control").is_none());
        assert_eq!(plain["system"][0]["cache_control"]["type"], "ephemeral");
        assert_eq!(plain["messages"][0]["content"][0]["cache_control"]["type"], "ephemeral");
        assert_eq!(plain["thinking"], json!({ "type": "adaptive" }));
        assert_eq!(plain["output_config"]["effort"], "high");
    }

    #[test]
    fn older_claude_models_use_budget_thinking_with_safe_max_tokens() {
        let req = Request { model: "claude-sonnet-4-5-20250929".into(), ..request() };
        let built = body(&req, &first_party(&req.model));
        assert_eq!(built["thinking"], json!({ "type": "enabled", "budget_tokens": 16_384 }));
        assert!(built.get("output_config").is_none());
        assert_eq!(built["max_tokens"], 32_000);

        // Small output_limit clamps budget strictly below max_tokens.
        let capped = Request { output_limit: Some(8_192), ..req.clone() };
        let built = body(&capped, &first_party(&capped.model));
        assert_eq!(built["max_tokens"], 8_192);
        assert_eq!(built["thinking"]["budget_tokens"], 7_168);

        // A small explicit max_output_tokens (e.g. titles) bumps max_tokens above the budget.
        let title = Request { max_output_tokens: Some(256), effort: Some(Effort::Minimal), ..req.clone() };
        let built = body(&title, &first_party(&title.model));
        assert_eq!(built["max_tokens"], 1_280);
        assert_eq!(built["thinking"]["budget_tokens"], 1_024);

        // Hard output_limit <= 1024 omits thinking rather than sending an invalid budget.
        let tiny = Request { output_limit: Some(1_024), effort: Some(Effort::Minimal), ..req };
        let built = body(&tiny, &first_party(&tiny.model));
        assert!(built.get("thinking").is_none());
    }

    #[test]
    fn unsigned_thinking_and_foreign_blocks_are_not_replayed() {
        let mut request = request();
        request.messages.push(Message {
            role: Role::Assistant,
            content: vec![
                Block::Thinking { text: "hm".into(), signature: None },
                Block::Opaque { format: WireFormat::OpenaiResponses, value: json!({"type": "reasoning"}) },
                Block::ToolUse { id: "t1".into(), name: "read".into(), input: Value::String("{\"pa".into()) },
            ],
        });
        let body = body(&request, &proxy(&request.model));
        let content = body["messages"][1]["content"].as_array().unwrap();
        assert_eq!(content.len(), 1);
        assert_eq!(content[0]["input"], json!({}));
    }

    #[test]
    fn tool_result_images_go_inside_the_result() {
        let mut request = request();
        let image = crate::Image::new("image/png", "AAAA");
        request.messages.push(Message {
            role: Role::User,
            content: vec![
                Block::ToolResult { tool_use_id: "t1".into(), content: "Shot.".into(), is_error: false, images: vec![image.clone()] },
                Block::ToolResult { tool_use_id: "t2".into(), content: "Plain.".into(), is_error: false, images: vec![] },
                Block::ToolResult { tool_use_id: "t3".into(), content: String::new(), is_error: false, images: vec![image] },
            ],
        });
        let body = body(&request, &first_party(&request.model));
        let content = &body["messages"][1]["content"];
        assert_eq!(content[0]["content"][0], json!({"type": "text", "text": "Shot."}));
        assert_eq!(content[0]["content"][1]["type"], "image");
        assert_eq!(content[0]["content"][1]["source"], json!({"type": "base64", "media_type": "image/png", "data": "AAAA"}));
        // Without pictures the result is the plain string it always was.
        assert_eq!(content[1]["content"], "Plain.");
        // An empty text sends no empty text block.
        assert_eq!(content[2]["content"].as_array().unwrap().len(), 1);
        assert_eq!(content[2]["content"][0]["type"], "image");
    }

    const STREAM: &str = r#"event: message_start
data: {"type":"message_start","message":{"usage":{"input_tokens":12,"cache_read_input_tokens":300,"cache_creation_input_tokens":40,"output_tokens":1}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Look first."}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig"}}

event: content_block_start
data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Reading."}}

event: content_block_start
data: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_1","name":"read","input":{}}}

event: content_block_delta
data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"path\":"}}

event: content_block_delta
data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"\"a.rs\"}"}}

event: content_block_start
data: {"type":"content_block_start","index":3,"content_block":{"type":"server_tool_use","id":"srv_1","name":"tool_search_tool_bm25","input":{}}}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":25}}

event: message_stop
data: {"type":"message_stop"}

"#;

    #[test]
    fn decodes_a_reply_with_thinking_text_and_a_tool_call() {
        let collected = testing::Collected::default();
        let mut decoder = Decoder::default();
        for event in testing::events(STREAM) {
            decoder.event(&event, &|delta| collected.push(delta)).unwrap();
        }
        let response = decoder.finish().unwrap();
        assert_eq!(response.stop, StopReason::ToolUse);
        assert_eq!(response.usage, Some(Usage { input: 12, output: 25, cache_read: 300, cache_write: 40 }));
        assert_eq!(collected.text(), "Reading.");
        let content = &response.message.content;
        assert_eq!(content[0], Block::Thinking { text: "Look first.".into(), signature: Some("sig".into()) });
        assert_eq!(content[2], Block::ToolUse { id: "toolu_1".into(), name: "read".into(), input: json!({"path": "a.rs"}) });
        assert!(matches!(&content[3], Block::Opaque { format: WireFormat::AnthropicMessages, .. }));
    }

    #[test]
    fn calls_another_provider_made_go_out_with_ids_this_one_takes() {
        // Two turns from Kimi, which names every first call `functions.read:0`.
        let turn = |text: &str| {
            [
                Message { role: Role::Assistant, content: vec![Block::ToolUse { id: "functions.read:0".into(), name: "read".into(), input: json!({}) }] },
                Message {
                    role: Role::User,
                    content: vec![Block::ToolResult { tool_use_id: "functions.read:0".into(), content: text.into(), is_error: false, images: vec![] }],
                },
            ]
        };
        let messages = [vec![Message::user("go")], turn("one").to_vec(), turn("two").to_vec(), vec![
            Message { role: Role::Assistant, content: vec![Block::ToolUse { id: "toolu_01A".into(), name: "read".into(), input: json!({}) }] },
        ]]
        .concat();
        let body = body(&Request { messages, ..request() }, &first_party("claude-opus-5-5"));
        let ids: Vec<&str> = body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|message| message["content"].as_array().unwrap())
            .filter_map(|block| block["id"].as_str().or(block["tool_use_id"].as_str()))
            .collect();
        assert_eq!(ids, ["functions_read_0", "functions_read_0", "functions_read_0_2", "functions_read_0_2", "toolu_01A"]);
    }

    #[test]
    fn tool_input_mends_what_models_get_wrong_and_nothing_else() {
        // A raw newline and an unescaped regex escape inside strings.
        assert_eq!(tool_input("{\"pattern\": \"\\d+\\s\", \"text\": \"a\nb\"}"), json!({ "pattern": "\\d+\\s", "text": "a\nb" }));
        // Valid escapes and \u sequences are kept as they are.
        assert_eq!(tool_input("{\"a\": \"q\\\"\\u00e9\\n\", \"b\": \"\\uZZ\"}"), json!({ "a": "q\"é\n", "b": "\\uZZ" }));
        // An object sent as a string of itself.
        assert_eq!(tool_input("\"{\\\"path\\\": \\\"a.rs\\\"}\""), json!({ "path": "a.rs" }));
        // Cut short stays broken, even after mending.
        assert!(tool_input("{\"text\": \"a\nb").is_string());
        assert_eq!(repair_json("{\"k\": [1, 2]}"), "{\"k\": [1, 2]}");
    }

    #[test]
    fn a_stream_cut_short_is_a_network_error_and_broken_input_stays_raw() {
        assert_eq!(Decoder::default().finish().unwrap_err().kind, ErrorKind::Network);
        assert_eq!(tool_input("{\"path\": \"a"), Value::String("{\"path\": \"a".into()));
        assert_eq!(tool_input(""), json!({}));
    }

    #[test]
    fn an_error_event_is_sorted_by_its_type() {
        let event = json!({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}});
        let error = Decoder::default().event(&event, &|_| {}).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unavailable);
    }

    /// Some servers give every call of a reply the same id, and no result could be told from another then.
    #[test]
    fn two_calls_of_a_reply_never_share_an_id() {
        let stream = r#"event: message_start
data: {"type":"message_start","message":{"usage":{"input_tokens":1}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"call","name":"read","input":{}}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"path\":\"a.rs\"}"}}

event: content_block_start
data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"call","name":"ls","input":{}}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"path\":\"src\"}"}}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":2}}

event: message_stop
data: {"type":"message_stop"}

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
