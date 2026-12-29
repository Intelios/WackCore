//! Google's native Generative AI API (`streamGenerateContent?alt=sse`).
//!
//! Handles Gemini's `systemInstruction`, `contents` (`user` / `model`), `functionDeclarations`,
//! `functionCall` / `functionResponse`, `inlineData` images, `thinkingConfig` (`thinkingLevel` on
//! Gemini 3+/4+ vs `thinkingBudget` on Gemini 2.5), `thought: true` streaming parts, and full
//! `thoughtSignature` preservation across thought, text and function-call parts.

use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value, json};

use crate::{
    Answer, Block, Delta, DeltaSink, Details, Effort, Extras, LlmError, Message, Request, Response, Role, StopReason, Usage, WireFormat,
    compat::{Compat, GeminiThinking},
    error::ErrorKind,
    extras::number,
    generations::Gemini,
    layout::Layout,
    model::synthetic_call_id,
};

/// What Google takes in place of the signature of a call that Gemini didn't make.
pub(crate) const SKIP_THOUGHT_SIGNATURE: &str = "skip_thought_signature_validator";
/// The most `stopSequences` a request may have.
const MOST_STOPS: usize = 5;

pub fn body(request: &Request, compat: &Compat) -> Value {
    let mut body = Map::new();

    let system: Vec<&str> = request.system.iter().map(|part| part.text.as_str()).collect();
    if !system.is_empty() {
        body.insert("systemInstruction".into(), json!({ "parts": [{ "text": system.join("\n\n") }] }));
    }

    let mut generation = Map::new();
    if let Some(max) = request.output_cap(request.max_output_tokens) {
        generation.insert("maxOutputTokens".into(), json!(max));
    }
    if let Some(effort) = request.effort {
        let thinking = match compat.gemini_thinking {
            GeminiThinking::Level => {
                let level = match effort {
                    Effort::Minimal => "MINIMAL",
                    Effort::Low => "LOW",
                    Effort::Medium => "MEDIUM",
                    Effort::High | Effort::Xhigh | Effort::Max => "HIGH",
                };
                json!({ "includeThoughts": true, "thinkingLevel": level })
            }
            GeminiThinking::Budget => json!({ "includeThoughts": true, "thinkingBudget": budget_for(effort) }),
        };
        generation.insert("thinkingConfig".into(), thinking);
    }
    if !generation.is_empty() {
        body.insert("generationConfig".into(), Value::Object(generation));
    }
    body.insert("contents".into(), Value::Array(contents(request.messages.iter(), compat)));
    if !request.tools.is_empty() {
        body.insert("tools".into(), tools(request));
    }

    Value::Object(body)
}

/// What a chat sends: [`body`] with everything [`Extras`] asks for that this model takes.
pub fn answer_body(request: &Request, extras: &Extras, compat: &Compat) -> Value {
    let mut layout = Layout::new(request, extras, WireFormat::GoogleGenerativeAi, compat.places);
    layout.say_something();
    let (opening, turns) = layout.turns.split_at(layout.opening);

    let mut body = Map::new();
    let system: Vec<String> = request
        .system
        .iter()
        .map(|part| part.text.clone())
        .chain(opening.iter().map(|turn| turn.message.text()))
        .filter(|text| !text.is_empty())
        .collect();
    if !system.is_empty() {
        body.insert("systemInstruction".into(), json!({ "parts": [{ "text": system.join("\n\n") }] }));
    }

    let mut generation = Map::new();
    if let Some(max) = request.output_cap(request.max_output_tokens) {
        generation.insert("maxOutputTokens".into(), json!(max));
    }
    let sampling = extras.fitting(request, compat);
    for (key, value) in [
        ("temperature", sampling.temperature),
        ("topP", sampling.top_p),
        ("frequencyPenalty", sampling.frequency_penalty),
        ("presencePenalty", sampling.presence_penalty),
    ] {
        if let Some(value) = value.and_then(number) {
            generation.insert(key.into(), value);
        }
    }
    if let Some(top_k) = sampling.top_k {
        generation.insert("topK".into(), json!(top_k));
    }
    if !sampling.stop.is_empty() {
        generation.insert("stopSequences".into(), json!(sampling.stop.iter().take(MOST_STOPS).collect::<Vec<_>>()));
    }
    if let Some(seed) = sampling.seed {
        generation.insert("seed".into(), json!(seed));
    }
    if let Some(thinking) = thinking(request, extras, compat) {
        generation.insert("thinkingConfig".into(), thinking);
    }
    if !generation.is_empty() {
        body.insert("generationConfig".into(), Value::Object(generation));
    }

    body.insert("contents".into(), Value::Array(contents(turns.iter().map(|turn| turn.message.as_ref()), compat)));
    if !request.tools.is_empty() {
        body.insert("tools".into(), tools(request));
    }
    Value::Object(body)
}

fn thinking(request: &Request, extras: &Extras, compat: &Compat) -> Option<Value> {
    let asked = extras.thinking;
    let mut config = Map::new();
    // The settings are an error on a model that doesn't think. With a level the app knows it
    // does; without one this has to.
    let thinks = compat.gemini.is_some_and(Gemini::thinks);
    if let Some(shown) = asked.shown.filter(|_| thinks || request.effort.is_some()) {
        config.insert("includeThoughts".into(), json!(shown));
    }
    let least_budget = compat.gemini.map_or(0, Gemini::least_budget);
    match compat.gemini_thinking {
        GeminiThinking::Level => {
            // Gemma isn't Gemini, and its lowest is all but nothing.
            let least = compat.least_effort().unwrap_or(Effort::Minimal);
            if let Some(level) = if asked.off { Some(least) } else { request.effort } {
                config.insert("thinkingLevel".into(), json!(level.as_str().to_ascii_uppercase()));
            }
        }
        GeminiThinking::Budget => {
            if let Some(budget) = if asked.off { Some(least_budget) } else { request.effort.map(budget_for) } {
                config.insert("thinkingBudget".into(), json!(budget));
            }
        }
    }
    (!config.is_empty()).then_some(Value::Object(config))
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

/// `messages` as Gemini takes them.
fn contents<'a>(messages: impl Iterator<Item = &'a Message>, compat: &Compat) -> Vec<Value> {
    // Build tool_use_id → tool_name and track which call ids originated from the server so
    // `functionResponse` can name every tool cleanly and echo server ids only when present. Both
    // are read along the way: another provider may use an id again for a later call (`ids.rs`),
    // and a result answers the latest one before it.
    let mut call_names: HashMap<&str, &str> = HashMap::new();
    let mut server_ids: HashSet<&str> = HashSet::new();

    let mut contents: Vec<Value> = Vec::new();
    for message in messages {
        for block in &message.content {
            match block {
                Block::ToolUse { id, name, .. } => {
                    call_names.insert(id.as_str(), name.as_str());
                    server_ids.remove(id.as_str());
                }
                Block::Opaque { format: WireFormat::GoogleGenerativeAi, value }
                    if value["type"] == "call_meta" && value["server_id"].as_bool() == Some(true) =>
                {
                    if let Some(call_id) = value["call_id"].as_str() {
                        server_ids.insert(call_id);
                    }
                }
                _ => {}
            }
        }
        let (role, parts) = encode_message(message, compat, &call_names, &server_ids);
        if parts.is_empty() {
            continue;
        }
        // Gemini requires strictly alternating `user` and `model` turns; merge adjacent same-role
        // messages (e.g. an app note right before a user message).
        if let Some(last) = contents.last_mut()
            && last["role"].as_str() == Some(role)
            && let Some(existing) = last["parts"].as_array_mut()
        {
            existing.extend(parts);
        } else {
            contents.push(json!({ "role": role, "parts": parts }));
        }
    }
    contents
}

fn tools(request: &Request) -> Value {
    let declarations: Vec<Value> = request
        .tools
        .iter()
        .map(|tool| {
            let mut decl = Map::new();
            decl.insert("name".into(), json!(tool.name));
            decl.insert("description".into(), json!(tool.description));
            let params = sanitize_schema(&tool.input_schema);
            if params.is_object() {
                decl.insert("parameters".into(), params);
            }
            Value::Object(decl)
        })
        .collect();
    json!([{ "functionDeclarations": declarations }])
}

struct CallMeta<'a> {
    signature: Option<&'a str>,
    server_id: bool,
}

fn encode_message<'a>(
    message: &'a Message,
    compat: &Compat,
    call_names: &HashMap<&str, &str>,
    server_ids: &HashSet<&str>,
) -> (&'static str, Vec<Value>) {
    match message.role {
        Role::Assistant => {
            let mut call_meta: HashMap<&str, CallMeta<'a>> = HashMap::new();
            let mut has_any_signature = false;
            for block in &message.content {
                if let Block::Opaque { format: WireFormat::GoogleGenerativeAi, value } = block {
                    match value["type"].as_str() {
                        Some("thought_signature")
                            if value["signature"].as_str().is_some_and(|s| !s.is_empty()) =>
                        {
                            has_any_signature = true;
                        }
                        Some("call_meta") => {
                            if let Some(call_id) = value["call_id"].as_str() {
                                let signature = value["signature"].as_str().filter(|s| !s.is_empty());
                                if signature.is_some() {
                                    has_any_signature = true;
                                }
                                call_meta.insert(
                                    call_id,
                                    CallMeta {
                                        signature,
                                        server_id: value["server_id"].as_bool().unwrap_or(false),
                                    },
                                );
                            }
                        }
                        Some("text_signature")
                            if value["signature"].as_str().is_some_and(|s| !s.is_empty()) =>
                        {
                            has_any_signature = true;
                        }
                        Some("part")
                            if value["part"]["thoughtSignature"].as_str().is_some_and(|s| !s.is_empty())
                                || value["part"]["thought_signature"].as_str().is_some_and(|s| !s.is_empty()) =>
                        {
                            has_any_signature = true;
                        }
                        _ => {}
                    }
                }
            }

            let mut parts = Vec::new();
            let mut attached_call_sig = false;
            for (index, block) in message.content.iter().enumerate() {
                match block {
                    // Display-only reasoning (including Anthropic-signed thinking from another turn)
                    // is never replayed to Gemini; Gemini's own signed thoughts ride in `Opaque`.
                    Block::Thinking { .. } => {}
                    Block::Opaque { format: WireFormat::GoogleGenerativeAi, value }
                        if value["type"] == "thought_signature" =>
                    {
                        if let Some(sig) = value["signature"].as_str().filter(|s| !s.is_empty()) {
                            let text = value["text"].as_str().unwrap_or_default();
                            parts.push(json!({ "text": text, "thought": true, "thoughtSignature": sig }));
                        }
                    }
                    Block::Text { text } if !text.is_empty() => {
                        let mut part = json!({ "text": text });
                        if let Some(Block::Opaque { format: WireFormat::GoogleGenerativeAi, value }) =
                            message.content.get(index + 1)
                            && value["type"] == "text_signature"
                            && let Some(sig) = value["signature"].as_str().filter(|s| !s.is_empty())
                        {
                            part["thoughtSignature"] = json!(sig);
                        }
                        parts.push(part);
                    }
                    Block::ToolUse { id, name, input } => {
                        let args = if input.is_object() { input.clone() } else { json!({}) };
                        let mut fc = json!({ "name": name, "args": args });
                        let meta = call_meta.get(id.as_str());
                        if meta.is_some_and(|meta| meta.server_id) {
                            fc["id"] = json!(id);
                        }
                        let mut part = json!({ "functionCall": fc });
                        if let Some(sig) = meta.and_then(|meta| meta.signature) {
                            part["thoughtSignature"] = json!(sig);
                            attached_call_sig = true;
                        } else if !has_any_signature
                            && !attached_call_sig
                            && compat.gemini_inject_skip_signature_for_foreign_calls
                        {
                            // Switching mid-chat from Claude/GPT to Gemini 3+/4+ leaves earlier
                            // function calls without a Gemini thoughtSignature; Google's documented
                            // bypass sentinel prevents an HTTP 400 on the migrated turn.
                            part["thoughtSignature"] = json!(SKIP_THOUGHT_SIGNATURE);
                            attached_call_sig = true;
                        }
                        parts.push(part);
                    }
                    Block::Opaque { format: WireFormat::GoogleGenerativeAi, value } if value["type"] == "part" => {
                        if let Some(raw) = value.get("part") {
                            parts.push(raw.clone());
                        }
                    }
                    _ => {}
                }
            }
            ("model", parts)
        }
        Role::User => {
            let mut parts = Vec::new();
            let mut trailing_parts = Vec::new();
            for block in &message.content {
                match block {
                    Block::ToolResult { tool_use_id, content, is_error, images } => {
                        let name = call_names.get(tool_use_id.as_str()).copied().unwrap_or("tool");
                        let response = if *is_error {
                            json!({ "error": content })
                        } else {
                            json!({ "output": content })
                        };
                        let mut fr = json!({ "name": name, "response": response });
                        if server_ids.contains(tool_use_id.as_str()) {
                            fr["id"] = json!(tool_use_id);
                        }
                        parts.push(json!({ "functionResponse": fr }));
                        for image in images {
                            let what = image.label.as_deref().map(|label| format!(" ({label})")).unwrap_or_default();
                            trailing_parts.push(json!({
                                "text": format!("The image returned by tool call {tool_use_id}{what}:")
                            }));
                            trailing_parts.push(inline_data(&image.media_type, &image.data));
                        }
                    }
                    Block::Text { text } if !text.is_empty() => trailing_parts.push(json!({ "text": text })),
                    Block::Image { media_type, data, .. } => trailing_parts.push(inline_data(media_type, data)),
                    _ => {}
                }
            }
            parts.extend(trailing_parts);
            ("user", parts)
        }
    }
}

fn inline_data(media_type: &str, data: &str) -> Value {
    json!({ "inlineData": { "mimeType": media_type, "data": data } })
}

/// Cleans a JSON Schema into the subset Gemini's `functionDeclarations[].parameters` accepts:
/// strips `$schema`, `$id`, `additionalProperties`, `default`, `title`, and converts nullable type
/// arrays (`["string", "null"]`) into `type: "string", nullable: true`.
fn sanitize_schema(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut out = Map::new();
            for (key, val) in map {
                if matches!(key.as_str(), "$schema" | "$id" | "additionalProperties" | "default" | "title" | "$defs" | "definitions") {
                    continue;
                }
                if key == "type"
                    && let Some(types) = val.as_array()
                {
                    let non_null: Vec<&str> =
                        types.iter().filter_map(Value::as_str).filter(|kind| *kind != "null").collect();
                    let nullable = types.iter().any(|kind| kind.as_str() == Some("null"));
                    if let Some(primary) = non_null.first() {
                        out.insert("type".into(), json!(primary));
                    }
                    if nullable {
                        out.insert("nullable".into(), json!(true));
                    }
                    continue;
                }
                if key == "properties"
                    && let Some(props) = val.as_object()
                {
                    let mut cleaned = Map::new();
                    for (prop_name, prop_schema) in props {
                        cleaned.insert(prop_name.clone(), sanitize_schema(prop_schema));
                    }
                    out.insert("properties".into(), Value::Object(cleaned));
                    continue;
                }
                out.insert(key.clone(), sanitize_schema(val));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(sanitize_schema).collect()),
        other => other.clone(),
    }
}

enum Piece {
    Thinking { text: String, signature: Option<String> },
    Text { text: String, signature: Option<String> },
    ToolUse { id: String, name: String, input: Value, signature: Option<String>, server_id: bool },
    RawPart(Value),
}

#[derive(Default)]
pub struct Decoder {
    pieces: Vec<Piece>,
    finish: Option<String>,
    usage: Option<Usage>,
    details: Details,
    /// Why the prompt itself was turned away. No reply follows one, and no reason for it to end.
    blocked: Option<String>,
}

impl Decoder {
    pub fn event(&mut self, data: &Value, deltas: DeltaSink<'_>) -> Result<(), LlmError> {
        let error = data
            .get("error")
            .filter(|e| !e.is_null())
            .or_else(|| data.as_array().and_then(|arr| arr.first()).and_then(|v| v.get("error")).filter(|e| !e.is_null()));
        if let Some(error) = error {
            let code = crate::error::json_error_code(&error["status"])
                .or_else(|| crate::error::json_error_code(&error["code"]))
                .unwrap_or_default();
            return Err(LlmError::from_stream(&code, error["message"].as_str().unwrap_or_default()));
        }

        if let Some(usage) = data.get("usageMetadata").filter(|usage| usage.is_object()) {
            let prompt = usage["promptTokenCount"].as_u64().unwrap_or(0);
            let cached = usage["cachedContentTokenCount"].as_u64().unwrap_or(0);
            let candidates = usage["candidatesTokenCount"].as_u64().unwrap_or(0);
            let thoughts = usage["thoughtsTokenCount"].as_u64().unwrap_or(0);
            if prompt > 0 || cached > 0 || candidates > 0 || thoughts > 0 {
                self.usage = Some(Usage {
                    input: prompt.saturating_sub(cached),
                    // Usage ledger contract: `output` includes reasoning/thoughts.
                    output: candidates.saturating_add(thoughts),
                    cache_read: cached,
                    cache_write: 0,
                });
                self.details.usage = self.usage;
                self.details.reasoning_tokens = usage["thoughtsTokenCount"].as_u64();
                // Google leaves out a count that is zero, the one for the cache included.
                self.details.cache_reported = true;
            }
        }
        for (kept, key) in [(&mut self.details.id, "responseId"), (&mut self.details.model, "modelVersion")] {
            if let Some(value) = data[key].as_str().filter(|value| !value.is_empty()) {
                *kept = Some(value.to_string());
            }
        }
        if let Some(reason) = data["promptFeedback"]["blockReason"].as_str().filter(|reason| !reason.is_empty()) {
            self.blocked = Some(reason.to_string());
            self.details.stop = self.blocked.clone();
        }

        let Some(candidate) = data["candidates"].as_array().and_then(|candidates| candidates.first()) else {
            return Ok(());
        };
        if let Some(reason) = candidate["finishReason"].as_str().filter(|reason| !reason.is_empty()) {
            self.finish = Some(reason.to_string());
            self.details.stop = self.finish.clone();
        }
        for part in candidate["content"]["parts"].as_array().into_iter().flatten() {
            let sig = part["thoughtSignature"]
                .as_str()
                .or_else(|| part["thought_signature"].as_str())
                .filter(|s| !s.is_empty())
                .map(str::to_string);

            if part["thought"].as_bool() == Some(true) {
                let piece = part["text"].as_str().unwrap_or_default();
                if !piece.is_empty() {
                    deltas(Delta::Thinking(piece.to_string()));
                }
                if let Some(Piece::Thinking { text, signature }) = self.pieces.last_mut() {
                    text.push_str(piece);
                    if let Some(sig) = sig {
                        *signature = Some(sig);
                    }
                } else {
                    self.pieces.push(Piece::Thinking { text: piece.to_string(), signature: sig });
                }
            } else if let Some(fc) = part.get("functionCall").filter(|fc| fc.is_object()) {
                let name = fc["name"].as_str().unwrap_or_default().to_string();
                let server_id = fc["id"].as_str().filter(|id| !id.is_empty()).map(str::to_string);
                let others = self.pieces.iter().filter_map(|piece| match piece {
                    Piece::ToolUse { id, .. } => Some(id.as_str()),
                    _ => None,
                });
                let id = match &server_id {
                    Some(id) => crate::model::own_call_id(id, others),
                    None => synthetic_call_id(),
                };
                let input = fc.get("args").cloned().filter(Value::is_object).unwrap_or_else(|| json!({}));
                deltas(Delta::ToolStart { id: id.clone(), name: name.clone() });
                deltas(Delta::ToolInput { id: id.clone(), json: input.to_string() });
                self.pieces.push(Piece::ToolUse {
                    id,
                    name,
                    input,
                    signature: sig,
                    server_id: server_id.is_some(),
                });
            } else if let Some(piece) = part["text"].as_str() {
                if piece.is_empty() {
                    if sig.is_some() {
                        self.pieces.push(Piece::RawPart(part.clone()));
                    }
                } else {
                    deltas(Delta::Text(piece.to_string()));
                    if let Some(Piece::Text { text, signature }) = self.pieces.last_mut()
                        && signature.is_none()
                    {
                        text.push_str(piece);
                        if sig.is_some() {
                            *signature = sig;
                        }
                    } else {
                        self.pieces.push(Piece::Text { text: piece.to_string(), signature: sig });
                    }
                }
            } else if sig.is_some() {
                self.pieces.push(Piece::RawPart(part.clone()));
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
        let blocked = self.finish.is_none().then(|| self.blocked.take()).flatten();
        if blocked.is_some() {
            self.finish.clone_from(&blocked);
        }
        let mut response = self.finish()?;
        if blocked.is_some() {
            response.stop = StopReason::Refusal;
        }
        Ok(Answer { response, others: Vec::new(), details })
    }

    pub fn finish(self) -> Result<Response, LlmError> {
        let Some(finish) = self.finish else {
            return Err(LlmError::new(ErrorKind::Network, "The provider's reply ended before it was complete."));
        };
        let mut content = Vec::new();
        let mut called = false;
        for piece in self.pieces {
            match piece {
                Piece::Thinking { text, signature } => {
                    if !text.is_empty() {
                        content.push(Block::Thinking { text: text.clone(), signature: None });
                    }
                    if let Some(signature) = signature {
                        content.push(Block::Opaque {
                            format: WireFormat::GoogleGenerativeAi,
                            value: json!({ "type": "thought_signature", "text": text, "signature": signature }),
                        });
                    }
                }
                Piece::Text { text, signature } => {
                    if !text.is_empty() {
                        content.push(Block::Text { text });
                        if let Some(signature) = signature {
                            content.push(Block::Opaque {
                                format: WireFormat::GoogleGenerativeAi,
                                value: json!({ "type": "text_signature", "signature": signature }),
                            });
                        }
                    }
                }
                Piece::ToolUse { id, name, input, signature, server_id } => {
                    called = true;
                    content.push(Block::ToolUse { id: id.clone(), name, input });
                    if signature.is_some() || server_id {
                        content.push(Block::Opaque {
                            format: WireFormat::GoogleGenerativeAi,
                            value: json!({
                                "type": "call_meta",
                                "call_id": id,
                                "signature": signature,
                                "server_id": server_id,
                            }),
                        });
                    }
                }
                Piece::RawPart(part) => {
                    content.push(Block::Opaque {
                        format: WireFormat::GoogleGenerativeAi,
                        value: json!({ "type": "part", "part": part }),
                    });
                }
            }
        }
        let stop = match finish.as_str() {
            "STOP" => StopReason::EndTurn,
            "MAX_TOKENS" => StopReason::MaxTokens,
            "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII" => StopReason::Refusal,
            other => StopReason::Other(other.to_string()),
        };
        let stop = stop.having_called(called);
        Ok(Response { message: Message { role: Role::Assistant, content }, stop, usage: self.usage })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Image, SystemPart, ToolDef, testing};

    fn compat(model: &str) -> Compat {
        Compat::resolve(WireFormat::GoogleGenerativeAi, "https://generativelanguage.googleapis.com/v1beta", model)
    }

    #[test]
    fn encodes_thinking_level_for_gemini_3_and_budget_for_gemini_25() {
        let base = Request {
            model: "gemini-3-pro".into(),
            system: vec![SystemPart { text: "Be helpful.".into() }],
            messages: vec![Message::user("hi")],
            tools: vec![ToolDef {
                name: "read".into(),
                description: "Read a file".into(),
                input_schema: json!({
                    "$schema": "http://json-schema.org/draft-07/schema#",
                    "type": "object",
                    "additionalProperties": false,
                    "properties": { "path": { "type": ["string", "null"] } },
                    "required": ["path"]
                }),
                deferred: false,
            }],
            max_output_tokens: Some(4_096),
            output_limit: None,
            effort: Some(Effort::High),
            session_id: None,
        };
        let g3 = body(&base, &compat("gemini-3-pro"));
        assert_eq!(g3["systemInstruction"]["parts"][0]["text"], "Be helpful.");
        assert_eq!(g3["generationConfig"]["maxOutputTokens"], 4_096);
        assert_eq!(g3["generationConfig"]["thinkingConfig"], json!({ "includeThoughts": true, "thinkingLevel": "HIGH" }));
        let params = &g3["tools"][0]["functionDeclarations"][0]["parameters"];
        assert!(params.get("$schema").is_none());
        assert!(params.get("additionalProperties").is_none());
        assert_eq!(params["properties"]["path"], json!({ "type": "string", "nullable": true }));

        let g25_req = Request { model: "gemini-2.5-pro".into(), ..base };
        let g25 = body(&g25_req, &compat("gemini-2.5-pro"));
        assert_eq!(
            g25["generationConfig"]["thinkingConfig"],
            json!({ "includeThoughts": true, "thinkingBudget": 16_384 })
        );
    }

    #[test]
    fn decodes_thoughts_calls_signatures_and_usage_then_replays_round_trip() {
        let stream = r#"data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Checking file.","thought":true,"thoughtSignature":"sig-thought"}]}}]}

data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Reading README."},{"functionCall":{"id":"fc_1","name":"read","args":{"path":"README.md"}},"thoughtSignature":"sig-call"},{"functionCall":{"name":"ls","args":{}}}]}}]}

data: {"candidates":[{"content":{"role":"model","parts":[]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":120,"cachedContentTokenCount":80,"candidatesTokenCount":15,"thoughtsTokenCount":25,"totalTokenCount":160}}

"#;
        let collected = testing::Collected::default();
        let mut decoder = Decoder::default();
        for event in testing::events(stream) {
            decoder.event(&event, &|delta| collected.push(delta)).unwrap();
        }
        let response = decoder.finish().unwrap();
        assert_eq!(response.stop, StopReason::ToolUse);
        assert_eq!(collected.text(), "Reading README.");
        assert_eq!(response.usage, Some(Usage { input: 40, output: 40, cache_read: 80, cache_write: 0 }));
        // The second function call had no server id, so the decoder gave it a unique synthetic id.
        let synthetic_id = response
            .message
            .tool_uses()
            .find_map(|(id, name, _)| (name == "ls").then(|| id.to_string()))
            .expect("synthetic id for ls");
        assert_ne!(synthetic_id, "fc_1");
        // Gemini thought signatures live in Opaque blocks, never in Block::Thinking.signature.
        assert!(response.message.content.iter().any(|block| matches!(
            block,
            Block::Thinking { text, signature: None } if text == "Checking file."
        )));

        let next = Request {
            model: "gemini-4-argon".into(),
            system: vec![],
            messages: vec![
                Message::user("Inspect"),
                response.message,
                Message {
                    role: Role::User,
                    content: vec![
                        Block::ToolResult {
                            tool_use_id: "fc_1".into(),
                            content: "# Hello".into(),
                            is_error: false,
                            images: vec![Image::new("image/png", "AAAA").labelled("shot.png")],
                        },
                        Block::ToolResult {
                            tool_use_id: synthetic_id,
                            content: "denied".into(),
                            is_error: true,
                            images: vec![],
                        },
                    ],
                },
            ],
            tools: vec![],
            max_output_tokens: None,
            output_limit: None,
            effort: None,
            session_id: None,
        };
        let built = body(&next, &compat("gemini-4-argon"));
        let model_parts = built["contents"][1]["parts"].as_array().unwrap();
        assert_eq!(model_parts[0], json!({ "text": "Checking file.", "thought": true, "thoughtSignature": "sig-thought" }));
        assert_eq!(model_parts[1], json!({ "text": "Reading README." }));
        assert_eq!(
            model_parts[2],
            json!({ "functionCall": { "id": "fc_1", "name": "read", "args": { "path": "README.md" } }, "thoughtSignature": "sig-call" })
        );
        assert_eq!(model_parts[3], json!({ "functionCall": { "name": "ls", "args": {} } }));

        let user_parts = built["contents"][2]["parts"].as_array().unwrap();
        assert_eq!(user_parts[0], json!({ "functionResponse": { "id": "fc_1", "name": "read", "response": { "output": "# Hello" } } }));
        assert_eq!(user_parts[1], json!({ "functionResponse": { "name": "ls", "response": { "error": "denied" } } }));
        assert!(user_parts[2]["text"].as_str().unwrap().contains("shot.png"));
        assert_eq!(user_parts[3], json!({ "inlineData": { "mimeType": "image/png", "data": "AAAA" } }));
    }

    #[test]
    fn injects_skip_signature_for_foreign_tool_calls_when_switching_to_gemini() {
        let request = Request {
            model: "gemini-3-pro".into(),
            system: vec![],
            messages: vec![
                Message::user("hi"),
                Message {
                    role: Role::Assistant,
                    content: vec![
                        Block::ToolUse { id: "toolu_from_claude".into(), name: "read".into(), input: json!({"path": "a.rs"}) },
                        Block::ToolUse { id: "toolu_second".into(), name: "ls".into(), input: json!({}) },
                    ],
                },
                Message {
                    role: Role::User,
                    content: vec![
                        Block::ToolResult { tool_use_id: "toolu_from_claude".into(), content: "ok".into(), is_error: false, images: vec![] },
                        Block::ToolResult { tool_use_id: "toolu_second".into(), content: "ok".into(), is_error: false, images: vec![] },
                    ],
                },
            ],
            tools: vec![],
            max_output_tokens: None,
            output_limit: None,
            effort: None,
            session_id: None,
        };
        let built = body(&request, &compat("gemini-3-pro"));
        let parts = built["contents"][1]["parts"].as_array().unwrap();
        assert_eq!(parts[0]["thoughtSignature"], SKIP_THOUGHT_SIGNATURE);
        assert!(parts[1].get("thoughtSignature").is_none());
    }

    #[test]
    fn merges_consecutive_same_role_messages_and_handles_array_errors() {
        let request = Request {
            model: "gemini-3-pro".into(),
            system: vec![],
            messages: vec![Message::user("note"), Message::user("prompt")],
            tools: vec![],
            max_output_tokens: None,
            output_limit: None,
            effort: None,
            session_id: None,
        };
        let built = body(&request, &compat("gemini-3-pro"));
        assert_eq!(built["contents"].as_array().unwrap().len(), 1);
        assert_eq!(built["contents"][0]["parts"].as_array().unwrap().len(), 2);

        let err_event = json!([{ "error": { "status": "RESOURCE_EXHAUSTED", "message": "Rate limit exceeded" } }]);
        let err = Decoder::default().event(&err_event, &|_| {}).unwrap_err();
        assert_eq!(err.kind, ErrorKind::RateLimited);
    }

    #[test]
    fn claude_and_gemini_thinking_signatures_never_cross_formats() {
        // 1. Gemini -> Claude: Gemini's thoughtSignature must never replay into Anthropic Messages.
        let gemini_stream = r#"data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Gemini thought.","thought":true,"thoughtSignature":"gemini-sig"},{"text":"Done."}]},"finishReason":"STOP"}]}

"#;
        let mut decoder = Decoder::default();
        for event in testing::events(gemini_stream) {
            decoder.event(&event, &|_| {}).unwrap();
        }
        let gemini_msg = decoder.finish().unwrap().message;
        let to_claude = Request {
            model: "claude-opus-4-6".into(),
            system: vec![],
            messages: vec![Message::user("hi"), gemini_msg, Message::user("continue")],
            tools: vec![],
            max_output_tokens: None,
            output_limit: None,
            effort: Some(Effort::High),
            session_id: None,
        };
        let claude_compat = Compat::resolve(WireFormat::AnthropicMessages, "https://api.anthropic.com", "claude-opus-4-6");
        let claude_body = crate::anthropic::body(&to_claude, &claude_compat);
        let assistant_blocks = claude_body["messages"][1]["content"].as_array().unwrap();
        assert_eq!(assistant_blocks, &[json!({ "type": "text", "text": "Done." })]);

        // 2. Claude -> Gemini: Anthropic's thinking signature must never replay into Gemini AND
        // must not suppress `skip_thought_signature_validator` on Claude's tool call.
        let to_gemini = Request {
            model: "gemini-3-pro".into(),
            system: vec![],
            messages: vec![
                Message::user("check"),
                Message {
                    role: Role::Assistant,
                    content: vec![
                        Block::Thinking { text: "Claude thought.".into(), signature: Some("anthropic-sig".into()) },
                        Block::ToolUse { id: "toolu_1".into(), name: "read".into(), input: json!({"path": "a.rs"}) },
                    ],
                },
                Message {
                    role: Role::User,
                    content: vec![Block::ToolResult {
                        tool_use_id: "toolu_1".into(),
                        content: "fn main() {}".into(),
                        is_error: false,
                        images: vec![],
                    }],
                },
            ],
            tools: vec![],
            max_output_tokens: None,
            output_limit: None,
            effort: None,
            session_id: None,
        };
        let gemini_body = body(&to_gemini, &compat("gemini-3-pro"));
        let model_parts = gemini_body["contents"][1]["parts"].as_array().unwrap();
        assert_eq!(model_parts.len(), 1, "Anthropic thinking block must not be replayed to Gemini");
        assert_eq!(model_parts[0]["functionCall"]["name"], "read");
        assert_eq!(model_parts[0]["thoughtSignature"], SKIP_THOUGHT_SIGNATURE);
    }

    #[test]
    fn multi_turn_gemini_calls_without_server_ids_do_not_collide() {
        let decode_call = |name: &str| {
            let stream = format!(
                "data: {{\"candidates\":[{{\"content\":{{\"role\":\"model\",\"parts\":[{{\"functionCall\":{{\"name\":\"{name}\",\"args\":{{}}}}}}]}},\"finishReason\":\"STOP\"}}]}}\n\n"
            );
            let mut decoder = Decoder::default();
            for event in testing::events(&stream) {
                decoder.event(&event, &|_| {}).unwrap();
            }
            decoder.finish().unwrap().message
        };
        let turn1 = decode_call("read");
        let turn2 = decode_call("bash");
        let id1 = turn1.tool_uses().next().unwrap().0.to_string();
        let id2 = turn2.tool_uses().next().unwrap().0.to_string();
        assert_ne!(id1, id2, "synthetic ids across turns must never collide");

        let req = Request {
            model: "gemini-3-pro".into(),
            system: vec![],
            messages: vec![
                Message::user("start"),
                turn1,
                Message {
                    role: Role::User,
                    content: vec![Block::ToolResult { tool_use_id: id1, content: "file".into(), is_error: false, images: vec![] }],
                },
                turn2,
                Message {
                    role: Role::User,
                    content: vec![Block::ToolResult { tool_use_id: id2, content: "ok".into(), is_error: false, images: vec![] }],
                },
            ],
            tools: vec![],
            max_output_tokens: None,
            output_limit: None,
            effort: None,
            session_id: None,
        };
        let built = body(&req, &compat("gemini-3-pro"));
        assert_eq!(built["contents"][2]["parts"][0]["functionResponse"]["name"], "read");
        assert_eq!(built["contents"][4]["parts"][0]["functionResponse"]["name"], "bash");
    }

    #[test]
    fn a_reply_that_was_cut_off_or_declined_says_so_whatever_it_called() {
        for (reason, stop) in [
            ("MAX_TOKENS", StopReason::MaxTokens),
            ("SAFETY", StopReason::Refusal),
            ("PROHIBITED_CONTENT", StopReason::Refusal),
            ("STOP", StopReason::ToolUse),
            ("OTHER", StopReason::ToolUse),
        ] {
            let mut decoder = Decoder::default();
            let part = json!({ "functionCall": { "name": "edit", "args": {} } });
            decoder.event(&json!({ "candidates": [{ "content": { "parts": [part] }, "finishReason": reason }] }), &|_| {}).unwrap();
            assert_eq!(decoder.finish().unwrap().stop, stop, "{reason}");
        }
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
        let request = Request::new("gemini-3.8-flash").message(Message::user("Go.")).messages(turn("edit")).messages(turn("read"));
        let compat = compat(&request.model);
        for sent in [body(&request, &compat), answer_body(&request, &Extras::default(), &compat)] {
            let name = |at: usize| sent["contents"][at]["parts"][0]["functionResponse"]["name"].clone();
            assert_eq!([name(2), name(4)], ["edit", "read"]);
        }
    }

    /// Some servers give every call of a reply the same id, and no result could be told from another then.
    #[test]
    fn two_calls_of_a_reply_never_share_an_id() {
        let stream = r#"data: {"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"id":"call","name":"read","args":{"path":"a.rs"}}},{"functionCall":{"id":"call","name":"ls","args":{"path":"src"}}}]},"finishReason":"STOP"}]}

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
