//! OpenAI's Responses API, stateless where supported (`store: false`, encrypted reasoning
//! round-tripped as opaque blocks) and gated via [`Compat`] so third-party / local Responses
//! servers do not receive unsupported fields.

use std::{collections::HashMap, sync::Arc};

use serde_json::{Map, Value, json};

use crate::{
    Answer, AppIdentity, Block, Delta, DeltaSink, Details, Effort, Extras, LlmError, Message, Request, Response, Role, StopReason, Usage,
    WireFormat,
    anthropic::tool_input,
    compat::Compat,
    error::ErrorKind,
    extras::number,
    layout::{Layout, Speaker},
    model::format_tool_error,
};

pub fn body(request: &Request, compat: &Compat) -> Value {
    let mut body = Map::new();
    body.insert("model".into(), json!(request.model));
    body.insert("stream".into(), json!(true));
    if compat.responses_send_store_false {
        body.insert("store".into(), json!(false));
    }
    if compat.responses_include_encrypted_reasoning && (request.effort.is_some() || has_encrypted_reasoning(request)) {
        body.insert("include".into(), json!(["reasoning.encrypted_content"]));
    }
    if compat.supports_prompt_cache_key
        && let Some(session_id) = request.session_id.as_deref().filter(|id| !id.is_empty())
    {
        body.insert("prompt_cache_key".into(), json!(session_id));
    }
    if let Some(max) = request.output_cap(request.max_output_tokens) {
        body.insert("max_output_tokens".into(), json!(max));
    }
    if let Some(effort) = request.effort {
        let level = match effort {
            Effort::Minimal => "minimal",
            Effort::Low => "low",
            Effort::Medium => "medium",
            Effort::High => "high",
            Effort::Xhigh | Effort::Max => "xhigh",
        };
        body.insert("reasoning".into(), json!({ "effort": level, "summary": "auto" }));
    }
    let system: Vec<&str> = request.system.iter().map(|part| part.text.as_str()).collect();
    if !system.is_empty() {
        body.insert("instructions".into(), json!(system.join("\n\n")));
    }

    let mut input = Vec::new();
    // Calls made by another provider may carry ids this one refuses (`ids.rs`).
    let mut ids = crate::ids::CallIds::default();
    for message in &request.messages {
        push_message(message, compat, &mut ids, &mut input);
    }
    body.insert("input".into(), Value::Array(input));

    let tools = tools(request);
    if !tools.is_empty() {
        body.insert("tools".into(), Value::Array(tools));
    }
    Value::Object(body)
}

fn tools(request: &Request) -> Vec<Value> {
    request
        .tools
        .iter()
        .map(|tool| {
            json!({
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
                "strict": false,
            })
        })
        .collect()
}

/// What a chat sends: [`body`] with everything [`Extras`] asks for that this format has. It has
/// no penalties, seed or stop texts.
///
/// The system prompt opens the conversation rather than going in `instructions`. From GPT-6.2 on
/// those follow the conversation, where nothing after them is ever read from the cache.
pub fn answer_body(request: &Request, extras: &Extras, compat: &Compat) -> Value {
    let layout = Layout::new(request, extras, WireFormat::OpenaiResponses, compat.places);
    let mut body = Map::new();
    body.insert("model".into(), json!(request.model));
    body.insert("stream".into(), json!(true));
    if compat.responses_send_store_false {
        body.insert("store".into(), json!(false));
    }
    if compat.responses_include_encrypted_reasoning && (request.effort.is_some() || has_encrypted_reasoning(request)) {
        body.insert("include".into(), json!(["reasoning.encrypted_content"]));
    }
    if compat.supports_prompt_cache_key
        && let Some(session_id) = request.session_id.as_deref().filter(|id| !id.is_empty())
    {
        body.insert("prompt_cache_key".into(), json!(session_id));
    }
    if let Some(max) = request.output_cap(request.max_output_tokens) {
        body.insert("max_output_tokens".into(), json!(max));
    }
    let sampling = extras.fitting(request, compat);
    for (key, value) in [("temperature", sampling.temperature), ("top_p", sampling.top_p)] {
        if let Some(value) = value.and_then(number) {
            body.insert(key.into(), value);
        }
    }
    let thinking = extras.thinking;
    let mut reasoning = Map::new();
    let off = compat.least_effort().map_or("none", Effort::as_str);
    if let Some(effort) = if thinking.off { Some(off) } else { request.effort.map(Effort::as_str) } {
        reasoning.insert("effort".into(), json!(effort));
    }
    // Without being asked for a summary it says nothing of what it thought. OpenAI refuses the
    // question for a model that doesn't.
    let thinks = !thinking.off && !(compat.openai && compat.gpt.is_none());
    if thinks && thinking.shown.unwrap_or(request.effort.is_some()) {
        reasoning.insert("summary".into(), json!("auto"));
    }
    if !reasoning.is_empty() {
        body.insert("reasoning".into(), Value::Object(reasoning));
    }

    let instruct = |text: String| json!({ "role": "system", "content": [{ "type": "input_text", "text": text }] });
    let mut input: Vec<Value> =
        request.system.iter().filter(|part| !part.text.is_empty()).map(|part| instruct(part.text.clone())).collect();
    // Calls made by another provider may carry ids this one refuses (`ids.rs`).
    let mut ids = crate::ids::CallIds::default();
    for turn in &layout.turns {
        match turn.speaker {
            Speaker::System => input.push(instruct(turn.message.text())),
            Speaker::User | Speaker::Assistant => push_message(&turn.message, compat, &mut ids, &mut input),
        }
    }
    body.insert("input".into(), Value::Array(input));

    let tools = tools(request);
    if !tools.is_empty() {
        body.insert("tools".into(), Value::Array(tools));
    }
    Value::Object(body)
}

// ChatGPT plan usage is a distinct contract on the same public Responses endpoint.
// Tool names in the registry and in saved sessions stay provider-neutral.
pub fn plan_body(request: &Request, compat: &Compat, app: &AppIdentity) -> Value {
    let mut value = body(request, compat);
    let fields = value.as_object_mut().unwrap();
    fields.insert("store".into(), json!(false));
    fields.remove("max_output_tokens");
    if let Some(tools) = fields.remove("tools") {
        fields.insert(
            "tools".into(),
            json!([{
                "type": "namespace", "name": app.tool_namespace(),
                "description": app.tool_description(),
                "tools": tools
            }]),
        );
    }
    // From GPT-6.2 on, top-level instructions follow the conversation, beyond every
    // cache breakpoint. Keep the guide and project instructions in the reusable prefix.
    let instructions = fields.remove("instructions");
    let input = fields.get_mut("input").unwrap().as_array_mut().unwrap();
    if let Some(Value::String(text)) = instructions
        && !text.is_empty()
    {
        // Plan access can reject explicit cache controls even on a model that
        // supports them via API key. Use automatic caching with plain text.
        input.insert(0, json!({"role": "developer", "content": text}));
    }
    input.retain_mut(|item| match item["type"].as_str() {
        Some("function_call") => {
            item["namespace"] = json!(app.tool_namespace());
            true
        }
        None | Some("message" | "function_call_output" | "reasoning") => true,
        _ => false,
    });
    value
}

/// Recover the original plan format if the endpoint rejects the leading developer
/// message. Only move the text we inserted, and never drop the instructions.
pub fn restore_plan_instructions(body: &mut Value) -> bool {
    if body.get("instructions").is_some() || body["input"][0]["role"] != "developer" || !body["input"][0]["content"].is_string() {
        return false;
    }
    let mut message = body["input"].as_array_mut().unwrap().remove(0);
    body["instructions"] = message["content"].take();
    true
}

fn has_encrypted_reasoning(request: &Request) -> bool {
    request.messages.iter().any(|message| {
        message.content.iter().any(|block| {
            matches!(
                block,
                Block::Opaque { format: WireFormat::OpenaiResponses, value }
                    if value["type"] == "reasoning"
                        && value.get("encrypted_content").and_then(Value::as_str).is_some_and(|s| !s.is_empty())
            )
        })
    })
}

fn push_message(message: &Message, compat: &Compat, ids: &mut crate::ids::CallIds, out: &mut Vec<Value>) {
    let mut parts = Vec::new();
    let flush = |parts: &mut Vec<Value>, out: &mut Vec<Value>| {
        if !parts.is_empty() {
            let role = if message.role == Role::User { "user" } else { "assistant" };
            out.push(json!({ "role": role, "content": std::mem::take(parts) }));
        }
    };
    for block in &message.content {
        match (block, message.role) {
            (Block::Text { text }, _) if text.is_empty() => {}
            (Block::Text { text }, Role::User) => parts.push(json!({ "type": "input_text", "text": text })),
            (Block::Text { text }, Role::Assistant) => parts.push(json!({ "type": "output_text", "text": text })),
            (Block::Image { media_type, data, .. }, Role::User) => parts.push(json!({
                "type": "input_image",
                "image_url": format!("data:{media_type};base64,{data}"),
            })),
            (Block::ToolUse { id, name, input }, _) => {
                flush(&mut parts, out);
                let arguments = if input.is_object() { input.to_string() } else { "{}".to_string() };
                out.push(json!({ "type": "function_call", "call_id": ids.call(id), "name": name, "arguments": arguments }));
            }
            (Block::ToolResult { tool_use_id, content, is_error, images }, _) => {
                flush(&mut parts, out);
                let text = if *is_error { format_tool_error(content) } else { content.clone() };
                // With pictures the output is a list of input items; without, the plain string.
                let output = if images.is_empty() {
                    json!(text)
                } else {
                    let mut items = Vec::new();
                    if !text.is_empty() {
                        items.push(json!({ "type": "input_text", "text": text }));
                    }
                    items.extend(images.iter().map(|image| json!({ "type": "input_image", "image_url": image.data_url() })));
                    Value::Array(items)
                };
                out.push(json!({ "type": "function_call_output", "call_id": ids.result(tool_use_id), "output": output }));
            }
            (Block::Opaque { format: WireFormat::OpenaiResponses, value }, _) => {
                // Under `store: false`, replaying a reasoning item without `encrypted_content`
                // makes OpenAI reject the request with `"Item with id 'rs_...' not found"`.
                if compat.responses_send_store_false
                    && value["type"] == "reasoning"
                    && value.get("encrypted_content").and_then(Value::as_str).is_none_or(str::is_empty)
                {
                    continue;
                }
                flush(&mut parts, out);
                out.push(value.clone());
            }
            _ => {}
        }
    }
    flush(&mut parts, out);
}

#[derive(Default)]
pub struct Decoder {
    /// Set on a ChatGPT plan, whose calls come back under the app's own tool group.
    plan: Option<Arc<AppIdentity>>,
    items: Vec<Value>,
    /// The stream names a call by its item id; everything else uses its call id.
    call_ids: HashMap<String, String>,
    finished: Option<Value>,
    details: Details,
}

fn foreign_call(item: &Value, app: &AppIdentity) -> bool {
    item["type"] == "function_call" && item["namespace"] != app.tool_namespace()
}

fn foreign_tool(app: &AppIdentity) -> LlmError {
    LlmError::new(ErrorKind::Invalid, format!("ChatGPT requested a tool outside {}.", app.name()))
}

impl Decoder {
    pub fn new(plan: Option<Arc<AppIdentity>>) -> Self {
        Self { plan, ..Self::default() }
    }

    pub fn event(&mut self, data: &Value, deltas: DeltaSink<'_>) -> Result<(), LlmError> {
        if let Some(app) = &self.plan {
            match data["type"].as_str() {
                Some("response.failed") => return Err(crate::http::plan_error(app, 0, &data["response"]["error"])),
                Some("error") => return Err(crate::http::plan_error(app, 0, if data["error"].is_object() { &data["error"] } else { data })),
                Some("response.completed") => {
                    let response = &data["response"];
                    if response["error"].is_object() {
                        return Err(crate::http::plan_error(app, 0, &response["error"]));
                    }
                    if !response.is_object() || response.get("status").is_some_and(|status| status != "completed") {
                        return Err(LlmError::new(ErrorKind::Invalid, "ChatGPT returned an incomplete response."));
                    }
                    // A terminal output array is authoritative, including when a proxy
                    // coalesced or omitted an individual output_item.done event.
                    if let Some(items) = response["output"].as_array() {
                        if items.iter().any(|item| foreign_call(item, app)) {
                            return Err(foreign_tool(app));
                        }
                        self.items.clone_from(items);
                    }
                }
                Some("response.incomplete") => return Err(LlmError::new(ErrorKind::Invalid, "ChatGPT returned an incomplete response.")),
                Some("response.output_item.added" | "response.output_item.done") if foreign_call(&data["item"], app) => {
                    return Err(foreign_tool(app));
                }
                _ => {}
            }
        }
        self.read_details(&data["response"]);
        match data["type"].as_str().unwrap_or_default() {
            "response.output_text.delta" => {
                let piece = text(&data["delta"]);
                if !piece.is_empty() {
                    deltas(Delta::Text(piece));
                }
            }
            "response.reasoning_summary_text.delta" => {
                let piece = text(&data["delta"]);
                if !piece.is_empty() {
                    deltas(Delta::Thinking(piece));
                }
            }
            "response.output_item.added" => {
                let item = &data["item"];
                if item["type"] == "function_call" {
                    let call_id = crate::model::own_call_id(&text(&item["call_id"]), self.call_ids.values().map(String::as_str));
                    self.call_ids.insert(text(&item["id"]), call_id.clone());
                    deltas(Delta::ToolStart { id: call_id, name: text(&item["name"]) });
                }
            }
            "response.function_call_arguments.delta" => {
                if let Some(call_id) = self.call_ids.get(data["item_id"].as_str().unwrap_or_default()) {
                    deltas(Delta::ToolInput { id: call_id.clone(), json: text(&data["delta"]) });
                }
            }
            "response.output_item.done" => self.items.push(data["item"].clone()),
            "response.completed" if self.plan.is_some() => {
                self.finished = Some(json!({"status": "completed", "usage": data["response"]["usage"]}));
            }
            "response.completed" | "response.incomplete" => self.finished = Some(data["response"].clone()),
            "response.failed" => {
                let error = &data["response"]["error"];
                let code = crate::error::json_error_code(&error["code"])
                    .or_else(|| crate::error::json_error_code(&error["type"]))
                    .unwrap_or_default();
                return Err(LlmError::from_stream(&code, error["message"].as_str().unwrap_or_default()));
            }
            "error" => {
                let code = crate::error::json_error_code(&data["code"])
                    .or_else(|| crate::error::json_error_code(&data["type"]))
                    .unwrap_or_default();
                return Err(LlmError::from_stream(&code, data["message"].as_str().unwrap_or_default()));
            }
            _ => {}
        }
        Ok(())
    }

    /// What an event says about the reply, apart from the reply. Every `response` in the stream
    /// is the whole of it so far.
    fn read_details(&mut self, response: &Value) {
        let details = &mut self.details;
        for (kept, key) in [(&mut details.id, "id"), (&mut details.model, "model")] {
            if let Some(value) = response[key].as_str().filter(|value| !value.is_empty()) {
                *kept = Some(value.to_string());
            }
        }
        if let Some(usage) = response.get("usage").filter(|usage| usage.is_object()) {
            details.usage = Some(usage_of(usage));
            details.cache_reported |= usage["input_tokens_details"]["cached_tokens"].is_u64();
            details.reasoning_tokens = usage["output_tokens_details"]["reasoning_tokens"].as_u64().or(details.reasoning_tokens);
        }
        if let Some(reason) = response["incomplete_details"]["reason"].as_str().or(response["status"].as_str())
            && reason != "in_progress"
        {
            details.stop = Some(reason.to_string());
        }
    }

    pub fn details(&self) -> &Details {
        &self.details
    }

    /// [`Decoder::finish`] with everything else the provider said.
    pub fn answer(mut self) -> Result<Answer, LlmError> {
        let details = std::mem::take(&mut self.details);
        Ok(Answer { response: self.finish()?, others: Vec::new(), details })
    }

    pub fn finish(self) -> Result<Response, LlmError> {
        let Some(finished) = self.finished else {
            return Err(LlmError::new(ErrorKind::Network, "The provider's reply ended before it was complete."));
        };
        let mut content = Vec::new();
        let mut called = false;
        for item in self.items {
            match item["type"].as_str().unwrap_or_default() {
                "message" => {
                    for part in item["content"].as_array().into_iter().flatten() {
                        let piece = part["text"].as_str().or(part["refusal"].as_str()).unwrap_or_default();
                        if !piece.is_empty() {
                            content.push(Block::Text { text: piece.to_string() });
                        }
                    }
                }
                "function_call" => {
                    called = true;
                    let others = content.iter().filter_map(|block| match block {
                        Block::ToolUse { id, .. } => Some(id.as_str()),
                        _ => None,
                    });
                    content.push(Block::ToolUse {
                        id: crate::model::own_call_id(&text(&item["call_id"]), others),
                        name: text(&item["name"]),
                        input: tool_input(item["arguments"].as_str().unwrap_or_default()),
                    });
                }
                kind => {
                    if kind == "reasoning" {
                        let summary: Vec<&str> = item["summary"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .filter_map(|part| part["text"].as_str())
                            .collect();
                        if !summary.is_empty() {
                            content.push(Block::Thinking { text: summary.join("\n\n"), signature: None });
                        }
                    }
                    content.push(Block::Opaque { format: WireFormat::OpenaiResponses, value: item });
                }
            }
        }
        let stop = if finished["status"] == "incomplete" {
            match finished["incomplete_details"]["reason"].as_str().unwrap_or_default() {
                "max_output_tokens" => StopReason::MaxTokens,
                "content_filter" => StopReason::Refusal,
                other => StopReason::Other(other.to_string()),
            }
        } else {
            StopReason::EndTurn
        };
        let stop = stop.having_called(called);
        let usage = finished.get("usage").filter(|usage| usage.is_object()).map(usage_of);
        Ok(Response { message: Message { role: Role::Assistant, content }, stop, usage })
    }
}

fn usage_of(usage: &Value) -> Usage {
    let input = usage["input_tokens"].as_u64().unwrap_or(0);
    let cached = usage["input_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0);
    let written = usage["input_tokens_details"]["cache_write_tokens"].as_u64().unwrap_or(0);
    Usage {
        input: input.saturating_sub(cached).saturating_sub(written),
        output: usage["output_tokens"].as_u64().unwrap_or(0),
        cache_read: cached,
        cache_write: written,
    }
}

fn text(value: &Value) -> String {
    value.as_str().unwrap_or_default().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing;

    fn openai() -> Compat {
        Compat::resolve(WireFormat::OpenaiResponses, "https://api.openai.com/v1", "gpt-5")
    }

    fn local() -> Compat {
        Compat::resolve(WireFormat::OpenaiResponses, "http://localhost:1234/v1", "qwen3")
    }

    #[test]
    fn plan_uses_final_output_once_and_rejects_unregistered_namespaces() {
        let mut decoder = Decoder::new(Some(Arc::new(testing::app())));
        let call = json!({"type":"function_call", "namespace":"wackcode", "name":"read", "call_id":"id", "arguments":"{}"});
        decoder
            .event(&json!({"type":"response.output_item.done","item":call}), &|_| {})
            .unwrap();
        let mut end = json!({"type":"response.completed","response":{"status":"completed","output":[
            {"type":"message","content":[{"text":"Reading."}]},call
        ]}});
        decoder.event(&end, &|_| {}).unwrap();
        let reply = decoder.finish().unwrap();
        assert!(matches!(&reply.message.content[..], [Block::Text { .. }, Block::ToolUse { .. }]));
        end["response"]["output"][1]["namespace"] = json!("other");
        assert!(Decoder::new(Some(Arc::new(testing::app()))).event(&end, &|_| {}).is_err());
    }

    #[test]
    fn plan_keeps_the_prefix_stable_across_a_namespaced_tool_call() {
        let request = Request {
            model: "gpt-6.2-sol".into(),
            system: vec![crate::SystemPart { text: "guide".into() }, crate::SystemPart { text: "project".into() }],
            messages: vec![
                Message::user("go"),
                Message {
                    role: Role::Assistant,
                    content: vec![
                        Block::Opaque {
                            format: WireFormat::OpenaiResponses,
                            value: json!({"type":"reasoning","encrypted_content":"abc"}),
                        },
                        Block::ToolUse {
                            id: "call_id".into(),
                            name: "tool_search".into(),
                            input: json!({"query":"read"}),
                        },
                    ],
                },
                Message {
                    role: Role::User,
                    content: vec![Block::ToolResult {
                        tool_use_id: "call_id".into(),
                        content: "ok".into(),
                        is_error: false,
                        images: vec![],
                    }],
                },
            ],
            tools: vec![crate::ToolDef {
                name: "tool_search".into(),
                description: "local".into(),
                input_schema: json!({"type":"object"}),
                deferred: false,
            }],
            max_output_tokens: Some(64),
            output_limit: None,
            effort: Some(Effort::High),
            session_id: Some("chat-9".into()),
        };
        let plan = plan_body(&request, &openai(), &testing::app());
        assert_eq!(plan["store"], false);
        assert_eq!(plan["stream"], true);
        assert!(plan.get("instructions").is_none());
        assert_eq!(plan["input"][0], json!({"role": "developer", "content": "guide\n\nproject"}));
        assert_eq!(plan["prompt_cache_key"], "chat-9");
        assert!(plan.get("prompt_cache_retention").is_none());
        assert!(plan.get("prompt_cache_options").is_none(), "keep automatic caching of later messages");
        assert!(plan.get("max_output_tokens").is_none());
        assert_eq!(plan["tools"][0]["type"], "namespace");
        assert_eq!(plan["tools"][0]["tools"][0]["type"], "function");
        assert_eq!(plan["tools"][0]["tools"][0]["name"], "tool_search");
        assert_eq!(plan["input"][2]["encrypted_content"], "abc");
        assert_eq!(plan["input"][3]["namespace"], "wackcode");
        assert_eq!(plan["input"][3]["call_id"], plan["input"][4]["call_id"]);
        let mut first = request.clone();
        first.messages.truncate(1);
        let initial = plan_body(&first, &openai(), &testing::app());
        assert_eq!(initial["tools"], plan["tools"]);
        assert_eq!(initial["prompt_cache_key"], plan["prompt_cache_key"]);
        assert!(plan["input"].as_array().unwrap().starts_with(initial["input"].as_array().unwrap()));

        for model in ["gpt-6.2-sol", "gpt-6.2-astra", "gpt-5.6", "gpt-5.5", "unknown"] {
            first.model = model.into();
            let sent = plan_body(&first, &openai(), &testing::app());
            assert!(!sent.to_string().contains("prompt_cache_breakpoint"));
            assert_eq!(sent["input"], initial["input"]);
        }
        let mut fallback = plan.clone();
        assert!(restore_plan_instructions(&mut fallback));
        assert_eq!(fallback["instructions"], "guide\n\nproject");
        assert_eq!(fallback["input"].as_array().unwrap(), &plan["input"].as_array().unwrap()[1..]);
        assert_eq!(fallback["prompt_cache_key"], "chat-9");
        assert!(!restore_plan_instructions(&mut fallback));
        first.system.clear();
        assert_eq!(plan_body(&first, &openai(), &testing::app())["input"][0]["role"], "user");
        let key = body(&request, &openai());
        assert_eq!(key["instructions"], "guide\n\nproject");
        assert_eq!(key["max_output_tokens"], 64);
        assert_eq!(key["tools"][0]["type"], "function");
    }

    #[test]
    fn plan_counts_cache_writes_separately_from_hits_and_uncached_tokens() {
        for (read, write) in [(0, 12_000), (12_000, 3_000)] {
            let mut decoder = Decoder::new(Some(Arc::new(testing::app())));
            let completed = json!({"type":"response.completed","response":{"status":"completed","usage":{
                "input_tokens": read + write + 100, "output_tokens": 13,
                "input_tokens_details": {"cached_tokens": read, "cache_write_tokens": write}
            }}});
            decoder.event(&completed, &|_| {}).unwrap();
            let usage = decoder.finish().unwrap().usage.unwrap();
            assert_eq!(usage, Usage { input: 100, output: 13, cache_read: read, cache_write: write });
            assert_eq!(usage.context_tokens(), read + write + 100);
        }
    }

    #[test]
    fn body_replays_encrypted_reasoning_and_calls_as_items() {
        let request = Request {
            model: "m".into(),
            system: vec![],
            messages: vec![
                Message::user("go"),
                Message {
                    role: Role::Assistant,
                    content: vec![
                        Block::Opaque { format: WireFormat::OpenaiResponses, value: json!({"type": "reasoning", "id": "rs_1", "encrypted_content": "enc"}) },
                        Block::Opaque { format: WireFormat::OpenaiResponses, value: json!({"type": "reasoning", "id": "rs_unencrypted"}) },
                        Block::Opaque { format: WireFormat::AnthropicMessages, value: json!({"type": "server_tool_use"}) },
                        Block::Text { text: "Looking.".into() },
                        Block::ToolUse { id: "call_1".into(), name: "ls".into(), input: json!({}) },
                    ],
                },
                Message {
                    role: Role::User,
                    content: vec![Block::ToolResult { tool_use_id: "call_1".into(), content: "a.rs".into(), is_error: false, images: vec![] }],
                },
            ],
            tools: vec![],
            max_output_tokens: None,
            output_limit: None,
            effort: Some(Effort::Max),
            session_id: Some("chat-9".into()),
        };
        let built = body(&request, &openai());
        let kinds: Vec<_> =
            built["input"].as_array().unwrap().iter().map(|item| item["type"].as_str().unwrap_or("message")).collect();
        assert_eq!(kinds, ["message", "reasoning", "message", "function_call", "function_call_output"]);
        assert_eq!(built["store"], false);
        assert_eq!(built["include"], json!(["reasoning.encrypted_content"]));
        assert_eq!(built["prompt_cache_key"], "chat-9");
        assert_eq!(built["reasoning"]["effort"], "xhigh");
        assert_eq!(built["input"][4]["output"], "a.rs");
        assert!(built.get("max_output_tokens").is_none());

        // Local Responses server omits store, include, and prompt_cache_key.
        let local_body = body(&request, &local());
        assert!(local_body.get("store").is_none());
        assert!(local_body.get("include").is_none());
        assert!(local_body.get("prompt_cache_key").is_none());

        let limit_only = Request { output_limit: Some(4_096), ..request.clone() };
        assert!(body(&limit_only, &openai()).get("max_output_tokens").is_none(), "a limit alone is never sent");
        let compaction = Request { max_output_tokens: Some(8_000), ..limit_only };
        assert_eq!(body(&compaction, &openai())["max_output_tokens"], 4_096);
    }

    #[test]
    fn tool_result_images_and_errors_are_encoded_in_output() {
        let image = crate::Image::new("image/jpeg", "BBBB");
        let request = Request {
            model: "m".into(),
            system: vec![],
            messages: vec![Message {
                role: Role::User,
                content: vec![
                    Block::ToolResult { tool_use_id: "call_1".into(), content: "Shot.".into(), is_error: false, images: vec![image] },
                    Block::ToolResult { tool_use_id: "call_2".into(), content: "not found".into(), is_error: true, images: vec![] },
                ],
            }],
            tools: vec![],
            max_output_tokens: None,
            output_limit: None,
            effort: None,
            session_id: None,
        };
        let built = body(&request, &openai());
        assert!(built.get("include").is_none(), "no include when neither reasoning nor encrypted history is present");
        let output = &built["input"][0]["output"];
        assert_eq!(output[0], json!({"type": "input_text", "text": "Shot."}));
        assert_eq!(output[1], json!({"type": "input_image", "image_url": "data:image/jpeg;base64,BBBB"}));
        assert_eq!(built["input"][1]["output"], "[Tool error]\nnot found");
    }

    const STREAM: &str = r#"data: {"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"read","arguments":""}}

data: {"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"path\":\"a.rs\"}"}

data: {"type":"response.output_item.done","item":{"type":"reasoning","id":"rs_1","encrypted_content":"abc","summary":[{"type":"summary_text","text":"Plan."}]}}

data: {"type":"response.output_text.delta","delta":"Reading."}

data: {"type":"response.output_item.done","item":{"type":"message","content":[{"type":"output_text","text":"Reading."}]}}

data: {"type":"response.output_item.done","item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"read","arguments":"{\"path\":\"a.rs\"}"}}

data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":50,"output_tokens":9,"input_tokens_details":{"cached_tokens":30}}}}

"#;

    #[test]
    fn decodes_items_and_names_calls_by_call_id() {
        let collected = testing::Collected::default();
        let mut decoder = Decoder::default();
        for event in testing::events(STREAM) {
            decoder.event(&event, &|delta| collected.push(delta)).unwrap();
        }
        let response = decoder.finish().unwrap();
        assert_eq!(response.stop, StopReason::ToolUse);
        assert_eq!(response.usage, Some(Usage { input: 20, output: 9, cache_read: 30, cache_write: 0 }));
        assert!(collected.0.lock().unwrap().contains(&Delta::ToolInput { id: "call_1".into(), json: "{\"path\":\"a.rs\"}".into() }));
        let content = &response.message.content;
        assert_eq!(content[0], Block::Thinking { text: "Plan.".into(), signature: None });
        assert!(matches!(&content[1], Block::Opaque { format: WireFormat::OpenaiResponses, .. }));
        assert_eq!(content[3], Block::ToolUse { id: "call_1".into(), name: "read".into(), input: json!({"path": "a.rs"}) });
    }

    #[test]
    fn another_apps_plan_tools_go_out_and_come_back_under_its_own_name() {
        let app = AppIdentity::new("Tale Spinner", "1.0");
        let request = Request::new("gpt-6.2-sol")
            .message(Message::user("Roll."))
            .message(Message { role: Role::Assistant, content: vec![Block::ToolUse { id: "c1".into(), name: "roll".into(), input: json!({}) }] })
            .message(Message::tool_results([Block::result("c1", "17")]))
            .tool(crate::ToolDef::new("roll", "Rolls a die", json!({"type": "object"})));
        let body = plan_body(&request, &openai(), &app);
        assert_eq!(body["tools"][0]["name"], "tale_spinner");
        assert_eq!(body["tools"][0]["description"], "Local Tale Spinner tools.");
        assert_eq!(body["input"][1]["namespace"], "tale_spinner");
        assert!(!body.to_string().to_lowercase().contains("wackcode"));

        let call = |space: &str| json!({"type": "response.output_item.done", "item": {"type": "function_call", "namespace": space, "name": "roll", "call_id": "c2", "arguments": "{}"}});
        let mut decoder = Decoder::new(Some(Arc::new(app)));
        assert!(decoder.event(&call("tale_spinner"), &|_| {}).is_ok());
        let error = decoder.event(&call("wackcode"), &|_| {}).unwrap_err();
        assert_eq!(error.message, "ChatGPT requested a tool outside Tale Spinner.");
    }

    #[test]
    fn a_reply_that_was_cut_off_or_declined_says_so_whatever_it_called() {
        let call = json!({ "type": "function_call", "call_id": "call_1", "name": "edit", "arguments": "{\"text\": \"She wa" });
        for (response, stop) in [
            (json!({ "status": "incomplete", "incomplete_details": { "reason": "max_output_tokens" } }), StopReason::MaxTokens),
            (json!({ "status": "incomplete", "incomplete_details": { "reason": "content_filter" } }), StopReason::Refusal),
            (json!({ "status": "completed" }), StopReason::ToolUse),
        ] {
            let mut decoder = Decoder::default();
            decoder.event(&json!({ "type": "response.output_item.done", "item": call }), &|_| {}).unwrap();
            decoder.event(&json!({ "type": format!("response.{}", response["status"].as_str().unwrap()), "response": response }), &|_| {}).unwrap();
            assert_eq!(decoder.finish().unwrap().stop, stop, "{response}");
        }
    }

    /// Some servers give every call of a reply the same id, and no result could be told from another then.
    #[test]
    fn two_calls_of_a_reply_never_share_an_id() {
        let stream = r#"event: response.output_item.added
data: {"type":"response.output_item.added","item":{"id":"fc_1","type":"function_call","call_id":"call","name":"read"}}

event: response.function_call_arguments.delta
data: {"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"path\":\"a.rs\"}"}

event: response.output_item.done
data: {"type":"response.output_item.done","item":{"id":"fc_1","type":"function_call","call_id":"call","name":"read","arguments":"{\"path\":\"a.rs\"}"}}

event: response.output_item.added
data: {"type":"response.output_item.added","item":{"id":"fc_2","type":"function_call","call_id":"call","name":"ls"}}

event: response.function_call_arguments.delta
data: {"type":"response.function_call_arguments.delta","item_id":"fc_2","delta":"{\"path\":\"src\"}"}

event: response.output_item.done
data: {"type":"response.output_item.done","item":{"id":"fc_2","type":"function_call","call_id":"call","name":"ls","arguments":"{\"path\":\"src\"}"}}

event: response.completed
data: {"type":"response.completed","response":{"status":"completed"}}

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
