//! Chat Completions, as spoken by OpenAI and most compatible servers.
//!
//! Optional fields (`stream_options`, `max_completion_tokens` vs `max_tokens`, `prompt_cache_key`,
//! `reasoning_content` replay, and Google `extra_content` replay on tool calls) are gated through
//! [`Compat`] so strict endpoints (Vertex, OpenAI, vLLM) never receive fields they reject while
//! interleaved-thinking models (Gemini, DeepSeek, Kimi, GLM, Qwen) keep their state across turns.

use std::collections::{BTreeMap, HashMap};

use serde_json::{Map, Value, json};

use crate::{
    Answer, Block, Delta, DeltaSink, Details, Effort, Extras, LlmError, Message, Request, Response, Role, Routing, StopReason,
    Usage, WireFormat,
    anthropic::{FIRST_WORDS, tool_input},
    compat::{ChatReasoning, Compat, GeminiThinking, MaxTokensField},
    error::ErrorKind,
    extras::number,
    generations::Gemini,
    google::SKIP_THOUGHT_SIGNATURE,
    ids::CallIds,
    layout::{Layout, Speaker, signed},
    model::{format_tool_error, synthetic_call_id},
    thoughts::Thoughts,
};

pub fn body(request: &Request, compat: &Compat) -> Value {
    let mut body = Map::new();
    body.insert("model".into(), json!(request.model));
    body.insert("stream".into(), json!(true));
    if compat.supports_stream_options {
        body.insert("stream_options".into(), json!({ "include_usage": true }));
    }
    if let Some(max) = request.output_cap(request.max_output_tokens) {
        body.insert(cap_field(compat).into(), json!(max));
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
    let mut ids = compat.chat_checks_call_ids.then(CallIds::default);
    for message in &request.messages {
        push_message(message, compat, None, &mut ids, &mut messages);
    }
    body.insert("messages".into(), Value::Array(messages));

    let tools = tools(request);
    if !tools.is_empty() {
        body.insert("tools".into(), Value::Array(tools));
    }
    if compat.chat_anthropic_cache_control {
        mark_cache_breakpoints(&mut body);
    }
    Value::Object(body)
}

pub(crate) fn cap_field(compat: &Compat) -> &'static str {
    match compat.max_tokens_field {
        MaxTokensField::MaxCompletionTokens => "max_completion_tokens",
        MaxTokensField::MaxTokens => "max_tokens",
    }
}

pub(crate) fn tools(request: &Request) -> Vec<Value> {
    request
        .tools
        .iter()
        .map(|tool| {
            json!({
                "type": "function",
                "function": { "name": tool.name, "description": tool.description, "parameters": tool.input_schema },
            })
        })
        .collect()
}

/// What a chat sends: [`body`] with everything [`Extras`] asks for that this server and model take.
pub fn answer_body(request: &Request, extras: &Extras, compat: &Compat, routing: &Routing, report_usage: bool) -> Value {
    let mut body = Map::new();
    body.insert("model".into(), json!(request.model));
    body.insert("stream".into(), json!(true));
    // OpenRouter always says what a reply used.
    if report_usage && compat.supports_stream_options && !compat.openrouter {
        body.insert("stream_options".into(), json!({ "include_usage": true }));
    }
    let most = request.output_limit.filter(|_| compat.chat_stops_early);
    if let Some(max) = request.output_cap(request.max_output_tokens).or(most) {
        body.insert(cap_field(compat).into(), json!(max));
    }
    if extras.replies > 1 && !(compat.openai && compat.gpt.is_some_and(|gpt| !gpt.takes_several())) {
        body.insert("n".into(), json!(extras.replies));
    }
    put_sampling(request, extras, compat, "seed", &mut body);
    put_reasoning(request, extras, compat, &mut body);
    if compat.supports_prompt_cache_key
        && let Some(session_id) = request.session_id.as_deref().filter(|id| !id.is_empty())
    {
        body.insert("prompt_cache_key".into(), json!(session_id));
    }
    if compat.openrouter {
        put_routing(routing, &mut body);
    }

    body.insert("messages".into(), Value::Array(answer_messages(request, extras, compat)));
    let tools = tools(request);
    if !tools.is_empty() {
        body.insert("tools".into(), Value::Array(tools));
    }
    Value::Object(body)
}

/// Shared with `mistral.rs`, which calls the seed something else.
pub(crate) fn put_sampling(request: &Request, extras: &Extras, compat: &Compat, seed: &str, body: &mut Map<String, Value>) {
    let sampling = extras.fitting(request, compat);
    for (key, value) in [
        ("temperature", sampling.temperature),
        ("top_p", sampling.top_p),
        ("frequency_penalty", sampling.frequency_penalty),
        ("presence_penalty", sampling.presence_penalty),
    ] {
        if let Some(value) = value.and_then(number) {
            body.insert(key.into(), value);
        }
    }
    // An empty list is an error on several servers.
    if !sampling.stop.is_empty() {
        body.insert("stop".into(), json!(sampling.stop));
    }
    if let Some(value) = sampling.seed {
        body.insert(seed.into(), json!(value));
    }
    // A plain server may refuse a field it doesn't know, so these go to the one that has them.
    if compat.openrouter {
        if let Some(top_k) = sampling.top_k {
            body.insert("top_k".into(), json!(top_k));
        }
        for (key, value) in
            [("min_p", sampling.min_p), ("top_a", sampling.top_a), ("repetition_penalty", sampling.repetition_penalty)]
        {
            if let Some(value) = value.and_then(number) {
                body.insert(key.into(), value);
            }
        }
    }
}

fn put_reasoning(request: &Request, extras: &Extras, compat: &Compat, body: &mut Map<String, Value>) {
    let thinking = extras.thinking;
    match compat.chat_reasoning {
        ChatReasoning::Object => {
            let mut reasoning = Map::new();
            if let Some(shown) = thinking.shown {
                reasoning.insert("exclude".into(), json!(!shown));
            }
            // Claude before 4.6 takes a budget, and OpenRouter would turn a level into one of its
            // own that the reply's cap knows nothing about. Later models ignore a budget.
            let budget = thinking.budget.filter(|_| compat.claude.is_some_and(|claude| !claude.takes_effort()));
            let least_budget = compat.gemini.map_or(0, Gemini::least_budget);
            if thinking.off {
                match compat.least_effort() {
                    Some(least) => reasoning.insert("effort".into(), json!(least.as_str())),
                    None if least_budget > 0 => reasoning.insert("max_tokens".into(), json!(least_budget)),
                    None => reasoning.insert("enabled".into(), json!(false)),
                };
            } else if let Some(budget) = budget {
                reasoning.insert("max_tokens".into(), json!(budget));
            } else if let Some(effort) = request.effort {
                reasoning.insert("effort".into(), json!(effort.as_str()));
            }
            if !reasoning.is_empty() {
                body.insert("reasoning".into(), Value::Object(reasoning));
            }
        }
        // Google takes this or `reasoning_effort`, never both, and only this can show the thoughts.
        ChatReasoning::Google => {
            let mut config = Map::new();
            if let Some(shown) = thinking.shown {
                config.insert("include_thoughts".into(), json!(shown));
            }
            match compat.gemini_thinking {
                GeminiThinking::Budget => {
                    let budget = match request.effort {
                        _ if thinking.off => compat.gemini.map(Gemini::least_budget),
                        // What Google's own `reasoning_effort` buys on these models.
                        Some(Effort::Minimal | Effort::Low) => Some(1_024),
                        Some(Effort::Medium) => Some(8_192),
                        Some(Effort::High | Effort::Xhigh | Effort::Max) => Some(24_576),
                        None => None,
                    };
                    if let Some(budget) = budget {
                        config.insert("thinking_budget".into(), json!(budget));
                    }
                }
                GeminiThinking::Level => {
                    let level = if thinking.off { compat.least_effort() } else { request.effort };
                    if let Some(level) = level {
                        config.insert("thinking_level".into(), json!(level.as_str()));
                    }
                }
            }
            if !config.is_empty() {
                body.insert("extra_body".into(), json!({ "google": { "thinking_config": config } }));
            }
        }
        kind if thinking.off => {
            match kind {
                _ if compat.least_effort().is_some() => {
                    body.insert("reasoning_effort".into(), json!(compat.least_effort().map(Effort::as_str)))
                }
                ChatReasoning::EffortAndType => body.insert("thinking".into(), json!({ "type": "disabled" })),
                ChatReasoning::EffortAndEnable => body.insert("enable_thinking".into(), json!(false)),
                _ => body.insert("reasoning_effort".into(), json!("none")),
            };
        }
        _ => {
            if let Some(effort) = request.effort {
                // OpenAI's models only go to the very top in its other format.
                let effort = if compat.openai && effort == Effort::Max { Effort::Xhigh } else { effort };
                body.insert("reasoning_effort".into(), json!(effort.as_str()));
            }
        }
    }
}

fn put_routing(routing: &Routing, body: &mut Map<String, Value>) {
    let mut provider = Map::new();
    if !routing.order.is_empty() {
        provider.insert("order".into(), json!(routing.order));
        provider.insert("allow_fallbacks".into(), json!(!routing.strict));
    }
    if !routing.quantizations.is_empty() {
        provider.insert("quantizations".into(), json!(routing.quantizations));
    }
    if !provider.is_empty() {
        body.insert("provider".into(), Value::Object(provider));
    }
    if routing.middle_out {
        body.insert("transforms".into(), json!(["middle-out"]));
    }
}

/// OpenRouter puts a chat into Claude's own format on the way, and has ways of its own to do it. It
/// writes a name in front of every part of a message, moves a chat's first message into the
/// instructions when it isn't the person's, and runs neighbours together ([`join_last`]). So all
/// of that is done here, as it is for that format, and nothing is left for it to do.
fn answer_messages(request: &Request, extras: &Extras, compat: &Compat) -> Vec<Value> {
    // Claude reads the tools before the instructions, so a mark on those covers both.
    let claude = compat.takes_cache_points(WireFormat::OpenaiChat);
    let mut layout = Layout::new(request, extras, WireFormat::OpenaiChat, compat.places);
    let source = Source::new(request, compat);
    let mut ids = compat.chat_checks_call_ids.then(CallIds::default);
    let mut messages = Vec::new();
    let mut system: Vec<String> =
        request.system.iter().filter(|part| !part.text.is_empty()).map(|part| part.text.clone()).collect();
    // Claude and Google's models are given their instructions apart from the conversation, whatever
    // it came in as.
    if compat.claude.is_some() || compat.gemini.is_some() || compat.chat_joins_system {
        layout.say_something();
    }
    let mut joined = 0;
    if compat.chat_joins_system {
        joined = layout.opening;
        system.extend(layout.turns[..joined].iter().map(|turn| match turn.name {
            Some(name) => format!("{name}: {}", turn.message.text()),
            None => turn.message.text(),
        }));
    }
    if !system.is_empty() {
        messages.push(json!({ "role": "system", "content": system.join("\n\n") }));
        if let Some(keep) = layout.system.filter(|_| claude) {
            mark_last_text(&mut messages[0], &keep.mark());
        }
    }
    for (at, turn) in layout.turns.iter().enumerate().skip(joined) {
        if claude && at == layout.opening && turn.speaker == Speaker::Assistant {
            messages.push(json!({ "role": "user", "content": FIRST_WORDS }));
        }
        let before = messages.len();
        let message = match turn.name {
            Some(name) if claude => &signed(&turn.message, name),
            _ => &*turn.message,
        };
        match turn.speaker {
            Speaker::System => messages.push(json!({ "role": "system", "content": message.text() })),
            Speaker::User | Speaker::Assistant => push_message(message, compat, Some(&source), &mut ids, &mut messages),
        }
        let sent = &mut messages[before..];
        if let Some(name) = turn.name.filter(|_| !claude) {
            for message in sent.iter_mut().filter(|message| message["role"] != "tool") {
                message["name"] = json!(name);
            }
        }
        if let Some(keep) = turn.keep.filter(|_| claude) {
            // A message of tool results is several here. The mark goes at the very end.
            let _ = sent.iter_mut().rev().any(|message| mark_last_text(message, &keep.mark()));
        }
        if claude && messages.len() == before + 1 {
            join_last(&mut messages);
        }
    }
    messages
}

/// Makes the last message part of the one before it, when both are only words from one speaker.
///
/// Claude reads neighbours as one message anyway. OpenRouter runs their words together too, except
/// where it finds a cache mark. Marks move along with a chat, so the same words came out in another
/// shape the turn after, and everything behind them had to be paid for again.
fn join_last(messages: &mut Vec<Value>) {
    let words = |message: &Value| {
        let known = |(key, value): (&String, &Value)| match key.as_str() {
            "content" => value.is_string() || value.is_array(),
            key => key == "role",
        };
        message["role"] != "system" && message["role"] != "tool" && message.as_object().is_some_and(|all| all.iter().all(known))
    };
    let Some([before, last]) = messages.last_chunk_mut() else { return };
    if before["role"] != last["role"] || !words(before) || !words(last) {
        return;
    }
    let parts = |message: &mut Value| match message["content"].take() {
        Value::Array(parts) => parts,
        text => vec![json!({ "type": "text", "text": text })],
    };
    let mut both = parts(before);
    both.extend(parts(last));
    before["content"] = Value::Array(both);
    messages.pop();
}

/// Who wrote a reply: what a provider keeps in one is only ever sent back to where it came from.
struct Source {
    from: Value,
    tools: bool,
}

impl Source {
    fn new(request: &Request, compat: &Compat) -> Self {
        Self { from: json!({ "host": compat.host, "model": request.model }), tools: !request.tools.is_empty() }
    }

    /// A chat begun before replies said where they came from is given the benefit of the doubt.
    fn wrote(&self, value: &Value) -> bool {
        value.get("from").is_none_or(|from| *from == self.from)
    }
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

/// `source` is where the request is going, for one that minds who wrote the replies in it
/// ([`answer_body`]), and `ids` what calls are sent under, for a model that minds that.
fn push_message(message: &Message, compat: &Compat, source: Option<&Source>, ids: &mut Option<CallIds>, out: &mut Vec<Value>) {
    match message.role {
        Role::Assistant => {
            let text = message.text();
            let mut extra_by_call: HashMap<&str, &Value> = HashMap::new();
            let mut opaque_reasoning: Option<(&str, &str)> = None;
            let mut reasoning_details: Option<&Value> = None;
            for block in &message.content {
                if let Block::Opaque { format: WireFormat::OpenaiChat, value } = block
                    && source.is_none_or(|source| source.wrote(value))
                {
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
                        Some("reasoning_details") if source.is_some() => reasoning_details = value.get("details"),
                        _ => {}
                    }
                }
            }

            let reasoning: Option<(String, Value)> = if let Some(details) = reasoning_details {
                Some(("reasoning_details".to_string(), details.clone()))
            } else if compat.replay_reasoning_content {
                if let Some((field, reasoning)) = opaque_reasoning {
                    Some((field.to_string(), json!(reasoning)))
                } else if let Some(source) = source {
                    // Never another model's thoughts: whose they were isn't known here.
                    (compat.chat_needs_reasoning_with_tools && source.tools)
                        .then(|| ("reasoning_content".to_string(), json!("")))
                } else if let Some(default_field) = compat.default_reasoning_field {
                    let parts: Vec<&str> = message
                        .content
                        .iter()
                        .filter_map(|block| match block {
                            Block::Thinking { text, .. } if !text.is_empty() => Some(text.as_str()),
                            _ => None,
                        })
                        .collect();
                    (!parts.is_empty()).then(|| (default_field.to_string(), json!(parts.join("\n\n"))))
                } else {
                    None
                }
            } else {
                None
            };

            let unsigned = source.is_some() && compat.chat_signs_calls && !compat.openrouter && extra_by_call.is_empty();
            let calls: Vec<Value> = message
                .tool_uses()
                .enumerate()
                .map(|(at, (id, name, input))| {
                    let arguments = if input.is_object() { input.to_string() } else { "{}".to_string() };
                    let sent_as = ids.as_mut().map_or_else(|| id.to_string(), |ids| ids.call(id));
                    let mut call =
                        json!({ "id": sent_as, "type": "function", "function": { "name": name, "arguments": arguments } });
                    if compat.replay_tool_call_extra_content
                        && let Some(extra) = extra_by_call.get(id)
                    {
                        call["extra_content"] = (*extra).clone();
                    } else if unsigned && at == 0 {
                        // Of several calls made at once only the first is signed.
                        call["extra_content"] = json!({ "google": { "thought_signature": SKIP_THOUGHT_SIGNATURE } });
                    }
                    call
                })
                .collect();
            if text.is_empty() && calls.is_empty() && reasoning.is_none() {
                return;
            }
            let mut entry = json!({ "role": "assistant", "content": if text.is_empty() { Value::Null } else { json!(text) } });
            if let Some((field, reasoning)) = reasoning {
                entry[field] = reasoning;
            }
            if let Some(first) = calls.first() {
                if source.is_some() && compat.chat_signs_calls && compat.openrouter {
                    sign_for_openrouter(&mut entry, &first["id"]);
                }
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
                        let tool_use_id = ids.as_ref().map_or_else(|| tool_use_id.clone(), |ids| ids.result(tool_use_id));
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

/// Google's stand-in for a signature, the way OpenRouter takes it: with the reasoning, once for the
/// whole reply, under the id of its first call. A reply that is signed is left as it is.
fn sign_for_openrouter(reply: &mut Value, first_call: &Value) {
    if !reply["reasoning_details"].is_array() {
        reply["reasoning_details"] = json!([]);
    }
    if let Value::Array(details) = &mut reply["reasoning_details"]
        && !details.iter().any(|detail| detail["type"] == "reasoning.encrypted")
    {
        details.push(json!({
            "type": "reasoning.encrypted",
            "data": SKIP_THOUGHT_SIGNATURE,
            "id": first_call,
            "format": "google-gemini-v1",
            "index": 0,
        }));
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
    /// As the server has it, which may be another call's too.
    sent_id: String,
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
    closely: Option<Closely>,
}

/// What a [`Reader`] keeps of each reply on top of the reply.
#[derive(Default)]
struct Closely {
    thoughts: Thoughts,
    /// OpenRouter's reasoning as it wants it back, signatures and all.
    reasoning_details: Vec<Value>,
    /// The word of the provider behind a router, which the router's own may smooth over.
    native: Option<String>,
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
            self.usage = Some(usage_of(usage));
        }
        self.choice(&data["choices"][0], deltas);
        Ok(())
    }

    /// One reply's part of an event.
    fn choice(&mut self, choice: &Value, deltas: DeltaSink<'_>) {
        if let Some(finish) = choice["finish_reason"].as_str() {
            self.finish = Some(finish.to_string());
        }
        // A server that doesn't stream sends the whole reply as a `message`.
        let delta = if self.closely.is_some() && !choice["delta"].is_object() { &choice["message"] } else { &choice["delta"] };
        if let Some(piece) = delta["content"].as_str().filter(|piece| !piece.is_empty()) {
            match &mut self.closely {
                Some(closely) => closely.thoughts.push(piece, sort(&mut self.text, &mut self.thinking, deltas)),
                None => {
                    self.text.push_str(piece);
                    deltas(Delta::Text(piece.to_string()));
                }
            }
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
                // Some send the same words under two names.
                if self.closely.is_some() {
                    break;
                }
            }
        }
        if let Some(closely) = &mut self.closely {
            if let Some(native) = choice["native_finish_reason"].as_str().filter(|reason| !reason.is_empty()) {
                closely.native = Some(native.to_string());
            }
            for piece in delta["reasoning_details"].as_array().into_iter().flatten() {
                merge_details(&mut closely.reasoning_details, piece);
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
        for call in self.calls.into_values() {
            // The reply ended before it said what it was calling. Sent back, no server would take that.
            if call.name.is_empty() {
                continue;
            }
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
            "stop" => StopReason::EndTurn,
            "length" => StopReason::MaxTokens,
            "content_filter" => StopReason::Refusal,
            other => StopReason::Other(other.to_string()),
        };
        let stop = stop.having_called(called);
        Ok(Response { message: Message { role: Role::Assistant, content }, stop, usage: self.usage })
    }
}

/// Tokens as a `usage` object counts them. Reads: OpenAI and OpenRouter
/// `prompt_tokens_details.cached_tokens`, DeepSeek `prompt_cache_hit_tokens`, Kimi a top-level
/// `cached_tokens`. Writes: OpenRouter's `cache_write_tokens` (Claude). Both are part of
/// `prompt_tokens`.
fn usage_of(usage: &Value) -> Usage {
    let prompt = usage["prompt_tokens"].as_u64().unwrap_or(0);
    let cached = cached_tokens(usage).unwrap_or(0);
    let written = usage["prompt_tokens_details"]["cache_write_tokens"].as_u64().unwrap_or(0);
    Usage {
        input: prompt.saturating_sub(cached).saturating_sub(written),
        output: usage["completion_tokens"].as_u64().unwrap_or(0),
        cache_read: cached,
        cache_write: written,
    }
}

fn cached_tokens(usage: &Value) -> Option<u64> {
    usage["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .or_else(|| usage["prompt_cache_hit_tokens"].as_u64())
        .or_else(|| usage["cached_tokens"].as_u64())
}

/// Puts each stretch of a reply with the words or with the reasoning, and passes it on.
fn sort<'a>(text: &'a mut String, thinking: &'a mut String, deltas: DeltaSink<'a>) -> impl FnMut(bool, &str) + 'a {
    move |thought, piece| {
        if thought {
            thinking.push_str(piece);
            deltas(Delta::Thinking(piece.to_string()));
        } else {
            text.push_str(piece);
            deltas(Delta::Text(piece.to_string()));
        }
    }
}

/// Adds a piece of OpenRouter's `reasoning_details` to the item with its `index`. What is written
/// bit by bit is joined up; anything else is whole each time, a signature above all.
fn merge_details(items: &mut Vec<Value>, piece: &Value) {
    let Some(fields) = piece.as_object() else { return };
    let known = piece["index"].as_u64().and_then(|index| items.iter_mut().find(|item| item["index"].as_u64() == Some(index)));
    let Some(item) = known else {
        items.push(piece.clone());
        return;
    };
    for (key, value) in fields {
        match value {
            Value::Null => {}
            Value::String(more) if matches!(key.as_str(), "text" | "summary" | "data") => {
                let so_far = item[key].as_str().unwrap_or_default();
                item[key] = json!(format!("{so_far}{more}"));
            }
            value => item[key] = value.clone(),
        }
    }
}

/// Past any number of replies somebody would ask for at once.
const MOST_REPLIES: u64 = 64;

/// Reads the answer to [`answer_body`].
pub struct Reader {
    from: Value,
    replies: BTreeMap<u64, Decoder>,
    details: Details,
    done: bool,
}

impl Reader {
    pub fn new(request: &Request, compat: &Compat) -> Self {
        Self {
            from: Source::new(request, compat).from,
            replies: BTreeMap::new(),
            details: Details::default(),
            done: false,
        }
    }

    pub fn event(&mut self, data: &Value, deltas: DeltaSink<'_>) -> Result<(), LlmError> {
        if let Some(error) = data.get("error").filter(|error| !error.is_null()) {
            let code = crate::error::json_error_code(&error["type"])
                .or_else(|| crate::error::json_error_code(&error["code"]))
                .unwrap_or_default();
            return Err(LlmError::from_stream(&code, &crate::error::told(data).unwrap_or_default()));
        }
        let details = &mut self.details;
        for (kept, key) in [(&mut details.id, "id"), (&mut details.model, "model"), (&mut details.provider, "provider")] {
            if let Some(value) = data[key].as_str().filter(|value| !value.is_empty()) {
                *kept = Some(value.to_string());
            }
        }
        if let Some(usage) = data.get("usage").filter(|usage| usage.is_object()) {
            read_details(usage, details);
        }
        for choice in data["choices"].as_array().into_iter().flatten() {
            let index = choice["index"].as_u64().filter(|index| *index < MOST_REPLIES).unwrap_or(0);
            let reply = self
                .replies
                .entry(index)
                .or_insert_with(|| Decoder { closely: Some(Closely::default()), ..Decoder::default() });
            // Only the first is shown as it is written.
            if index == 0 {
                reply.choice(choice, deltas);
                self.details.stop = reply.closely.as_ref().and_then(|closely| closely.native.clone()).or_else(|| reply.finish.clone());
            } else {
                reply.choice(choice, &|_| {});
            }
        }
        Ok(())
    }

    /// The stream said it was over. Some servers say only that, and give no reason.
    pub fn done(&mut self) {
        self.done = true;
    }

    pub fn details(&self) -> &Details {
        &self.details
    }

    pub fn finish(mut self, deltas: DeltaSink<'_>) -> Result<Answer, LlmError> {
        let first = self.replies.remove(&0).unwrap_or_else(|| Decoder { closely: Some(Closely::default()), ..Decoder::default() });
        let mut response = first.answer(self.done, &self.from, deltas)?;
        response.usage = self.details.usage;
        // One that failed or stayed empty is only missing: the reply on screen is whole.
        let others = self
            .replies
            .into_values()
            .filter_map(|reply| reply.answer(self.done, &self.from, &|_| {}).ok())
            .filter(|reply| !reply.message.content.is_empty())
            .collect();
        Ok(Answer { response, others, details: self.details })
    }
}

/// What a `usage` object says beyond the four counts.
fn read_details(usage: &Value, details: &mut Details) {
    let mut counts = usage_of(usage);
    let mut reasoning = usage["completion_tokens_details"]["reasoning_tokens"].as_u64();
    // Google's Chat Completions leaves a model's thoughts out of what it wrote: they show only in
    // the total. They are paid for as output.
    if let (Some(prompt), Some(completion), Some(total)) =
        (usage["prompt_tokens"].as_u64(), usage["completion_tokens"].as_u64(), usage["total_tokens"].as_u64())
    {
        let unreported = total.saturating_sub(prompt).saturating_sub(completion);
        if unreported > 0 {
            counts.output += unreported;
            reasoning = Some(reasoning.unwrap_or(0).max(unreported));
        }
    }
    details.usage = Some(counts);
    details.reasoning_tokens = reasoning.or(details.reasoning_tokens);
    details.cache_reported |= cached_tokens(usage).is_some();
    let dollars = |value: &Value| value.as_f64().filter(|amount| amount.is_finite() && *amount >= 0.0);
    if let Some(cost) = dollars(&usage["cost"]) {
        // With a person's own key OpenRouter's `cost` is only its fee, and the rest is beside it.
        let upstream = if usage["is_byok"] == true { dollars(&usage["cost_details"]["upstream_inference_cost"]) } else { None };
        details.cost = Some(cost + upstream.unwrap_or(0.0));
    }
}

impl Decoder {
    /// [`Decoder::finish`] for a [`Reader`].
    fn answer(mut self, done: bool, from: &Value, deltas: DeltaSink<'_>) -> Result<Response, LlmError> {
        let mut closely = self.closely.take().unwrap_or_default();
        closely.thoughts.finish(sort(&mut self.text, &mut self.thinking, deltas));
        if self.finish.is_none() && done {
            self.finish = Some("stop".into());
        }
        let reason = self.finish.clone().unwrap_or_default();
        // OpenRouter's word for a provider that fell over partway. What came before it is no answer.
        if reason.eq_ignore_ascii_case("error") {
            return Err(LlmError::new(ErrorKind::Unavailable, "The provider hit an error partway through the reply."));
        }
        let mut response = self.finish()?;
        if crate::error::is_filter(&reason) || closely.native.as_deref().is_some_and(crate::error::is_filter) {
            response.stop = StopReason::Refusal;
        }
        for block in &mut response.message.content {
            if let Block::Opaque { value, .. } = block {
                value["from"] = from.clone();
            }
        }
        if !closely.reasoning_details.is_empty() {
            // They hold the thought already, and a copy of it in plain words would be read twice.
            let content = &mut response.message.content;
            content.retain(|block| !matches!(block, Block::Opaque { value, .. } if value["type"] == "reasoning"));
            let at = content.iter().take_while(|block| matches!(block, Block::Thinking { .. })).count();
            let value = json!({ "type": "reasoning_details", "details": closely.reasoning_details, "from": from });
            content.insert(at, Block::Opaque { format: WireFormat::OpenaiChat, value });
        }
        Ok(response)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cache, CachePoint, Keep, SystemPart, ToolDef, testing};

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

    /// Two turns of a chat in which the person said two things in a row, just where the mark is.
    #[test]
    fn neighbours_keep_their_shape_when_a_mark_moves_on() {
        let said = |model: &str, words: &[&str], notes: &[usize], mark: usize| -> Vec<Value> {
            let messages = words.iter().map(|words| match words.strip_prefix("> ") {
                Some(reply) => Message::assistant(reply),
                None => Message::user(*words),
            });
            let mut request = Request::new(model);
            request.messages = messages.collect();
            let mut extras = Extras::default().cache(Cache::At(vec![CachePoint::message(mark, Keep::FiveMinutes)]));
            extras.system.extend(notes);
            answer_messages(&request, &extras, &compat("https://openrouter.ai/api/v1", model))
        };
        let part = |text: &str| json!({ "type": "text", "text": text });
        let marked = |text: &str| json!({ "type": "text", "text": text, "cache_control": { "type": "ephemeral" } });

        let claude = "anthropic/claude-opus-5.6";
        let first = said(claude, &["Is it lit?", "[Eleven.]", "Is it?", "[Be brief.]"], &[1, 3], 0);
        let second = said(claude, &["Is it lit?", "Is it?", "> Yes.", "[Eleven.]", "And the door?", "[Be brief.]"], &[3, 5], 2);
        assert_eq!(first[0], json!({ "role": "user", "content": [marked("Is it lit?"), part("[Eleven.]"), part("Is it?")] }));
        assert_eq!(second[0], json!({ "role": "user", "content": [part("Is it lit?"), part("Is it?")] }));
        assert_eq!(second[1], json!({ "role": "assistant", "content": [marked("Yes.")] }));
        assert_eq!((first.len(), second.len()), (2, 4), "each ends on the instruction, which stands alone");

        // Elsewhere a message is a message, and there are no marks.
        let other = said("deepseek/deepseek-r2", &["Is it lit?", "Is it?"], &[], 0);
        assert_eq!(other, [json!({ "role": "user", "content": "Is it lit?" }), json!({ "role": "user", "content": "Is it?" })]);
    }

    /// OpenRouter would put the greeting into the instructions, and both names where only one goes.
    #[test]
    fn a_chat_with_claude_opens_with_the_person_and_has_its_names_in_the_text() {
        let model = "anthropic/claude-opus-5.6";
        let mut request = Request::new(model);
        request.messages =
            vec![Message::user("Write as Wren."), Message::assistant("You're late."), Message::user("[Eleven.]"), Message::user("I know.")];
        let mut extras = Extras::default().cache(Cache::At(Vec::new()));
        extras.system.insert(0);
        extras.names.extend([(1, "Wren".to_string()), (3, "Sam".to_string())]);
        let sent = answer_messages(&request, &extras, &compat("https://openrouter.ai/api/v1", model));
        assert_eq!(
            json!(sent),
            json!([
                { "role": "system", "content": "Write as Wren." },
                { "role": "user", "content": FIRST_WORDS },
                { "role": "assistant", "content": "Wren: You're late." },
                { "role": "user", "content": [{ "type": "text", "text": "[Eleven.]" }, { "type": "text", "text": "Sam: I know." }] },
            ])
        );
    }

    #[test]
    fn nobody_in_between_makes_up_a_cap() {
        let asked = |host: &str, model: &str, cap: Option<u32>, limit: Option<u32>| {
            let request = Request { max_output_tokens: cap, output_limit: limit, ..Request::new(model) };
            let compat = compat(&format!("https://{host}/v1"), model);
            answer_body(&request, &Extras::default(), &compat, &Routing::default(), true).get("max_tokens").cloned()
        };
        assert_eq!(asked("proxy.example", "claude-opus-5-6", None, Some(128_000)), Some(json!(128_000)));
        assert_eq!(asked("proxy.example", "claude-opus-5-6", Some(900), Some(128_000)), Some(json!(900)));
        assert_eq!(asked("proxy.example", "claude-opus-5-6", None, None), None);
        assert_eq!(asked("api.deepseek.com", "deepseek-v4-pro", None, Some(384_000)), Some(json!(384_000)));
        // Everybody else lets a model write until it is done.
        assert_eq!(asked("proxy.example", "some-model", None, Some(128_000)), None);
        assert_eq!(asked("openrouter.ai", "deepseek/deepseek-v4-pro", None, Some(128_000)), None);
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

    /// The last call of a reply that was cut off may be half a call, so whoever runs them has to know.
    #[test]
    fn a_reply_that_was_cut_off_or_declined_says_so_whatever_it_called() {
        let calls = json!({ "choices": [{ "delta": { "tool_calls": [
            { "index": 0, "id": "call_a", "function": { "name": "read", "arguments": "{}" } },
            { "index": 1, "id": "call_b", "function": { "name": "edit", "arguments": "{\"text\": \"She wa" } },
        ] } }] });
        let ends = |reason: &str| json!({ "choices": [{ "delta": {}, "finish_reason": reason }] });
        for (reason, stop) in [
            ("length", StopReason::MaxTokens),
            ("content_filter", StopReason::Refusal),
            ("tool_calls", StopReason::ToolUse),
            // Many servers say no more than this of a reply with calls in it.
            ("stop", StopReason::ToolUse),
            ("function_call", StopReason::ToolUse),
        ] {
            let mut decoder = Decoder::default();
            let request = Request::new("some-model");
            let mut reader = Reader::new(&request, &compat("https://openrouter.ai/api/v1", &request.model));
            for event in [&calls, &ends(reason)] {
                decoder.event(event, &|_| {}).unwrap();
                reader.event(event, &|_| {}).unwrap();
            }
            let (streamed, answered) = (decoder.finish().unwrap(), reader.finish(&|_| {}).unwrap().response);
            assert_eq!((&streamed.stop, &answered.stop), (&stop, &stop), "{reason}");
            assert_eq!(streamed.message.tool_uses().count(), 2, "what there is of them is still shown");
        }
    }

    /// Providers refuse a call without a name when it comes back to them, and the chat would be stuck.
    #[test]
    fn a_call_cut_off_before_it_had_a_name_is_none() {
        let mut decoder = Decoder::default();
        for event in [
            json!({ "choices": [{ "delta": { "content": "I'll read it.", "tool_calls": [{ "index": 0, "id": "call_a", "function": { "arguments": "" } }] } }] }),
            json!({ "choices": [{ "delta": {}, "finish_reason": "length" }] }),
        ] {
            decoder.event(&event, &|_| {}).unwrap();
        }
        let response = decoder.finish().unwrap();
        assert_eq!(response.message.content, [Block::Text { text: "I'll read it.".into() }]);
        assert_eq!(response.stop, StopReason::MaxTokens);
    }

    /// Two turns of a model that names the first call of every turn alike, in a way only it reads.
    fn calls_named_alike(model: &str) -> Request {
        let turn = |tool: &str, came: &str| {
            [
                Message {
                    role: Role::Assistant,
                    content: vec![Block::ToolUse { id: "functions.edit:0".into(), name: tool.into(), input: json!({}) }],
                },
                Message::tool_results([Block::result("functions.edit:0", came)]),
            ]
        };
        Request::new(model).message(Message::user("Go.")).messages(turn("edit", "Edited.")).messages(turn("read", "It says so."))
    }

    #[test]
    fn claude_is_sent_ids_it_takes_and_other_models_the_ones_that_were_made() {
        let ids = |url: &str, model: &str| -> [Vec<String>; 2] {
            let (request, compat) = (calls_named_alike(model), compat(url, model));
            let bodies = [body(&request, &compat), answer_body(&request, &Extras::default(), &compat, &Routing::default(), true)];
            bodies.map(|body| {
                let of = |message: &Value| message["tool_calls"][0]["id"].as_str().or(message["tool_call_id"].as_str()).map(str::to_string);
                body["messages"].as_array().unwrap().iter().filter_map(of).collect()
            })
        };
        for url in ["https://openrouter.ai/api/v1", "https://proxy.example/v1"] {
            for sent in ids(url, "anthropic/claude-opus-5.6") {
                assert_eq!(sent, ["functions_edit_0", "functions_edit_0", "functions_edit_0_2", "functions_edit_0_2"], "{url}");
            }
        }
        // Kimi was taught to read its own.
        for sent in ids("https://openrouter.ai/api/v1", "moonshotai/kimi-k3") {
            assert_eq!(sent, ["functions.edit:0"; 4]);
        }
    }

    #[test]
    fn a_picture_is_labelled_with_the_id_its_call_was_sent_under() {
        let mut request = calls_named_alike("anthropic/claude-opus-5.6");
        let Block::ToolResult { images, .. } = &mut request.messages[4].content[0] else { unreachable!() };
        images.push(crate::Image::new("image/png", "AAAA"));
        let sent = body(&request, &compat("https://openrouter.ai/api/v1", &request.model));
        let label = sent["messages"][5]["content"][0]["text"].as_str().unwrap();
        assert_eq!(label, "The image returned by tool call functions_edit_0_2:");
    }

    /// Gemini refuses a call without a signature, and one that another model made has none.
    #[test]
    fn calls_gemini_did_not_make_reach_it_through_openrouter_with_the_stand_in_for_a_signature() {
        let stand_in = |id: &str| json!({ "type": "reasoning.encrypted", "data": SKIP_THOUGHT_SIGNATURE, "id": id, "format": "google-gemini-v1", "index": 0 });
        let made_by = |opaque: Option<Value>| {
            let mut content = vec![
                Block::ToolUse { id: "toolu_1".into(), name: "read".into(), input: json!({}) },
                Block::ToolUse { id: "toolu_2".into(), name: "edit".into(), input: json!({}) },
            ];
            content.extend(opaque.map(|value| Block::Opaque { format: WireFormat::OpenaiChat, value }));
            vec![
                Message::user("Go."),
                Message { role: Role::Assistant, content },
                Message::tool_results([Block::result("toolu_1", "Read."), Block::result("toolu_2", "Edited.")]),
            ]
        };
        let sent = |url: &str, model: &str, messages: Vec<Message>| {
            let request = Request::new(model).messages(messages);
            answer_body(&request, &Extras::default(), &compat(url, model), &Routing::default(), true)["messages"][1].take()
        };
        let (openrouter, gemini) = ("https://openrouter.ai/api/v1", "google/gemini-3.8-flash");
        let details = |details: Value, model: &str| {
            Some(json!({ "type": "reasoning_details", "details": details, "from": { "host": "openrouter.ai", "model": model } }))
        };
        let signed = json!([{ "type": "reasoning.encrypted", "data": "c2ln", "id": "toolu_1", "format": "google-gemini-v1", "index": 0 }]);

        let foreign = sent(openrouter, gemini, made_by(None));
        assert_eq!(foreign["reasoning_details"], json!([stand_in("toolu_1")]), "one for the reply, by its first call");
        assert!(foreign["tool_calls"][0].get("extra_content").is_none(), "that is how Google's own address takes it");
        let claudes = sent(openrouter, gemini, made_by(details(json!([{ "type": "reasoning.text", "text": "Hm.", "signature": "x" }]), "anthropic/claude-opus-5.6")));
        assert_eq!(claudes["reasoning_details"], json!([stand_in("toolu_1")]), "and nothing of what Claude thought");
        let own = sent(openrouter, gemini, made_by(details(signed.clone(), gemini)));
        assert_eq!(own["reasoning_details"], signed, "its own goes back as it came");

        for (url, model) in [
            (openrouter, "google/gemini-2.5-flash"),
            (openrouter, "anthropic/claude-opus-5.6"),
            (openrouter, "moonshotai/kimi-k3"),
            ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-3.8-flash"),
        ] {
            assert!(sent(url, model, made_by(None)).get("reasoning_details").is_none(), "{url} {model}");
        }
        let words = vec![Message::user("Hi."), Message::assistant("Hello."), Message::user("Go on.")];
        assert!(sent(openrouter, gemini, words).get("reasoning_details").is_none(), "without a call there is nothing to sign");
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
