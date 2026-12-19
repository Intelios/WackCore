//! Every request shape: each format and provider with its own rules, each reasoning level, caps,
//! keys, tools, pictures, and conversations that began with another model.

use serde_json::json;
use wackcore_providers::{Block, Effort, Image, Message, Provider, Request, Role, SystemPart, ToolDef, WireFormat};

use crate::{Book, connect, server::{Reply, Server}};

use WireFormat::{AnthropicMessages, GoogleGenerativeAi, MistralConversations, OpenaiChat, OpenaiResponses};

/// The addresses and models whose requests differ, or must not.
pub const PROVIDERS: &[(WireFormat, &str, &[&str])] = &[
    (
        AnthropicMessages,
        "https://api.anthropic.com",
        &[
            "claude-fable-5-2",
            "claude-opus-5-5",
            "claude-haiku-5-5",
            "claude-opus-4-8",
            "claude-opus-4-5-20251101",
            "claude-sonnet-4-5-20250929",
            "claude-3-7-sonnet-20250219",
            "not-a-known-model",
        ],
    ),
    (AnthropicMessages, "https://api.anthropic.com/v1/", &["claude-sonnet-5-5"]),
    (AnthropicMessages, "https://opencode.ai/zen/go", &["claude-opus-5-5", "minimax-m3"]),
    (AnthropicMessages, "https://api.fireworks.ai/inference", &["accounts/fireworks/models/minimax-m3"]),
    (AnthropicMessages, "https://proxy.example", &["claude-opus-5-5", "claude-sonnet-4-5"]),
    (OpenaiResponses, "https://api.openai.com/v1", &["gpt-6.2-sol", "gpt-5"]),
    (OpenaiResponses, "https://opencode.ai/zen/v1", &["gpt-6"]),
    (OpenaiResponses, "https://openrouter.ai/api/v1", &["openai/gpt-6"]),
    (OpenaiResponses, "https://ai-gateway.vercel.sh/v1", &["openai/gpt-6"]),
    (OpenaiResponses, "https://resource.openai.azure.com/openai/v1", &["gpt-6"]),
    (OpenaiResponses, "https://resource.cognitiveservices.azure.com/openai/v1", &["gpt-6"]),
    (OpenaiResponses, "http://localhost:1234/v1", &["qwen3-coder"]),
    (OpenaiChat, "https://api.openai.com/v1", &["gpt-5"]),
    (
        OpenaiChat,
        "https://openrouter.ai/api/v1",
        &[
            "anthropic/claude-sonnet-5.5",
            "~anthropic/claude-opus-5.5",
            "google/gemini-3-pro",
            "deepseek/deepseek-r2",
            "openai/gpt-6",
        ],
    ),
    (
        OpenaiChat,
        "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/p/locations/us-central1/endpoints/openapi",
        &["google/gemini-3-pro"],
    ),
    (OpenaiChat, "https://aiplatform.googleapis.com/v1/projects/p/locations/global/endpoints/openapi", &["google/gemini-3-pro"]),
    (OpenaiChat, "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/endpoints/99", &["deepseek-r1"]),
    (OpenaiChat, "https://generativelanguage.googleapis.com/v1beta/openai", &["gemini-3-flash"]),
    (OpenaiChat, "https://api.deepseek.com/v1", &["deepseek-reasoner"]),
    (OpenaiChat, "https://api.moonshot.ai/v1", &["kimi-k3"]),
    (OpenaiChat, "https://api.z.ai/api/paas/v4", &["glm-5"]),
    (OpenaiChat, "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", &["qwen4-max"]),
    (OpenaiChat, "https://opencode.ai/zen/v1", &["kimi-k3", "some-model"]),
    (OpenaiChat, "https://proxy.example/v1", &["some-model"]),
    (OpenaiChat, "http://localhost:11434/v1", &["qwen3"]),
    (
        GoogleGenerativeAi,
        "https://generativelanguage.googleapis.com/v1beta",
        &["gemini-3-pro", "models/gemini-3-flash", "gemini-2.5-pro", "gemini-2.0-flash", "tuned models/my café"],
    ),
    (GoogleGenerativeAi, "https://opencode.ai/inference/go/v1", &["gemini-4-argon"]),
    (MistralConversations, "https://api.mistral.ai", &["mistral-large-4"]),
    (MistralConversations, "https://api.mistral.ai/v1", &["magistral-medium"]),
    (MistralConversations, "https://proxy.example", &["mistral-large-4"]),
];

const EFFORTS: [Effort; 6] = [Effort::Minimal, Effort::Low, Effort::Medium, Effort::High, Effort::Xhigh, Effort::Max];

pub fn file(format: WireFormat) -> &'static str {
    match format {
        AnthropicMessages => "anthropic-messages",
        OpenaiResponses => "openai-responses",
        OpenaiChat => "openai-chat",
        GoogleGenerativeAi => "google-generative-ai",
        MistralConversations => "mistral-conversations",
    }
}

/// The shortest reply each format reads as complete, for recordings about the request.
pub fn short_reply(format: WireFormat) -> Reply {
    let event = match format {
        AnthropicMessages => json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}}),
        OpenaiResponses => json!({"type": "response.completed", "response": {"status": "completed", "output": []}}),
        GoogleGenerativeAi => json!({"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}),
        OpenaiChat | MistralConversations => json!({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}),
    };
    Reply::stream(format!("data: {event}\n\n"))
}

pub fn request(model: &str) -> Request {
    Request {
        model: model.into(),
        system: vec![],
        messages: vec![Message::user("hi")],
        tools: vec![],
        max_output_tokens: None,
        output_limit: None,
        effort: None,
        session_id: None,
    }
}

/// Values that only survive when numbers, order, escapes and Unicode are all left alone.
fn awkward_input() -> serde_json::Value {
    json!({
        "path": "src/überblick \"final\".rs",
        "line": 42,
        "after": -7,
        "ratio": 0.1,
        "large": 18_446_744_073_709_551_615u64,
        "nested": { "zebra": 1, "apple": [true, null, "🦀", "tab\there", "back\\slash"] },
        "empty": {},
    })
}

fn tools() -> Vec<ToolDef> {
    vec![
        ToolDef {
            name: "read".into(),
            description: "Reads a file.\nOne line per line.".into(),
            input_schema: json!({
                "$schema": "http://json-schema.org/draft-07/schema#",
                "type": "object",
                "title": "Read",
                "properties": {
                    "path": { "type": "string", "description": "Where it is" },
                    "limit": { "type": ["integer", "null"], "default": 100, "minimum": 1 },
                    "ranges": {
                        "type": "array",
                        "items": { "type": "object", "properties": { "from": { "type": "integer" }, "title": { "type": "string" } }, "additionalProperties": false },
                    },
                    "mode": { "enum": ["text", "hex"], "type": "string" },
                },
                "required": ["path"],
                "additionalProperties": false,
            }),
            deferred: false,
        },
        ToolDef { name: "ls".into(), description: String::new(), input_schema: json!({}), deferred: false },
        ToolDef {
            name: "browser".into(),
            description: "Opens a page".into(),
            input_schema: json!({ "type": "object", "properties": { "url": { "type": "string" } } }),
            deferred: true,
        },
    ]
}

fn assistant(content: Vec<Block>) -> Message {
    Message { role: Role::Assistant, content }
}

fn user(content: Vec<Block>) -> Message {
    Message { role: Role::User, content }
}

fn text(text: &str) -> Block {
    Block::Text { text: text.into() }
}

fn call(id: &str, input: serde_json::Value) -> Block {
    Block::ToolUse { id: id.into(), name: "read".into(), input }
}

fn result(id: &str, content: &str, is_error: bool, images: Vec<Image>) -> Block {
    Block::ToolResult { tool_use_id: id.into(), content: content.into(), is_error, images }
}

/// What each format's own replies leave in a conversation.
fn own_history(format: WireFormat) -> Vec<Message> {
    let opaque = |value| Block::Opaque { format, value };
    let (reply, id) = match format {
        AnthropicMessages => (
            vec![
                Block::Thinking { text: "Look first.".into(), signature: Some("c2lnbmVk".into()) },
                opaque(json!({"type": "redacted_thinking", "data": "aGlkZGVu"})),
                text("Reading."),
                opaque(json!({"type": "server_tool_use", "id": "srvtoolu_1", "name": "tool_search_tool_bm25", "input": {"query": "read"}})),
                call("toolu_01A-b", awkward_input()),
            ],
            "toolu_01A-b",
        ),
        OpenaiResponses => (
            vec![
                Block::Thinking { text: "Look first.".into(), signature: None },
                opaque(json!({"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Look first."}], "encrypted_content": "Z0FBQUE="})),
                opaque(json!({"type": "reasoning", "id": "rs_2", "summary": []})),
                text("Reading."),
                call("call_AbC123", awkward_input()),
            ],
            "call_AbC123",
        ),
        OpenaiChat => (
            vec![
                Block::Thinking { text: "Look first.".into(), signature: None },
                opaque(json!({"type": "reasoning", "field": "reasoning", "text": "Look first."})),
                text("Reading."),
                call("functions.read:0", awkward_input()),
                opaque(json!({"type": "tool_call_extra_content", "call_id": "functions.read:0", "extra_content": {"google": {"thought_signature": "c2ln"}}})),
            ],
            "functions.read:0",
        ),
        GoogleGenerativeAi => (
            vec![
                Block::Thinking { text: "Look first.".into(), signature: None },
                opaque(json!({"type": "thought_signature", "text": "Look first.", "signature": "dGhvdWdodA=="})),
                text("Reading."),
                opaque(json!({"type": "text_signature", "signature": "dGV4dA=="})),
                call("fc-1", awkward_input()),
                opaque(json!({"type": "call_meta", "call_id": "fc-1", "signature": "Y2FsbA==", "server_id": true})),
                opaque(json!({"type": "part", "part": {"text": "", "thoughtSignature": "cGFydA=="}})),
            ],
            "fc-1",
        ),
        MistralConversations => (
            vec![
                Block::Thinking { text: "Look first.".into(), signature: None },
                opaque(json!({"type": "thinking", "text": "Look first."})),
                text("Reading."),
                call("abc123XYZ", awkward_input()),
            ],
            "abc123XYZ",
        ),
    };
    vec![
        Message::user("Read it."),
        assistant(reply),
        user(vec![result(id, "fn main() {}\n", false, vec![])]),
        assistant(vec![text("Done.")]),
        Message::user("Thanks."),
    ]
}

/// One conversation holding everything a message can, from every format, in awkward orders.
fn everything() -> Vec<Message> {
    let picture = Image::new("image/png", "iVBORw0KGgo=");
    let mut messages = vec![
        user(vec![
            text("Look at this."),
            Block::Image { media_type: "image/jpeg".into(), data: "/9j/4AAQ".into(), label: Some("photo.jpg".into()), id: Some("sha".into()) },
            text(""),
        ]),
        assistant(vec![
            Block::Thinking { text: "Unsigned.".into(), signature: None },
            text("Two things"),
            text(" at once."),
            call("functions.read:0", awkward_input()),
            call("functions.read:1", json!("{\"path\": \"cut sho")),
            call("x".repeat(70).as_str(), json!({})),
        ]),
        user(vec![
            result("functions.read:0", "A picture.", false, vec![picture.clone().labelled("shot of a page"), picture.clone()]),
            result("functions.read:1", "No such file", true, vec![]),
            result("x".repeat(70).as_str(), "", false, vec![picture.clone()]),
            text("And be quick."),
        ]),
        // Some servers name the first call of every turn alike.
        assistant(vec![call("functions.read:0", json!({"path": "b.rs"}))]),
        user(vec![result("functions.read:0", "[Tool error]\nalready framed", true, vec![])]),
        assistant(vec![call("functions.read:0", json!({"path": "c.rs"})), text("After the call.")]),
        user(vec![result("functions.read:0", "  ", true, vec![picture]), result("never-called", "Stray.", false, vec![])]),
        assistant(vec![]),
        assistant(vec![text("")]),
        // Two user messages in a row: a note from the app, then the person.
        Message::user("<note>It is Tuesday.</note>"),
        Message::user("Go on."),
    ];
    for format in [AnthropicMessages, OpenaiResponses, OpenaiChat, GoogleGenerativeAi, MistralConversations] {
        messages.extend(own_history(format));
    }
    messages
}

fn system() -> Vec<SystemPart> {
    vec![SystemPart { text: "Be brief.\n\nUse “quotes”.".into() }, SystemPart { text: "The project is in Rust.".into() }]
}

async fn sent(server: &Server, format: WireFormat, base: &str, key: &str, request: &Request) -> String {
    server.script(vec![short_reply(format)]);
    let outcome = connect::provider(format, base, key).stream(request, &|_| {}).await;
    match outcome {
        Ok(_) => server.take().join("\n\n"),
        Err(error) => {
            server.script(vec![]);
            let sent = server.take();
            assert!(sent.is_empty(), "{base} was sent a request, then failed: {error}");
            format!("nothing sent: {:?}: {}", error.kind, error.message)
        }
    }
}

pub async fn record(server: &Server, book: &mut Book) {
    for &(format, base, models) in PROVIDERS {
        for &model in models {
            let name = |what: &str| format!("{base} {model}, {what}");
            let file = format!("requests/{}.txt", file(format));
            let add = async |book: &mut Book, what: &str, key: &str, request: Request| {
                book.add(&file, &name(what), sent(server, format, base, key, &request).await);
            };

            add(book, "first message", "sk-test", request(model)).await;
            for effort in EFFORTS {
                add(book, &format!("{} effort", effort.as_str()), "sk-test", Request { effort: Some(effort), ..request(model) }).await;
            }
            let everything = Request {
                system: system(),
                messages: everything(),
                tools: tools(),
                max_output_tokens: Some(20_000),
                output_limit: Some(128_000),
                effort: Some(Effort::High),
                session_id: Some("chat-1".into()),
                ..request(model)
            };
            add(book, "everything", "sk-test", everything.clone()).await;
            add(book, "everything without effort", "sk-test", Request { effort: None, ..everything }).await;
        }
    }

    // What doesn't depend on the model: once for each format's own address.
    for (format, base, model) in [
        (AnthropicMessages, "https://api.anthropic.com", "claude-opus-5-5"),
        (AnthropicMessages, "https://api.anthropic.com", "claude-sonnet-4-5-20250929"),
        (OpenaiResponses, "https://api.openai.com/v1", "gpt-6.2-sol"),
        (OpenaiChat, "https://api.openai.com/v1", "gpt-6"),
        (OpenaiChat, "https://openrouter.ai/api/v1", "anthropic/claude-sonnet-5.5"),
        (OpenaiChat, "https://api.deepseek.com/v1", "deepseek-chat"),
        (GoogleGenerativeAi, "https://generativelanguage.googleapis.com/v1beta", "gemini-3-flash"),
        (MistralConversations, "https://api.mistral.ai", "mistral-medium-4"),
    ] {
        let file = format!("requests/{}.txt", file(format));
        let add = async |book: &mut Book, what: &str, key: &str, request: Request| {
            book.add(&file, &format!("{base} {model}, {what}"), sent(server, format, base, key, &request).await);
        };
        for made_by in [AnthropicMessages, OpenaiResponses, OpenaiChat, GoogleGenerativeAi, MistralConversations] {
            let request = Request { messages: own_history(made_by), effort: Some(Effort::Medium), ..request(model) };
            add(book, &format!("a chat that began on {}", self::file(made_by)), "sk-test", request).await;
        }
        for (asked, limit) in [(Some(256), None), (None, Some(8_192)), (Some(8_000), Some(4_096)), (Some(256), Some(1_024)), (None, Some(0))] {
            let what = format!("cap {asked:?} of {limit:?}");
            let request = Request { max_output_tokens: asked, output_limit: limit, ..request(model) };
            add(book, &what, "sk-test", request.clone()).await;
            add(book, &format!("{what}, with effort"), "sk-test", Request { effort: Some(Effort::Minimal), ..request }).await;
        }
        add(book, "no key", "", request(model)).await;
        add(book, "a key with spaces around it", "  sk-test\n", request(model)).await;
        add(book, "a chat id", "sk-test", Request { session_id: Some("chat-1".into()), ..request(model) }).await;
        add(book, "an empty chat id", "sk-test", Request { session_id: Some(String::new()), ..request(model) }).await;
        add(book, "a system prompt alone", "sk-test", Request { system: system(), ..request(model) }).await;
        add(book, "tools alone", "sk-test", Request { tools: tools(), ..request(model) }).await;
        add(book, "no messages", "sk-test", Request { messages: vec![], ..request(model) }).await;
        add(book, "a reply to continue", "sk-test", Request {
            messages: vec![Message::user("Count."), assistant(vec![text("One, two,")])],
            system: system(),
            ..request(model)
        })
        .await;
    }
    let file = "requests/google-generative-ai.txt";
    for (what, base) in [("an address with a query", "https://proxy.example/v1?key=abc"), ("an address that isn't one", "not an address")] {
        book.add(file, what, sent(server, GoogleGenerativeAi, base, "sk-test", &request("gemini-3-pro")).await);
    }
    for (format, base) in [
        (AnthropicMessages, "https://api.anthropic.com"),
        (AnthropicMessages, "https://proxy.example"),
        (OpenaiResponses, "https://api.openai.com/v1"),
        (OpenaiChat, "https://api.openai.com/v1"),
    ] {
        let provider = connect::provider(format, base, "");
        let answer = format!("{} {:?} {}", provider.base_url(), provider.format(), provider.native_tool_search());
        book.add("requests/tool-search.txt", &format!("{} {base}", self::file(format)), answer);
    }
}

/// The requests recorded for a ChatGPT plan, which `replies.rs` drives.
pub fn plan_requests() -> Vec<(String, Request)> {
    let mut requests = vec![("first message".to_string(), request("gpt-6.3-astra"))];
    for effort in EFFORTS {
        requests.push((format!("{} effort", effort.as_str()), Request { effort: Some(effort), ..request("gpt-6.3-astra") }));
    }
    for made_by in [AnthropicMessages, OpenaiResponses, OpenaiChat, GoogleGenerativeAi, MistralConversations] {
        requests.push((
            format!("a chat that began on {}", file(made_by)),
            Request { messages: own_history(made_by), effort: Some(Effort::Medium), ..request("gpt-6.2-sol") },
        ));
    }
    requests.push((
        "everything".into(),
        Request {
            system: system(),
            messages: everything(),
            tools: tools(),
            max_output_tokens: Some(20_000),
            output_limit: Some(128_000),
            effort: Some(Effort::High),
            session_id: Some("chat-1".into()),
            ..request("gpt-6.2-sol")
        },
    ));
    requests.push(("an empty system prompt".into(), Request { system: vec![SystemPart { text: String::new() }], ..request("gpt-6.2-sol") }));
    requests
}
