//! What replies are read as: streams split anywhere, streams cut short, failures of every kind,
//! ChatGPT plans, and providers' model lists.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde_json::{Value, json};
use wackcore_providers::{ChatGptSession, ErrorKind, HttpProvider, LlmError, Message, Provider, Request, Response, SystemPart, WireFormat};

use crate::{
    Book, connect,
    requests::{file, plan_requests, request, short_reply},
    server::{End, Reply, Server},
};

use WireFormat::{AnthropicMessages, GoogleGenerativeAi, MistralConversations, OpenaiChat, OpenaiResponses};

const FORMATS: [(WireFormat, &str, &str); 5] = [
    (AnthropicMessages, "https://api.anthropic.com", "claude-opus-5-5"),
    (OpenaiResponses, "https://api.openai.com/v1", "gpt-6.2-sol"),
    (OpenaiChat, "https://openrouter.ai/api/v1", "anthropic/claude-sonnet-5.5"),
    (GoogleGenerativeAi, "https://generativelanguage.googleapis.com/v1beta", "gemini-3-pro"),
    (MistralConversations, "https://api.mistral.ai", "mistral-large-4"),
];

/// Everything the caller learns from one request, with the message as it is saved in a chat.
async fn read(provider: &HttpProvider, request: &Request) -> String {
    let deltas = Mutex::new(String::new());
    let outcome = provider.stream(request, &|delta| deltas.lock().unwrap().push_str(&format!("{delta:?}\n"))).await;
    format!("{}{}", deltas.into_inner().unwrap(), describe(&outcome))
}

fn describe(outcome: &Result<Response, LlmError>) -> String {
    match outcome {
        Ok(Response { message, stop, usage }) => {
            format!("-> {stop:?} {usage:?}\n{}", serde_json::to_string_pretty(message).unwrap())
        }
        Err(LlmError { kind, message, retry_after }) => format!("-> {kind:?}, retry after {retry_after:?}\n{message}"),
    }
}

/// Ids made up for a server that sent none are random. They become `made-up-1`, `made-up-2`… in
/// the order they appear, which still shows whether two places share one.
fn steady_ids(text: &str) -> String {
    let mut seen: Vec<&str> = Vec::new();
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = ["id\": \"", "id: \""].iter().filter_map(|mark| rest.find(mark).map(|at| at + mark.len())).min() {
        let (before, tail) = rest.split_at(at);
        let (id, after) = tail.split_once('"').unwrap();
        let number = seen.iter().position(|known| *known == id).unwrap_or_else(|| {
            seen.push(id);
            seen.len() - 1
        });
        out.push_str(&format!("{before}made-up-{}\"", number + 1));
        rest = after;
    }
    out + rest
}

fn streams(format: WireFormat) -> Vec<(String, Vec<u8>)> {
    let folder = crate::folder().join("streams").join(file(format));
    let mut found: Vec<_> = std::fs::read_dir(&folder)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "sse"))
        .map(|path| (path.file_stem().unwrap().to_str().unwrap().to_string(), std::fs::read(&path).unwrap()))
        .collect();
    found.sort();
    found
}

pub async fn record(server: &Server, book: &mut Book) {
    for (format, base, model) in FORMATS {
        let out = format!("replies/{}.txt", file(format));
        let provider = connect::provider(format, base, "sk-test");
        let answer = async |reply: Reply| {
            server.script(vec![reply]);
            let read = read(&provider, &request(model)).await;
            server.take();
            read
        };
        for (name, body) in streams(format) {
            let steady = |text: String| if name.contains("without-ids") { steady_ids(&text) } else { text };
            let whole = steady(answer(Reply::stream(body.clone())).await);
            for chunk in [1, 7, 64] {
                let split = steady(answer(Reply { chunk, ..Reply::stream(body.clone()) }).await);
                assert_eq!(split, whole, "{out} / {name} in pieces of {chunk}");
            }
            book.add(&out, &name, whole);
        }
        let (_, text) = streams(format).into_iter().find(|(name, _)| name == "text").unwrap();
        let half = text[..text.len() / 2].to_vec();
        book.add(&out, "text, ended halfway", answer(Reply::stream(half.clone())).await);
        book.add(&out, "text, dropped halfway", answer(Reply { end: End::Dropped, ..Reply::stream(half) }).await);
        book.add(&out, "nothing", answer(Reply::stream("")).await);
        book.add(&out, "hung up without a word", {
            let read = read(&provider, &request(model)).await;
            server.take();
            read
        });
    }
    failures(server, book).await;
    plans(server, book).await;
    lists(server, book).await;
}

/// Failures before a stream begins. How they are sorted decides whether an app retries, compacts
/// or tells the person to check their key.
async fn failures(server: &Server, book: &mut Book) {
    let error = |message: &str| json!({ "error": { "message": message } }).to_string();
    let coded = |code: Value, message: &str| json!({ "error": { "code": code, "message": message } }).to_string();
    let html = |title: &str| format!("<html><head><title>{title}</title></head><body><h1>{title}</h1></body></html>");
    let cases: Vec<(&str, Reply)> = vec![
        ("400 plain", Reply::new("400 Bad Request", error("temperature must be between 0 and 2"))),
        ("400 empty", Reply::new("400 Bad Request", "")),
        ("400 not json", Reply::new("400 Bad Request", "x".repeat(1_000))),
        ("400 too long", Reply::new("400 Bad Request", error("This model's maximum context length is 128000 tokens"))),
        ("400 names the key", Reply::new("400 Bad Request", error("bad key sk-test in request"))),
        ("401", Reply::new("401 Unauthorized", error("Incorrect API key provided: sk-test"))),
        ("401 empty", Reply::new("401 Unauthorized", "{}")),
        ("402 no credit", Reply::new("402 Payment Required", coded(json!(402), "Insufficient credits"))),
        ("403", Reply::new("403 Forbidden", json!({"message": "Not for you"}).to_string())),
        ("404", Reply::new("404 Not Found", json!({"detail": "No such model"}).to_string())),
        ("408", Reply::new("408 Request Timeout", "")),
        ("409", Reply::new("409 Conflict", json!({"error": "busy"}).to_string())),
        ("413", Reply::new("413 Payload Too Large", html("413 Request Entity Too Large"))),
        ("422", Reply::new("422 Unprocessable Entity", json!({"detail": [{"msg": "field required"}]}).to_string())),
        ("429", Reply::new("429 Too Many Requests", error("Slow down"))),
        ("429 in seconds", Reply::new("429 Too Many Requests", error("Slow down")).header("retry-after", "2.5")),
        ("429 in milliseconds", Reply::new("429 Too Many Requests", "").header("retry-after-ms", "1500").header("retry-after", "60")),
        ("429 until a past date", Reply::new("429 Too Many Requests", "").header("retry-after", "Wed, 21 Oct 2015 07:28:00 GMT")),
        ("429 until nonsense", Reply::new("429 Too Many Requests", "").header("retry-after", "soon")),
        ("429 out of quota", Reply::new("429 Too Many Requests", coded(json!("insufficient_quota"), "You exceeded your current quota"))),
        ("429 tokens per minute", Reply::new("429 Too Many Requests", error("too many tokens per minute"))),
        ("429 from google", Reply::new("429 Too Many Requests", json!([{"error": {"code": 429, "message": "Quota exceeded per minute", "status": "RESOURCE_EXHAUSTED"}}]).to_string())),
        ("499", Reply::new("499 Client Closed Request", "")),
        ("500", Reply::new("500 Internal Server Error", error("The server had an error"))),
        ("502 page", Reply::new("502 Bad Gateway", html("502 Bad Gateway"))),
        ("503", Reply::new("503 Service Unavailable", error("Overloaded")).header("retry-after", "5")),
        ("504 page", Reply::new("504 Gateway Time-out", "<html><body><center>nginx</center></body></html>")),
        ("529", Reply::new("529 Overloaded", json!({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}).to_string())),
        ("moved elsewhere", Reply::new("307 Temporary Redirect", "").header("location", "https://elsewhere.example/v1/chat/completions")),
        ("moved nowhere", Reply::new("307 Temporary Redirect", "")),
    ];
    let provider = connect::provider(OpenaiChat, "https://proxy.example/v1", "sk-test");
    for (name, reply) in &cases {
        server.script(vec![reply.clone()]);
        book.add("replies/failures.txt", name, read(&provider, &request("some-model")).await);
        server.take();
    }
    // A redirect inside the same origin is followed, with the key.
    server.script(vec![Reply::new("307 Temporary Redirect", "").header("location", "/v2/chat/completions"), short_reply(OpenaiChat)]);
    let read = read(&provider, &request("some-model")).await;
    book.add("replies/failures.txt", "moved within the same address", format!("{}\n\n{read}", server.take().join("\n\n")));
}

struct Session;

#[async_trait]
impl ChatGptSession for Session {
    async fn access(&self, rejected: Option<&str>) -> Result<String, LlmError> {
        match rejected {
            None => Ok("first-token".into()),
            Some("first-token") => Ok("renewed-token".into()),
            Some(other) => Err(LlmError::new(ErrorKind::Auth, format!("renewed for {other}"))),
        }
    }
}

async fn plans(server: &Server, book: &mut Book) {
    let provider = connect::chatgpt(Arc::new(Session));
    for (name, request) in plan_requests() {
        server.script(vec![short_reply(OpenaiResponses)]);
        provider.stream(&request, &|_| {}).await.unwrap();
        book.add("requests/chatgpt-plan.txt", &name, server.take().join("\n\n"));
    }

    let chat = Request {
        system: vec![SystemPart { text: "Be brief.".into() }],
        messages: vec![Message::user("hi")],
        session_id: Some("chat-1".into()),
        ..request("gpt-6.2-sol")
    };
    let events = |events: &[Value]| Reply::stream(events.iter().map(|event| format!("data: {event}\n\n")).collect::<String>());
    let message = json!({"type": "message", "content": [{"type": "output_text", "text": "Hello"}]});
    let call = |space: &str| json!({"type": "function_call", "id": "fc_1", "call_id": "call_A", "namespace": space, "name": "read", "arguments": "{}"});
    let completed = |output: Value| json!({"type": "response.completed", "response": {"status": "completed", "output": output, "usage": {"input_tokens": 1457, "output_tokens": 5, "input_tokens_details": {"cached_tokens": 1408}}}});
    let failure = |status, error: Value| Reply::new(status, json!({ "error": error }).to_string());
    let cases: Vec<(&str, Vec<Reply>)> = vec![
        ("a reply", vec![events(&[json!({"type": "response.output_text.delta", "delta": "Hello"}), completed(json!([message]))])]),
        ("a call", vec![events(&[json!({"type": "response.output_item.added", "item": call("wackcode")}), json!({"type": "response.output_item.done", "item": call("wackcode")}), completed(json!([call("wackcode")]))])]),
        ("a call without a final list", vec![events(&[json!({"type": "response.output_item.done", "item": call("wackcode")}), json!({"type": "response.completed", "response": {"status": "completed"}})])]),
        ("a call to someone else's tool", vec![events(&[json!({"type": "response.output_item.added", "item": call("other")})])]),
        ("a final list with someone else's tool", vec![events(&[completed(json!([call("other")]))])]),
        ("an error inside a finished reply", vec![events(&[json!({"type": "response.completed", "response": {"error": {"code": "server_error"}}})])]),
        ("a finished reply that isn't", vec![events(&[json!({"type": "response.completed", "response": {"status": "queued"}})])]),
        ("an incomplete reply", vec![events(&[json!({"type": "response.incomplete", "response": {"status": "incomplete"}})])]),
        ("a failed reply", vec![events(&[json!({"type": "response.failed", "response": {"error": {"code": "subscription_sharing_usage_limit_exceeded"}}})])]),
        ("an error event", vec![events(&[json!({"type": "error", "error": {"type": "overloaded_error"}})])]),
        ("a flat error event", vec![events(&[json!({"type": "error", "code": "rate_limit_exceeded"})])]),
        ("an expired sign-in", vec![Reply::new("401 Unauthorized", "{}"), events(&[completed(json!([message]))])]),
        ("a sign-in refused twice", vec![Reply::new("401 Unauthorized", "{}"), Reply::new("401 Unauthorized", "{}")]),
        ("a refused developer message", vec![failure("400 Bad Request", json!({"type": "invalid_request_error", "param": "input[0].role"})), events(&[completed(json!([message]))])]),
        ("a developer message refused twice", vec![failure("400 Bad Request", json!({"param": "instructions"})), failure("400 Bad Request", json!({"param": "instructions"}))]),
        ("another refused field", vec![failure("400 Bad Request", json!({"type": "invalid_request_error", "param": "model"}))]),
        ("a rate limit", vec![failure("429 Too Many Requests", json!({"message": "first-token"})).header("retry-after", "7")]),
        ("a redirect", vec![Reply::new("307 Temporary Redirect", "").header("location", "https://api.openai.com/v2/responses")]),
    ];
    for (name, replies) in cases {
        server.script(replies);
        let read = read(&provider, &chat).await;
        book.add("replies/chatgpt-plan.txt", name, format!("{}\n\n{read}", server.take().join("\n\n")));
    }

    let codes = [
        "subscription_sharing_usage_limit_exceeded",
        "subscription_sharing_user_not_eligible",
        "subscription_sharing_unsupported_capability",
        "subscription_sharing_route_not_supported",
        "subscription_sharing_usage_unavailable",
        "subscription_sharing_user_unavailable",
        "server_error",
        "overloaded_error",
        "subscription_sharing_invalid_user",
        "chatpass_v2_scope_not_authorized",
        "chatpass_v2_invalid_authorization_context",
        "context_length_exceeded",
        "rate_limit_exceeded",
    ];
    for code in codes {
        let reply = failure("400 Bad Request", json!({ "code": code }));
        server.script(vec![reply]);
        book.add("replies/chatgpt-plan.txt", &format!("error {code}"), read(&provider, &chat).await);
        server.take();
    }
    for status in ["400 Bad Request", "401 Unauthorized", "403 Forbidden", "404 Not Found", "408 Request Timeout", "429 Too Many Requests", "500 Internal Server Error", "503 Service Unavailable"] {
        // A rejected sign-in is renewed once, so it takes two refusals to fail.
        server.script(vec![Reply::new(status, ""); if status.starts_with("401") { 2 } else { 1 }]);
        book.add("replies/chatgpt-plan.txt", &format!("status {status}"), read(&provider, &chat).await);
        server.take();
    }
    book.add("replies/model-lists.txt", "chatgpt", format!("{:?}", provider.list_models().await));
}

async fn lists(server: &Server, book: &mut Book) {
    let json = |value: Value| Reply::new("200 OK", value.to_string()).header("content-type", "application/json");
    let anthropic = "https://api.anthropic.com";
    let google = "https://generativelanguage.googleapis.com/v1beta";
    let cases: Vec<(&str, WireFormat, &str, &str, Vec<Reply>)> = vec![
        ("anthropic, two pages", AnthropicMessages, anthropic, "sk-test", vec![
            json(json!({"data": [{"id": "claude-a"}, {"id": "claude-b"}], "has_more": true, "last_id": "claude-b"})),
            json(json!({"data": [{"id": "claude-b"}, {"id": "claude-c"}], "has_more": false})),
        ]),
        ("anthropic, the same page again", AnthropicMessages, "https://proxy.example/v1", "", vec![
            json(json!({"data": [{"id": "claude-a"}], "has_more": true, "last_id": "claude-a"})),
            json(json!({"data": [{"id": "claude-a"}], "has_more": true, "last_id": "claude-a"})),
        ]),
        ("google, two pages", GoogleGenerativeAi, google, "sk-test", vec![
            json(json!({"models": [{"name": "models/gemini-a"}], "nextPageToken": "n 2"})),
            json(json!({"models": [{"name": "models/gemini-b"}], "nextPageToken": ""})),
        ]),
        ("google with a query", GoogleGenerativeAi, "https://proxy.example/v1?key=abc", "sk-test", vec![]),
        ("openai", OpenaiResponses, "https://api.openai.com/v1", "sk-test", vec![json(json!({"object": "list", "data": [{"id": "gpt-6"}, {"id": " gpt-5 "}, {"id": ""}, {"object": "model"}]}))]),
        ("openrouter", OpenaiChat, "https://openrouter.ai/api/v1", "sk-test", vec![json(json!({"data": [{"id": "anthropic/claude-opus-5.5", "name": "Claude"}]}))]),
        ("opencode", OpenaiChat, "https://opencode.ai/zen/v1", "sk-test", vec![json(json!(["kimi-k3", "glm-5"]))]),
        ("a local server", OpenaiChat, "http://localhost:11434/v1", "", vec![json(json!({"models": [{"name": "qwen3:8b"}]}))]),
        ("mistral", MistralConversations, "https://api.mistral.ai", "sk-test", vec![json(json!({"data": [{"id": "mistral-large-4"}]}))]),
        ("mistral behind v1", MistralConversations, "https://api.mistral.ai/v1", "sk-test", vec![json(json!({"data": []}))]),
        ("not a list", OpenaiChat, "https://proxy.example/v1", "sk-test", vec![Reply::new("200 OK", "<html>")]),
        ("a refused key", OpenaiChat, "https://proxy.example/v1", "sk-test", vec![Reply::new("401 Unauthorized", json!({"error": {"message": "bad key sk-test"}}).to_string())]),
        ("no list here", OpenaiChat, "https://proxy.example/v1", "sk-test", vec![Reply::new("404 Not Found", "")]),
        ("a broken server", OpenaiChat, "https://proxy.example/v1", "sk-test", vec![Reply::new("500 Internal Server Error", "oops")]),
        ("moved elsewhere", OpenaiChat, "https://proxy.example/v1", "sk-test", vec![Reply::new("302 Found", "").header("location", "https://elsewhere.example/models")]),
        ("not an address", OpenaiChat, "nonsense", "sk-test", vec![]),
    ];
    for (name, format, base, key, replies) in cases {
        server.script(replies);
        let listed = connect::provider(format, base, key).list_models().await;
        book.add("replies/model-lists.txt", name, format!("{}\n\n-> {listed:?}", server.take().join("\n\n")));
    }
}
