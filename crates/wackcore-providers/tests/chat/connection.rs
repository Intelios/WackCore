//! What belongs to the connection rather than the chat: a person's own headers, and answers that
//! aren't a stream.

use serde_json::json;
use wackcore_providers::{Answer, Delta, ErrorKind, Extras, HttpProvider, LlmError, Message, Provider, Request, StopReason, WireFormat};

use crate::{
    provider,
    replies::Diary,
    requests::short_reply,
    server::{End, Reply, Server},
};

const OPENROUTER: &str = "https://openrouter.ai/api/v1";

fn hello() -> Request {
    Request::new("some/model").message(Message::user("hi")).session("chat-1")
}

fn openrouter() -> HttpProvider {
    provider(WireFormat::OpenaiChat, OPENROUTER)
}

fn header<'a>(sent: &'a str, name: &str) -> Vec<&'a str> {
    let head = sent.split("\n\n").next().unwrap();
    head.lines().filter_map(|line| line.split_once(": ")).filter(|(key, _)| key.eq_ignore_ascii_case(name)).map(|(_, value)| value).collect()
}

pub async fn check(server: &Server) {
    what_models_take();
    own_headers(server).await;
    answers_that_are_no_stream(server).await;
    a_dropped_connection(server).await;
    refusals(server).await;
}

async fn own_headers(server: &Server) {
    let set = |pairs: &[(&str, &str)]| pairs.iter().map(|(name, value)| (name.to_string(), value.to_string())).collect::<Vec<_>>();
    let sent = async |provider: HttpProvider| {
        server.script(vec![short_reply(WireFormat::OpenaiChat)]);
        provider.answer(&hello(), &Extras::default(), &|_| {}).await.unwrap();
        server.take().remove(0)
    };

    let plain = sent(openrouter()).await;
    assert_eq!(header(&plain, "authorization"), ["Bearer sk-test"]);
    assert_eq!(header(&plain, "x-session-id"), ["chat-1"]);
    assert_eq!((header(&plain, "http-referer"), header(&plain, "x-title")), (vec!["https://tales.example"], vec!["Tale Spinner"]));

    let own = openrouter()
        .with_headers(set(&[
            ("AUTHORIZATION", "Token {{key}} and {{key}}"),
            ("X-Title", ""),
            ("X-Plan", "a"),
            ("x-plan", "b"),
            ("Content-Type", "application/json; charset=utf-8"),
        ]))
        .unwrap();
    let own = sent(own).await;
    assert_eq!(header(&own, "authorization"), ["Token sk-test and sk-test"]);
    assert_eq!(header(&own, "content-type"), ["application/json; charset=utf-8"]);
    assert_eq!((header(&own, "x-title"), header(&own, "x-plan")), (vec![], vec!["b"]));

    // With no key, nothing may go out that says `{{key}}`, and ours isn't sent in its place.
    let keyless = HttpProvider::new(&wackcore_providers::AppIdentity::new("Tale Spinner", "1"), WireFormat::OpenaiChat, OPENROUTER, "")
        .unwrap()
        .with_headers(set(&[("Accept", "{{key}}"), ("X-Other", "kept")]))
        .unwrap();
    let keyless = sent(keyless).await;
    assert!(!keyless.contains("key}}") && header(&keyless, "authorization").is_empty());
    assert_eq!((header(&keyless, "accept"), header(&keyless, "x-other")), (vec!["*/*"], vec!["kept"]));
    // And nobody is told which app it is, since this one didn't say where it lives.
    assert!(header(&keyless, "x-title").is_empty());

    // The list of models is behind the same door.
    server.script(vec![Reply::new("200 OK", json!({ "data": [{ "id": "some/model" }] }).to_string())]);
    let provider = openrouter().with_headers(set(&[("Authorization", "Token {{key}}")])).unwrap();
    assert_eq!(provider.list_models().await.unwrap(), ["some/model"]);
    assert_eq!(header(&server.take()[0], "authorization"), ["Token sk-test"]);

    for (name, value, why) in [
        ("Not a name", "x", "“Not a name” can't be the name of a header."),
        ("X-Name", "two\nlines", "The value of “X-Name” has characters a header can't carry."),
        ("Content-Length", "5", "“Content-Length” is worked out for each request and can't be set."),
    ] {
        assert_eq!(openrouter().with_headers(set(&[(name, value)])).err().as_deref(), Some(why));
    }
}

async fn answers_that_are_no_stream(server: &Server) {
    let ask = async |format: WireFormat, base: &str, reply: Reply| {
        server.script(vec![reply]);
        let outcome = provider(format, base).answer(&hello(), &Extras::default(), &|_| {}).await;
        server.take();
        outcome
    };

    // A server that can't stream sends all of it at once, whatever it was asked.
    let whole = json!({
        "id": "c1", "model": "local", "choices": [
            { "index": 0, "message": { "role": "assistant", "content": "<think>Hm.</think>Yes.", "tool_calls": [{ "id": "t1", "type": "function", "function": { "name": "read", "arguments": "{}" } }] }, "finish_reason": "stop" },
            { "index": 1, "message": { "role": "assistant", "content": "No." }, "finish_reason": "length" },
        ],
        "usage": { "prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12 },
    });
    // Its headers may well say otherwise.
    let reply = Reply::new("200 OK", format!("\n  {whole}")).header("content-type", "text/event-stream");
    let Answer { response, others, details } = ask(WireFormat::OpenaiChat, OPENROUTER, reply).await.unwrap();
    assert_eq!((response.message.text().as_str(), &response.stop), ("Yes.", &StopReason::ToolUse));
    assert_eq!(response.message.tool_uses().count(), 1);
    assert_eq!((others[0].message.text().as_str(), &others[0].stop), ("No.", &StopReason::MaxTokens));
    assert_eq!((details.id.as_deref(), details.usage.unwrap().output, details.cache_reported), (Some("c1"), 3, false));

    // Google without `alt=sse`: the same pieces, in a list.
    let pieces = json!([
        { "candidates": [{ "content": { "parts": [{ "text": "Y" }] } }] },
        { "candidates": [{ "content": { "parts": [{ "text": "es." }] }, "finishReason": "STOP" }] },
    ]);
    let reply = Reply::new("200 OK", pieces.to_string()).header("content-type", "application/json");
    let answer = ask(WireFormat::GoogleGenerativeAi, "https://generativelanguage.googleapis.com/v1beta", reply).await.unwrap();
    assert_eq!(answer.response.message.text(), "Yes.");

    let events = "data: {\"choices\":[{\"delta\":{\"content\":\"Yes.\"},\"finish_reason\":\"stop\"}]}\n\n";
    let reply = Reply::new("200 OK", events).header("content-type", "application/json");
    assert_eq!(ask(WireFormat::OpenaiChat, OPENROUTER, reply).await.unwrap().response.message.text(), "Yes.");

    for (body, kind, said) in [
        (
            "<!doctype html><title>Sign in</title>",
            ErrorKind::Invalid,
            "The provider answered with a web page. Check the base URL in Settings › Connections.",
        ),
        ("{\"choices\": [", ErrorKind::Network, "The provider's reply can't be read."),
        ("", ErrorKind::Network, "The provider's reply ended before it was complete."),
    ] {
        let error = ask(WireFormat::OpenaiChat, OPENROUTER, Reply::new("200 OK", body)).await.unwrap_err();
        assert_eq!(error, LlmError::new(kind, said), "{body}");
    }
}

/// What a model takes depends on where it is asked, too.
fn what_models_take() {
    let takes = |format, base: &str, model| {
        let takes = provider(format, base).takes(model);
        let said = [
            (takes.cache_points, "cache points"),
            (takes.prefill, "prefill"),
            (takes.sampling, "sampling"),
            (takes.system_in_place, "system in place"),
            (takes.names, "names"),
            (takes.thinking_budget, "thinking budget"),
            (takes.bound_reasoning, "bound reasoning"),
        ];
        said.iter().filter(|(takes, _)| *takes).map(|(_, what)| *what).collect::<Vec<_>>().join(", ")
    };
    let chat = WireFormat::OpenaiChat;
    assert_eq!(takes(chat, OPENROUTER, "anthropic/claude-haiku-5.5"), "cache points, system in place, names, bound reasoning");
    assert_eq!(takes(chat, OPENROUTER, "anthropic/claude-haiku-4.5"), "cache points, prefill, sampling, names, thinking budget");
    assert_eq!(takes(chat, "https://proxy.example/v1", "claude-haiku-4-5"), "prefill, sampling, names");
    assert_eq!(takes(chat, OPENROUTER, "google/gemini-3.8-flash"), "system in place, names");
    assert_eq!(takes(chat, OPENROUTER, "deepseek/deepseek-r2"), "prefill, sampling, system in place, names");
    let anthropic = WireFormat::AnthropicMessages;
    assert_eq!(takes(anthropic, "https://api.anthropic.com", "claude-opus-5-6"), "cache points, system in place, bound reasoning");
    assert_eq!(takes(anthropic, "https://proxy.example", "claude-opus-5-6"), "cache points, bound reasoning");
    let google = WireFormat::GoogleGenerativeAi;
    assert_eq!(takes(google, "https://generativelanguage.googleapis.com/v1beta", "gemini-2.5-flash"), "prefill, sampling");
}

/// Nobody gets an answer, but what came is known, and so is what it cost up to then.
async fn a_dropped_connection(server: &Server) {
    let half = concat!(
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"usage\":{\"input_tokens\":12,\"output_tokens\":1}}}\n\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Half\"}}\n\n",
    );
    server.script(vec![Reply { end: End::Dropped, ..Reply::stream(half) }]);
    let diary = Diary::default();
    let claude = provider(WireFormat::AnthropicMessages, "https://api.anthropic.com");
    let error = claude.answer(&Request::new("claude-opus-5-6").message(Message::user("hi")), &Extras::default(), &diary).await.unwrap_err();
    server.take();
    assert_eq!(error.kind, ErrorKind::Network);
    assert_eq!(*diary.deltas.lock().unwrap(), [Delta::Text("Half".into())]);
    assert_eq!(diary.details.lock().unwrap().last().unwrap().usage.unwrap().input, 12);
}

/// A router's own words are no use without the ones from behind it.
async fn refusals(server: &Server) {
    let ask = async |status: &'static str, body: String| {
        server.script(vec![Reply::new(status, body)]);
        let outcome = openrouter().answer(&hello(), &Extras::default(), &|_| {}).await;
        server.take();
        outcome.unwrap_err()
    };
    let behind = |message: &str| json!({ "type": "error", "error": { "type": "invalid_request_error", "message": message } }).to_string();
    let router = |said: &str, raw: serde_json::Value| json!({ "error": { "code": 400, "message": said, "metadata": { "raw": raw } } }).to_string();

    let error = ask("400 Bad Request", router("Provider returned error", json!(behind("temperature is not supported")))).await;
    assert_eq!(error, LlmError::new(ErrorKind::Invalid, "The provider answered with HTTP 400: temperature is not supported"));
    let error = ask("400 Bad Request", router("Provider returned error", json!(behind("prompt is too long: 250000 tokens > 200000 maximum")))).await;
    assert_eq!(error.kind, ErrorKind::ContextOverflow);
    let error = ask("400 Bad Request", router("Upstream said no", json!("plain words from sk-test"))).await;
    assert_eq!(error.message, "The provider answered with HTTP 400: Upstream said no: plain words from [key removed]");
    let error = ask("404 Not Found", json!({ "detail": "No such model" }).to_string()).await;
    assert_eq!(error.message, "The provider answered with HTTP 404: No such model");
    let error = ask("500 Internal Server Error", "not json".into()).await;
    assert_eq!((error.kind, error.message.as_str()), (ErrorKind::Unavailable, "The provider answered with HTTP 500: not json"));
}
