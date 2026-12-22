//! Chats as apps send them: instructions ahead of a greeting, a note a few messages deep, one at
//! the very end, samplers, cache points, names, a reply to go on from, and a conversation with tools.

use serde_json::{Value, json};
use wackcore_providers::{
    Block, Cache, CachePoint, Effort, Extras, Keep, Message, Provider, Request, Role, Routing, Sampling, Thinking, ToolDef, WireFormat,
};

use crate::{
    file, provider,
    server::{Reply, Server},
};

use WireFormat::{AnthropicMessages, GoogleGenerativeAi, MistralConversations, OpenaiChat, OpenaiResponses};

/// The addresses and models whose requests differ.
const PROVIDERS: &[(WireFormat, &str, &[&str])] = &[
    (
        OpenaiChat,
        "https://openrouter.ai/api/v1",
        &[
            "anthropic/claude-haiku-5.5",
            "anthropic/claude-sonnet-5.5",
            "anthropic/claude-opus-5.6",
            "anthropic/claude-sonnet-4.6",
            "anthropic/claude-haiku-4.5",
            "google/gemini-3.8-flash",
            "deepseek/deepseek-r2",
        ],
    ),
    (OpenaiChat, "https://api.openai.com/v1", &["gpt-6", "gpt-5.4"]),
    (OpenaiChat, "https://api.deepseek.com/v1", &["deepseek-v4-pro"]),
    (OpenaiChat, "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", &["qwen4-max"]),
    (OpenaiChat, "https://generativelanguage.googleapis.com/v1beta/openai", &["gemini-3.5-flash", "gemini-2.5-flash", "gemma-4-31b-it"]),
    (OpenaiChat, "https://proxy.example/v1", &["claude-opus-5-5", "some-model"]),
    (AnthropicMessages, "https://api.anthropic.com", &["claude-opus-5-6", "claude-sonnet-5-5", "claude-opus-4-8", "claude-sonnet-4-6", "claude-haiku-4-5"]),
    (AnthropicMessages, "https://proxy.example", &["claude-opus-5-5", "minimax-m3"]),
    (GoogleGenerativeAi, "https://generativelanguage.googleapis.com/v1beta", &["gemini-3.8-flash", "gemini-3-pro-preview", "gemini-2.5-flash", "gemma-4-31b-it"]),
    (OpenaiResponses, "https://api.openai.com/v1", &["gpt-6.2-sol", "gpt-4.1"]),
    (MistralConversations, "https://api.mistral.ai", &["mistral-large-4"]),
];

const HOUR: Keep = Keep::Hour;
const FIVE: Keep = Keep::FiveMinutes;

/// A chat the way an app assembles one, as (who, words): `s` for the app's own instructions.
fn chat(messages: &[(char, &str)]) -> (Request, Extras) {
    let mut request = Request::new("");
    let mut extras = Extras::default();
    for (index, (who, words)) in messages.iter().enumerate() {
        request.messages.push(if *who == 'a' { Message::assistant(*words) } else { Message::user(*words) });
        if *who == 's' {
            extras.system.insert(index);
        }
    }
    (request, extras)
}

/// Two turns of a story, with the note two messages from the end and an instruction after it all.
fn story() -> (Request, Extras) {
    let (mut request, mut extras) = chat(&[
        ('s', "Write the next reply of this story as Wren."),
        ('s', "Wren keeps the lamp at Farrow Point."),
        ('s', "Is anyone there?"),
        ('s', "Mind the third step."),
        ('a', "*The door is already open.*\n\n\"You're late,\" says Wren."),
        ('u', "\"The tide held me up.\""),
        ('a', "\"It holds everyone up.\""),
        ('u', "I hang up my coat."),
        ('s', "[The storm is an hour away.]"),
        ('a', "\"Not there. That's the lamp's hook.\""),
        ('u', "\"Where, then?\""),
        ('s', "[Stay in the scene.]"),
    ]);
    extras.names.extend([(2, "example_user".to_string()), (3, "example_assistant".to_string())]);
    extras.cache = Cache::At(vec![CachePoint::message(3, FIVE), CachePoint::message(7, FIVE)]);
    request.session_id = Some("chat-1".into());
    (request, extras)
}

/// Every setting there is, away from its usual value.
fn settings() -> Sampling {
    Sampling {
        temperature: Some(0.85),
        top_p: Some(0.95),
        frequency_penalty: Some(0.2),
        presence_penalty: Some(-0.1),
        seed: Some(7),
        stop: vec!["\nWren:".into(), "\n".into()],
        top_k: Some(40),
        min_p: Some(0.05),
        top_a: Some(0.1),
        repetition_penalty: Some(1.1),
    }
}

/// What an app would do to ask `model` for this much thought.
fn thinking(request: &mut Request, extras: &mut Extras, effort: Effort, takes_budget: bool) {
    request.effort = Some(effort);
    if takes_budget {
        extras.thinking.budget = Some(4_000);
        request.max_output_tokens = Some(request.max_output_tokens.unwrap_or(32_000) + 4_000);
    }
}

/// A conversation about an example card, one tool call in.
fn with_tools(format: WireFormat) -> (Request, Extras) {
    let mut request = Request::new("").system("Help with a character card.").system("The card is below.\n\nname: Wren");
    request.messages = vec![
        Message::user("Give her a temper."),
        Message {
            role: Role::Assistant,
            content: vec![
                Block::Text { text: "Changing the description.".into() },
                Block::ToolUse { id: "call_1".into(), name: "edit".into(), input: json!({ "field": "description", "text": "Quick to anger." }) },
            ],
        },
        Message::tool_results([Block::result("call_1", "Done.")]),
    ];
    if format == OpenaiChat {
        request.messages[1].content.insert(
            0,
            Block::Opaque { format, value: json!({ "type": "reasoning", "field": "reasoning_content", "text": "Somebody else's.", "from": { "host": "elsewhere.example", "model": "other" } }) },
        );
    }
    request = request.tool(ToolDef::new("edit", "Changes a field.", json!({ "type": "object", "properties": { "field": { "type": "string" } } })));
    (request, Extras::default().cache(Cache::Automatic(HOUR)))
}

fn cases(format: WireFormat, takes_budget: bool) -> Vec<(&'static str, Request, Extras)> {
    let mut cases = Vec::new();

    let (mut request, extras) = story();
    request.max_output_tokens = Some(800);
    cases.push(("a story", request, extras.sampling(settings())));

    let (mut request, mut extras) = story();
    extras.sampling = Sampling { temperature: Some(1.0), top_p: Some(0.9), ..Sampling::default() };
    extras.thinking.shown = Some(true);
    thinking(&mut request, &mut extras, Effort::High, takes_budget);
    cases.push(("thinking hard, in the open", request, extras));

    let (mut request, mut extras) = story();
    extras.thinking.shown = Some(false);
    thinking(&mut request, &mut extras, Effort::Minimal, takes_budget);
    cases.push(("thinking a little, unseen", request, extras));

    let (request, extras) = story();
    cases.push(("told not to think", request, extras.sampling(settings()).thinking(Thinking { off: true, ..Thinking::default() })));

    let (request, extras) = story();
    cases.push(("left to itself, in the open", request, extras.thinking(Thinking { shown: Some(true), ..Thinking::default() })));

    let (mut request, extras) = chat(&[('s', "Go on from where the reply stops."), ('u', "\"Where, then?\""), ('a', "\"On the nail by the ")]);
    request.max_output_tokens = Some(200);
    cases.push(("a reply to go on from", request, extras));

    let (request, extras) = chat(&[('s', "Name three birds."), ('s', "One word each.")]);
    cases.push(("instructions alone", request, extras));

    let (request, extras) = with_tools(format);
    cases.push(("with tools", request, extras));
    cases
}

/// The shortest reply each format reads as complete.
pub fn short_reply(format: WireFormat) -> Reply {
    let event = match format {
        AnthropicMessages => json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}}),
        OpenaiResponses => json!({"type": "response.completed", "response": {"status": "completed", "output": []}}),
        GoogleGenerativeAi => json!({"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}),
        OpenaiChat | MistralConversations => json!({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}),
    };
    Reply::stream(format!("data: {event}\n\n"))
}

/// A request as it went out, with its body spread over lines to be read.
fn spread(sent: &str) -> String {
    let (head, body) = sent.split_once("\n\n").unwrap();
    let head: Vec<&str> = head.lines().filter(|line| !line.starts_with("content-length") && !line.starts_with("host:")).collect();
    format!("{}\n\n{:#}", head.join("\n"), serde_json::from_str::<Value>(body).unwrap())
}

pub async fn record(server: &Server) -> Vec<(String, String)> {
    let mut files: Vec<(String, String)> = Vec::new();
    for &(format, base, models) in PROVIDERS {
        for &model in models {
            let name = format!("requests/{}/{} at {}.txt", file(format), model.replace('/', " "), base.split('/').nth(2).unwrap());
            let mut text = String::new();
            let provider = provider(format, base).with_routing(Routing { order: vec!["one".into(), "two".into()], ..Routing::default() });
            for (what, request, extras) in cases(format, provider.takes(model).thinking_budget) {
                let request = Request { model: model.into(), ..request };
                server.script(vec![short_reply(format)]);
                provider.answer(&request, &extras, &|_| {}).await.unwrap();
                let sent = server.take().remove(0);
                // What an app is shown is what goes out.
                let body: Value = serde_json::from_str(sent.split_once("\n\n").unwrap().1).unwrap();
                assert_eq!(provider.body(&request, &extras).to_string(), body.to_string(), "{model}, {what}");
                text.push_str(&format!("=== {what}\n{}\n\n", spread(&sent)));
            }
            files.push((name, text));
        }
    }
    files
}
