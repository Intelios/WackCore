//! How messages are written into an app's saved chats. A renamed field would make old chats
//! unreadable, so both directions are pinned: today's text, and lines from before some fields
//! existed.

use serde_json::json;
use wackcore_providers::{Block, Effort, Image, Message, Role, StopReason, Usage, WireFormat};

use crate::Book;

pub fn record(book: &mut Book) {
    let message = |role, content| Message { role, content };
    let image = Image { media_type: "image/png".into(), data: "AAAA".into(), label: Some("shot".into()), id: Some("sha".into()) };
    let messages = [
        ("text", message(Role::User, vec![Block::Text { text: "hi".into() }])),
        (
            "pictures",
            message(Role::User, vec![
                Block::Image { media_type: "image/png".into(), data: "AAAA".into(), label: None, id: None },
                Block::Image { media_type: "image/png".into(), data: "AAAA".into(), label: Some("photo.png".into()), id: Some("sha".into()) },
            ]),
        ),
        (
            "thinking",
            message(Role::Assistant, vec![
                Block::Thinking { text: "hm".into(), signature: None },
                Block::Thinking { text: "hm".into(), signature: Some("sig".into()) },
            ]),
        ),
        (
            "tools",
            message(Role::Assistant, vec![
                Block::ToolUse { id: "a".into(), name: "read".into(), input: json!({"zebra": 1, "apple": 2}) },
                Block::ToolUse { id: "b".into(), name: "read".into(), input: json!("{\"cut") },
                Block::ToolResult { tool_use_id: "a".into(), content: "ok".into(), is_error: false, images: vec![] },
                Block::ToolResult { tool_use_id: "b".into(), content: "no".into(), is_error: true, images: vec![image, Image::new("image/png", "BBBB")] },
            ]),
        ),
        (
            "opaque",
            message(
                Role::Assistant,
                [
                    WireFormat::AnthropicMessages,
                    WireFormat::OpenaiResponses,
                    WireFormat::OpenaiChat,
                    WireFormat::GoogleGenerativeAi,
                    WireFormat::MistralConversations,
                ]
                .map(|format| Block::Opaque { format, value: json!({"type": "reasoning", "id": 1}) })
                .to_vec(),
            ),
        ),
    ];
    for (name, message) in messages {
        let line = serde_json::to_string(&message).unwrap();
        assert_eq!(serde_json::from_str::<Message>(&line).unwrap(), message);
        book.add("saved.txt", name, line);
    }

    let old = [
        r#"{"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":"ok"}]}"#,
        r#"{"role":"user","content":[{"type":"image","media_type":"image/png","data":"AAAA"}]}"#,
        r#"{"role":"assistant","content":[{"type":"thinking","text":"hm"}]}"#,
    ];
    for (index, line) in old.iter().enumerate() {
        let message: Message = serde_json::from_str(line).unwrap();
        book.add("saved.txt", &format!("an old line {}", index + 1), format!("{message:?}"));
    }

    let stops = [StopReason::EndTurn, StopReason::ToolUse, StopReason::MaxTokens, StopReason::Refusal, StopReason::Other("pause".into())];
    book.add("saved.txt", "stop reasons", serde_json::to_string(&stops).unwrap());
    let efforts = [Effort::Minimal, Effort::Low, Effort::Medium, Effort::High, Effort::Xhigh, Effort::Max];
    assert!(efforts.iter().all(|effort| Effort::parse(effort.as_str()) == Some(*effort)));
    book.add("saved.txt", "efforts", serde_json::to_string(&efforts).unwrap());
    let usage = Usage { input: 1, output: 2, cache_read: 3, cache_write: 4 };
    book.add("saved.txt", "usage", serde_json::to_string(&usage).unwrap());
}
