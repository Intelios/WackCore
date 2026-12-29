//! The provider-neutral conversation model.
//!
//! A [`Block::Opaque`] carries a provider's own item that we do not model (a signed reasoning item,
//! a server tool's result). It is replayed untouched to the format that produced it and dropped
//! for any other, which is what lets signatures round-trip without per-provider patches.

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WireFormat {
    /// Anthropic's Messages API.
    AnthropicMessages,
    /// OpenAI's Responses API.
    OpenaiResponses,
    /// Chat Completions, as spoken by OpenAI and most compatible servers.
    OpenaiChat,
    /// Google's native Generative AI API (`streamGenerateContent?alt=sse`).
    GoogleGenerativeAi,
    /// Mistral's native Chat Completions format (typed content chunks and 9-character tool ids).
    MistralConversations,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: Vec<Block>,
}

impl Message {
    pub fn user(text: impl Into<String>) -> Self {
        Self { role: Role::User, content: vec![Block::Text { text: text.into() }] }
    }

    pub fn assistant(text: impl Into<String>) -> Self {
        Self { role: Role::Assistant, content: vec![Block::Text { text: text.into() }] }
    }

    /// The answers to a reply's tool calls. Every call needs one ([`Block::result`],
    /// [`Block::error`]), all in the message straight after the reply.
    pub fn tool_results(results: impl IntoIterator<Item = Block>) -> Self {
        Self { role: Role::User, content: results.into_iter().collect() }
    }

    /// The message's plain text, blocks joined in order.
    pub fn text(&self) -> String {
        let mut text = String::new();
        for block in &self.content {
            if let Block::Text { text: part } = block {
                text.push_str(part);
            }
        }
        text
    }

    pub fn tool_uses(&self) -> impl Iterator<Item = (&str, &str, &Value)> {
        self.content.iter().filter_map(|block| match block {
            Block::ToolUse { id, name, input } => Some((id.as_str(), name.as_str(), input)),
            _ => None,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Block {
    Text {
        text: String,
    },
    /// The model's reasoning as shown to the user. `signature` is Anthropic's cryptographic proof
    /// that lets the block be sent back to Anthropic Messages; other wire formats keep their own
    /// replay tokens in [`Block::Opaque`] so signatures never cross formats.
    Thinking {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    /// `input` is an object. When the model's JSON could not be parsed it is the raw string
    /// instead, so the caller can answer with an error rather than run the tool.
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    /// `images` are a tool's pictures (a screenshot) beside its text. Older session lines have
    /// none, and a result without any is written exactly as before, so the field is optional both
    /// ways. Every format can carry them; whether a model is sent them is the agent's call.
    ToolResult {
        tool_use_id: String,
        content: String,
        #[serde(default)]
        is_error: bool,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        images: Vec<Image>,
    },
    /// A picture the user attached. `label` (its file name, say) is ours, never sent: it names
    /// the picture when a request leaves it out.
    Image {
        media_type: String,
        /// Base64.
        data: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
        /// The saved original's id, ours and never sent (see [`Image::id`]).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    Opaque {
        format: WireFormat,
        value: Value,
    },
}

impl Block {
    /// What a tool answered.
    pub fn result(tool_use_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self::ToolResult { tool_use_id: tool_use_id.into(), content: content.into(), is_error: false, images: Vec::new() }
    }

    /// Why a tool couldn't answer, in words the model can act on.
    pub fn error(tool_use_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self::ToolResult { tool_use_id: tool_use_id.into(), content: content.into(), is_error: true, images: Vec::new() }
    }
}

/// A picture a tool returned, as the providers take it inline.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Image {
    /// `image/png`, `image/jpeg`, `image/gif` or `image/webp`: what every format accepts.
    pub media_type: String,
    /// Base64.
    pub data: String,
    /// What the picture is ("screenshot of http://localhost:3000", a file's path). It names the
    /// picture when a request leaves it out, so the model knows it already saw it, and Chat
    /// Completions sends it beside the picture, whose tool messages can't hold it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// The id (a SHA-256) of the original the agent saved for the chat, which the model and the
    /// transcript reopen it by. Ours and never sent; `None` for a picture saved nowhere.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
}

impl Image {
    pub fn new(media_type: impl Into<String>, data: impl Into<String>) -> Self {
        Self { media_type: media_type.into(), data: data.into(), label: None, id: None }
    }

    pub fn labelled(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    pub fn data_url(&self) -> String {
        format!("data:{};base64,{}", self.media_type, self.data)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl Effort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        Some(match text {
            "minimal" => Self::Minimal,
            "low" => Self::Low,
            "medium" => Self::Medium,
            "high" => Self::High,
            "xhigh" => Self::Xhigh,
            "max" => Self::Max,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SystemPart {
    pub text: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolDef {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
    /// Declared but not loaded into the model's context until it searches for it. Only sent this
    /// way to a provider with native tool search.
    pub deferred: bool,
}

impl ToolDef {
    /// `input_schema` is a JSON Schema object.
    pub fn new(name: impl Into<String>, description: impl Into<String>, input_schema: Value) -> Self {
        Self { name: name.into(), description: description.into(), input_schema, deferred: false }
    }
}

/// Order matters for prompt caching: providers render tools, then system, then messages, and a
/// change anywhere invalidates everything after it. Keep the stable parts first.
#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    pub model: String,
    pub system: Vec<SystemPart>,
    pub messages: Vec<Message>,
    pub tools: Vec<ToolDef>,
    /// `None` leaves the provider's default in place.
    pub max_output_tokens: Option<u32>,
    /// The most the model can write, when known: a ceiling on what is asked for, never sent on
    /// its own. Anthropic always names a cap, so there it lowers the default too.
    pub output_limit: Option<u32>,
    /// `None` sends no reasoning settings at all, for models without reasoning.
    pub effort: Option<Effort>,
    /// Opaque conversation id for prompt-cache session affinity (`prompt_cache_key`,
    /// ChatGPT's `session-id`, OpenCode's `x-opencode-session`). Never a filesystem path or credential.
    pub session_id: Option<String>,
}

impl Request {
    /// A request with the provider's defaults for everything. The fields are public too, for an
    /// app that builds its own.
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            system: Vec::new(),
            messages: Vec::new(),
            tools: Vec::new(),
            max_output_tokens: None,
            output_limit: None,
            effort: None,
            session_id: None,
        }
    }

    /// Adds a part to the system prompt. Put what never changes first.
    pub fn system(mut self, text: impl Into<String>) -> Self {
        self.system.push(SystemPart { text: text.into() });
        self
    }

    pub fn message(mut self, message: Message) -> Self {
        self.messages.push(message);
        self
    }

    pub fn messages(mut self, messages: impl IntoIterator<Item = Message>) -> Self {
        self.messages.extend(messages);
        self
    }

    /// Adds a tool. Keep them in the same order from one request to the next.
    pub fn tool(mut self, tool: ToolDef) -> Self {
        self.tools.push(tool);
        self
    }

    pub fn max_output_tokens(mut self, tokens: u32) -> Self {
        self.max_output_tokens = Some(tokens);
        self
    }

    /// How hard to reason. `None` sends nothing about reasoning, which is right for a model that
    /// has none.
    pub fn effort(mut self, effort: impl Into<Option<Effort>>) -> Self {
        self.effort = effort.into();
        self
    }

    /// An id for the conversation, the same for every request in it, so providers that route by
    /// one find the cache the last turn left. Never a name, path or anything private.
    pub fn session(mut self, id: impl Into<String>) -> Self {
        self.session_id = Some(id.into());
        self
    }

    /// The output cap to send for `asked`: never above the model's own limit.
    pub fn output_cap(&self, asked: Option<u32>) -> Option<u32> {
        asked.map(|asked| self.output_limit.map_or(asked, |limit| asked.min(limit.max(1))))
    }
}

/// Frames an error tool result for wire formats that have no native `is_error` flag
/// (OpenAI Chat Completions, OpenAI Responses, and Mistral).
pub(crate) fn format_tool_error(content: &str) -> String {
    let trimmed = content.trim();
    if trimmed.is_empty() {
        "[Tool error]".to_string()
    } else if trimmed.starts_with("[Tool error]") {
        content.to_string()
    } else {
        format!("[Tool error]\n{content}")
    }
}

/// Which of a streamed reply's tool calls a Chat Completions `tool_calls` delta continues. Its
/// `index` when it has one; servers that leave it out are matched by the call's id, a new id
/// starts the next call, and a piece with neither continues the latest one.
pub(crate) fn call_slot<T>(calls: &std::collections::BTreeMap<u64, T>, delta: &Value, id_of: impl Fn(&T) -> &str) -> u64 {
    if let Some(index) = delta["index"].as_u64() {
        return index;
    }
    let latest = calls.keys().next_back().copied();
    match delta["id"].as_str().filter(|id| !id.is_empty()) {
        Some(id) => calls
            .iter()
            .find(|(_, call)| id_of(call) == id)
            .map(|(index, _)| *index)
            .unwrap_or_else(|| latest.map_or(0, |last| last + 1)),
        None => latest.unwrap_or(0),
    }
}

/// What a call goes by in its reply: the id its server gave it, unless another call of that reply
/// has that already. Some servers give all of them the same, and then no result could be told from
/// another.
pub(crate) fn own_call_id<'a>(id: &str, others: impl Iterator<Item = &'a str>) -> String {
    let others: Vec<&str> = others.collect();
    if !others.contains(&id) {
        return id.to_string();
    }
    (2..).map(|n| format!("{id}_{n}")).find(|own| !others.contains(&own.as_str())).unwrap_or_default()
}

/// Adds a streamed piece of a tool call's name. Servers disagree: most send the name once, some
/// send it again with every piece, a few send it growing, and a rare one in fragments. A repeat
/// or a growing copy replaces what came before; anything else is a fragment and is appended.
pub(crate) fn merge_name(name: &mut String, piece: &str) {
    if piece.starts_with(name.as_str()) {
        *name = piece.to_string();
    } else {
        name.push_str(piece);
    }
}

/// Generates a unique fallback tool-call id when a provider (notably native Gemini) omits one on a
/// streamed function call. Combines a monotonic counter with a randomized per-call prefix so ids
/// never collide across turns, parallel sub-agents, or app restarts.
pub(crate) fn synthetic_call_id() -> String {
    use std::{
        collections::hash_map::RandomState,
        hash::{BuildHasher, Hasher},
        sync::atomic::{AtomicU64, Ordering},
        time::{SystemTime, UNIX_EPOCH},
    };
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u64(seq);
    hasher.write_u64(nanos);
    format!("call_{:012x}_{seq:x}", hasher.finish() & 0xFFFF_FFFF_FFFF)
}

/// What arrives while a response streams. The finished blocks come back in the [`Response`].
#[derive(Clone, Debug, PartialEq)]
pub enum Delta {
    Text(String),
    Thinking(String),
    /// A tool call has begun; its input follows as [`Delta::ToolInput`].
    ToolStart { id: String, name: String },
    ToolInput { id: String, json: String },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    EndTurn,
    ToolUse,
    MaxTokens,
    Refusal,
    Other(String),
}

impl StopReason {
    /// The same, for a reply that called tools or didn't. Most servers only say of one with calls
    /// that it stopped, so then the calls are why. But one that was cut off may end in half a
    /// call, and one that a filter ended isn't to be acted on: those two stand whatever was called.
    pub(crate) fn having_called(self, called: bool) -> Self {
        match self {
            Self::MaxTokens | Self::Refusal => self,
            _ if called => Self::ToolUse,
            _ => self,
        }
    }
}

/// Token counts as the usage ledger wants them: the four categories are additive, `input` excludes
/// both cache categories, and `output` includes reasoning.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub input: u64,
    pub output: u64,
    pub cache_read: u64,
    pub cache_write: u64,
}

impl Usage {
    /// Everything the model read for this request: the size of the context it was given.
    pub fn context_tokens(&self) -> u64 {
        self.input + self.cache_read + self.cache_write
    }
}

impl std::ops::AddAssign for Usage {
    fn add_assign(&mut self, other: Self) {
        self.input += other.input;
        self.output += other.output;
        self.cache_read += other.cache_read;
        self.cache_write += other.cache_write;
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Response {
    pub message: Message,
    pub stop: StopReason,
    /// `None` when the provider reported no usable counts. Never an estimate.
    pub usage: Option<Usage>,
}
