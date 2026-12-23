//! Talks to model providers.
//!
//! ```no_run
//! use wackcore_providers::{AppIdentity, Delta, HttpProvider, Message, Provider, Request, WireFormat};
//!
//! # async fn chat(key: &str) -> Result<(), Box<dyn std::error::Error>> {
//! let app = AppIdentity::new("My App", env!("CARGO_PKG_VERSION"));
//! let provider = HttpProvider::new(&app, WireFormat::OpenaiChat, "https://openrouter.ai/api/v1", key)?;
//! let request = Request::new("anthropic/claude-haiku-5.5").system("Be brief.").message(Message::user("Hello!"));
//! let reply = provider.stream(&request, &|delta| if let Delta::Text(text) = delta { print!("{text}") }).await?;
//! println!("\n{:?}", reply.usage);
//! # Ok(())
//! # }
//! ```
//!
//! Five wire formats live here (Anthropic Messages, OpenAI Responses, OpenAI-compatible Chat
//! Completions, Google Generative AI, and Mistral native Chat Completions) behind one request,
//! one stream of deltas and one response type, so nothing above this crate knows which provider it
//! is talking to. This crate has no UI dependency and never reads credentials from disk: a key is
//! handed in by the caller and lives only in the client that makes the request.

mod anthropic;
mod chat;
mod compat;
mod error;
mod extras;
mod generations;
mod google;
mod http;
mod ids;
mod layout;
mod mistral;
mod model;
mod responses;
mod retry;
/// Server-sent events, for an app that reads a stream of its own (an MCP client, say).
pub mod sse;
/// A provider that plays back a script, for an app's own tests.
pub mod testing;
mod thoughts;
pub mod url;

use async_trait::async_trait;

pub use error::{ErrorKind, LlmError};
pub use extras::{After, Answer, Arrivals, Cache, CachePoint, Details, Extras, Keep, Routing, Sampling, Takes, Thinking};
pub use wackcore_identity::AppIdentity;
pub use http::{CHATGPT_API, CHATGPT_LIMIT, Charge, ChatGptSession, HttpProvider, Offer, plan_error};
pub use model::{
    Block, Delta, Effort, Image, Message, Request, Response, Role, StopReason, SystemPart, ToolDef, Usage, WireFormat,
};
pub use retry::{MAX_ATTEMPTS, RetryNotice, answer_with_retry, next_wait, stream_with_retry, stream_with_retry_opts};

/// Where deltas go while a response streams. Called from the task that drives the request.
pub type DeltaSink<'a> = &'a (dyn Fn(Delta) + Send + Sync);

/// One way of reaching a model.
#[async_trait]
pub trait Provider: Send + Sync {
    /// Sends `request`, reports text and tool input to `deltas` as it arrives, and returns the
    /// finished response. Dropping the returned future abandons the request.
    async fn stream(&self, request: &Request, deltas: DeltaSink<'_>) -> Result<Response, LlmError>;

    /// [`Self::stream`] for a chat. It takes what [`Extras`] can ask for, and brings back
    /// everything the provider said about the reply ([`Details`]).
    ///
    /// It reads replies more closely too: one that ends in an error is an error, one a filter
    /// ended says so, and reasoning written between tags is told from the reply.
    ///
    /// A provider that knows nothing of extras sends the request without them.
    async fn answer(&self, request: &Request, extras: &Extras, arrivals: &dyn Arrivals) -> Result<Answer, LlmError> {
        let _ = extras;
        Ok(self.stream(request, &|delta| arrivals.delta(delta)).await?.into())
    }

    /// Whether this provider discovers deferred tools itself. When it does not, the agent offers
    /// its own search tool instead.
    fn native_tool_search(&self) -> bool {
        false
    }
}
