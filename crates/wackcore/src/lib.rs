//! Building blocks for apps that talk to language models.
//!
//! An app says who it is, makes a [`Provider`] and sends it requests. One
//! request and one reply type cover every provider; what differs between them (prompt caching,
//! reasoning settings, tool calls, retries) is handled here.
//!
//! ```no_run
//! use wackcore::{AppIdentity, Delta, HttpProvider, Message, Provider, Request, WireFormat};
//!
//! # async fn chat(key: &str) -> Result<(), Box<dyn std::error::Error>> {
//! let app = AppIdentity::new("My App", "1.0.0");
//! let provider = HttpProvider::new(&app, WireFormat::OpenaiChat, "https://openrouter.ai/api/v1", key)?;
//! let request = Request::new("anthropic/claude-haiku-5.5").system("Be brief.").message(Message::user("Hello!"));
//! let reply = provider.stream(&request, &|delta| if let Delta::Text(text) = delta { print!("{text}") }).await?;
//! # Ok(())
//! # }
//! ```
//!
//! Each part is a feature, all on by default, and works without the ones it doesn't name:
//!
//! | Feature | What it adds |
//! | --- | --- |
//! | `providers` | [`providers`]: requests, streaming, caching, reasoning, tool calls and retries |
//! | `catalog` | [`catalog`]: what is known about each model, from models.dev |
//! | `agent` | [`agent`]: keeping a long conversation inside a model's context window |
//! | `logos` | [`logos`]: a logo for each model's maker, as SVG |
//!
//! What stays with the app: its prompts, its tools, where it keeps chats and keys, and when it
//! does any of this.

pub use wackcore_identity::AppIdentity;

#[cfg(feature = "agent")]
pub use wackcore_agent as agent;
#[cfg(feature = "catalog")]
pub use wackcore_catalog as catalog;
#[cfg(feature = "logos")]
pub use wackcore_logos as logos;
#[cfg(feature = "providers")]
pub use wackcore_providers as providers;

#[cfg(feature = "providers")]
pub use wackcore_providers::{
    Answer, Arrivals, Block, Cache, CachePoint, Delta, Details, Effort, ErrorKind, Extras, HttpProvider, Keep, LlmError, Message,
    Provider, Request, Response, Role, Sampling, StopReason, Thinking, ToolDef, Usage, WireFormat, answer_with_retry,
    stream_with_retry,
};

/// The catalogue's word for a reasoning level as the one a request takes. `Off` is no effort at
/// all, which sends no reasoning settings: [`Thinking::off`] is what tells a model not to.
#[cfg(all(feature = "catalog", feature = "providers"))]
pub fn effort(level: catalog::Level) -> Option<Effort> {
    use catalog::Level;
    match level {
        Level::Off => None,
        Level::Minimal => Some(Effort::Minimal),
        Level::Low => Some(Effort::Low),
        Level::Medium => Some(Effort::Medium),
        Level::High => Some(Effort::High),
        Level::Xhigh => Some(Effort::Xhigh),
        Level::Max => Some(Effort::Max),
    }
}
