//! What a chat asks for beyond a [`Request`](crate::Request), and what it learns beyond a [`Response`].
//!
//! These sit beside those two types rather than inside them, so an app that needs none of it sends
//! and reads exactly what it always did.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};

use crate::{Delta, Request, Response, Usage, compat::Compat};

/// Everything a request to [`Provider::answer`](crate::Provider::answer) can ask for on top of
/// [`Request`](crate::Request). `Extras::default()` asks for nothing.
///
/// What a model or a provider doesn't take is left out rather than sent and refused, so an app can
/// pass a person's settings as they are. [`HttpProvider::takes`](crate::HttpProvider::takes) says
/// which of them do something.
///
/// ```
/// use wackcore_providers::{Cache, CachePoint, Extras, Keep, Message, Request, Sampling};
///
/// let chat = Request::new("anthropic/claude-haiku-5.5")
///     .message(Message::user("Write the next reply as Wren."))
///     .message(Message::assistant("\"You're late.\""))
///     .message(Message::user("\"The tide held me up.\""))
///     .message(Message::user("[The storm is an hour away.]"));
/// let mut extras = Extras::default()
///     .sampling(Sampling { temperature: Some(0.9), ..Sampling::default() })
///     // The note after it moves down every turn, so this is as far as the next turn is the same.
///     .cache(Cache::At(vec![CachePoint::message(2, Keep::Hour)]));
/// extras.system.extend([0, 3]);
/// # assert_eq!(chat.messages.len(), 4);
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Extras {
    /// Which of the request's messages are the app's own instructions, by their place in
    /// `messages`. They stay where they are in the conversation wherever that is possible: a
    /// provider that would move one to the top, which throws away the prompt cache, gets it as
    /// user text instead. The message itself is a [`Role::User`](crate::Role::User) one with text.
    pub system: BTreeSet<usize>,
    /// Names for messages, by their place in `messages`: who is speaking, or the `example_user`
    /// and `example_assistant` of a dialogue that never happened. A format without names gets
    /// them in front of the text ("Ada: Hello").
    pub names: BTreeMap<usize, String>,
    pub sampling: Sampling,
    pub cache: Cache,
    pub thinking: Thinking,
    /// How many replies to write at once, where that can be asked for. 0 and 1 are both one.
    /// The others come back in [`Answer::others`].
    pub replies: u32,
}

impl Extras {
    pub fn cache(mut self, cache: Cache) -> Self {
        self.cache = cache;
        self
    }

    pub fn sampling(mut self, sampling: Sampling) -> Self {
        self.sampling = sampling;
        self
    }

    pub fn thinking(mut self, thinking: Thinking) -> Self {
        self.thinking = thinking;
        self
    }

    /// The sampling settings this model takes, out of the ones asked for.
    pub(crate) fn fitting(&self, request: &Request, compat: &Compat) -> Sampling {
        let mut fits = self.sampling.clone();
        if let Some(claude) = compat.claude {
            let thinks = !self.thinking.off && (request.effort.is_some() || self.thinking.budget.is_some());
            if thinks || !claude.takes_samplers() {
                fits.temperature = None;
                fits.top_p = None;
                fits.top_k = None;
                fits.min_p = None;
                fits.top_a = None;
                fits.repetition_penalty = None;
            }
            // Anthropic stops at 1 where others go to 2, and refuses the two together. The one
            // that was changed is the one that was meant.
            fits.temperature = fits.temperature.map(|value| value.min(1.0));
            if fits.temperature.is_some() && fits.top_p.is_some() {
                if fits.temperature == Some(1.0) && fits.top_p != Some(1.0) {
                    fits.temperature = None;
                } else {
                    fits.top_p = None;
                }
            }
        }
        if let Some(gpt) = compat.gpt.filter(|_| compat.openai) {
            fits.stop.clear();
            let reasons = if self.thinking.off { gpt.least().is_some() } else { request.effort.is_some() || gpt.reasons_unasked() };
            if reasons {
                fits = Sampling { seed: fits.seed, ..Sampling::default() };
            }
        }
        if compat.xai && compat.grok.is_some_and(|grok| !grok.takes_stop()) {
            fits.stop.clear();
        }
        if compat.gemini.is_some_and(|gemini| !gemini.takes_penalties()) || (compat.xai && compat.grok.is_some()) {
            fits.frequency_penalty = None;
            fits.presence_penalty = None;
        }
        fits
    }
}

/// How words are picked. `None` leaves the provider's own default.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sampling {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub seed: Option<u64>,
    /// Texts that end the reply when the model writes one.
    pub stop: Vec<String>,
    /// Anthropic's, Google's and OpenRouter's.
    pub top_k: Option<u32>,
    /// These three are OpenRouter's alone.
    pub min_p: Option<f64>,
    pub top_a: Option<f64>,
    pub repetition_penalty: Option<f64>,
}

/// Where a provider that only caches what it is told to (Claude) is told to. Everyone else
/// caches by themselves and is sent none of this.
///
/// A mark is a write, dearer than plain input, and it is only read by a later request that is the
/// same up to that point. So it belongs where the conversation will still be the same next time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Cache {
    /// The end of the system prompt, the tools, and the conversation so far. Right for a
    /// conversation that only grows.
    Automatic(Keep),
    /// Only these places, for a prompt whose end changes every turn. Four at most: past that the
    /// latest ones win, since each covers everything before it. An empty list caches nothing.
    At(Vec<CachePoint>),
}

impl Default for Cache {
    fn default() -> Self {
        Self::Automatic(Keep::FiveMinutes)
    }
}

/// The end of a stretch worth keeping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CachePoint {
    pub after: After,
    pub keep: Keep,
}

impl CachePoint {
    /// After the message at `index`. One with no text can't carry a mark and is passed over.
    pub fn message(index: usize, keep: Keep) -> Self {
        Self { after: After::Message(index), keep }
    }

    /// After [`Request::system`](crate::Request::system), and the tools ahead of it.
    pub fn system(keep: Keep) -> Self {
        Self { after: After::System, keep }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum After {
    System,
    /// By its place in the request's `messages`.
    Message(usize),
}

/// How long something stays in the cache after it was last read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Keep {
    #[default]
    FiveMinutes,
    /// Costs more to write (2x the input price instead of 1.25x), for a conversation somebody
    /// stops to think in.
    Hour,
}

impl Keep {
    /// The mark as Anthropic spells it, which OpenRouter passes on. Five minutes is what a mark
    /// without a lifetime means.
    pub(crate) fn mark(self) -> Value {
        match self {
            Self::FiveMinutes => json!({ "type": "ephemeral" }),
            Self::Hour => json!({ "type": "ephemeral", "ttl": "1h" }),
        }
    }
}

/// How a model reasons, beside the level in [`Request::effort`](crate::Request::effort).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Thinking {
    /// Don't. This wins over a level. A model that can't stop reasoning does the least of it.
    pub off: bool,
    /// Tokens to reason with, for Claude before 4.6, which takes a number and no level
    /// ([`Takes::thinking_budget`]). The reply's own cap has to be larger than this. Other models
    /// ignore it.
    pub budget: Option<u32>,
    /// Whether the reasoning comes back to be read. It is done, and paid for, either way. `None`
    /// leaves the provider's default. Ask for it only of a model that reasons: a server other than
    /// the makers' own may refuse the question for one that doesn't.
    pub shown: Option<bool>,
}

/// A finished reply.
#[derive(Clone, Debug, PartialEq)]
pub struct Answer {
    pub response: Response,
    /// The other replies, when [`Extras::replies`] asked for several and the provider wrote them.
    /// The counts in `response` and `details` are for all of them together.
    pub others: Vec<Response>,
    pub details: Details,
}

impl From<Response> for Answer {
    fn from(response: Response) -> Self {
        let details = Details { usage: response.usage, ..Details::default() };
        Self { response, others: Vec::new(), details }
    }
}

/// What the provider said about a reply, apart from the reply.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Details {
    /// The provider's own id for the reply, which its records go by.
    pub id: Option<String>,
    /// The model that answered, as the provider names it.
    pub model: Option<String>,
    /// Who ran the model, when the address passes requests on to others (OpenRouter).
    pub provider: Option<String>,
    /// The counts so far, as in [`Response::usage`]. `None` until any are known.
    pub usage: Option<Usage>,
    /// The part of [`Usage::output`] that went on reasoning, when the provider says.
    pub reasoning_tokens: Option<u64>,
    /// The part of [`Usage::cache_write`] kept for an hour, which costs more to write.
    pub cache_write_hour: u64,
    /// Whether the provider said anything about its cache. When it didn't, no reads means
    /// nobody knows, not a miss.
    pub cache_reported: bool,
    /// What the provider charged, in US dollars. Never worked out from a price list.
    pub cost: Option<f64>,
    /// Why the reply ended, in the provider's own word.
    pub stop: Option<String>,
}

/// Where a reply goes while it is being written. A closure that takes a [`Delta`] is one.
pub trait Arrivals: Send + Sync {
    /// Called from the task that drives the request, so anything slow belongs elsewhere.
    fn delta(&self, delta: Delta);

    /// What is known about the reply, whenever that grows. Somebody can stop a reply half way,
    /// and a failed one brings no [`Answer`], so this is where their counts come from.
    fn details(&self, _details: &Details) {}
}

impl<F: Fn(Delta) + Send + Sync> Arrivals for F {
    fn delta(&self, delta: Delta) {
        self(delta);
    }
}

/// How OpenRouter chooses who runs a model. Sent to OpenRouter only.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Routing {
    /// The hosts to try, in order.
    pub order: Vec<String>,
    /// Fail rather than go past `order`.
    pub strict: bool,
    /// Only hosts that run the model at one of these precisions (`fp8`).
    pub quantizations: Vec<String>,
    /// Lets OpenRouter leave out the middle of a conversation that doesn't fit.
    pub middle_out: bool,
}

/// What a model takes at an address, for an app that shapes its prompt or its settings around it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Takes {
    /// It caches only where it is told to, so [`Cache::At`] matters.
    pub cache_points: bool,
    /// It finishes a reply that was started for it: the conversation may end with the
    /// assistant's words.
    pub prefill: bool,
    /// Temperature and top-p do something, while it isn't reasoning.
    pub sampling: bool,
    /// System messages keep their place inside the conversation. Elsewhere later ones are sent as
    /// user text.
    pub system_in_place: bool,
    /// Messages can carry a name.
    pub names: bool,
    /// Reasoning is bought with [`Thinking::budget`] rather than a level.
    pub thinking_budget: bool,
    /// Its reasoning may only be sent back in the very conversation it came from: once anything
    /// ahead of it was changed or summarised away, the newest of Claude refuse the request. An app
    /// that does either leaves out the reasoning it kept.
    pub bound_reasoning: bool,
}

/// A number as JSON would be written by hand: `1`, not `1.0`. Some servers insist on a whole one
/// where they expect it. `None` for what isn't a number at all.
pub(crate) fn number(value: f64) -> Option<Value> {
    if !value.is_finite() {
        return None;
    }
    // Every whole number up to 2^53 is exact.
    let whole = value.fract() == 0.0 && value.abs() < 9_007_199_254_740_992.0;
    Some(if whole { json!(value as i64) } else { json!(value) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_written_the_short_way() {
        let written = |value| number(value).map(|value| value.to_string());
        assert_eq!(written(1.0).as_deref(), Some("1"));
        assert_eq!(written(-0.0).as_deref(), Some("0"));
        assert_eq!(written(0.7).as_deref(), Some("0.7"));
        assert_eq!(written(-0.25).as_deref(), Some("-0.25"));
        assert_eq!(written(f64::NAN), None);
        assert_eq!(written(f64::INFINITY), None);
    }

    #[test]
    fn a_closure_takes_deltas() {
        fn takes(arrivals: &dyn Arrivals) {
            arrivals.delta(Delta::Text("hi".into()));
            arrivals.details(&Details::default());
        }
        let seen = std::sync::Mutex::new(Vec::new());
        takes(&|delta| seen.lock().unwrap().push(delta));
        assert_eq!(*seen.lock().unwrap(), [Delta::Text("hi".into())]);
    }

    #[test]
    fn xai_is_sent_no_penalties_and_nothing_to_stop_at() {
        let asked = Sampling { temperature: Some(0.8), presence_penalty: Some(0.1), frequency_penalty: Some(0.2), stop: vec!["x".into()], ..Sampling::default() };
        let extras = Extras::default().sampling(asked.clone());
        let fits = |address, model| extras.fitting(&Request::new(model), &Compat::resolve(crate::WireFormat::OpenaiChat, address, model));
        assert_eq!(fits("https://api.x.ai/v1", "grok-4.7"), Sampling { temperature: Some(0.8), ..Sampling::default() });
        assert_eq!(fits("https://openrouter.ai/api/v1", "x-ai/grok-4.7"), asked, "OpenRouter leaves out what a model doesn't take");
    }
}
