//! What each generation of Claude, Gemini, GPT and Grok accepts, worked out from a model's name.
//!
//! Their makers changed the rules several times and refuse what a model doesn't take, so a
//! request that suits one model is an error on the next. A name this doesn't know is taken for
//! the newest model, since that is what an unknown one usually is.
//!
//! Claude's are from <https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration>
//! and <https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages>,
//! Gemini's from <https://firebase.google.com/docs/ai-logic/model-parameters>, GPT's from
//! <https://developers.openai.com/api/docs/guides/reasoning> and Grok's from
//! <https://docs.x.ai/developers/model-capabilities/text/reasoning>, with the levels models.dev
//! lists for each.

use crate::Effort;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    Opus,
    Sonnet,
    Haiku,
    /// Fable, Mythos and whatever comes next.
    Other,
}

/// How a model is told not to think.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Off {
    /// It only thinks when asked.
    Unasked,
    /// `thinking: {type: "disabled"}`.
    Disabled,
    /// `thinking: {type: "between_tools"}`, which is Sonnet 5.5's word for it.
    BetweenTools,
    /// It always thinks. The least of it is the lowest effort.
    Never,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Claude {
    family: Family,
    /// `None` when the name gives none (`claude-opus-latest`).
    version: Option<(u32, u32)>,
}

impl Claude {
    /// `None` for a model that isn't Claude. Reads every spelling in use: `claude-opus-4-8`,
    /// `anthropic/claude-opus-4.8:beta`, `claude-3-7-sonnet-20250219`, `us.anthropic.claude-…`.
    pub fn parse(model: &str) -> Option<Self> {
        let name = plain(model);
        let (before, rest) = name.split_once("claude-")?;
        // `not-claude-3` is somebody else's.
        if !(before.is_empty() || before.ends_with(['/', '~']) || before.ends_with("anthropic-")) {
            return None;
        }
        let family = rest.split('-').find_map(|part| match part {
            "opus" => Some(Family::Opus),
            "sonnet" => Some(Family::Sonnet),
            "haiku" => Some(Family::Haiku),
            _ => None,
        });
        Some(Self { family: family.unwrap_or(Family::Other), version: version(rest) })
    }

    fn at_least(self, major: u32, minor: u32) -> bool {
        self.version.is_none_or(|version| version >= (major, minor))
    }

    /// Takes a level of effort. Before this a model that thinks was given a number of tokens.
    pub fn takes_effort(self) -> bool {
        self.at_least(4, 6)
    }

    /// Thinks without being asked to.
    pub fn thinks_unasked(self) -> bool {
        self.at_least(5, 0)
    }

    pub fn off(self) -> Off {
        match self.family {
            _ if !self.at_least(4, 6) => Off::Unasked,
            _ if !self.at_least(5, 0) => Off::Disabled,
            Family::Opus | Family::Sonnet if !self.at_least(5, 1) => Off::Disabled,
            Family::Haiku if !self.at_least(5, 6) => Off::Disabled,
            Family::Sonnet if !self.at_least(5, 6) => Off::BetweenTools,
            _ => Off::Never,
        }
    }

    /// Takes temperature, top-p and top-k, while it isn't thinking.
    pub fn takes_samplers(self) -> bool {
        !self.at_least(4, 7)
    }

    /// Finishes a reply that was started for it. Later models refuse a conversation that ends
    /// with their own words.
    pub fn takes_prefill(self) -> bool {
        !self.at_least(4, 6)
    }

    /// Reads a system message inside the conversation where it stands. For the others it has to
    /// go at the very top, ahead of everything already cached.
    pub fn reads_system_in_place(self) -> bool {
        match self.family {
            Family::Opus => self.at_least(4, 8),
            Family::Sonnet | Family::Haiku => self.at_least(5, 5),
            Family::Other => self.at_least(5, 0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gemini {
    version: Option<(u32, u32)>,
    pro: bool,
}

impl Gemini {
    /// `None` for a model that isn't Gemini, Google's other ones (Gemma) included.
    pub fn parse(model: &str) -> Option<Self> {
        let name = plain(model);
        let bare = name.rsplit('/').next().unwrap_or_default().trim_start_matches('~');
        bare.strip_prefix("gemini-").map(|rest| Self { version: version(rest), pro: rest.split('-').any(|part| part == "pro") })
    }

    fn at_least(self, major: u32, minor: u32) -> bool {
        self.version.is_none_or(|version| version >= (major, minor))
    }

    pub fn thinks(self) -> bool {
        self.at_least(2, 5)
    }

    /// The lowest level of a model that can't be told not to think. Before Gemini 3 it is told
    /// with [`Self::least_budget`].
    pub fn least(self) -> Option<Effort> {
        match self.version {
            Some(version) if version < (3, 0) => None,
            Some(version) if version < (3, 7) && !self.pro => Some(Effort::Minimal),
            _ => Some(Effort::Low),
        }
    }

    /// The fewest tokens of thought a model that takes a number accepts.
    pub fn least_budget(self) -> u32 {
        if self.pro { 128 } else { 0 }
    }

    /// Temperature, top-p and top-k do something. Later models ignore them without a word.
    pub fn takes_samplers(self) -> bool {
        !self.at_least(3, 5)
    }

    /// Later models refuse a request with a frequency or presence penalty.
    pub fn takes_penalties(self) -> bool {
        !self.at_least(3, 7)
    }

    /// Later models refuse a conversation that ends with their own words.
    pub fn takes_prefill(self) -> bool {
        !self.at_least(3, 6)
    }
}

/// One of OpenAI's models that reason: GPT from 5 on, and the `o` series before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gpt {
    /// `None` for the `o` series and the open models.
    version: Option<(u32, u32)>,
    least: Option<Effort>,
    unasked: bool,
}

impl Gpt {
    /// `None` for one that doesn't reason, such as GPT-4.1.
    pub fn parse(model: &str) -> Option<Self> {
        let name = plain(model);
        let bare = name.rsplit('/').next().unwrap_or_default().trim_start_matches('~');
        let has = |part: &str| bare.split('-').any(|word| word == part);
        let always = |version| Some(Self { version, least: Some(Effort::Low), unasked: true });
        if bare.strip_prefix('o').is_some_and(|rest| rest.starts_with(|ch: char| ch.is_ascii_digit())) || bare.starts_with("gpt-oss") {
            return always(None);
        }
        let rest = bare.strip_prefix("gpt-")?;
        if has("latest") && !rest.contains(|ch: char| ch.is_ascii_digit()) {
            return always(Some((u32::MAX, 0)));
        }
        // GPT-4o's name goes on with a date.
        rest.split('-').next()?.parse::<u32>().ok()?;
        let version = version(rest).filter(|version| *version >= (5, 0))?;
        let least = match version {
            (5, 0) if has("chat") => return None,
            (5, 0) if has("pro") => Some(Effort::High),
            (5, ..=5) if has("pro") => Some(Effort::Medium),
            (5, ..=2) if has("codex") => Some(Effort::Low),
            (5, 0) => Some(Effort::Minimal),
            (5, _) => None,
            (6, 0) if has("sol") || has("luna") => None,
            (6, 1) if has("terra") => None,
            _ => Some(Effort::Low),
        };
        let unasked = least.is_some() || has("codex") || !matches!(version, (5, 1..=4));
        Some(Self { version: Some(version), least, unasked })
    }

    /// The lowest level of a model that can't be told not to reason.
    pub fn least(self) -> Option<Effort> {
        self.least
    }

    /// Reasons without being asked to. While it does, OpenAI refuses the sampling settings.
    pub fn reasons_unasked(self) -> bool {
        self.unasked
    }

    /// Writes several replies to one request.
    pub fn takes_several(self) -> bool {
        self.version.is_none_or(|version| version < (6, 0))
    }
}

/// xAI's Grok.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grok {
    version: Option<(u32, u32)>,
    reasons: bool,
}

impl Grok {
    pub fn parse(model: &str) -> Option<Self> {
        let name = plain(model);
        let bare = name.rsplit('/').next().unwrap_or_default().trim_start_matches('~');
        let rest = bare.strip_prefix("grok-")?;
        Some(Self { version: version(rest), reasons: !rest.contains("non-reasoning") })
    }

    /// The lowest level of a model that can't be told not to reason.
    pub fn least(self) -> Option<Effort> {
        // 4.20 came before 4.3, and both can do without.
        (self.reasons && !matches!(self.version, Some((4, 3 | 20)))).then_some(Effort::Low)
    }

    /// Stops at a text it is given.
    pub fn takes_stop(self) -> bool {
        !self.reasons
    }
}

/// A model's name in small letters with `-` between its parts, without what a host hangs on its
/// end (`:beta`, `@20250514`).
fn plain(model: &str) -> String {
    let name = model.trim().to_ascii_lowercase().replace(['.', '_'], "-");
    name.split([':', '@']).next().unwrap_or_default().to_string()
}

/// The first number in a name's parts and the one straight after it. A snapshot's date
/// (`20250514`, `2025-08-07`) is neither.
fn version(parts: &str) -> Option<(u32, u32)> {
    let number = |part: &str| if part.len() <= 2 { part.parse().ok() } else { None };
    let mut parts = parts.split('-');
    let major = parts.by_ref().find_map(number)?;
    Some((major, parts.next().and_then(number).unwrap_or(0)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn claude(model: &str) -> Claude {
        Claude::parse(model).unwrap_or_else(|| panic!("{model} is Claude"))
    }

    #[test]
    fn every_spelling_of_a_name_is_read() {
        for model in [
            "claude-opus-4-8",
            "claude-opus-4.8",
            "claude-opus-4-8-20260115",
            "anthropic/claude-opus-4.8",
            "~anthropic/claude-opus-4.8:beta",
            "us.anthropic.claude-opus-4-8-v1:0",
            "claude-opus-4-8@20260115",
            " Claude-Opus-4-8 ",
        ] {
            assert_eq!(claude(model), Claude { family: Family::Opus, version: Some((4, 8)) }, "{model}");
        }
        assert_eq!(claude("claude-3-7-sonnet-20250219"), Claude { family: Family::Sonnet, version: Some((3, 7)) });
        assert_eq!(claude("claude-sonnet-4-20250514"), Claude { family: Family::Sonnet, version: Some((4, 0)) });
        assert_eq!(claude("claude-fable-5"), Claude { family: Family::Other, version: Some((5, 0)) });
        assert_eq!(claude("~anthropic/claude-opus-latest"), Claude { family: Family::Opus, version: None });
        for other in ["gpt-6", "deepseek/deepseek-r2", "notclaude-3", "my-claude-3-finetune", "claudette", ""] {
            assert_eq!(Claude::parse(other), None, "{other}");
        }
    }

    #[test]
    fn each_generation_has_its_own_rules() {
        // effort, thinks unasked, off, samplers, prefill, system in place
        let rules = [
            ("claude-3-5-haiku-20241022", false, false, Off::Unasked, true, true, false),
            ("claude-opus-4-1", false, false, Off::Unasked, true, true, false),
            ("claude-haiku-4-5", false, false, Off::Unasked, true, true, false),
            ("claude-opus-4-5", false, false, Off::Unasked, true, true, false),
            ("claude-sonnet-4-6", true, false, Off::Disabled, true, false, false),
            ("claude-opus-4-6", true, false, Off::Disabled, true, false, false),
            ("claude-opus-4-7", true, false, Off::Disabled, false, false, false),
            ("claude-opus-4-8", true, false, Off::Disabled, false, false, true),
            ("claude-opus-5", true, true, Off::Disabled, false, false, true),
            ("claude-opus-5-5", true, true, Off::Never, false, false, true),
            ("claude-opus-5-6", true, true, Off::Never, false, false, true),
            ("claude-sonnet-5", true, true, Off::Disabled, false, false, false),
            ("claude-sonnet-5-5", true, true, Off::BetweenTools, false, false, true),
            ("claude-sonnet-5-6", true, true, Off::Never, false, false, true),
            ("claude-haiku-5-5", true, true, Off::Disabled, false, false, true),
            ("claude-fable-5", true, true, Off::Never, false, false, true),
            ("claude-mythos-5-2", true, true, Off::Never, false, false, true),
            // Not out when this was written.
            ("claude-opus-7", true, true, Off::Never, false, false, true),
            ("claude-opus-latest", true, true, Off::Never, false, false, true),
        ];
        for (model, effort, unasked, off, samplers, prefill, in_place) in rules {
            let claude = claude(model);
            assert_eq!(
                (
                    claude.takes_effort(),
                    claude.thinks_unasked(),
                    claude.off(),
                    claude.takes_samplers(),
                    claude.takes_prefill(),
                    claude.reads_system_in_place()
                ),
                (effort, unasked, off, samplers, prefill, in_place),
                "{model}"
            );
        }
    }

    #[test]
    fn gemini_lost_its_settings_one_by_one() {
        // samplers, penalties, prefill
        let rules = [
            ("gemini-2.5-flash", true, true, true),
            ("models/gemini-3-pro-preview", true, true, true),
            ("google/gemini-3.5-flash", false, true, true),
            ("gemini-3.6-flash", false, true, false),
            ("~google/gemini-3.7-flash:free", false, false, false),
            ("gemini-4-argon", false, false, false),
            ("gemini-flash-latest", false, false, false),
        ];
        for (model, samplers, penalties, prefill) in rules {
            let gemini = Gemini::parse(model).unwrap();
            let takes = (gemini.takes_samplers(), gemini.takes_penalties(), gemini.takes_prefill());
            assert_eq!(takes, (samplers, penalties, prefill), "{model}");
        }

        for (model, level, tokens) in [
            ("gemini-2.5-flash", None, 0),
            ("google/gemini-2.5-pro", None, 128),
            ("gemini-3-flash-preview", Some(Effort::Minimal), 0),
            ("gemini-3.1-pro-preview", Some(Effort::Low), 128),
            ("gemini-3.8-flash", Some(Effort::Low), 0),
            ("gemini-flash-latest", Some(Effort::Low), 0),
        ] {
            let gemini = Gemini::parse(model).unwrap();
            assert_eq!((gemini.least(), gemini.least_budget()), (level, tokens), "{model}");
        }
        assert!(Gemini::parse("gemini-2.5-pro").unwrap().thinks());
        assert!(!Gemini::parse("gemini-2.0-flash").unwrap().thinks());
        for other in ["gemma-4-31b-it", "google/lyria-4", "my-gemini-3", "claude-opus-5"] {
            assert_eq!(Gemini::parse(other), None, "{other}");
        }
    }

    #[test]
    fn some_of_openais_models_cant_be_told_not_to_reason() {
        let least = |model| Gpt::parse(model).unwrap_or_else(|| panic!("{model} reasons")).least();
        for model in ["gpt-5.1", "gpt-5.4-mini", "openai/gpt-5.6-sol", "gpt-5.3-codex", "gpt-6-luna", "gpt-6.1-terra-2026-10-26"] {
            assert_eq!(least(model), None, "{model}");
        }
        for (model, level) in [
            ("gpt-5", Effort::Minimal),
            ("gpt-5-2025-08-07", Effort::Minimal),
            ("gpt-5-pro", Effort::High),
            ("gpt-5.4-pro", Effort::Medium),
            ("gpt-5-codex", Effort::Low),
            ("gpt-6-astra", Effort::Low),
            ("gpt-6.1-sol", Effort::Low),
            ("openai/gpt-6.2-sol", Effort::Low),
            ("~openai/gpt-latest", Effort::Low),
            ("gpt-7", Effort::Low),
            ("o4-mini", Effort::Low),
            ("gpt-oss-120b", Effort::Low),
        ] {
            assert_eq!(least(model), Some(level), "{model}");
        }
        for model in ["gpt-4.1", "gpt-4o", "gpt-4o-2024-11-20", "chatgpt-4o-latest", "gpt-3.5-turbo", "gpt-5-chat-latest", "olmo-3", "my-gpt-5"] {
            assert_eq!(Gpt::parse(model), None, "{model}");
        }
    }

    #[test]
    fn some_of_openais_models_wait_to_be_asked() {
        let unasked = |model| Gpt::parse(model).unwrap().reasons_unasked();
        assert!(["gpt-5", "gpt-5.5", "gpt-5.6-terra", "gpt-5.3-codex", "gpt-5.4-pro", "gpt-6-sol", "o3"].into_iter().all(unasked));
        assert!(!["gpt-5.1", "gpt-5.2", "gpt-5.4", "gpt-5.4-nano"].into_iter().any(unasked));
        assert!(Gpt::parse("gpt-5.6").unwrap().takes_several() && !Gpt::parse("gpt-6-luna").unwrap().takes_several());
    }

    #[test]
    fn grok_mostly_always_reasons() {
        let least = |model| Grok::parse(model).unwrap().least();
        assert_eq!((least("grok-4.7"), least("~x-ai/grok-latest"), least("grok-5")), (Some(Effort::Low), Some(Effort::Low), Some(Effort::Low)));
        assert_eq!((least("x-ai/grok-4.3"), least("x-ai/grok-4.20"), least("grok-4.20-0309-non-reasoning")), (None, None, None));
        assert!(Grok::parse("grok-4.20-0309-non-reasoning").unwrap().takes_stop());
        assert_eq!(Grok::parse("not-grok-1"), None);
    }
}
