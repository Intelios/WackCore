//! Automatic provider and model compatibility detection.
//!
//! Different hosts and model generations disagree on request fields (`thinking.type: "adaptive"`
//! vs `"enabled"` with `budget_tokens`, `anthropic-version`, `stream_options`, `max_tokens` vs
//! `max_completion_tokens`, `store: false`, `reasoning_content` replay, Gemini `thinkingLevel` vs
//! `thinkingBudget`, and session-affinity headers). Rather than pushing these quirks onto user
//! settings, [`Compat::resolve`] derives the exact request shape from `(WireFormat, base_url, model)`.

use reqwest::Url;

use crate::{WireFormat, anthropic};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnthropicThinking {
    /// Modern Claude (4.6+, 5.x, Fable 5.x): `thinking: { type: "adaptive" }` + `output_config.effort`.
    Adaptive,
    /// Older Claude (3.7, 4, 4.1, 4.5) and most third-party Anthropic-compat models:
    /// `thinking: { type: "enabled", budget_tokens: N }`.
    Budget,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeminiThinking {
    /// Gemini 3.x / 4.x+: `thinkingConfig: { thinkingLevel, includeThoughts }`.
    Level,
    /// Gemini 2.5: `thinkingConfig: { thinkingBudget, includeThoughts }`.
    Budget,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaxTokensField {
    MaxTokens,
    MaxCompletionTokens,
}

/// Request-shaping flags for one `(WireFormat, base_url, model)` call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Compat {
    // Anthropic Messages
    pub anthropic_first_party: bool,
    pub anthropic_thinking: AnthropicThinking,
    pub anthropic_version: &'static str,
    pub anthropic_summarized_display: bool,

    // OpenAI Chat Completions
    pub max_tokens_field: MaxTokensField,
    pub supports_stream_options: bool,
    pub supports_reasoning_effort: bool,
    pub replay_reasoning_content: bool,
    /// Fallback field name when replaying a legacy `Block::Thinking` without an opaque field tag.
    pub default_reasoning_field: Option<&'static str>,
    pub replay_tool_call_extra_content: bool,
    /// Marks the system prompt, the last tool and the latest message with Anthropic's
    /// `cache_control`, for Claude behind an OpenAI-shaped router that passes it through
    /// (OpenRouter). Without it every turn pays for the whole prompt again.
    pub chat_anthropic_cache_control: bool,

    // OpenAI Responses
    pub responses_send_store_false: bool,
    pub responses_include_encrypted_reasoning: bool,

    // Native Google Generative AI
    pub gemini_thinking: GeminiThinking,
    pub gemini_inject_skip_signature_for_foreign_calls: bool,

    // Prompt cache & session affinity
    pub supports_prompt_cache_key: bool,
    pub opencode_headers: bool,
}

impl Compat {
    /// Resolves compatibility flags from the wire format, configured base URL and model id.
    pub fn resolve(format: WireFormat, base_url: &str, model: &str) -> Self {
        let parsed = Url::parse(base_url.trim()).ok();
        let host = parsed.as_ref().and_then(|url| url.host_str()).map(str::to_ascii_lowercase).unwrap_or_default();
        let path = parsed.as_ref().map(|url| url.path().to_ascii_lowercase()).unwrap_or_default();

        let anthropic_first_party = format == WireFormat::AnthropicMessages && host == "api.anthropic.com";
        let openai_first_party = host == "api.openai.com";
        let vertex_openai =
            (host == "aiplatform.googleapis.com" || host.ends_with("-aiplatform.googleapis.com")) && path.contains("/endpoints/openapi");
        let gemini_openai = host == "generativelanguage.googleapis.com";
        let opencode_headers = host == "opencode.ai";

        let responses_stateless_capable = openai_first_party
            || host == "opencode.ai"
            || host == "openrouter.ai"
            || host == "ai-gateway.vercel.sh"
            || host.ends_with(".openai.azure.com")
            || host.ends_with(".cognitiveservices.azure.com");

        let anthropic_thinking = detect_anthropic_thinking(&host, model);
        let anthropic_version = if anthropic_first_party && anthropic_thinking == AnthropicThinking::Adaptive {
            anthropic::VERSION_MODERN
        } else {
            anthropic::VERSION_COMPAT
        };
        let anthropic_summarized_display = anthropic_first_party && anthropic_thinking == AnthropicThinking::Adaptive;

        let max_tokens_field = if openai_first_party {
            MaxTokensField::MaxCompletionTokens
        } else {
            MaxTokensField::MaxTokens
        };

        // Vertex's OpenAI-compat route rejects stream_options outright; Gemini's own OpenAI route
        // and standard OpenAI-compatible servers accept it.
        let supports_stream_options = !vertex_openai;

        // OpenAI's Chat Completions API and Google's strict OpenAI-compat layers reject unknown
        // assistant fields like `reasoning_content`; DeepSeek, Kimi, GLM, Qwen, OpenRouter,
        // OpenCode Go and local vLLM/SGLang servers accept or require it.
        let replay_reasoning_content = !openai_first_party && !vertex_openai && !gemini_openai;
        let default_reasoning_field = if replay_reasoning_content && expects_reasoning_content(&host, model) {
            Some("reasoning_content")
        } else {
            None
        };
        let is_gemini_model = normalized_bare(model).contains("gemini");
        let replay_tool_call_extra_content =
            !openai_first_party && (vertex_openai || gemini_openai || is_gemini_model);

        let chat_anthropic_cache_control = format == WireFormat::OpenaiChat
            && host == "openrouter.ai"
            && model.trim().trim_start_matches('~').to_ascii_lowercase().starts_with("anthropic/");

        let gemini_thinking = detect_gemini_thinking(model);
        let gemini_inject_skip_signature_for_foreign_calls = gemini_thinking == GeminiThinking::Level;

        let supports_prompt_cache_key =
            openai_first_party && matches!(format, WireFormat::OpenaiResponses | WireFormat::OpenaiChat);

        Self {
            anthropic_first_party,
            anthropic_thinking,
            anthropic_version,
            anthropic_summarized_display,
            max_tokens_field,
            supports_stream_options,
            supports_reasoning_effort: true,
            replay_reasoning_content,
            default_reasoning_field,
            replay_tool_call_extra_content,
            chat_anthropic_cache_control,
            responses_send_store_false: responses_stateless_capable,
            responses_include_encrypted_reasoning: responses_stateless_capable,
            gemini_thinking,
            gemini_inject_skip_signature_for_foreign_calls,
            supports_prompt_cache_key,
            opencode_headers,
        }
    }
}

/// Bare normalized model id: lowercase, vendor prefix stripped, `.` and `_` replaced with `-`.
fn normalized_bare(model: &str) -> String {
    let trimmed = model.trim().to_ascii_lowercase();
    let bare = trimmed.rsplit('/').next().unwrap_or(&trimmed);
    bare.trim_start_matches('~').replace(['.', '_'], "-")
}

/// Detects whether an Anthropic Messages model requires adaptive thinking or budget thinking.
///
/// Every Claude >= 4.6 (4.6, 4.7, 4.8, 5.x, Fable 5.x) uses adaptive thinking; Claude 3.7, 4,
/// 4.1, and 4.5 require budget-based `thinking: { type: "enabled", budget_tokens }`.
fn detect_anthropic_thinking(host: &str, model: &str) -> AnthropicThinking {
    let bare = normalized_bare(model);
    if let Some(rest) = bare.strip_prefix("claude-") {
        let parts: Vec<&str> = rest.split('-').collect();
        if let Some((&family, tail)) = parts.split_first()
            && matches!(family, "opus" | "sonnet" | "haiku" | "fable")
            && let Some(major) = tail.first().and_then(|s| s.parse::<u32>().ok())
        {
            // Ignore 8-digit snapshot dates (e.g. `claude-opus-4-20250514`) as minor versions.
            let minor = tail
                .get(1)
                .filter(|s| (1..=2).contains(&s.len()))
                .and_then(|s| s.parse::<u32>().ok());
            if major >= 5 || (major == 4 && minor.is_some_and(|m| m >= 6)) {
                return AnthropicThinking::Adaptive;
            }
            return AnthropicThinking::Budget;
        }
        return AnthropicThinking::Budget;
    }
    // Fireworks' MiniMax M3 endpoint requires adaptive thinking; other gateways (e.g. OpenCode Go)
    // accept standard budget thinking.
    if host == "api.fireworks.ai" && bare.starts_with("minimax-m3") {
        return AnthropicThinking::Adaptive;
    }
    AnthropicThinking::Budget
}

/// Gemini 2.5 (and earlier) uses `thinkingBudget`; Gemini 3.x / 4.x+ uses `thinkingLevel`.
fn detect_gemini_thinking(model: &str) -> GeminiThinking {
    let bare = normalized_bare(model);
    if bare.starts_with("gemini-2-5") || bare.starts_with("gemini-2-0") || bare.starts_with("gemini-1-5") {
        GeminiThinking::Budget
    } else {
        GeminiThinking::Level
    }
}

/// Whether this host or model family is known to use `reasoning_content` for interleaved thinking
/// (used only as a fallback when replaying older session blocks that lack an opaque field tag).
fn expects_reasoning_content(host: &str, model: &str) -> bool {
    if matches!(
        host,
        "api.deepseek.com"
            | "api.moonshot.ai"
            | "api.moonshot.cn"
            | "api.z.ai"
            | "open.bigmodel.cn"
            | "dashscope.aliyuncs.com"
            | "dashscope-intl.aliyuncs.com"
    ) {
        return true;
    }
    let bare = normalized_bare(model);
    ["deepseek", "kimi", "glm-", "qwen", "qwq", "minimax"].iter().any(|needle| bare.contains(needle))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_anthropic_adaptive_vs_budget_and_version() {
        for model in [
            "claude-opus-4-6",
            "claude-sonnet-4-6",
            "claude-opus-4-7",
            "claude-opus-4-8-21000101",
            "claude-opus-5",
            "claude-opus-5-5",
            "claude-sonnet-5-5",
            "claude-haiku-5-5",
            "claude-fable-5-1",
            "anthropic/claude-opus-4.6",
        ] {
            let own = Compat::resolve(WireFormat::AnthropicMessages, "https://api.anthropic.com", model);
            assert_eq!(own.anthropic_thinking, AnthropicThinking::Adaptive, "{model}");
            assert_eq!(own.anthropic_version, anthropic::VERSION_MODERN, "{model}");
            assert!(own.anthropic_summarized_display, "{model}");

            let proxy = Compat::resolve(WireFormat::AnthropicMessages, "https://opencode.ai/zen/go", model);
            assert_eq!(proxy.anthropic_thinking, AnthropicThinking::Adaptive, "{model} on proxy");
            assert_eq!(proxy.anthropic_version, anthropic::VERSION_COMPAT, "{model} on proxy");
            assert!(!proxy.anthropic_summarized_display, "{model} on proxy");
        }

        for model in [
            "claude-3-7-sonnet-20250219",
            "claude-opus-4-20250514",
            "claude-sonnet-4-20250514",
            "claude-opus-4-1-20250805",
            "claude-sonnet-4-5-20250929",
            "claude-haiku-4-5-20251001",
            "claude-opus-4-5-20251101",
            "minimax-m3",
            "totally-unknown-9",
        ] {
            let own = Compat::resolve(WireFormat::AnthropicMessages, "https://api.anthropic.com", model);
            assert_eq!(own.anthropic_thinking, AnthropicThinking::Budget, "{model}");
            assert_eq!(own.anthropic_version, anthropic::VERSION_COMPAT, "{model}");
            assert!(!own.anthropic_summarized_display, "{model}");
        }
    }

    #[test]
    fn vertex_and_gemini_openai_compat_gate_strict_fields() {
        let vertex = "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/p/locations/us-central1/endpoints/openapi";
        let c = Compat::resolve(WireFormat::OpenaiChat, vertex, "google/gemini-3-pro");
        assert!(!c.supports_stream_options);
        assert_eq!(c.max_tokens_field, MaxTokensField::MaxTokens);
        assert!(!c.replay_reasoning_content);
        assert!(c.replay_tool_call_extra_content);
        assert!(!c.supports_prompt_cache_key);

        let gemini = "https://generativelanguage.googleapis.com/v1beta/openai";
        let g = Compat::resolve(WireFormat::OpenaiChat, gemini, "gemini-3-flash");
        assert!(g.supports_stream_options);
        assert_eq!(g.max_tokens_field, MaxTokensField::MaxTokens);
        assert!(!g.replay_reasoning_content);
        assert!(g.replay_tool_call_extra_content);

        // Dedicated Model Garden endpoint on aiplatform is vLLM/TGI, not Vertex's strict OpenAI route.
        let garden = "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/endpoints/99";
        let mg = Compat::resolve(WireFormat::OpenaiChat, garden, "deepseek-r1");
        assert!(mg.supports_stream_options);
        assert!(mg.replay_reasoning_content);
        assert!(!mg.replay_tool_call_extra_content);

        // Gemini on a third-party gateway still replays Google extra_content; non-Gemini models do not.
        assert!(Compat::resolve(WireFormat::OpenaiChat, "https://openrouter.ai/api/v1", "google/gemini-3-pro").replay_tool_call_extra_content);
        assert!(!Compat::resolve(WireFormat::OpenaiChat, "https://api.deepseek.com/v1", "deepseek-reasoner").replay_tool_call_extra_content);
        assert!(!Compat::resolve(WireFormat::OpenaiChat, "http://localhost:11434/v1", "qwen3").replay_tool_call_extra_content);
    }

    #[test]
    fn openai_first_party_vs_local_responses_and_chat() {
        let openai_chat = Compat::resolve(WireFormat::OpenaiChat, "https://api.openai.com/v1", "gpt-5");
        assert_eq!(openai_chat.max_tokens_field, MaxTokensField::MaxCompletionTokens);
        assert!(openai_chat.supports_prompt_cache_key);
        assert!(!openai_chat.replay_reasoning_content);
        assert!(!openai_chat.replay_tool_call_extra_content);

        let openai_resp = Compat::resolve(WireFormat::OpenaiResponses, "https://api.openai.com/v1", "gpt-5");
        assert!(openai_resp.responses_send_store_false);
        assert!(openai_resp.responses_include_encrypted_reasoning);
        assert!(openai_resp.supports_prompt_cache_key);

        let local_resp = Compat::resolve(WireFormat::OpenaiResponses, "http://localhost:1234/v1", "qwen3-coder");
        assert!(!local_resp.responses_send_store_false);
        assert!(!local_resp.responses_include_encrypted_reasoning);
        assert!(!local_resp.supports_prompt_cache_key);
    }

    #[test]
    fn detects_gemini_thinking_mode_and_opencode_headers() {
        assert_eq!(
            Compat::resolve(WireFormat::GoogleGenerativeAi, "https://generativelanguage.googleapis.com/v1beta", "gemini-2.5-pro").gemini_thinking,
            GeminiThinking::Budget
        );
        assert_eq!(
            Compat::resolve(WireFormat::GoogleGenerativeAi, "https://generativelanguage.googleapis.com/v1beta", "gemini-3-pro").gemini_thinking,
            GeminiThinking::Level
        );
        assert_eq!(
            Compat::resolve(WireFormat::GoogleGenerativeAi, "https://opencode.ai/inference/go/v1", "gemini-4-argon").gemini_thinking,
            GeminiThinking::Level
        );
        assert!(Compat::resolve(WireFormat::GoogleGenerativeAi, "https://opencode.ai/inference/go/v1", "gemini-4-argon").opencode_headers);
        assert!(!Compat::resolve(WireFormat::GoogleGenerativeAi, "https://opencode.ai.example/v1", "gemini-4-argon").opencode_headers);
    }
}
