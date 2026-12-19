//! Base URL validation, canonicalization, per-model derivation and loopback detection.
//!
//! Each wire format appends its own request path:
//! - `OpenaiChat` appends `/chat/completions`
//! - `OpenaiResponses` appends `/responses`
//! - `AnthropicMessages` appends `/v1/messages` (its base leaves `/v1` off)
//! - `MistralConversations` appends `/v1/chat/completions` (its base leaves `/v1` off)
//! - `GoogleGenerativeAi` appends `/models/<id>:streamGenerateContent?alt=sse`
//!
//! When a model on a multi-API connection (such as OpenCode Go) overrides the connection's wire
//! format, [`resolve_base_url`] derives the base URL that model's format needs without doubling
//! `/v1` or stripping a custom version segment like z.ai's `/paas/v4`.

use reqwest::Url;

use crate::WireFormat;

/// Whether `base_url` points at this computer (`localhost`, `*.localhost`, `127.0.0.0/8`, or `[::1]`).
/// Local servers such as Ollama, LM Studio and vLLM often accept requests without an API key.
pub fn is_local_url(base_url: &str) -> bool {
    let Ok(url) = Url::parse(base_url.trim()) else {
        return false;
    };
    if !matches!(url.scheme(), "http" | "https") {
        return false;
    }
    let Some(host) = url.host_str() else {
        return false;
    };
    if let Some(bracketed) = host.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        return bracketed.parse::<std::net::Ipv6Addr>().is_ok_and(|ip| ip.is_loopback());
    }
    if let Ok(ip) = host.parse::<std::net::Ipv4Addr>() {
        return ip.is_loopback();
    }
    let lower = host.to_ascii_lowercase();
    lower == "localhost" || (lower.ends_with(".localhost") && lower.len() > ".localhost".len())
}

/// Puts a base URL into the canonical form for `format`, trimming pasted endpoint suffixes
/// (`…/v1/messages`, `…/v1/chat/completions`, `…/models/<id>:streamGenerateContent?alt=sse`, etc.)
/// so requests never double the path.
pub fn normalize_base_url(base_url: &str, format: WireFormat) -> String {
    let trimmed = base_url.trim();
    if format == WireFormat::GoogleGenerativeAi {
        return normalize_google_url(trimmed);
    }
    let suffixes: &[&str] = match format {
        WireFormat::AnthropicMessages => &["/v1/messages", "/v1"],
        WireFormat::MistralConversations => &["/v1/chat/completions", "/v1"],
        WireFormat::OpenaiChat => &["/chat/completions"],
        WireFormat::OpenaiResponses => &["/responses"],
        WireFormat::GoogleGenerativeAi => &[],
    };
    strip_suffixes(trimmed, suffixes)
}

fn normalize_google_url(base_url: &str) -> String {
    let Ok(mut url) = Url::parse(base_url) else {
        return base_url.trim_end_matches('/').to_string();
    };
    let path = url.path().trim_end_matches('/').to_string();
    let segments: Vec<&str> = path.split('/').collect();
    let mut streaming = false;
    let endpoint = segments
        .iter()
        .enumerate()
        .find_map(|(index, segment)| {
            (*segment == "models"
                && index > 0
                && matches!(segments[index - 1], "v1" | "v1beta" | "v1alpha")
                && segments.len() - index <= 2)
                .then_some(index)
        })
        .filter(|index| match segments.get(*index + 1) {
            None => true,
            Some(id) => {
                let (id, action) = id.split_once(':').unwrap_or((id, ""));
                streaming = action == "streamGenerateContent";
                !id.is_empty() && matches!(action, "" | "generateContent" | "streamGenerateContent")
            }
        });
    let normalized_path = match endpoint {
        Some(index) => segments[..index].join("/"),
        None => path.clone(),
    };
    if normalized_path == url.path() && url.fragment().is_none() {
        return base_url.trim_end_matches('/').to_string();
    }
    url.set_path(&normalized_path);
    url.set_fragment(None);
    if endpoint.is_some() && streaming {
        let existing: Vec<(String, String)> =
            url.query_pairs().map(|(k, v)| (k.into_owned(), v.into_owned())).collect();
        let filtered: Vec<(String, String)> = existing
            .iter()
            .filter(|(k, v)| !(k == "alt" && v == "sse"))
            .cloned()
            .collect();
        if filtered.len() != existing.len() {
            url.set_query(None);
            if !filtered.is_empty() {
                url.query_pairs_mut().extend_pairs(filtered);
            }
        }
    }
    url.to_string().trim_end_matches('/').to_string()
}

/// Validates and canonicalizes a connection's base URL before saving.
pub fn validate_base_url(base_url: &str, format: WireFormat) -> Result<String, String> {
    let trimmed = base_url.trim();
    if !(trimmed.starts_with("https://") || trimmed.starts_with("http://")) {
        return Err("The address must start with https:// or http://.".to_string());
    }
    let normalized = normalize_base_url(trimmed, format);
    let parsed = Url::parse(&normalized)
        .ok()
        .filter(|url| matches!(url.scheme(), "http" | "https") && url.host_str().is_some())
        .ok_or_else(|| "Enter a valid base URL, such as https://api.example.com/v1.".to_string())?;
    if format == WireFormat::GoogleGenerativeAi && parsed.query().is_some() {
        return Err(
            "Google base URLs cannot include query parameters. Remove the query and enter any API key in the API key field."
                .to_string(),
        );
    }
    Ok(normalized)
}

/// Derives the base URL a model speaking `model_format` needs on a connection whose saved base URL
/// and format are `connection_base` and `connection_format`.
pub fn resolve_base_url(
    connection_base: &str,
    connection_format: WireFormat,
    model_format: WireFormat,
) -> Result<String, String> {
    let mut base = normalize_base_url(connection_base, connection_format);
    if model_format == WireFormat::GoogleGenerativeAi {
        let mut url = Url::parse(&base)
            .ok()
            .filter(|url| matches!(url.scheme(), "http" | "https") && url.host_str().is_some())
            .ok_or_else(|| "Enter a valid base URL, such as https://generativelanguage.googleapis.com/v1beta.".to_string())?;
        if url.query().is_some() {
            return Err(
                "Google base URLs cannot include query parameters. Remove the query and enter any API key in the API key field."
                    .to_string(),
            );
        }
        // OpenCode's legacy /zen/go prefix serves OpenAI and Anthropic formats, but its native
        // Google API lives at /inference/go/v1 on the exact same origin.
        let path_trimmed = url.path().trim_end_matches('/');
        if url.scheme() == "https"
            && url.host_str() == Some("opencode.ai")
            && url.port().is_none()
            && matches!(path_trimmed, "/zen/go" | "/zen/go/v1")
        {
            url.set_path("/inference/go/v1");
            url.set_fragment(None);
            return Ok(url.to_string().trim_end_matches('/').to_string());
        }
        if url.fragment().is_some() {
            url.set_fragment(None);
            base = url.to_string().trim_end_matches('/').to_string();
        }
    }
    let resolved = match model_format {
        WireFormat::AnthropicMessages => strip_suffixes(&base, &["/v1/messages", "/v1"]),
        WireFormat::MistralConversations => strip_suffixes(&base, &["/v1/chat/completions", "/v1"]),
        WireFormat::OpenaiChat | WireFormat::OpenaiResponses | WireFormat::GoogleGenerativeAi => {
            if model_format != connection_format && !ends_with_version_segment(&base) {
                format!("{base}/v1")
            } else {
                base
            }
        }
    };
    Ok(resolved)
}

fn strip_suffixes(base: &str, suffixes: &[&str]) -> String {
    let mut value = base.trim_end_matches('/').to_string();
    for suffix in suffixes {
        if let Some(start) = value.len().checked_sub(suffix.len())
            && value.get(start..).is_some_and(|tail| tail.eq_ignore_ascii_case(suffix))
        {
            value.truncate(start);
            break;
        }
    }
    value.trim_end_matches('/').to_string()
}

/// True when the last path segment looks like a version (`v1`, `v1beta`, `v4`, etc.).
fn ends_with_version_segment(base: &str) -> bool {
    let Ok(url) = Url::parse(base) else {
        return false;
    };
    let last = url.path().trim_end_matches('/').rsplit('/').next().unwrap_or_default();
    let mut chars = last.chars();
    matches!(chars.next(), Some('v' | 'V')) && chars.next().is_some_and(|c| c.is_ascii_digit())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_loopback_hosts_and_rejects_remote_ones() {
        assert!(is_local_url("http://localhost:11434/v1"));
        assert!(is_local_url("http://LOCALHOST:1234/v1"));
        assert!(is_local_url("http://ollama.localhost:11434/v1"));
        assert!(is_local_url("http://127.0.0.1:1234/v1"));
        assert!(is_local_url("http://[::1]:8080/v1"));
        assert!(is_local_url("https://localhost:8443/v1"));
        assert!(!is_local_url("https://api.openai.com/v1"));
        assert!(!is_local_url("http://192.168.1.50:11434/v1"));
        assert!(!is_local_url("https://localhost.example.com/v1"));
        assert!(!is_local_url("ftp://localhost:11434/v1"));
        assert!(!is_local_url("localhost:11434/v1"));
    }

    #[test]
    fn normalizes_pasted_endpoints_for_each_format() {
        assert_eq!(
            normalize_base_url("https://opencode.ai/zen/go/v1/messages/", WireFormat::AnthropicMessages),
            "https://opencode.ai/zen/go"
        );
        assert_eq!(
            normalize_base_url("https://api.anthropic.com/v1", WireFormat::AnthropicMessages),
            "https://api.anthropic.com"
        );
        assert_eq!(
            normalize_base_url("https://api.mistral.ai/v1", WireFormat::MistralConversations),
            "https://api.mistral.ai"
        );
        assert_eq!(
            normalize_base_url("https://api.mistral.ai/v1/chat/completions", WireFormat::MistralConversations),
            "https://api.mistral.ai"
        );
        assert_eq!(
            normalize_base_url("https://api.openai.com/v1/chat/completions/", WireFormat::OpenaiChat),
            "https://api.openai.com/v1"
        );
        assert_eq!(
            normalize_base_url("https://api.openai.com/v1/responses", WireFormat::OpenaiResponses),
            "https://api.openai.com/v1"
        );
        assert_eq!(
            normalize_base_url(
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-3-pro:streamGenerateContent?alt=sse",
                WireFormat::GoogleGenerativeAi
            ),
            "https://generativelanguage.googleapis.com/v1beta"
        );
        assert_eq!(
            normalize_base_url("https://example.test/v1/models/gemini#docs", WireFormat::GoogleGenerativeAi),
            "https://example.test/v1"
        );
        // Unrelated paths or actions stay intact.
        assert_eq!(
            normalize_base_url("https://example.test/catalog/models/gemini", WireFormat::GoogleGenerativeAi),
            "https://example.test/catalog/models/gemini"
        );
        assert_eq!(
            normalize_base_url("https://example.test/v1/models/gemini:unrelated", WireFormat::GoogleGenerativeAi),
            "https://example.test/v1/models/gemini:unrelated"
        );
    }

    #[test]
    fn rejects_google_urls_with_query_parameters() {
        assert!(validate_base_url("https://generativelanguage.googleapis.com/v1beta?key=secret", WireFormat::GoogleGenerativeAi).is_err());
        assert!(validate_base_url("https://generativelanguage.googleapis.com/v1beta/models/gemini:streamGenerateContent?alt=sse", WireFormat::GoogleGenerativeAi).is_ok());
        assert!(validate_base_url("https://example.test/v1?route=go", WireFormat::OpenaiChat).is_ok());
    }

    #[test]
    fn resolves_per_model_base_urls_across_mixed_api_connections() {
        // Completions connection with Anthropic & Mistral model overrides drops /v1.
        assert_eq!(
            resolve_base_url("https://gateway.example/v1", WireFormat::OpenaiChat, WireFormat::AnthropicMessages).unwrap(),
            "https://gateway.example"
        );
        assert_eq!(
            resolve_base_url("https://gateway.example/v1", WireFormat::OpenaiChat, WireFormat::MistralConversations).unwrap(),
            "https://gateway.example"
        );
        // Anthropic connection with Completions / Responses / Google model override adds /v1.
        assert_eq!(
            resolve_base_url("https://opencode.ai/inference/go", WireFormat::AnthropicMessages, WireFormat::OpenaiChat).unwrap(),
            "https://opencode.ai/inference/go/v1"
        );
        assert_eq!(
            resolve_base_url("https://opencode.ai/inference/go", WireFormat::AnthropicMessages, WireFormat::GoogleGenerativeAi).unwrap(),
            "https://opencode.ai/inference/go/v1"
        );
        // Preserves non-v1 version segments like z.ai's /paas/v4.
        assert_eq!(
            resolve_base_url("https://api.z.ai/api/coding/paas/v4", WireFormat::OpenaiChat, WireFormat::OpenaiResponses).unwrap(),
            "https://api.z.ai/api/coding/paas/v4"
        );
        // OpenCode Go legacy /zen/go rewrites to /inference/go/v1 for native Gemini only.
        for conn_format in [WireFormat::OpenaiChat, WireFormat::AnthropicMessages, WireFormat::GoogleGenerativeAi] {
            let base = if conn_format == WireFormat::AnthropicMessages {
                "https://opencode.ai/zen/go"
            } else {
                "https://opencode.ai/zen/go/v1"
            };
            assert_eq!(
                resolve_base_url(base, conn_format, WireFormat::GoogleGenerativeAi).unwrap(),
                "https://opencode.ai/inference/go/v1"
            );
        }
        // Does not reroute other origins, ports or non-Go paths.
        for base in [
            "https://opencode.ai.example/zen/go/v1",
            "https://opencode.ai:8443/zen/go/v1",
            "https://opencode.ai/zen/v1",
        ] {
            assert_eq!(resolve_base_url(base, WireFormat::GoogleGenerativeAi, WireFormat::GoogleGenerativeAi).unwrap(), base);
        }
        // Rejects query parameters when a model overrides to Google.
        assert!(resolve_base_url("https://example.test/v1?key=abc", WireFormat::OpenaiChat, WireFormat::GoogleGenerativeAi).is_err());
    }

    #[test]
    fn non_ascii_and_emoji_urls_never_panic_on_suffix_stripping() {
        let urls = [
            "https://api.example.com/🦆",
            "https://api.example.com/v1/🚀",
            "https://api.example.com/ééé",
            "https://api.example.com/path/✨/v1",
        ];
        let formats = [
            WireFormat::OpenaiChat,
            WireFormat::OpenaiResponses,
            WireFormat::AnthropicMessages,
            WireFormat::MistralConversations,
            WireFormat::GoogleGenerativeAi,
        ];
        for url in urls {
            for &format in &formats {
                let normalized = normalize_base_url(url, format);
                assert!(!normalized.is_empty());
                let _ = validate_base_url(url, format);
                for &model_format in &formats {
                    let _ = resolve_base_url(url, format, model_format);
                }
            }
        }
        assert_eq!(
            normalize_base_url("https://api.example.com/🦆/v1", WireFormat::AnthropicMessages),
            "https://api.example.com/🦆"
        );
    }
}
