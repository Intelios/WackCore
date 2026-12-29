//! Errors from a provider, sorted by what the caller should do about them.

use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// Too many requests. Retry after a wait.
    RateLimited,
    /// The provider is busy or failed on its side. Retry.
    Unavailable,
    /// The connection failed or dropped. Retry.
    Network,
    /// The conversation no longer fits the model's context window. Compact, then retry.
    ContextOverflow,
    /// The key was rejected.
    Auth,
    /// The request itself was refused. Retrying the same request cannot help.
    Invalid,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LlmError {
    pub kind: ErrorKind,
    /// A sentence fit to show the user. Never contains the key.
    pub message: String,
    pub retry_after: Option<Duration>,
}

impl LlmError {
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self { kind, message: message.into(), retry_after: None }
    }

    pub fn retryable(&self) -> bool {
        matches!(self.kind, ErrorKind::RateLimited | ErrorKind::Unavailable | ErrorKind::Network)
    }

    /// Sorts an HTTP failure. `detail` is the provider's own message, when it sent one.
    pub fn from_status(status: u16, detail: &str, retry_after: Option<Duration>) -> Self {
        Self::from_status_with_code(status, None, detail, retry_after)
    }

    /// Sorts an HTTP failure when the provider also sent a structured error `code` or `type`
    /// (for example OpenAI's HTTP 429 `insufficient_quota`, which is non-retryable).
    pub fn from_status_with_code(
        status: u16,
        code: Option<&str>,
        detail: &str,
        retry_after: Option<Duration>,
    ) -> Self {
        let cleaned = clean_html_detail(status, detail.trim());
        let detail = cleaned.as_str();
        let kind = if is_context_overflow(status, detail) {
            ErrorKind::ContextOverflow
        } else if status == 402 && retry_after.is_some() {
            // The replies being written at the moment hold all of a small balance at OpenRouter.
            // It says how long to wait only then, and not when there is nothing left to pay with.
            ErrorKind::RateLimited
        } else if is_quota_exhausted(code, detail) {
            ErrorKind::Invalid
        } else {
            match status {
                401 | 403 => ErrorKind::Auth,
                408 | 409 | 429 => ErrorKind::RateLimited,
                499..=599 => ErrorKind::Unavailable,
                _ => ErrorKind::Invalid,
            }
        };
        let message = match (kind, status, detail.is_empty()) {
            (ErrorKind::ContextOverflow, 413, _) => {
                "This chat is too large for this endpoint, so the provider rejected the request (HTTP 413). Start a new chat, or compact this one, then send again. Removing large attachments also helps.".to_string()
            }
            (ErrorKind::Auth, _, true) => "The provider rejected the API key.".to_string(),
            (ErrorKind::Auth, _, false) => format!("The provider rejected the API key: {detail}"),
            (_, _, true) => format!("The provider answered with HTTP {status}."),
            (_, _, false) => format!("The provider answered with HTTP {status}: {detail}"),
        };
        Self { kind, message, retry_after }
    }

    /// Sorts an error reported inside an otherwise successful stream.
    pub fn from_stream(error_type: &str, detail: &str) -> Self {
        let kind_key = error_type.trim().to_ascii_lowercase();
        let detail_trimmed = detail.trim();
        let detail_lower = detail_trimmed.to_ascii_lowercase();
        let rate_limited = matches!(
            kind_key.as_str(),
            "rate_limit_error"
                | "rate_limit_exceeded"
                | "resource_exhausted"
                | "too_many_requests"
                | "throttling_error"
                | "429"
                | "408"
                | "409"
        ) || is_rate_limit_wording(&detail_lower);
        let kind = if is_context_overflow(if rate_limited { 429 } else { 400 }, detail_trimmed) {
            ErrorKind::ContextOverflow
        } else if is_quota_exhausted(Some(error_type), detail_trimmed) {
            ErrorKind::Invalid
        } else if let Ok(status) = kind_key.parse::<u16>() {
            match status {
                401 | 403 => ErrorKind::Auth,
                408 | 409 | 429 => ErrorKind::RateLimited,
                499..=599 => ErrorKind::Unavailable,
                _ if is_transient_wording(&detail_lower) => ErrorKind::Unavailable,
                _ => ErrorKind::Invalid,
            }
        } else {
            match kind_key.as_str() {
                "rate_limit_error"
                | "rate_limit_exceeded"
                | "resource_exhausted"
                | "too_many_requests"
                | "throttling_error"
                | "request_timeout" => ErrorKind::RateLimited,
                "overloaded_error"
                | "overloaded"
                | "api_error"
                | "server_error"
                | "unavailable"
                | "service_unavailable"
                | "temporarily_unavailable"
                | "internal"
                | "internal_error"
                | "internal_server_error"
                | "deadline_exceeded"
                | "gateway_timeout"
                | "gateway_time_out"
                | "timeout"
                | "upstream_timeout"
                | "bad_gateway"
                | "upstream_error"
                | "provider_error"
                | "stream_error"
                | "connection_error" => ErrorKind::Unavailable,
                "authentication_error"
                | "permission_error"
                | "unauthenticated"
                | "permission_denied"
                | "invalid_api_key" => ErrorKind::Auth,
                _ if is_rate_limit_wording(&detail_lower) => ErrorKind::RateLimited,
                _ if is_transient_wording(&detail_lower) => ErrorKind::Unavailable,
                _ => ErrorKind::Invalid,
            }
        };
        let message = if detail_trimmed.is_empty() {
            "The provider reported an error.".to_string()
        } else {
            detail_trimmed.to_string()
        };
        Self { kind, message, retry_after: None }
    }
}

/// Extracts an error `code`/`type`/`status` from a JSON value whether the server sent a string
/// (`"gateway_timeout"`) or a numeric HTTP status (`504`, as OpenRouter and some gateways do).
pub(crate) fn json_error_code(value: &serde_json::Value) -> Option<String> {
    if let Some(text) = value.as_str().map(str::trim).filter(|text| !text.is_empty()) {
        return Some(text.to_string());
    }
    if let Some(code) = value.as_u64() {
        return Some(code.to_string());
    }
    if let Some(code) = value.as_i64() {
        return Some(code.to_string());
    }
    None
}

/// What an error body says went wrong, with what a router was told by the provider behind it. A
/// router's own words are often just "Provider returned error", and the reason sits in
/// `metadata.raw`, sometimes as JSON inside a string. `None` when it says nothing.
pub(crate) fn told(body: &serde_json::Value) -> Option<String> {
    fn read(body: &serde_json::Value, depth: u8) -> Option<String> {
        if depth > 3 {
            return None;
        }
        // Google wraps the errors in a stream in a list.
        if let Some(list) = body.as_array() {
            return list.iter().find_map(|body| read(body, depth + 1));
        }
        let error = &body["error"];
        let said = [&error["message"], &body["message"], error, &body["detail"]]
            .into_iter()
            .filter_map(serde_json::Value::as_str)
            .map(str::trim)
            .find(|text| !text.is_empty());
        let raw = &error["metadata"]["raw"];
        let behind = match raw.as_str() {
            Some(raw) => match serde_json::from_str(raw) {
                Ok(inner) => read(&inner, depth + 1),
                Err(_) => Some(raw.trim().chars().take(500).collect()).filter(|raw: &String| !raw.is_empty()),
            },
            None => read(raw, depth + 1),
        };
        match (said, behind) {
            (Some(said), Some(behind)) if said.eq_ignore_ascii_case("provider returned error") || said == behind => Some(behind),
            (Some(said), Some(behind)) => Some(format!("{said}: {behind}")),
            (said, behind) => behind.or(said.map(str::to_string)),
        }
    }
    read(body, 0)
}

/// Whether a reply's reason for ending names a filter: the provider's own, or the model's refusal.
/// Google's words reach an app as they are when a layer in between doesn't translate them.
pub(crate) fn is_filter(reason: &str) -> bool {
    let reason = reason.trim().to_ascii_lowercase();
    reason.starts_with("content_filter")
        || matches!(reason.as_str(), "refusal" | "safety" | "prohibited_content" | "blocklist" | "spii" | "recitation")
}

/// Replaces raw HTML gateway/proxy error pages (nginx/Cloudflare `504 Gateway Time-out`) with
/// their `<title>` or a short status phrase so the user never sees raw HTML tags.
fn clean_html_detail(status: u16, detail: &str) -> String {
    let lower = detail.to_ascii_lowercase();
    let html = lower.contains("<html") || lower.contains("<!doctype") || lower.contains("<head") || lower.contains("<body");
    if !html {
        return detail.to_string();
    }
    if let Some(start) = lower.find("<title")
        && let Some(gt) = lower[start..].find('>')
        && let Some(end) = lower[start + gt + 1..].find("</title>")
    {
        let raw = &detail[start + gt + 1..start + gt + 1 + end];
        let collapsed: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
        let status_prefix = format!("{status} ");
        let trimmed = collapsed.strip_prefix(&status_prefix).unwrap_or(&collapsed).trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    match status {
        408 => "Request timeout",
        429 => "Too many requests",
        500 => "Internal server error",
        502 => "Bad gateway",
        503 => "Service unavailable",
        504 | 524 => "Gateway timeout",
        529 => "Service overloaded",
        _ => "",
    }
    .to_string()
}

/// Words a transient gateway, proxy, timeout or overloaded server uses in an error message.
/// `detail` is lowercase.
fn is_transient_wording(detail: &str) -> bool {
    [
        "gateway timeout",
        "gateway time-out",
        "bad gateway",
        "service unavailable",
        "temporarily unavailable",
        "upstream request timeout",
        "upstream connect error",
        "upstream error",
        "provider returned error",
        "timed out",
        "request timeout",
        "connection timeout",
        "read timeout",
        "internal server error",
        "server error",
        "server overloaded",
        "high demand",
        "connection reset",
        "broken pipe",
        "unexpected eof",
        "try again",
        "502",
        "503",
        "504",
        "524",
        "529",
    ]
    .iter()
    .any(|needle| detail.contains(needle))
}

impl std::error::Error for LlmError {}

impl std::fmt::Display for LlmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

/// Billing or credit exhaustion that retrying cannot fix (distinct from temporary RPM/TPM rate
/// limits such as Google's `RESOURCE_EXHAUSTED`).
fn is_quota_exhausted(code: Option<&str>, detail: &str) -> bool {
    if code.is_some_and(|code| code.eq_ignore_ascii_case("insufficient_quota")) {
        return true;
    }
    let detail = detail.to_ascii_lowercase();
    [
        "insufficient_quota",
        "exceeded your current quota",
        "credit balance is too low",
        "out of credits",
        "insufficient balance",
        "insufficient credits",
        "billing hard limit",
    ]
    .iter()
    .any(|needle| detail.contains(needle))
}

/// Whether the provider refused the request as too long for the model, which compaction fixes.
/// A rate limit is never one, whatever it says: "too many tokens per minute" is retried with
/// backoff, not answered by summarising the chat away.
fn is_context_overflow(status: u16, detail: &str) -> bool {
    if status == 413 {
        return true;
    }
    let detail = detail.to_ascii_lowercase();
    if status == 429 || is_rate_limit_wording(&detail) {
        return false;
    }
    [
        "prompt is too long",
        "context length",
        "context window",
        "context_length_exceeded",
        "maximum context",
        "too many tokens",
        "input is too long",
        "exceeds the model's maximum",
        "exceeds the maximum number of tokens",
        "token count exceeds",
        "input token count",
        "reduce the length of the messages",
        "request entity too large",
        "payload too large",
        "request_too_large",
        // llama.cpp, and servers that name their own context size.
        "available context size",
        "configured context size",
        // OpenRouter, xAI, z.ai, Kimi, DashScope.
        "maximum allowed input length",
        "maximum prompt length",
        "prompt exceeds max length",
        "model token limit",
        "context_window_exceeded",
        "range of input length",
        "token limit exceeded",
    ]
    .iter()
    .any(|needle| detail.contains(needle))
}

/// Words a rate limit or a busy server uses, which an overflow never does. `detail` is lowercase.
fn is_rate_limit_wording(detail: &str) -> bool {
    [
        "rate limit",
        "rate_limit",
        "ratelimit",
        "too many requests",
        "per minute",
        "tokens per min",
        "(tpm)",
        "throttl",
        "try again in",
        "overloaded",
    ]
    .iter()
    .any(|needle| detail.contains(needle))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorts_http_failures() {
        assert_eq!(LlmError::from_status(429, "slow down", None).kind, ErrorKind::RateLimited);
        assert_eq!(LlmError::from_status(529, "", None).kind, ErrorKind::Unavailable);
        assert_eq!(LlmError::from_status(401, "", None).kind, ErrorKind::Auth);
        assert_eq!(LlmError::from_status(400, "bad field", None).kind, ErrorKind::Invalid);
        assert_eq!(
            LlmError::from_status(400, "prompt is too long: 250000 tokens > 200000", None).kind,
            ErrorKind::ContextOverflow
        );
        assert_eq!(
            LlmError::from_status(400, "This model's maximum context length is 128000 tokens", None).kind,
            ErrorKind::ContextOverflow
        );
        assert_eq!(
            LlmError::from_status(400, "The input token count (1200000) exceeds the maximum number of tokens allowed", None).kind,
            ErrorKind::ContextOverflow
        );
        let too_large = LlmError::from_status(413, "<html>413 Request Entity Too Large</html>", None);
        assert_eq!(too_large.kind, ErrorKind::ContextOverflow);
        assert!(too_large.message.contains("HTTP 413"));
        assert!(!too_large.message.contains("<html>"));
    }

    #[test]
    fn a_rate_limit_is_never_an_overflow_and_more_servers_overflows_are_known() {
        let overflow = |status, detail| LlmError::from_status(status, detail, None).kind == ErrorKind::ContextOverflow;
        // Rate limits that talk about tokens are retried, not compacted.
        assert_eq!(LlmError::from_status(429, "Tokens per minute limit exceeded - too many tokens processed.", None).kind, ErrorKind::RateLimited);
        assert!(!overflow(400, "Rate limit reached: too many tokens per minute. Please try again in 20s."));
        assert_eq!(LlmError::from_stream("rate_limit_error", "too many tokens").kind, ErrorKind::RateLimited);
        assert_eq!(LlmError::from_stream("error", "prompt is too long: 9 > 8").kind, ErrorKind::ContextOverflow);
        for detail in [
            "the request exceeds the available context size, try increasing it",
            "This endpoint's maximum allowed input length of 131072 tokens was exceeded",
            "This model's maximum prompt length is 131072 but the request contains 140000 tokens.",
            "Prompt exceeds max length",
            "exceeded model token limit: 262144",
            "model_context_window_exceeded",
            "Range of input length should be [1, 98304]",
        ] {
            assert!(overflow(400, detail), "{detail}");
        }
    }

    #[test]
    fn sorts_google_and_quota_stream_errors() {
        assert_eq!(LlmError::from_stream("RESOURCE_EXHAUSTED", "quota").kind, ErrorKind::RateLimited);
        assert_eq!(LlmError::from_stream("UNAVAILABLE", "busy").kind, ErrorKind::Unavailable);
        assert_eq!(LlmError::from_stream("UNAUTHENTICATED", "bad key").kind, ErrorKind::Auth);
        assert_eq!(LlmError::from_stream("insufficient_quota", "out of credits").kind, ErrorKind::Invalid);
    }

    #[test]
    fn quota_exhaustion_429_is_not_retried_while_rate_limits_still_retry() {
        let openai_quota = LlmError::from_status_with_code(
            429,
            Some("insufficient_quota"),
            "You exceeded your current quota, please check your plan and billing details.",
            None,
        );
        assert_eq!(openai_quota.kind, ErrorKind::Invalid);
        assert!(!openai_quota.retryable());

        let busy = "This request would exceed your available credits given your current in-flight requests.";
        assert!(LlmError::from_status(402, busy, Some(Duration::from_secs(5))).retryable());
        assert!(!LlmError::from_status(402, "Insufficient credits", None).retryable());
        let credits = LlmError::from_status(429, "Your credit balance is too low to access the API.", None);
        assert_eq!(credits.kind, ErrorKind::Invalid);
        assert!(!credits.retryable());

        // Temporary per-minute quota limits (Google RESOURCE_EXHAUSTED) remain retryable.
        let gemini_rpm = LlmError::from_status_with_code(
            429,
            Some("RESOURCE_EXHAUSTED"),
            "Quota exceeded for quota metric 'Generate Content API requests per minute'",
            None,
        );
        assert_eq!(gemini_rpm.kind, ErrorKind::RateLimited);
        assert!(gemini_rpm.retryable());
    }

    #[test]
    fn only_transient_failures_retry() {
        assert!(LlmError::new(ErrorKind::Network, "").retryable());
        assert!(!LlmError::new(ErrorKind::ContextOverflow, "").retryable());
        assert!(!LlmError::new(ErrorKind::Invalid, "").retryable());
    }

    #[test]
    fn gateway_timeout_and_numeric_stream_errors_are_retryable() {
        let bare = LlmError::from_stream("", "Gateway timeout");
        assert_eq!(bare.kind, ErrorKind::Unavailable);
        assert!(bare.retryable());

        let numeric_504 = LlmError::from_stream("504", "Gateway timeout");
        assert_eq!(numeric_504.kind, ErrorKind::Unavailable);
        assert!(numeric_504.retryable());

        let numeric_429 = LlmError::from_stream("429", "Too many requests");
        assert_eq!(numeric_429.kind, ErrorKind::RateLimited);
        assert!(numeric_429.retryable());

        let typed = LlmError::from_stream("gateway_timeout", "Upstream request timed out");
        assert_eq!(typed.kind, ErrorKind::Unavailable);
        assert!(typed.retryable());

        let bad_gw = LlmError::from_stream("error", "502 Bad Gateway");
        assert_eq!(bad_gw.kind, ErrorKind::Unavailable);
        assert!(bad_gw.retryable());

        let invalid = LlmError::from_stream("invalid_request_error", "temperature must be between 0 and 2");
        assert_eq!(invalid.kind, ErrorKind::Invalid);
        assert!(!invalid.retryable());

        let html_504 = LlmError::from_status(
            504,
            "<html><head><title>504 Gateway Time-out</title></head><body><center><h1>504 Gateway Time-out</h1></center></body></html>",
            None,
        );
        assert_eq!(html_504.kind, ErrorKind::Unavailable);
        assert!(html_504.retryable());
        assert_eq!(html_504.message, "The provider answered with HTTP 504: Gateway Time-out");
        assert!(!html_504.message.contains("<html>"));
    }
}
