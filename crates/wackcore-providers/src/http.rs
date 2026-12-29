//! The one HTTP client behind all five wire formats, and the provider's own model list.

use std::{
    collections::HashSet,
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use async_trait::async_trait;
use futures::StreamExt;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    Answer, AppIdentity, Arrivals, DeltaSink, Details, Extras, LlmError, Provider, Request, Response, Routing, Takes, WireFormat,
    anthropic, chat, compat::Compat, error::ErrorKind, generations::{Claude, Gemini}, google, layout::Places, mistral, responses,
    sse::SseParser,
};

/// How long a provider may say nothing before the connection is taken for dead.
const SILENCE: Duration = Duration::from_secs(300);
/// What stands for the API key in a header of the person's own.
const KEY: &str = "{{key}}";

pub const CHATGPT_API: &str = "https://api.openai.com/v1";
pub const CHATGPT_LIMIT: &str = "ChatGPT usage limit reached. Manage usage in ChatGPT settings.";

/// The engine owns renewable credentials. A rejected token lets concurrent callers share one renewal.
#[async_trait]
pub trait ChatGptSession: Send + Sync {
    async fn access(&self, rejected: Option<&str>) -> Result<String, LlmError>;
}

/// Per-request authentication comes from a renewable ChatGPT session, a fixed API key,
/// or no credential for keyless local servers. The shared HTTP clients hold no credentials.
pub struct HttpProvider {
    format: WireFormat,
    base_url: String,
    api_key: String,
    plan: Option<Arc<dyn ChatGptSession>>,
    app: Arc<AppIdentity>,
    headers: Vec<(HeaderName, String)>,
    patience: Duration,
    routing: Routing,
    report_usage: bool,
}

impl HttpProvider {
    /// A provider at `base_url` that speaks `format`. `api_key` may be empty for a server that
    /// wants none.
    pub fn new(app: &AppIdentity, format: WireFormat, base_url: &str, api_key: &str) -> Result<Self, String> {
        Ok(Self {
            app: Arc::new(app.clone()),
            format,
            base_url: base_url.trim().trim_end_matches('/').to_string(),
            api_key: api_key.trim().to_string(),
            plan: None,
            headers: Vec::new(),
            patience: SILENCE,
            routing: Routing::default(),
            report_usage: true,
        })
    }

    /// A person's ChatGPT plan, through the app's own sign-in. The destination and protocol are
    /// fixed, whatever the app has saved for the connection.
    pub fn chatgpt(app: &AppIdentity, session: Arc<dyn ChatGptSession>) -> Self {
        Self {
            app: Arc::new(app.clone()),
            format: WireFormat::OpenaiResponses,
            base_url: CHATGPT_API.into(),
            api_key: String::new(),
            plan: Some(session),
            headers: Vec::new(),
            patience: SILENCE,
            routing: Routing::default(),
            report_usage: true,
        }
    }

    /// Headers a person set for the connection, sent with everything it asks for. Each replaces
    /// one made here, however either is capitalised, and an empty one just removes it. `{{key}}`
    /// stands for the API key, so an app can show a header without showing the key; with no key
    /// such a header is left out. The error is a sentence for the person.
    pub fn with_headers(mut self, headers: impl IntoIterator<Item = (String, String)>) -> Result<Self, String> {
        for (name, value) in headers {
            let name = name.trim();
            let known = HeaderName::from_bytes(name.as_bytes()).map_err(|_| format!("“{name}” can't be the name of a header."))?;
            if matches!(known.as_str(), "content-length" | "transfer-encoding" | "connection") {
                return Err(format!("“{name}” is worked out for each request and can't be set."));
            }
            if HeaderValue::from_bytes(value.replace(KEY, &self.api_key).as_bytes()).is_err() {
                return Err(format!("The value of “{name}” has characters a header can't carry."));
            }
            self.headers.push((known, value));
        }
        Ok(self)
    }

    /// How long the provider may say nothing before the connection is taken for dead, five
    /// minutes unless told otherwise. Some models think for longer than that before a first word.
    pub fn with_patience(mut self, silence: Duration) -> Self {
        self.patience = silence;
        self
    }

    /// How OpenRouter chooses who runs a model, for [`Provider::answer`].
    pub fn with_routing(mut self, routing: Routing) -> Self {
        self.routing = routing;
        self
    }

    /// Whether [`Provider::answer`] asks a Chat Completions server to count what a reply used.
    /// On by default, and to be turned off for a server that refuses to be asked.
    pub fn with_usage(mut self, reported: bool) -> Self {
        self.report_usage = reported;
        self
    }

    /// What `model` takes here.
    pub fn takes(&self, model: &str) -> Takes {
        let compat = self.compat(model);
        let (claude, gemini) = (compat.claude, compat.gemini);
        Takes {
            cache_points: compat.takes_cache_points(self.format),
            prefill: claude.is_none_or(Claude::takes_prefill) && gemini.is_none_or(Gemini::takes_prefill),
            sampling: claude.is_none_or(Claude::takes_samplers)
                && gemini.is_none_or(Gemini::takes_samplers)
                && !(compat.openai && compat.gpt.is_some_and(|gpt| gpt.least().is_some())),
            system_in_place: compat.places != Places::Start,
            names: self.format == WireFormat::OpenaiChat,
            thinking_budget: claude.is_some_and(|claude| !claude.takes_effort())
                && (compat.openrouter || self.format == WireFormat::AnthropicMessages),
            // Those that think by the token need theirs in the middle of a tool call, and don't mind.
            bound_reasoning: claude.is_some_and(Claude::takes_effort),
        }
    }

    /// The body [`Provider::answer`] sends for this, to show or keep. It never holds the key.
    pub fn body(&self, request: &Request, extras: &Extras) -> Value {
        let compat = self.compat(&request.model);
        match self.format {
            WireFormat::OpenaiResponses if self.plan.is_some() => responses::plan_body(request, &compat, &self.app),
            WireFormat::AnthropicMessages => anthropic::answer_body(request, extras, &compat),
            WireFormat::OpenaiChat => chat::answer_body(request, extras, &compat, &self.routing, self.report_usage),
            WireFormat::OpenaiResponses => responses::answer_body(request, extras, &compat),
            WireFormat::GoogleGenerativeAi => google::answer_body(request, extras, &compat),
            WireFormat::MistralConversations => mistral::answer_body(request, extras, &compat),
        }
    }

    fn compat(&self, model: &str) -> Compat {
        Compat::resolve(self.format, if self.plan.is_some() { CHATGPT_API } else { &self.base_url }, model)
    }

    /// The network client for a request starting now. A provider is built for every run, so the
    /// client is shared instead: one per Tokio runtime (a pooled connection belongs to the runtime
    /// that opened it), which keeps connections to a provider open between messages rather than
    /// paying for a new TLS handshake each time. It holds no key: that goes on each request.
    fn client(&self) -> Result<reqwest::Client, LlmError> {
        type Clients = std::sync::Mutex<std::collections::HashMap<(tokio::runtime::Id, bool, Duration), reqwest::Client>>;
        static CLIENTS: std::sync::LazyLock<Clients> =
            std::sync::LazyLock::new(Default::default);
        let runtime = tokio::runtime::Handle::try_current().ok().map(|handle| (handle.id(), self.plan.is_some(), self.patience));
        if let Some(runtime) = runtime
            && let Some(client) = CLIENTS.lock().unwrap_or_else(|error| error.into_inner()).get(&runtime)
        {
            return Ok(client.clone());
        }
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(30))
            // A reply can take many minutes, but silence for this long means the connection died.
            .read_timeout(self.patience)
            .redirect(if self.plan.is_some() { reqwest::redirect::Policy::none() } else { same_origin_redirects() })
            // The web tools turn on reqwest's decompression for the whole build; provider streams
            // stay uncompressed, as they always were.
            .no_gzip()
            .no_brotli()
            .no_deflate()
            .build()
            .map_err(|error| self.fail(LlmError::new(ErrorKind::Network, format!("Could not set up the network client: {error}"))))?;
        if let Some(runtime) = runtime {
            CLIENTS.lock().unwrap_or_else(|error| error.into_inner()).insert(runtime, client.clone());
        }
        Ok(client)
    }

    /// Sets up what requests go through, which takes about a third of a second the first time on a
    /// Tokio runtime. An app that has this done when it starts spares somebody's first message the
    /// wait. It asks nobody for anything.
    pub fn prepare(&self) -> Result<(), String> {
        self.client().map(drop).map_err(|error| error.message)
    }

    /// The resolved base URL this provider sends requests to.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// The wire format this provider speaks.
    pub fn format(&self) -> WireFormat {
        self.format
    }

    fn url(&self, model: &str) -> Result<String, LlmError> {
        Ok(match self.format {
            WireFormat::AnthropicMessages if self.base_url.ends_with("/v1") => format!("{}/messages", self.base_url),
            WireFormat::AnthropicMessages => format!("{}/v1/messages", self.base_url),
            WireFormat::OpenaiResponses => format!("{}/responses", self.base_url),
            WireFormat::OpenaiChat => format!("{}/chat/completions", self.base_url),
            WireFormat::MistralConversations if self.base_url.ends_with("/v1") => {
                format!("{}/chat/completions", self.base_url)
            }
            WireFormat::MistralConversations => format!("{}/v1/chat/completions", self.base_url),
            WireFormat::GoogleGenerativeAi => {
                let mut url = reqwest::Url::parse(&self.base_url)
                    .map_err(|_| LlmError::new(ErrorKind::Invalid, "Enter a valid base URL."))?;
                if url.query().is_some() {
                    return Err(LlmError::new(
                        ErrorKind::Invalid,
                        "Google base URLs cannot include query parameters. Remove the query and enter any API key in the API key field.",
                    ));
                }
                let bare = model.trim().strip_prefix("models/").unwrap_or(model.trim());
                let encoded = encode_path_segment(bare);
                let path = format!("{}/models/{encoded}:streamGenerateContent", url.path().trim_end_matches('/'));
                url.set_path(&path);
                url.set_fragment(None);
                url.set_query(Some("alt=sse"));
                url.to_string()
            }
        })
    }

    /// Sends a request with the person's own headers in place of the ones made here.
    async fn execute(&self, call: reqwest::RequestBuilder) -> Result<reqwest::Response, reqwest::Error> {
        if self.headers.is_empty() {
            return call.send().await;
        }
        let (client, request) = call.build_split();
        let mut request = request?;
        self.put_own_headers(request.headers_mut());
        client.execute(request).await
    }

    fn put_own_headers(&self, headers: &mut HeaderMap) {
        for (name, value) in &self.headers {
            headers.remove(name);
            if value.is_empty() || (value.contains(KEY) && self.api_key.is_empty()) {
                continue;
            }
            if let Ok(mut value) = HeaderValue::from_bytes(value.replace(KEY, &self.api_key).as_bytes()) {
                value.set_sensitive(true);
                headers.insert(name, value);
            }
        }
    }

    fn host_is(&self, host: &str) -> bool {
        reqwest::Url::parse(&self.base_url)
            .ok()
            .and_then(|url| url.host_str().map(|h| h.eq_ignore_ascii_case(host)))
            .unwrap_or(false)
    }

    /// Removes the key from text that may be shown or stored, in case a server echoes it back.
    fn redact(&self, text: &str) -> String {
        if self.api_key.is_empty() { text.to_string() } else { text.replace(&self.api_key, "[key removed]") }
    }

    fn fail(&self, mut error: LlmError) -> LlmError {
        error.message = self.redact(&error.message);
        error
    }
}

/// Percent-encodes characters that would break a URL path segment while leaving normal model-id
/// characters (`a-z`, `A-Z`, `0-9`, `-`, `_`, `.`, `~`) readable.
fn encode_path_segment(segment: &str) -> String {
    let mut out = String::with_capacity(segment.len());
    for byte in segment.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

/// A model as the provider that offers it describes it. Many say nothing beside its id. An app can
/// store the list, to have something to show before the next one is there.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Offer {
    pub id: String,
    /// What it is called there, where that is more than its id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The context window, in tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<u64>,
    /// The most it writes in one reply, in tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<u64>,
    /// What it costs there now. Only OpenRouter's is read: other lists have prices in units of
    /// their own, and the catalogue knows those.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub charge: Option<Charge>,
}

/// US dollars per million tokens. Nothing is free, and not unknown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Charge {
    pub input: f64,
    pub output: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write: Option<f64>,
}

/// The most a model list may be: a long gateway's is a few hundred kilobytes.
const LIST_CAP: usize = 8 * 1024 * 1024;
/// Anthropic and Google page their lists; this many pages is far past any real one.
const LIST_PAGES: usize = 20;

impl HttpProvider {
    /// Where the provider lists its models, beside the address chat requests go to. Anthropic's
    /// and Mistral's sit behind `/v1`, which their base addresses leave out, as [`Self::url`] does.
    fn models_url(&self) -> String {
        match self.format {
            WireFormat::AnthropicMessages | WireFormat::MistralConversations if self.base_url.ends_with("/v1") => {
                format!("{}/models", self.base_url)
            }
            WireFormat::AnthropicMessages | WireFormat::MistralConversations => format!("{}/v1/models", self.base_url),
            WireFormat::OpenaiResponses | WireFormat::OpenaiChat | WireFormat::GoogleGenerativeAi => {
                format!("{}/models", self.base_url)
            }
        }
    }

    /// The ids of the models the provider offers, in its own order: [`Self::list_offers`] without
    /// what it says of them.
    pub async fn list_models(&self) -> Result<Vec<String>, String> {
        Ok(self.list_offers().await?.into_iter().map(|offer| offer.id).collect())
    }

    /// The models the provider offers, in its own order. It asks only the address the provider was
    /// made with and its own origin; without a key (a server on this computer) no credential header
    /// is sent at all. The error is a sentence for the user, with any echoed key removed.
    pub async fn list_offers(&self) -> Result<Vec<Offer>, String> {
        if self.plan.is_some() {
            return Err(self.app.at_connections("Refresh ChatGPT models"));
        }
        let host = reqwest::Url::parse(&self.base_url)
            .ok()
            .and_then(|url| url.host_str().map(str::to_string))
            .unwrap_or_else(|| self.base_url.clone());
        let mut offers: Vec<Offer> = Vec::new();
        let mut seen = HashSet::new();
        let mut seen_tokens = HashSet::new();
        let mut cursor: Option<String> = None;
        for _ in 0..LIST_PAGES {
            let mut url = reqwest::Url::parse(&self.models_url())
                .map_err(|_| "Enter a valid base URL, such as https://api.example.com/v1.".to_string())?;
            if self.format == WireFormat::GoogleGenerativeAi && url.query().is_some() {
                return Err(
                    "Google base URLs cannot include query parameters. Remove the query and enter any API key in the API key field."
                        .to_string(),
                );
            }
            match self.format {
                WireFormat::AnthropicMessages => {
                    url.query_pairs_mut().append_pair("limit", "1000");
                    if let Some(after) = &cursor {
                        url.query_pairs_mut().append_pair("after_id", after);
                    }
                }
                WireFormat::GoogleGenerativeAi => {
                    if let Some(token) = &cursor {
                        url.query_pairs_mut().append_pair("pageToken", token);
                    }
                }
                _ => {}
            }
            let mut call = self.client().map_err(|error| error.message)?.get(url.clone()).timeout(Duration::from_secs(30)).header("accept", "application/json");
            if self.host_is("opencode.ai") {
                call = call.header("user-agent", self.app.product());
            }
            if self.format == WireFormat::AnthropicMessages {
                let version = if self.host_is("api.anthropic.com") {
                    anthropic::VERSION_MODERN
                } else {
                    anthropic::VERSION_COMPAT
                };
                call = call.header("anthropic-version", version);
            }
            if !self.api_key.is_empty() {
                call = match self.format {
                    WireFormat::AnthropicMessages => call.header("x-api-key", &self.api_key),
                    WireFormat::GoogleGenerativeAi => call.header("x-goog-api-key", &self.api_key),
                    _ => call.bearer_auth(&self.api_key),
                };
            }
            let reply = self.execute(call).await.map_err(|error| self.redact(&unreachable(&host, error)))?;
            let status = reply.status();
            if status.is_redirection() {
                return Err(self.redact(&moved(&self.app, &reply).message));
            }
            let body = read_capped(reply, LIST_CAP, &host).await.map_err(|error| self.redact(&error))?;
            if !status.is_success() {
                let detail = error_detail(&String::from_utf8_lossy(&body));
                let detail = if detail.trim().is_empty() { String::new() } else { format!(": {}", detail.trim()) };
                let code = status.as_u16();
                return Err(self.redact(&match code {
                    401 | 403 => format!("{host} did not accept the API key ({code}){detail}"),
                    404 => format!("{host} has no model list at {}. Add the models by hand.", url.path()),
                    _ => format!("{host} answered with HTTP {code}{detail}"),
                }));
            }
            let json: Value = serde_json::from_slice(&body)
                .map_err(|_| format!("{host} answered, but not with a model list {} can read.", self.app.name()))?;
            let before = offers.len();
            // Its prices are per token. Nobody else's say what they are per.
            let priced = self.host_is("openrouter.ai");
            offers.extend(read_offers(&json, priced).filter(|offer| seen.insert(offer.id.clone())));
            match self.format {
                WireFormat::AnthropicMessages => {
                    let next = json["last_id"].as_str().map(str::to_string).or_else(|| Some(offers.last()?.id.clone()));
                    if json["has_more"].as_bool() != Some(true) || offers.len() == before || next == cursor {
                        break;
                    }
                    cursor = next;
                }
                WireFormat::GoogleGenerativeAi => {
                    let next = json["nextPageToken"]
                        .as_str()
                        .map(str::trim)
                        .filter(|token| !token.is_empty())
                        .map(str::to_string);
                    let Some(next) = next else { break };
                    if !seen_tokens.insert(next.clone()) {
                        break;
                    }
                    cursor = Some(next);
                }
                _ => break,
            }
        }
        if offers.is_empty() {
            return Err(format!("{host} listed no models. Add them by hand."));
        }
        Ok(offers)
    }
}

/// The models in a list, whichever shape it came in: OpenAI's `data[]`, a `models[]` list (with
/// Google's `models/` prefix taken off), or a bare array, of ids or of objects.
fn read_offers(json: &Value, priced: bool) -> impl Iterator<Item = Offer> + '_ {
    let items = json["data"].as_array().or(json["models"].as_array()).or(json.as_array());
    items.into_iter().flatten().filter_map(move |item| {
        let id = item.as_str().or(item["id"].as_str()).or(item["name"].as_str())?.trim();
        let id = id.strip_prefix("models/").unwrap_or(id);
        if id.is_empty() {
            return None;
        }
        let said = |keys: &[&str]| keys.iter().find_map(|key| item[*key].as_str()).map(str::trim);
        let tokens = |keys: &[&str]| keys.iter().find_map(|key| item[*key].as_u64()).filter(|tokens| *tokens > 0);
        // Where there is no id, the name was one.
        let name = said(&["display_name", "displayName", "name"]).filter(|name| !name.is_empty() && !name.ends_with(id));
        Some(Offer {
            id: id.to_string(),
            name: name.map(str::to_string),
            // OpenRouter and most gateways, Groq and Vercel, vLLM, Mistral, Anthropic, Google.
            context: tokens(&["context_length", "context_window", "max_model_len", "max_context_length", "max_input_tokens", "inputTokenLimit"]),
            output: tokens(&["max_completion_tokens", "max_output_tokens", "outputTokenLimit"])
                .or_else(|| item["top_provider"]["max_completion_tokens"].as_u64().filter(|tokens| *tokens > 0)),
            charge: priced.then(|| charge(&item["pricing"])).flatten(),
        })
    })
}

/// OpenRouter's prices, which are text and per token. A router that picks the model itself has -1.
fn charge(pricing: &Value) -> Option<Charge> {
    let rate = |key: &str| {
        let value = &pricing[key];
        let dollars: f64 = value.as_str().and_then(|text| text.trim().parse().ok()).or_else(|| value.as_f64())?;
        // 0.0000004 times a million isn't quite 0.4.
        (dollars.is_finite() && dollars >= 0.0).then(|| (dollars * 1e12).round() / 1e6)
    };
    Some(Charge {
        input: rate("prompt")?,
        output: rate("completion")?,
        cache_read: rate("input_cache_read"),
        cache_write: rate("input_cache_write"),
    })
}

/// A reply's body, refused past `cap` bytes (by its stated length, and again while reading).
async fn read_capped(mut reply: reqwest::Response, cap: usize, host: &str) -> Result<Vec<u8>, String> {
    let too_big = || format!("{host} sent a model list too large to read.");
    if reply.content_length().is_some_and(|length| length as usize > cap) {
        return Err(too_big());
    }
    let mut body = Vec::new();
    while let Some(chunk) = reply
        .chunk()
        .await
        .map_err(|error| format!("The answer from {host} broke off: {}", error.without_url()))?
    {
        body.extend_from_slice(&chunk);
        if body.len() > cap {
            return Err(too_big());
        }
    }
    Ok(body)
}

/// A request that never got an answer, as a sentence naming the host.
fn unreachable(host: &str, error: reqwest::Error) -> String {
    if error.is_timeout() {
        format!("{host} didn't answer in time.")
    } else if error.is_connect() {
        format!("Couldn't connect to {host}.")
    } else {
        format!("The request to {host} failed: {}", error.without_url())
    }
}

enum Decoder {
    Anthropic(anthropic::Decoder),
    Chat(chat::Decoder),
    Responses(responses::Decoder),
    Google(google::Decoder),
    Mistral(mistral::Decoder),
}

#[async_trait]
impl Provider for HttpProvider {
    async fn stream(&self, request: &Request, deltas: DeltaSink<'_>) -> Result<Response, LlmError> {
        let plan = self.plan.is_some();
        let compat = self.compat(&request.model);
        let body = match self.format {
            WireFormat::OpenaiResponses if plan => responses::plan_body(request, &compat, &self.app),
            WireFormat::AnthropicMessages => anthropic::body(request, &compat),
            WireFormat::OpenaiChat => chat::body(request, &compat),
            WireFormat::OpenaiResponses => responses::body(request, &compat),
            WireFormat::GoogleGenerativeAi => google::body(request, &compat),
            WireFormat::MistralConversations => mistral::body(request),
        };
        let mut call = self.call(request, &compat, compat.anthropic_version)?;
        let reply = if let Some(session) = &self.plan {
            // ChatGPT derives the effective cache key from session-id. Without it
            // the service can replace even a stable prompt_cache_key on each turn.
            if let Some(key) = body["prompt_cache_key"].as_str()
                && let Ok(id) = reqwest::header::HeaderValue::from_str(key)
            {
                call = call.header("session-id", id);
            }
            send_plan(&self.app, session.as_ref(), call, body).await?
        } else {
            self.execute(call.json(&body)).await.map_err(|error| self.fail(network(error)))?
        };

        let status = reply.status();
        if status.is_redirection() {
            return Err(self.fail(moved(&self.app, &reply)));
        }
        if !status.is_success() {
            let retry_after = parse_retry_after(reply.headers(), SystemTime::now());
            let text = reply.text().await.unwrap_or_default();
            let code = error_code(&text);
            return Err(self.fail(LlmError::from_status_with_code(
                status.as_u16(),
                code.as_deref(),
                &error_detail(&text),
                retry_after,
            )));
        }

        let mut decoder = match self.format {
            WireFormat::AnthropicMessages => Decoder::Anthropic(anthropic::Decoder::default()),
            WireFormat::OpenaiChat => Decoder::Chat(chat::Decoder::default()),
            WireFormat::OpenaiResponses => Decoder::Responses(responses::Decoder::new(plan.then(|| self.app.clone()))),
            WireFormat::GoogleGenerativeAi => Decoder::Google(google::Decoder::default()),
            WireFormat::MistralConversations => Decoder::Mistral(mistral::Decoder::default()),
        };
        let mut parser = SseParser::default();
        let mut bytes = reply.bytes_stream();
        'events: while let Some(chunk) = bytes.next().await {
            let chunk = chunk.map_err(|error| self.fail(network(error)))?;
            for event in parser.push(&chunk) {
                if event.data == "[DONE]" {
                    continue;
                }
                let Ok(data) = serde_json::from_str::<Value>(&event.data) else {
                    continue;
                };
                match &mut decoder {
                    Decoder::Anthropic(decoder) => decoder.event(&data, deltas),
                    Decoder::Chat(decoder) => decoder.event(&data, deltas),
                    Decoder::Responses(decoder) => decoder.event(&data, deltas),
                    Decoder::Google(decoder) => decoder.event(&data, deltas),
                    Decoder::Mistral(decoder) => decoder.event(&data, deltas),
                }
                .map_err(|error| self.fail(error))?;
                if plan && data["type"] == "response.completed" {
                    break 'events;
                }
            }
        }
        match decoder {
            Decoder::Anthropic(decoder) => decoder.finish(),
            Decoder::Chat(decoder) => decoder.finish(),
            Decoder::Responses(decoder) => decoder.finish(),
            Decoder::Google(decoder) => decoder.finish(),
            Decoder::Mistral(decoder) => decoder.finish(),
        }
    }

    /// A ChatGPT plan has a contract of its own and takes none of the extras.
    async fn answer(&self, request: &Request, extras: &Extras, arrivals: &dyn Arrivals) -> Result<Answer, LlmError> {
        if self.plan.is_some() {
            return Ok(self.stream(request, &|delta| arrivals.delta(delta)).await?.into());
        }
        let compat = self.compat(&request.model);
        let mut body = self.body(request, extras);
        let reply = loop {
            let mut call = self.call(request, &compat, anthropic::answer_version(&compat))?;
            if compat.openrouter {
                // Keeps a conversation with the provider that holds its cache.
                if let Some(id) = request.session_id.as_deref().filter(|id| (1..=256).contains(&id.len()))
                    && let Ok(id) = HeaderValue::from_str(id)
                {
                    call = call.header("x-session-id", id);
                }
                if let Some(site) = self.app.web_address() {
                    call = call.header("http-referer", site).header("x-title", title(self.app.name()));
                }
            }
            let reply = self.execute(call.json(&body)).await.map_err(|error| self.fail(network(error)))?;

            let status = reply.status();
            if status.is_redirection() {
                return Err(self.fail(moved(&self.app, &reply)));
            }
            if status.is_success() {
                break reply;
            }
            let retry_after = parse_retry_after(reply.headers(), SystemTime::now());
            let text = reply.text().await.unwrap_or_default();
            let told = serde_json::from_str(&text).ok().and_then(|body| crate::error::told(&body));
            let told = told.unwrap_or_else(|| error_detail(&text));
            if status == reqwest::StatusCode::PAYMENT_REQUIRED
                && self.format == WireFormat::OpenaiChat
                && ask_for_less(&mut body, chat::cap_field(&compat), &told)
            {
                continue;
            }
            return Err(self.fail(LlmError::from_status_with_code(
                status.as_u16(),
                error_code(&text).as_deref(),
                &told,
                retry_after,
            )));
        };

        let mut reader = Reader::new(self.format, request, &compat);
        let mut known = Details::default();
        let mut take = |reader: &mut Reader, data: &Value| {
            reader.event(data, &|delta| arrivals.delta(delta)).map_err(|error| self.fail(error))?;
            if *reader.details() != known {
                known.clone_from(reader.details());
                arrivals.details(&known);
            }
            Ok(())
        };
        // What an answer starts with says what it is. Its headers often don't.
        let mut bytes = reply.bytes_stream();
        let mut start = Vec::new();
        let first = loop {
            let Some(chunk) = bytes.next().await.transpose().map_err(|error| self.fail(network(error)))? else { break None };
            start.extend_from_slice(&chunk);
            if let Some(first) = start.iter().find(|byte| !byte.is_ascii_whitespace()) {
                break Some(*first);
            }
        };
        match first {
            // A sign-in page, or a whole website: the address is wrong.
            Some(b'<') => {
                let place = self.app.at_connections("Check the base URL");
                return Err(self.fail(LlmError::new(ErrorKind::Invalid, format!("The provider answered with a web page. {place}"))));
            }
            // Some servers can't stream and send all of it at once, whatever they were asked.
            Some(b'{' | b'[') => {
                while let Some(chunk) = bytes.next().await.transpose().map_err(|error| self.fail(network(error)))? {
                    start.extend_from_slice(&chunk);
                }
                match serde_json::from_slice::<Value>(&start) {
                    Ok(Value::Array(pieces)) => pieces.iter().try_for_each(|piece| take(&mut reader, piece))?,
                    Ok(whole) => take(&mut reader, &whole)?,
                    Err(_) => return Err(self.fail(LlmError::new(ErrorKind::Network, "The provider's reply can't be read."))),
                }
                reader.done();
            }
            _ => {
                let mut parser = SseParser::default();
                let mut events = parser.push(&start);
                let mut closed = first.is_none();
                'reply: loop {
                    for event in events {
                        if event.data.trim() == "[DONE]" {
                            reader.done();
                            break 'reply;
                        }
                        let Ok(data) = serde_json::from_str::<Value>(&event.data) else { continue };
                        take(&mut reader, &data)?;
                        if matches!(data["type"].as_str(), Some("message_stop" | "response.completed" | "response.incomplete")) {
                            break 'reply;
                        }
                    }
                    if closed {
                        break;
                    }
                    let chunk = bytes.next().await.transpose().map_err(|error| self.fail(network(error)))?;
                    closed = chunk.is_none();
                    // The stream may end without the blank line that ends its last event.
                    events = parser.push(chunk.as_deref().unwrap_or(b"\n\n"));
                }
                // A connection read to its end can carry the next request. One that a server
                // holds open after the reply isn't worth the wait.
                if !closed {
                    let rest = async { while let Some(Ok(_)) = bytes.next().await {} };
                    let _ = tokio::time::timeout(Duration::from_millis(250), rest).await;
                }
            }
        }
        reader.finish(&|delta| arrivals.delta(delta)).map_err(|error| self.fail(error))
    }

    /// Only Anthropic's own endpoint is known to run tool search; a proxy speaking the same format
    /// may not, and the agent's own search tool works everywhere.
    fn native_tool_search(&self) -> bool {
        self.format == WireFormat::AnthropicMessages && self.host_is("api.anthropic.com")
    }
}

impl HttpProvider {
    /// The request without its body: where it goes, and the headers every one of them needs.
    fn call(&self, request: &Request, compat: &Compat, anthropic_version: &str) -> Result<reqwest::RequestBuilder, LlmError> {
        let url = self.url(&request.model).map_err(|error| self.fail(error))?;
        let mut call = self.client()?.post(url).header("accept", "text/event-stream");
        if self.format == WireFormat::AnthropicMessages {
            call = call.header("anthropic-version", anthropic_version);
        }
        if !self.api_key.is_empty() {
            call = match self.format {
                WireFormat::AnthropicMessages => call.header("x-api-key", &self.api_key),
                WireFormat::GoogleGenerativeAi => call.header("x-goog-api-key", &self.api_key),
                _ => call.bearer_auth(&self.api_key),
            };
        }
        if compat.opencode_headers {
            call = call.header("user-agent", self.app.product());
            if let Some(session_id) = request.session_id.as_deref().filter(|id| !id.is_empty()) {
                call = call.header("x-opencode-session", session_id);
            }
        }
        Ok(call)
    }
}

/// Reads a reply for [`Provider::answer`], whichever format it is in.
enum Reader {
    Anthropic(anthropic::Decoder),
    Chat(Box<chat::Reader>),
    Responses(responses::Decoder),
    Google(google::Decoder),
    Mistral(mistral::Decoder),
}

impl Reader {
    fn new(format: WireFormat, request: &Request, compat: &Compat) -> Self {
        match format {
            WireFormat::AnthropicMessages => Self::Anthropic(anthropic::Decoder::default()),
            WireFormat::OpenaiChat => Self::Chat(Box::new(chat::Reader::new(request, compat))),
            WireFormat::OpenaiResponses => Self::Responses(responses::Decoder::new(None)),
            WireFormat::GoogleGenerativeAi => Self::Google(google::Decoder::default()),
            WireFormat::MistralConversations => Self::Mistral(mistral::Decoder::default()),
        }
    }

    fn event(&mut self, data: &Value, deltas: DeltaSink<'_>) -> Result<(), LlmError> {
        match self {
            Self::Anthropic(decoder) => decoder.event(data, deltas),
            Self::Chat(reader) => reader.event(data, deltas),
            Self::Responses(decoder) => decoder.event(data, deltas),
            Self::Google(decoder) => decoder.event(data, deltas),
            Self::Mistral(decoder) => decoder.event(data, deltas),
        }
    }

    /// The stream said it was over. The other formats always say why as well.
    fn done(&mut self) {
        if let Self::Chat(reader) = self {
            reader.done();
        }
    }

    fn details(&self) -> &Details {
        match self {
            Self::Anthropic(decoder) => decoder.details(),
            Self::Chat(reader) => reader.details(),
            Self::Responses(decoder) => decoder.details(),
            Self::Google(decoder) => decoder.details(),
            Self::Mistral(decoder) => decoder.details(),
        }
    }

    fn finish(self, deltas: DeltaSink<'_>) -> Result<Answer, LlmError> {
        match self {
            Self::Anthropic(decoder) => decoder.answer(),
            Self::Chat(reader) => reader.finish(deltas),
            Self::Responses(decoder) => decoder.answer(),
            Self::Google(decoder) => decoder.answer(),
            Self::Mistral(decoder) => decoder.answer(),
        }
    }
}

/// An app's name as a header can carry it.
fn title(name: &str) -> String {
    name.chars().map(|ch| if (' '..='~').contains(&ch) { ch } else { '-' }).collect()
}

/// Only a validation failure identifying the leading developer message or missing
/// instructions can switch formats. Never replay a started stream or a usage failure.
async fn send_plan(
    app: &AppIdentity,
    session: &dyn ChatGptSession,
    call: reqwest::RequestBuilder,
    mut body: Value,
) -> Result<reqwest::Response, LlmError> {
    let mut token = session.access(None).await?;
    let mut renewed = false;
    loop {
        let request = call.try_clone().ok_or_else(|| LlmError::new(ErrorKind::Invalid, "Could not build the ChatGPT request."))?;
        let reply = request.json(&body).bearer_auth(&token).send().await.map_err(network)?;
        let status = reply.status();
        if status.is_success() {
            return Ok(reply);
        }
        if status == reqwest::StatusCode::UNAUTHORIZED && !renewed {
            token = session.access(Some(&token)).await?;
            renewed = true;
            continue;
        }
        let retry_after = parse_retry_after(reply.headers(), SystemTime::now());
        let bytes = read_capped(reply, 65536, "OpenAI").await.unwrap_or_default();
        let parsed = serde_json::from_slice::<Value>(&bytes).unwrap_or_default();
        let error = &parsed["error"];
        let code = error["code"].as_str().or_else(|| error["type"].as_str());
        if matches!(status.as_u16(), 400 | 422)
            && matches!(code, None | Some("invalid_request_error" | "invalid_value" | "missing_required_parameter"
                | "unsupported_value" | "unsupported_parameter" | "subscription_sharing_unsupported_capability"))
            && matches!(error["param"].as_str(), Some("instructions" | "input[0]" | "input[0].role" | "input[0].content"))
            && responses::restore_plan_instructions(&mut body)
        {
            continue;
        }
        let mut problem = plan_error(app, status.as_u16(), error);
        problem.retry_after = retry_after;
        return Err(problem);
    }
}

/// Apply plan semantics before generic 429 retry or API-key advice. Do not echo server text.
pub fn plan_error(app: &AppIdentity, status: u16, error: &Value) -> LlmError {
    use ErrorKind::*;
    let manage = app.at_connections("Check the ChatGPT account and plan permission");
    let sign_in = app.at_connections("Sign in to ChatGPT again");
    let code = error["code"].as_str().or_else(|| error["type"].as_str()).unwrap_or_default();
    let (kind, message) = match code {
        "subscription_sharing_usage_limit_exceeded" => (Invalid, CHATGPT_LIMIT),
        "subscription_sharing_user_not_eligible" => (Invalid, "This account or workspace is not eligible for ChatGPT plan usage."),
        "subscription_sharing_unsupported_capability" => {
            (Invalid, "This model or request uses a capability unavailable on your ChatGPT plan.")
        }
        "subscription_sharing_route_not_supported" => (Invalid, "This request is unavailable through ChatGPT plan usage."),
        "subscription_sharing_usage_unavailable" | "subscription_sharing_user_unavailable" | "server_error" | "overloaded_error" => {
            (Unavailable, "ChatGPT is temporarily unavailable. Try again later.")
        }
        "subscription_sharing_invalid_user" | "chatpass_v2_scope_not_authorized" | "chatpass_v2_invalid_authorization_context" => {
            (Auth, manage.as_str())
        }
        "context_length_exceeded" => (ContextOverflow, "This conversation exceeds the model’s context window."),
        "rate_limit_exceeded" => (RateLimited, "ChatGPT is rate limiting requests."),
        _ => match status {
            401 => (Auth, sign_in.as_str()),
            403 => (Auth, "ChatGPT denied access. Check your account, workspace and plan permissions."),
            429 => (RateLimited, "ChatGPT is rate limiting requests."),
            408 | 500..=599 => (Unavailable, "ChatGPT is temporarily unavailable. Try again later."),
            _ => (
                Invalid,
                "ChatGPT could not complete this request. Check the selected model and its capabilities.",
            ),
        },
    };
    LlmError::new(kind, message)
}

/// Parses `retry-after-ms` (OpenAI, Azure, Anthropic) or `retry-after` (integer/float seconds or
/// RFC 9110 HTTP-date).
fn parse_retry_after(headers: &reqwest::header::HeaderMap, now: SystemTime) -> Option<Duration> {
    if let Some(raw) = headers.get("retry-after-ms").and_then(|v| v.to_str().ok()).map(str::trim)
        && let Ok(ms) = raw.parse::<f64>()
        && ms.is_finite()
        && ms >= 0.0
    {
        return Some(Duration::from_secs_f64(ms / 1000.0));
    }
    let raw = headers.get("retry-after").and_then(|v| v.to_str().ok())?.trim();
    if let Ok(seconds) = raw.parse::<f64>()
        && seconds.is_finite()
        && seconds >= 0.0
    {
        return Some(Duration::from_secs_f64(seconds));
    }
    let target = parse_http_date(raw)?;
    Some(target.duration_since(now).unwrap_or(Duration::ZERO))
}

/// Parses RFC 9110 HTTP-date formats:
/// - IMF-fixdate: `Wed, 21 Oct 2026 07:28:00 GMT`
/// - RFC 850: `Wednesday, 21-Oct-26 07:28:00 GMT`
/// - ANSI C asctime: `Wed Oct 21 07:28:00 2026`
fn parse_http_date(raw: &str) -> Option<SystemTime> {
    let raw = raw.trim();
    let (day, month, year, hms) = if let Some((_, rest)) = raw.split_once(',') {
        let parts: Vec<&str> = rest.split_whitespace().collect();
        match parts.as_slice() {
            // IMF-fixdate: "21 Oct 2026 07:28:00 GMT"
            [d, m, y, hms, "GMT"] => (d.parse::<u32>().ok()?, parse_month(m)?, y.parse::<i64>().ok()?, *hms),
            // RFC 850: "21-Oct-26 07:28:00 GMT"
            [dmy, hms, "GMT"] => {
                let mut segs = dmy.split('-');
                let d = segs.next()?.parse::<u32>().ok()?;
                let m = parse_month(segs.next()?)?;
                let y_raw = segs.next()?.parse::<i64>().ok()?;
                if segs.next().is_some() {
                    return None;
                }
                let y = if y_raw < 70 { 2000 + y_raw } else if y_raw < 100 { 1900 + y_raw } else { y_raw };
                (d, m, y, *hms)
            }
            _ => return None,
        }
    } else {
        // asctime: "Wed Oct 21 07:28:00 2026"
        let parts: Vec<&str> = raw.split_whitespace().collect();
        match parts.as_slice() {
            [_, m, d, hms, y] => (d.parse::<u32>().ok()?, parse_month(m)?, y.parse::<i64>().ok()?, *hms),
            _ => return None,
        }
    };

    if !(1..=31).contains(&day) || !(1970..=9999).contains(&year) {
        return None;
    }
    let mut time = hms.split(':');
    let hour: u64 = time.next()?.parse().ok()?;
    let minute: u64 = time.next()?.parse().ok()?;
    let second: u64 = time.next()?.parse().ok()?;
    if time.next().is_some() || hour > 23 || minute > 59 || second > 60 {
        return None;
    }
    let days = days_from_civil(year, month, day)?;
    if days < 0 {
        return None;
    }
    let secs = (days as u64).checked_mul(86_400)? + hour * 3_600 + minute * 60 + second;
    UNIX_EPOCH.checked_add(Duration::from_secs(secs))
}

fn parse_month(word: &str) -> Option<u32> {
    Some(match word.to_ascii_lowercase().as_str() {
        "jan" => 1,
        "feb" => 2,
        "mar" => 3,
        "apr" => 4,
        "may" => 5,
        "jun" => 6,
        "jul" => 7,
        "aug" => 8,
        "sep" => 9,
        "oct" => 10,
        "nov" => 11,
        "dec" => 12,
        _ => return None,
    })
}

/// Howard Hinnant's `days_from_civil`: days since 1970-01-01 in the proleptic Gregorian calendar.
fn days_from_civil(year: i64, month: u32, day: u32) -> Option<i64> {
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 {
                29
            } else {
                28
            }
        }
        _ => return None,
    };
    if day == 0 || day > max_day {
        return None;
    }
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400) as u64;
    let m = month as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + day as u64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + doe as i64 - 719_468)
}

/// Redirects are followed only within the address's own origin, five at most. reqwest strips the
/// standard credential headers on a hop to another host, but not custom key headers (`x-api-key`,
/// `x-goog-api-key`), so a key would otherwise follow a redirect anywhere (docs/security.md).
pub(crate) fn same_origin_redirects() -> reqwest::redirect::Policy {
    reqwest::redirect::Policy::custom(|attempt| {
        let leaves = attempt.previous().first().is_some_and(|first| first.origin() != attempt.url().origin());
        if leaves || attempt.previous().len() > 5 { attempt.stop() } else { attempt.follow() }
    })
}

/// The shortest reply worth asking for when an account can't cover a longer one, in tokens.
const WORTHWHILE: u64 = 4_000;

/// OpenRouter refuses a request when the account can't cover the longest reply there could be, which
/// costs a hundred times what a real one does, and says how long a reply it does cover. This asks
/// for that one, so that nothing but the money is a limit. False when there is no point to it.
fn ask_for_less(body: &mut Value, field: &str, told: &str) -> bool {
    let Some((_, rest)) = told.split_once("can only afford ") else { return false };
    let number: String = rest.chars().take_while(char::is_ascii_digit).collect();
    let Ok(covered) = number.parse::<u64>() else { return false };
    // Thinking that is bought by the token comes out of it too.
    let bought = body["reasoning"]["max_tokens"].as_u64().unwrap_or(0);
    if covered < bought + WORTHWHILE || body[field].as_u64().is_some_and(|asked| asked <= covered) {
        return false;
    }
    body[field] = Value::from(covered);
    true
}

/// A redirect that was not followed: to another host, or one too many.
fn moved(app: &AppIdentity, reply: &reqwest::Response) -> LlmError {
    let to = reply
        .headers()
        .get("location")
        .and_then(|value| value.to_str().ok())
        .and_then(|location| reply.url().join(location).ok())
        .and_then(|url| url.host_str().map(str::to_string));
    let message = match to {
        Some(host) => format!(
            "The provider redirected the request to {host}. {} sends a key only to the address you set, so change the connection's base URL to the final address.",
            app.name()
        ),
        None => "The provider kept redirecting the request. Change the connection's base URL to the final address.".to_string(),
    };
    LlmError::new(ErrorKind::Invalid, message)
}

fn network(error: reqwest::Error) -> LlmError {
    let message = if error.is_timeout() {
        "The provider stopped answering.".to_string()
    } else if error.is_connect() {
        "Could not connect to the provider.".to_string()
    } else {
        // reqwest names the URL in its message; the URL holds no key, but the detail is noise.
        format!("The connection to the provider failed: {}", error.without_url())
    };
    LlmError::new(ErrorKind::Network, message)
}

/// The structured error code or type from a JSON error body, when the provider sent one
/// (for example OpenAI's `error.code = "insufficient_quota"`, OpenRouter's numeric `error.code = 504`,
/// or Google's `error.status`).
fn error_code(body: &str) -> Option<String> {
    let json = serde_json::from_str::<Value>(body).ok()?;
    let root = json.as_array().and_then(|arr| arr.first()).unwrap_or(&json);
    crate::error::json_error_code(&root["error"]["code"])
        .or_else(|| crate::error::json_error_code(&root["error"]["type"]))
        .or_else(|| crate::error::json_error_code(&root["error"]["status"]))
        .or_else(|| crate::error::json_error_code(&root["code"]))
        .or_else(|| crate::error::json_error_code(&root["type"]))
}

/// The provider's own words from an error body, whichever shape it used (including Google's
/// array-wrapped streaming errors `[{"error": {"message": ...}}]`).
fn error_detail(body: &str) -> String {
    let Ok(json) = serde_json::from_str::<Value>(body) else {
        return body.chars().take(400).collect();
    };
    let root = json.as_array().and_then(|arr| arr.first()).unwrap_or(&json);
    root["error"]["message"]
        .as_str()
        .or(root["message"].as_str())
        .or(root["error"].as_str())
        .or(root["detail"].as_str())
        .map(str::to_string)
        .unwrap_or_else(|| body.chars().take(400).collect())
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpListener,
    };

    use super::*;
    use crate::{Delta, Message, StopReason, stream_with_retry, testing};

    /// A one-file HTTP server: answers each connection with the next canned reply and keeps what
    /// it was sent.
    async fn serve(replies: Vec<String>) -> (String, Arc<std::sync::Mutex<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let record = seen.clone();
        tokio::spawn(async move {
            for reply in replies {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = Vec::new();
                let mut buffer = [0u8; 4096];
                loop {
                    let read = socket.read(&mut buffer).await.unwrap();
                    request.extend_from_slice(&buffer[..read]);
                    let text = String::from_utf8_lossy(&request);
                    if let Some(split) = text.find("\r\n\r\n") {
                        let length = text
                            .lines()
                            .find_map(|line| {
                                line.to_ascii_lowercase()
                                    .strip_prefix("content-length:")
                                    .map(|v| v.trim().parse::<usize>().unwrap())
                            })
                            .unwrap_or(0);
                        if request.len() >= split + 4 + length {
                            break;
                        }
                    }
                    if read == 0 {
                        break;
                    }
                }
                record.lock().unwrap().push(String::from_utf8_lossy(&request).to_string());
                socket.write_all(reply.as_bytes()).await.unwrap();
                socket.shutdown().await.ok();
            }
        });
        (address, seen)
    }

    fn sse(body: &str) -> String {
        format!("HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n{body}")
    }

    fn request() -> Request {
        Request {
            model: "m".into(),
            system: vec![],
            messages: vec![Message::user("hi")],
            tools: vec![],
            max_output_tokens: None,
            output_limit: None,
            effort: None,
            session_id: None,
        }
    }

    const CHAT_REPLY: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
    const GOOGLE_REPLY: &str = "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Hi from Gemini\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":10,\"candidatesTokenCount\":5}}\n\n";
    const MISTRAL_REPLY: &str = "data: {\"choices\":[{\"delta\":{\"content\":[{\"type\":\"text\",\"text\":\"Bonjour\"}]},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";

    struct Session;
    #[async_trait]
    impl ChatGptSession for Session {
        async fn access(&self, rejected: Option<&str>) -> Result<String, LlmError> {
            if rejected == Some("first-token") {
                Ok("renewed-token".into())
            } else {
                Ok("first-token".into())
            }
        }
    }

    #[tokio::test]
    async fn plan_routes_followups_by_the_chat_id_and_counts_only_reported_hits() {
        let completed = |cached| sse(&format!(
            "data: {}\n\n",
            serde_json::json!({"type":"response.completed","response":{"status":"completed",
                "output":[{"type":"message","content":[{"text":"red"}]}],
                "usage":{"input_tokens":1457,"output_tokens":5,"input_tokens_details":{"cached_tokens":cached,"cache_write_tokens":0}}
            }})
        ));
        let (address, seen) = serve(vec![completed(0), completed(1408), completed(0), completed(0), completed(0)]).await;
        let mut provider = HttpProvider::chatgpt(&testing::app(), Arc::new(Session));
        provider.base_url = address.clone();
        let mut chat = Request { model: "gpt-6.3-astra".into(), session_id: Some("chat-a".into()), ..request() };
        let first = provider.stream(&chat, &|_| {}).await.unwrap();
        assert_eq!(first.usage.unwrap().cache_read, 0);
        chat.messages.extend([first.message, Message::user("again")]);
        let next = provider.stream(&chat, &|_| {}).await.unwrap();
        assert_eq!(next.usage.unwrap(), crate::Usage { input: 49, output: 5, cache_read: 1408, cache_write: 0 });
        chat.session_id = Some("chat-b".into());
        provider.stream(&chat, &|_| {}).await.unwrap();
        HttpProvider::new(&testing::app(), WireFormat::OpenaiResponses, &address, "test").unwrap().stream(&chat, &|_| {}).await.unwrap();
        chat.session_id = None;
        provider.stream(&chat, &|_| {}).await.unwrap();

        let calls = seen.lock().unwrap();
        for (call, expected) in calls.iter().zip([Some("chat-a"), Some("chat-a"), Some("chat-b"), None, None]) {
            let (headers, body) = call.split_once("\r\n\r\n").unwrap();
            assert_eq!(headers.lines().find_map(|line| line.strip_prefix("session-id: ")), expected);
            assert_eq!(serde_json::from_str::<Value>(body).unwrap()["prompt_cache_key"].as_str(), expected);
        }
    }

    #[tokio::test]
    async fn plan_reauthenticates_once_and_streams_local_tools() {
        let (address, seen) = serve(vec![json_reply("401 Unauthorized","{}"), sse(concat!(
            "data: {\"type\":\"response.output_item.added\",\"item\":{\"type\":\"function_call\",\"id\":\"fc\",\"call_id\":\"c1\",\"namespace\":\"wackcode\",\"name\":\"read\"}}\n\n",
            "data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"function_call\",\"call_id\":\"c1\",\"namespace\":\"wackcode\",\"name\":\"read\",\"arguments\":\"{}\"}}\n\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":14,\"output_tokens\":3}}}\n\n"
        ))]).await;
        let mut provider = HttpProvider::chatgpt(&testing::app(), Arc::new(Session));
        assert_eq!(provider.base_url(), CHATGPT_API);
        provider.base_url = address;
        let chat = Request { session_id: Some("chat-1".into()), ..request() };
        let response = provider.stream(&chat, &|_| {}).await.unwrap();
        assert_eq!(response.stop, StopReason::ToolUse);
        assert_eq!(response.usage.unwrap().output, 3);
        let calls = seen.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert!(calls[0].contains("Bearer first-token"));
        assert!(calls[1].contains("Bearer renewed-token"));
        assert!(calls.iter().all(|call| call.contains("\r\nsession-id: chat-1\r\n")));
    }

    #[tokio::test]
    async fn plan_recovers_from_a_rejected_developer_message_once() {
        let rejection = json_reply("400 Bad Request", r#"{"error":{"type":"invalid_request_error","param":"input[0].role"}}"#);
        let completed = sse(concat!(
            "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",",
            "\"output\":[{\"type\":\"message\",\"content\":[{\"text\":\"Hello!\"}]}]}}\n\n"
        ));
        let (address, seen) = serve(vec![rejection.clone(), completed, rejection.clone(), rejection]).await;
        let mut provider = HttpProvider::chatgpt(&testing::app(), Arc::new(Session));
        provider.base_url = address;
        let greeting = Request {
            model: "gpt-6.2-sol".into(),
            system: vec![crate::SystemPart { text: "guide".into() }],
            messages: vec![Message::user("Hello")],
            session_id: Some("chat-1".into()),
            ..request()
        };
        let reply = provider.stream(&greeting, &|_| {}).await.unwrap();
        assert_eq!(reply.message.text(), "Hello!");
        let problem = provider.stream(&greeting, &|_| {}).await.unwrap_err();
        assert_eq!(problem.kind, ErrorKind::Invalid);
        let calls = seen.lock().unwrap();
        assert_eq!(calls.len(), 4);
        assert!(calls.iter().all(|call| call.contains("\r\nsession-id: chat-1\r\n")));
        let sent = |index: usize| serde_json::from_str::<Value>(calls[index].split_once("\r\n\r\n").unwrap().1).unwrap();
        let mut first = sent(0);
        assert_eq!(first["input"][0], serde_json::json!({"role":"developer","content":"guide"}));
        assert_eq!(first["input"][1]["content"][0]["text"], "Hello");
        first["input"].as_array_mut().unwrap().remove(0);
        first["instructions"] = Value::from("guide");
        assert_eq!(sent(1), first);
    }

    #[tokio::test]
    async fn plan_limits_and_incomplete_streams_never_succeed_or_auto_retry() {
        for reply in [
            json_reply("400 Bad Request", r#"{"error":{"type":"invalid_request_error","param":"model"}}"#),
            json_reply(
                "429 Too Many Requests",
                r#"{"error":{"code":"subscription_sharing_usage_limit_exceeded","message":"first-token"}}"#,
            ),
            sse(
                "data: {\"type\":\"response.output_text.delta\",\"delta\":\"partial\"}\n\ndata: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"subscription_sharing_usage_limit_exceeded\"}}}\n\n",
            ),
            sse("data: {\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\"}}\n\n"),
        ] {
            let (address, seen) = serve(vec![reply]).await;
            let mut provider = HttpProvider::chatgpt(&testing::app(), Arc::new(Session));
            provider.base_url = address;
            let mut request = request();
            request.system.push(crate::SystemPart { text: "guide".into() });
            let problem = provider.stream(&request, &|_| {}).await.unwrap_err();
            assert!(!problem.retryable());
            assert!(problem.message == CHATGPT_LIMIT || problem.message.contains("incomplete") || problem.message.contains("selected model"));
            assert_eq!(seen.lock().unwrap().len(), 1);
        }
    }

    #[tokio::test]
    async fn retries_a_rate_limit_then_streams_the_reply() {
        let limited = "HTTP/1.1 429 Too Many Requests\r\nretry-after: 0\r\ncontent-length: 43\r\nconnection: close\r\n\r\n{\"error\":{\"message\":\"Slow down, sk-secret\"}}".to_string();
        let (address, seen) = serve(vec![limited, sse(CHAT_REPLY)]).await;
        let provider = HttpProvider::new(&testing::app(), WireFormat::OpenaiChat, &address, "sk-secret").unwrap();
        let collected = testing::Collected::default();
        let notices = AtomicUsize::new(0);
        let reasons = std::sync::Mutex::new(Vec::new());
        let response = stream_with_retry(&provider, &request(), &|delta| collected.push(delta), &|notice| {
            notices.fetch_add(1, Ordering::Relaxed);
            reasons.lock().unwrap().push(notice.reason);
        })
        .await
        .unwrap();
        assert_eq!(response.stop, StopReason::EndTurn);
        assert_eq!(collected.text(), "Hello");
        assert_eq!(notices.load(Ordering::Relaxed), 1);
        assert!(!reasons.lock().unwrap()[0].contains("sk-secret"), "the key must never reach an error message");
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert!(seen[0].starts_with("POST /chat/completions "));
        assert!(seen[0].to_ascii_lowercase().contains("authorization: bearer sk-secret"));
    }

    #[tokio::test]
    async fn empty_api_key_omits_auth_header_on_stream_for_all_formats() {
        let (address, seen) = serve(vec![
            sse(CHAT_REPLY),
            sse("data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":1}}\n\n"),
            sse(GOOGLE_REPLY),
            sse(MISTRAL_REPLY),
        ])
        .await;
        HttpProvider::new(&testing::app(), WireFormat::OpenaiChat, &address, "").unwrap().stream(&request(), &|_| {}).await.unwrap();
        HttpProvider::new(&testing::app(), WireFormat::AnthropicMessages, &address, "").unwrap().stream(&request(), &|_| {}).await.unwrap();
        HttpProvider::new(&testing::app(), WireFormat::GoogleGenerativeAi, &format!("{address}/v1beta"), "").unwrap().stream(&request(), &|_| {}).await.unwrap();
        HttpProvider::new(&testing::app(), WireFormat::MistralConversations, &address, "").unwrap().stream(&request(), &|_| {}).await.unwrap();

        let seen = seen.lock().unwrap();
        let chat_sent = seen[0].to_ascii_lowercase();
        assert!(!chat_sent.contains("authorization:"), "empty key must never send Authorization: Bearer");

        let ant_sent = seen[1].to_ascii_lowercase();
        assert!(!ant_sent.contains("x-api-key:"), "empty key must never send x-api-key");
        assert!(ant_sent.contains("anthropic-version: 2023-06-01"), "proxy keeps anthropic-version even without key");

        let goog_sent = seen[2].to_ascii_lowercase();
        assert!(!goog_sent.contains("x-goog-api-key:"), "empty key must never send x-goog-api-key");
        assert!(goog_sent.starts_with("post /v1beta/models/m:streamgeneratecontent?alt=sse "));

        let mis_sent = seen[3].to_ascii_lowercase();
        assert!(!mis_sent.contains("authorization:"));
        assert!(mis_sent.starts_with("post /v1/chat/completions "));
    }

    #[tokio::test]
    async fn anthropic_requests_carry_the_key_and_compat_version_on_proxies() {
        let reply = sse("data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":1}}\n\n");
        let (address, seen) = serve(vec![reply]).await;
        let provider = HttpProvider::new(&testing::app(), WireFormat::AnthropicMessages, &address, "key").unwrap();
        assert!(!provider.native_tool_search());
        provider.stream(&request(), &|_| {}).await.unwrap();
        let sent = seen.lock().unwrap()[0].to_ascii_lowercase();
        assert!(sent.starts_with("post /v1/messages "));
        assert!(sent.contains("x-api-key: key"));
        assert!(sent.contains("anthropic-version: 2023-06-01"));
    }

    #[tokio::test]
    async fn google_and_mistral_stream_end_to_end() {
        let (address, seen) = serve(vec![sse(GOOGLE_REPLY), sse(MISTRAL_REPLY)]).await;

        let google = HttpProvider::new(&testing::app(), WireFormat::GoogleGenerativeAi, &format!("{address}/v1beta"), "g-key").unwrap();
        let res = google.stream(&Request { model: "gemini-3-pro".into(), ..request() }, &|_| {}).await.unwrap();
        assert_eq!(res.message.text(), "Hi from Gemini");
        assert_eq!(res.usage, Some(crate::Usage { input: 10, output: 5, cache_read: 0, cache_write: 0 }));

        let mistral = HttpProvider::new(&testing::app(), WireFormat::MistralConversations, &address, "m-key").unwrap();
        let res = mistral.stream(&Request { model: "mistral-large-4".into(), ..request() }, &|_| {}).await.unwrap();
        assert_eq!(res.message.text(), "Bonjour");

        let seen = seen.lock().unwrap();
        let g = seen[0].to_ascii_lowercase();
        assert!(g.starts_with("post /v1beta/models/gemini-3-pro:streamgeneratecontent?alt=sse "));
        assert!(g.contains("x-goog-api-key: g-key"));
        assert!(!g.contains("authorization:"));

        let m = seen[1].to_ascii_lowercase();
        assert!(m.starts_with("post /v1/chat/completions "));
        assert!(m.contains("authorization: bearer m-key"));
    }

    /// As OpenRouter said it to an account with $1.61 left.
    #[tokio::test]
    async fn an_account_that_runs_low_is_asked_for_what_it_covers() {
        let refusal = |covered: u32| {
            let body = format!(
                "{{\"error\":{{\"message\":\"This request requires more credits, or fewer max_tokens. You requested up to 128000 tokens, but can only afford {covered}. To increase, visit https://openrouter.ai/settings/credits and add more credits\",\"code\":402}}}}"
            );
            format!("HTTP/1.1 402 Payment Required\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}", body.len())
        };
        let request = || Request { model: "anthropic/claude-opus-5.6".into(), output_limit: Some(128_000), ..request() };
        let asked = |seen: &std::sync::Mutex<Vec<String>>| -> Vec<Value> {
            let body = |request: &String| serde_json::from_str::<Value>(request.split_once("\r\n\r\n").unwrap().1).unwrap();
            seen.lock().unwrap().iter().map(|request| body(request)["max_tokens"].clone()).collect()
        };

        let (address, seen) = serve(vec![refusal(80_472), sse(CHAT_REPLY)]).await;
        let provider = HttpProvider::new(&testing::app(), WireFormat::OpenaiChat, &address, "key").unwrap();
        let answer = provider.answer(&request(), &Extras::default(), &|_: Delta| {}).await.unwrap();
        assert_eq!(answer.response.message.text(), "Hello");
        assert_eq!(asked(&seen), [128_000, 80_472]);

        // Too little for a reply worth having, so the person is told instead.
        let (address, seen) = serve(vec![refusal(900)]).await;
        let provider = HttpProvider::new(&testing::app(), WireFormat::OpenaiChat, &address, "key").unwrap();
        let error = provider.answer(&request(), &Extras::default(), &|_: Delta| {}).await.unwrap_err();
        assert!(error.message.contains("can only afford 900") && !error.retryable(), "{error}");
        assert_eq!(asked(&seen), [128_000]);
    }

    #[tokio::test]
    async fn an_overflow_is_not_retried() {
        let overflow = "HTTP/1.1 400 Bad Request\r\ncontent-length: 48\r\nconnection: close\r\n\r\n{\"error\":{\"message\":\"prompt is too long: 1 > 0\"}}".to_string();
        let (address, seen) = serve(vec![overflow]).await;
        let provider = HttpProvider::new(&testing::app(), WireFormat::OpenaiResponses, &address, "key").unwrap();
        let error = stream_with_retry(&provider, &request(), &|_| {}, &|_| {}).await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::ContextOverflow);
        assert_eq!(seen.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn an_insufficient_quota_429_is_not_retried() {
        let body = r#"{"error":{"message":"Out of credits.","type":"insufficient_quota","code":"insufficient_quota"}}"#;
        let reply = format!(
            "HTTP/1.1 429 Too Many Requests\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        );
        let (address, seen) = serve(vec![reply]).await;
        let provider = HttpProvider::new(&testing::app(), WireFormat::OpenaiChat, &address, "key").unwrap();
        let error = stream_with_retry(&provider, &request(), &|_| {}, &|_| {}).await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(seen.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn a_redirect_to_another_host_is_not_followed() {
        let (elsewhere, reached) = serve(vec![sse(CHAT_REPLY)]).await;
        let redirect = format!(
            "HTTP/1.1 307 Temporary Redirect\r\nlocation: {elsewhere}/v1/messages\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
        );
        let (address, _) = serve(vec![redirect]).await;
        let provider = HttpProvider::new(&testing::app(), WireFormat::AnthropicMessages, &address, "sk-secret").unwrap();
        let error = provider.stream(&request(), &|_| {}).await.unwrap_err();
        assert!(error.message.contains("redirected the request to 127.0.0.1"), "{}", error.message);
        assert!(reached.lock().unwrap().is_empty(), "the key must not follow a redirect to another origin");
    }

    #[tokio::test]
    async fn a_redirect_within_the_origin_is_followed() {
        let redirect = "HTTP/1.1 307 Temporary Redirect\r\nlocation: /v2/chat/completions\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".to_string();
        let (address, seen) = serve(vec![redirect, sse(CHAT_REPLY)]).await;
        let provider = HttpProvider::new(&testing::app(), WireFormat::OpenaiChat, &address, "sk-secret").unwrap();
        provider.stream(&request(), &|_| {}).await.unwrap();
        let seen = seen.lock().unwrap();
        assert!(seen[1].starts_with("POST /v2/chat/completions "));
        assert!(seen[1].to_ascii_lowercase().contains("authorization: bearer sk-secret"));
    }

    fn json_reply(status: &str, body: &str) -> String {
        format!(
            "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    #[test]
    fn the_model_list_sits_beside_the_requests() {
        let at = |format, base| HttpProvider::new(&testing::app(), format, base, "k").unwrap().models_url();
        assert_eq!(at(WireFormat::OpenaiChat, "https://openrouter.ai/api/v1/"), "https://openrouter.ai/api/v1/models");
        assert_eq!(at(WireFormat::OpenaiResponses, "https://api.openai.com/v1"), "https://api.openai.com/v1/models");
        assert_eq!(at(WireFormat::AnthropicMessages, "https://api.anthropic.com"), "https://api.anthropic.com/v1/models");
        assert_eq!(at(WireFormat::AnthropicMessages, "https://proxy.example/v1"), "https://proxy.example/v1/models");
        assert_eq!(at(WireFormat::GoogleGenerativeAi, "https://generativelanguage.googleapis.com/v1beta"), "https://generativelanguage.googleapis.com/v1beta/models");
        assert_eq!(at(WireFormat::MistralConversations, "https://api.mistral.ai"), "https://api.mistral.ai/v1/models");
        assert_eq!(at(WireFormat::MistralConversations, "https://api.mistral.ai/v1"), "https://api.mistral.ai/v1/models");
    }

    #[test]
    fn model_ids_come_from_every_common_shape() {
        let ids = |json| read_offers(&json, false).map(|offer| offer.id).collect::<Vec<_>>();
        assert_eq!(ids(serde_json::json!({"data": [{"id": "a"}, {"id": " "}, {"name": "b"}]})), ["a", "b"]);
        assert_eq!(ids(serde_json::json!({"models": [{"name": "models/gemini-3-pro"}, "c"]})), ["gemini-3-pro", "c"]);
        assert_eq!(ids(serde_json::json!(["x", {"id": "y"}, 3])), ["x", "y"]);
        assert!(ids(serde_json::json!({"object": "list"})).is_empty());
    }

    #[tokio::test]
    async fn lists_models_with_the_bearer_key_in_the_servers_order() {
        let (address, seen) = serve(vec![json_reply("200 OK", r#"{"data":[{"id":"zeta"},{"id":"alpha"},{"id":"zeta"}]}"#)]).await;
        let provider = HttpProvider::new(&testing::app(), WireFormat::OpenaiChat, &format!("{address}/v1"), "sk-secret").unwrap();
        assert_eq!(provider.list_models().await.unwrap(), ["zeta", "alpha"]);
        let sent = seen.lock().unwrap()[0].to_ascii_lowercase();
        assert!(sent.starts_with("get /v1/models "));
        assert!(sent.contains("authorization: bearer sk-secret"));
    }

    #[test]
    fn a_list_says_what_it_knows_of_its_models() {
        let read = |json: Value, priced| read_offers(&json, priced).collect::<Vec<_>>();
        let router = serde_json::json!({ "data": [
            { "id": "anthropic/claude-opus-5.6", "name": "Anthropic: Claude Opus 5.6", "context_length": 1_000_000,
              "top_provider": { "context_length": 1_000_000, "max_completion_tokens": 128_000 },
              "pricing": { "prompt": "0.000004", "completion": "0.00002", "input_cache_read": "0.0000002" } },
            { "id": "openrouter/auto", "name": "Auto Router", "pricing": { "prompt": "-1", "completion": "-1" } },
            { "id": "some/model:free", "pricing": { "prompt": "0", "completion": "0" } },
            { "id": "some/other", "context_length": 0, "pricing": { "prompt": "soon" } },
        ] });
        let offers = read(router.clone(), true);
        let opus = Charge { input: 4.0, output: 20.0, cache_read: Some(0.2), cache_write: None };
        assert_eq!(
            offers[0],
            Offer {
                id: "anthropic/claude-opus-5.6".into(),
                name: Some("Anthropic: Claude Opus 5.6".into()),
                context: Some(1_000_000),
                output: Some(128_000),
                charge: Some(opus),
            }
        );
        assert_eq!(serde_json::from_str::<Vec<Offer>>(&serde_json::to_string(&offers).unwrap()).unwrap(), offers);
        assert_eq!(offers[1].charge, None, "it depends on the model it picks");
        assert_eq!(offers[2].charge, Some(Charge::default()), "free is a price");
        assert_eq!((offers[3].context, offers[3].charge), (None, None));
        assert!(read(router, false).iter().all(|offer| offer.charge.is_none()), "another's may be per million");

        let of = |json| read(json, false).remove(0);
        let google = of(serde_json::json!({ "models": [
            { "name": "models/gemini-4-neon", "displayName": "Gemini 4 Neon", "inputTokenLimit": 1_048_576, "outputTokenLimit": 65_536 }
        ] }));
        assert_eq!((&*google.id, google.name.as_deref()), ("gemini-4-neon", Some("Gemini 4 Neon")));
        assert_eq!((google.context, google.output), (Some(1_048_576), Some(65_536)));
        let local = of(serde_json::json!([{ "id": "qwen3:32b", "name": "qwen3:32b", "max_model_len": 32_768 }]));
        assert_eq!((local.name, local.context), (None, Some(32_768)), "its id again is no name");
        assert_eq!(of(serde_json::json!(["bare"])), Offer { id: "bare".into(), ..Offer::default() });
    }

    #[tokio::test]
    async fn google_lists_models_page_by_page_with_google_key_header() {
        let (address, seen) = serve(vec![
            json_reply("200 OK", r#"{"models":[{"name":"models/gemini-3-pro"}],"nextPageToken":"tok1"}"#),
            json_reply("200 OK", r#"{"models":[{"name":"models/gemini-4-argon"}]}"#),
        ])
        .await;
        let provider = HttpProvider::new(&testing::app(), WireFormat::GoogleGenerativeAi, &format!("{address}/v1beta"), "g-secret").unwrap();
        assert_eq!(provider.list_models().await.unwrap(), ["gemini-3-pro", "gemini-4-argon"]);
        let seen = seen.lock().unwrap();
        assert!(seen[0].starts_with("GET /v1beta/models "));
        assert!(seen[1].starts_with("GET /v1beta/models?pageToken=tok1 "));
        let first = seen[0].to_ascii_lowercase();
        assert!(first.contains("x-goog-api-key: g-secret"));
        assert!(!first.contains("authorization:"));
    }

    #[tokio::test]
    async fn anthropic_lists_page_by_page_with_its_own_headers() {
        let (address, seen) = serve(vec![
            json_reply("200 OK", r#"{"data":[{"id":"claude-a"}],"has_more":true,"last_id":"claude-a"}"#),
            json_reply("200 OK", r#"{"data":[{"id":"claude-b"}],"has_more":false,"last_id":"claude-b"}"#),
        ])
        .await;
        let provider = HttpProvider::new(&testing::app(), WireFormat::AnthropicMessages, &address, "key").unwrap();
        assert_eq!(provider.list_models().await.unwrap(), ["claude-a", "claude-b"]);
        let seen = seen.lock().unwrap();
        assert!(seen[0].starts_with("GET /v1/models?limit=1000 "));
        assert!(seen[1].starts_with("GET /v1/models?limit=1000&after_id=claude-a "));
        let sent = seen[0].to_ascii_lowercase();
        assert!(sent.contains("x-api-key: key") && sent.contains("anthropic-version: "));
        assert!(!sent.contains("authorization:"));
    }

    #[tokio::test]
    async fn a_refused_key_is_said_plainly_and_never_echoed() {
        let (address, _) = serve(vec![json_reply("401 Unauthorized", r#"{"error":{"message":"Bad key sk-secret"}}"#)]).await;
        let provider = HttpProvider::new(&testing::app(), WireFormat::OpenaiChat, &address, "sk-secret").unwrap();
        let error = provider.list_models().await.unwrap_err();
        assert!(error.starts_with("127.0.0.1 did not accept the API key (401)"), "{error}");
        assert!(!error.contains("sk-secret"));
    }

    #[tokio::test]
    async fn a_server_without_a_list_or_without_models_says_so() {
        let (address, _) = serve(vec![json_reply("404 Not Found", "{}"), json_reply("200 OK", r#"{"data":[]}"#)]).await;
        let provider = HttpProvider::new(&testing::app(), WireFormat::OpenaiChat, &address, "").unwrap();
        assert_eq!(provider.list_models().await.unwrap_err(), "127.0.0.1 has no model list at /models. Add the models by hand.");
        assert_eq!(provider.list_models().await.unwrap_err(), "127.0.0.1 listed no models. Add them by hand.");
    }

    #[tokio::test]
    async fn without_a_key_no_credential_is_sent() {
        let (address, seen) = serve(vec![json_reply("200 OK", r#"{"data":[{"id":"local"}]}"#)]).await;
        let provider = HttpProvider::new(&testing::app(), WireFormat::OpenaiChat, &address, "").unwrap();
        assert_eq!(provider.list_models().await.unwrap(), ["local"]);
        assert!(!seen.lock().unwrap()[0].to_ascii_lowercase().contains("authorization:"));
    }

    #[tokio::test]
    async fn a_model_list_never_follows_a_redirect_to_another_host() {
        let (elsewhere, reached) = serve(vec![json_reply("200 OK", r#"{"data":[{"id":"x"}]}"#)]).await;
        let redirect = format!("HTTP/1.1 302 Found\r\nlocation: {elsewhere}/models\r\ncontent-length: 0\r\nconnection: close\r\n\r\n");
        let (address, _) = serve(vec![redirect]).await;
        let provider = HttpProvider::new(&testing::app(), WireFormat::AnthropicMessages, &address, "sk-secret").unwrap();
        let error = provider.list_models().await.unwrap_err();
        assert!(error.contains("redirected the request to 127.0.0.1"), "{error}");
        assert!(reached.lock().unwrap().is_empty());
    }

    #[test]
    fn parses_retry_after_ms_fractional_seconds_and_http_dates() {
        let now = parse_http_date("Wed, 21 Oct 2026 07:28:00 GMT").unwrap();

        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("retry-after-ms", "1250".parse().unwrap());
        headers.insert("retry-after", "99".parse().unwrap());
        assert_eq!(parse_retry_after(&headers, now), Some(Duration::from_millis(1250)));

        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("retry-after", "1.5".parse().unwrap());
        assert_eq!(parse_retry_after(&headers, now), Some(Duration::from_millis(1500)));

        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("retry-after", "Wed, 21 Oct 2026 07:28:15 GMT".parse().unwrap());
        assert_eq!(parse_retry_after(&headers, now), Some(Duration::from_secs(15)));

        // Past HTTP-date clamps to zero rather than failing.
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("retry-after", "Wed, 21 Oct 2026 07:27:00 GMT".parse().unwrap());
        assert_eq!(parse_retry_after(&headers, now), Some(Duration::ZERO));

        // RFC 850 and asctime formats parse too.
        assert_eq!(parse_http_date("Wednesday, 21-Oct-26 07:28:00 GMT"), Some(now));
        assert_eq!(parse_http_date("Wed Oct 21 07:28:00 2026"), Some(now));
    }

    #[test]
    fn error_detail_reads_google_array_wrapped_errors() {
        let body = r#"[{"error":{"code":400,"message":"Function call is missing a thought_signature","status":"INVALID_ARGUMENT"}}]"#;
        assert_eq!(error_detail(body), "Function call is missing a thought_signature");
    }

    #[test]
    fn native_tool_search_is_only_for_anthropics_own_host() {
        let own = HttpProvider::new(&testing::app(), WireFormat::AnthropicMessages, "https://api.anthropic.com/", "k").unwrap();
        assert!(own.native_tool_search());
        assert_eq!(own.url("claude-opus-5-5").unwrap(), "https://api.anthropic.com/v1/messages");
        let proxy = HttpProvider::new(&testing::app(), WireFormat::AnthropicMessages, "https://proxy.example/v1", "k").unwrap();
        assert!(!proxy.native_tool_search());
        assert_eq!(proxy.url("claude-opus-5-5").unwrap(), "https://proxy.example/v1/messages");
    }

    #[tokio::test]
    async fn retries_in_stream_numeric_gateway_timeout_and_wakes_immediately() {
        let timeout_sse = sse("data: {\"error\":{\"code\":504,\"message\":\"Gateway timeout\"}}\n\n");
        let (address, seen) = serve(vec![timeout_sse, sse(CHAT_REPLY)]).await;
        let provider = HttpProvider::new(&testing::app(), WireFormat::OpenaiChat, &address, "key").unwrap();
        let collected = testing::Collected::default();
        let wake = std::sync::Arc::new(tokio::sync::Notify::new());
        let wake_on_notice = wake.clone();
        let notices = std::sync::Mutex::new(Vec::new());
        let response = crate::stream_with_retry_opts(
            &provider,
            &request(),
            &|delta| collected.push(delta),
            &|notice| {
                notices.lock().unwrap().push(notice);
                wake_on_notice.notify_one();
            },
            crate::MAX_ATTEMPTS,
            Some(wake.as_ref()),
        )
        .await
        .unwrap();
        assert_eq!(response.stop, StopReason::EndTurn);
        assert_eq!(collected.text(), "Hello");
        let notices = notices.lock().unwrap();
        assert_eq!(notices.len(), 1);
        assert_eq!(notices[0].attempt, 2);
        assert_eq!(notices[0].max_attempts, crate::MAX_ATTEMPTS);
        assert_eq!(notices[0].reason, "Gateway timeout");
        assert_eq!(seen.lock().unwrap().len(), 2);
    }
}
