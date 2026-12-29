//! Which logo a model wears, from its name and the connection it runs on.

use std::sync::LazyLock;

use regex::Regex;

use crate::Brand;

struct Rule {
    brand: Brand,
    pattern: Regex,
}

fn rule(brand: Brand, pattern: &str) -> Rule {
    Rule { brand, pattern: Regex::new(pattern).expect("valid brand regex") }
}

/// Pass 1: Model-family keywords (matched by earliest occurrence in the string).
/// Capture group 1 always frames the matched keyword so start indices compare fairly across rules.
///
/// A name that is also an everyday word ("ergo", "muse", "step") counts only where an id starts, and
/// with what follows it there, so nobody's own model gets a logo by accident.
static MODEL_FAMILY_RULES: LazyLock<Vec<Rule>> = LazyLock::new(|| {
    vec![
        rule(Brand::Claude, r"(?i)(?:^|[^a-z0-9])(claude|sonnet|opus|haiku)(?:$|[^a-z])"),
        rule(Brand::Gemma, r"(?i)(?:^|[^a-z0-9])(gemma|codegemma|paligemma|diffusiongemma)(?:$|[^a-z])"),
        rule(Brand::Gemini, r"(?i)(?:^|[^a-z0-9])(gemini|bard|palm)(?:$|[^a-z])|(?:^|/)(lyria-\d)"),
        rule(Brand::Glm, r"(?i)(?:^|[^a-z0-9])(glm|chatglm|autoglm|codegeex|cogview)(?:$|[^a-z])"),
        rule(Brand::Deepseek, r"(?i)(?:^|[^a-z0-9])(deepseek)(?:$|[^a-z])"),
        rule(Brand::Qwen, r"(?i)(?:^|[^a-z0-9])(qwen|qwq|qvq|tongyi)(?:$|[^a-z])|(千问)"),
        rule(Brand::Openai, r"(?i)(?:^|[^a-z0-9])(chatgpt|gpt|codex|dall-e|whisper)(?:$|[^a-z])|(?:^|[^a-z0-9])(o[134](?:-[a-z0-9]+)?)(?:$|[^a-z0-9])"),
        rule(Brand::Grok, r"(?i)(?:^|[^a-z0-9])(grok)(?:$|[^a-z])"),
        rule(Brand::Kimi, r"(?i)(?:^|[^a-z0-9])(kimi)(?:$|[^a-z])"),
        rule(Brand::Meta, r"(?i)(?:^|[^a-z0-9])(llama|codellama)(?:$|[^a-z])|(?:^|/)(muse)-(?:spark|ember|glimmer|wonder)"),
        rule(Brand::Cognition, r"(?i)(?:^|[^a-z0-9])(swe[- ]?\d[a-z0-9._-]*)(?:$|[^a-z0-9])"),
        rule(Brand::Mistral, r"(?i)(?:^|[^a-z0-9])(mistral|mixtral|codestral|pixtral|ministral|devstral|mathstral|magistral|voxtral)(?:$|[^a-z])"),
        rule(Brand::Microsoft, r"(?i)(?:^|[^a-z0-9])(phi|wizardlm|copilot)(?:$|[^a-z])|(?:^|/)(mai)-(?:code|thinking|\d)"),
        rule(Brand::Cohere, r"(?i)(?:^|[^a-z0-9])(command-r|command-a|aya|north-mini|north-small)(?:$|[^a-z])"),
        rule(Brand::Minimax, r"(?i)(?:^|[^a-z0-9])(minimax|abab|hailuo)(?:$|[^a-z])"),
        rule(Brand::Xiaomi, r"(?i)(?:^|[^a-z0-9])(mimo)(?:$|[^a-z])"),
        rule(Brand::Doubao, r"(?i)(?:^|[^a-z0-9])(doubao|seed-coder|skylark)(?:$|[^a-z])|(?:^|/)(seed)-(?:\d|oss|character|evolving|translation)|(?:^|/)(coze-\d|ui-tars-\d)|(豆包)"),
        rule(Brand::Yi, r"(?i)(?:^|[^a-z0-9])(yi)(?:$|[^a-z])"),
        rule(Brand::Stepfun, r"(?i)(?:^|[^a-z0-9])(step-[123])(?:$|[^a-z0-9])|(?:^|/)(step(?:audio)?-\d)"),
        rule(Brand::Nvidia, r"(?i)(?:^|[^a-z0-9])(nemotron)(?:$|[^a-z])|(?:^|/)(cosmos-reason|riva-translate|ising-calibration)"),
        rule(Brand::Nova, r"(?i)(?:^|[^a-z0-9])(nova|titan)(?:$|[^a-z])"),
        rule(Brand::Ergo, r"(?i)(?:^|[/.])(ergo)(?:$|\s|:|-\d)|(?:^|[^a-z0-9])amazon[-_. /]+?(ergo)(?:$|\s|:|-\d)"),
        rule(Brand::Subquadratic, r"(?i)(?:^|[^a-z0-9])(subquadratic|subq)(?:$|[^a-z])"),
        rule(Brand::Perplexity, r"(?i)(?:^|[^a-z0-9])(sonar)(?:$|[^a-z])"),
        rule(Brand::Hunyuan, r"(?i)(?:^|[^a-z0-9])(hunyuan)(?:$|[^a-z])|(?:^|/)(hy(?:-mt)?\d)|(混元)"),
        rule(Brand::Ernie, r"(?i)(?:^|[^a-z0-9])(ernie|wenxin|cobuddy)(?:$|[^a-z])|(文心)"),
        rule(Brand::Huggingface, r"(?i)(?:^|[^a-z0-9])(smollm|starcoder|zephyr)(?:$|[^a-z])"),
        rule(Brand::Longcat, r"(?i)(?:^|[^a-z0-9])(longcat)(?:$|[^a-z])"),
        rule(Brand::Reflection, r"(?i)(?:^|/)(beam)(?:$|:|-\d)"),
    ]
});

/// Pass 2: Company / vendor names and common API slug prefixes (matched when no model-family keyword matched).
static VENDOR_RULES: LazyLock<Vec<Rule>> = LazyLock::new(|| {
    vec![
        rule(Brand::Claude, r"(?i)(?:^|[^a-z0-9])(anthropic)(?:$|[^a-z0-9])"),
        rule(Brand::Gemini, r"(?i)(?:^|[^a-z0-9])(google|deepmind)(?:$|[^a-z0-9])"),
        rule(Brand::Glm, r"(?i)(?:^|[^a-z0-9])(zhipu|zhipuai|z[.-]ai)(?:$|[^a-z0-9])|(智谱)"),
        rule(Brand::Deepseek, r"(深度求索)"),
        rule(Brand::Qwen, r"(?i)(?:^|[^a-z0-9])(alibaba|aliyun)(?:$|[^a-z0-9])|(通义)"),
        rule(Brand::Openai, r"(?i)(?:^|[^a-z0-9])(openai)(?:$|[^a-z0-9])"),
        rule(Brand::Grok, r"(?i)(?:^|[^a-z0-9])(xai|x[.-]ai)(?:$|[^a-z0-9])"),
        rule(Brand::Kimi, r"(?i)(?:^|[^a-z0-9])(moonshot|moonshotai)(?:$|[^a-z0-9])|(月之暗面)"),
        rule(Brand::Meta, r"(?i)(?:^|[^a-z0-9])(meta)(?:$|[^a-z0-9])"),
        rule(Brand::Cognition, r"(?i)(?:^|[^a-z0-9])(cognition)(?:$|[^a-z0-9])"),
        rule(Brand::Mistral, r"(?i)(?:^|[^a-z0-9])(mistralai)(?:$|[^a-z0-9])"),
        rule(Brand::Microsoft, r"(?i)(?:^|[^a-z0-9])(microsoft|azure)(?:$|[^a-z0-9])"),
        rule(Brand::Cohere, r"(?i)(?:^|[^a-z0-9])(cohere)(?:$|[^a-z0-9])"),
        rule(Brand::Minimax, r"(?i)(?:^|[^a-z0-9])(minimaxi)(?:$|[^a-z0-9])"),
        rule(Brand::Xiaomi, r"(?i)(?:^|[^a-z0-9])(xiaomi)(?:$|[^a-z0-9])"),
        rule(Brand::Doubao, r"(?i)(?:^|[^a-z0-9])(bytedance)(?:$|[^a-z0-9])|(字节)"),
        rule(Brand::Yi, r"(?i)(?:^|[^a-z0-9])(zeroone|01[.-]ai)(?:$|[^a-z0-9])|(零一万物)"),
        rule(Brand::Stepfun, r"(?i)(?:^|[^a-z0-9])(stepfun)(?:$|[^a-z0-9])|(阶跃星辰)"),
        rule(Brand::Nvidia, r"(?i)(?:^|[^a-z0-9])(nvidia)(?:$|[^a-z0-9])"),
        rule(Brand::Nova, r"(?i)(?:^|[^a-z0-9])(amazon|aws|bedrock)(?:$|[^a-z0-9])"),
        rule(Brand::Perplexity, r"(?i)(?:^|[^a-z0-9])(perplexity)(?:$|[^a-z0-9])"),
        rule(Brand::Hunyuan, r"(?i)(?:^|[^a-z0-9])(tencent)(?:$|[^a-z0-9])"),
        rule(Brand::Ernie, r"(?i)(?:^|[^a-z0-9])(baidu)(?:$|[^a-z0-9])"),
        rule(Brand::Huggingface, r"(?i)(?:^|[^a-z0-9])(huggingface|hugging face|huggingfaceh4)(?:$|[^a-z0-9])"),
        rule(Brand::Longcat, r"(?i)(?:^|[^a-z0-9])(meituan)(?:$|[^a-z0-9])"),
        // Only as a vendor: Reflection-70B is a fine-tune by someone else.
        rule(Brand::Reflection, r"(?i)^(reflection)(?:/|$)"),
        rule(Brand::Subquadratic, r"(?i)(?:^|[^a-z0-9])(subquadratic|subq)(?:$|[^a-z0-9])"),
    ]
});

fn match_earliest(input: &str, rules: &[Rule]) -> Option<Brand> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut best: Option<(usize, Brand)> = None;
    for rule in rules {
        let Some(captures) = rule.pattern.captures(trimmed) else {
            continue;
        };
        let start = captures.iter().skip(1).flatten().map(|m| m.start()).min()?;
        if best.is_none_or(|(best_start, _)| start < best_start) {
            best = Some((start, rule.brand));
        }
    }
    best.map(|(_, brand)| brand)
}

fn match_text(input: &str) -> Option<Brand> {
    match_earliest(input, &MODEL_FAMILY_RULES).or_else(|| match_earliest(input, &VENDOR_RULES))
}

/// Direct single-vendor API host fallback. Multi-maker gateways (OpenRouter, Groq, Together,
/// Vercel, localhost, etc.) return `None` so custom models on a gateway never wear a wrong logo.
fn host_brand(base_url: &str) -> Option<Brand> {
    let trimmed = base_url.trim();
    if trimmed.is_empty() {
        return None;
    }
    let without_scheme = trimmed.split_once("://").map_or(trimmed, |(_, rest)| rest);
    let authority = without_scheme.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority.rsplit_once('@').map_or(authority, |(_, host)| host);
    let host = host_port.split(':').next().unwrap_or("").to_ascii_lowercase();
    match host.as_str() {
        "api.anthropic.com" => Some(Brand::Claude),
        "api.openai.com" => Some(Brand::Openai),
        "generativelanguage.googleapis.com" => Some(Brand::Gemini),
        "api.deepseek.com" => Some(Brand::Deepseek),
        "api.mistral.ai" | "codestral.mistral.ai" => Some(Brand::Mistral),
        "api.x.ai" => Some(Brand::Grok),
        "api.z.ai" | "open.bigmodel.cn" => Some(Brand::Glm),
        "api.moonshot.cn" | "api.moonshot.ai" => Some(Brand::Kimi),
        "dashscope.aliyuncs.com" | "dashscope-intl.aliyuncs.com" => Some(Brand::Qwen),
        "api.cohere.com" | "api.cohere.ai" => Some(Brand::Cohere),
        "api.perplexity.ai" => Some(Brand::Perplexity),
        "api.minimax.chat" | "api.minimaxi.chat" | "api.minimax.io" => Some(Brand::Minimax),
        "api.stepfun.com" => Some(Brand::Stepfun),
        "api.lingyiwanwu.com" => Some(Brand::Yi),
        "api.subq.ai" => Some(Brand::Subquadratic),
        _ => None,
    }
}

/// The logo for a model known only by its name or id, however a tool wrote it down.
///
/// The model's own family comes before the vendor in front of it, so "google/gemma-3-27b" is
/// Gemma, and a fine-tune on another maker's host is still that maker's model.
pub fn for_model(name: &str) -> Option<Brand> {
    match_text(name)
}

/// The logo for a model on a connection, for an app that knows both.
///
/// Priority:
/// 1. Model-family keywords in `model_name`, then `model_id` (earliest occurrence wins).
/// 2. Vendor / maker keywords in `model_name`, then `model_id`.
/// 3. Direct single-vendor API host in `base_url`.
/// 4. Connection name (family, then vendor).
pub fn resolve(model_id: &str, model_name: Option<&str>, connection_name: &str, base_url: &str) -> Option<Brand> {
    let name = model_name.map(str::trim).filter(|name| !name.is_empty());
    if let Some(brand) = name.and_then(|name| match_earliest(name, &MODEL_FAMILY_RULES)) {
        return Some(brand);
    }
    if let Some(brand) = match_earliest(model_id, &MODEL_FAMILY_RULES) {
        return Some(brand);
    }
    if let Some(brand) = name.and_then(|name| match_earliest(name, &VENDOR_RULES)) {
        return Some(brand);
    }
    if let Some(brand) = match_earliest(model_id, &VENDOR_RULES) {
        return Some(brand);
    }
    host_brand(base_url).or_else(|| match_text(connection_name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_godot_bench_cases() {
        let cases: &[(&str, &str, Brand)] = &[
            ("GLM 5.3", "", Brand::Glm),
            ("GLM 5.3", "Other", Brand::Glm),
            ("Gemini 3 Flash", "", Brand::Gemini),
            ("Gemini 3.1 Pro", "Google", Brand::Gemini),
            ("Gemma 3 27B", "Google", Brand::Gemma),
            ("Claude Opus 5", "Anthropic", Brand::Claude),
            ("Claude Sonnet 5.5", "", Brand::Claude),
            ("GPT-5.6", "OpenAI", Brand::Openai),
            ("o3-mini", "", Brand::Openai),
            ("DeepSeek V4", "DeepSeek", Brand::Deepseek),
            ("Qwen 3.5 Max", "Qwen", Brand::Qwen),
            ("Grok 5", "xAI", Brand::Grok),
            ("Llama 5 405B", "Meta", Brand::Meta),
            ("SWE-1.5", "Cognition AI", Brand::Cognition),
            ("SWE-1.5 Pro", "", Brand::Cognition),
            ("Custom Fine-Tune", "Cognition AI", Brand::Cognition),
            ("MiMo-VL-7B", "Xiaomi", Brand::Xiaomi),
            ("Custom Fine-Tune", "Xiaomi", Brand::Xiaomi),
            ("Mistral Large 3", "Mistral", Brand::Mistral),
            ("Kimi K3 (智谱 reasoning · 1M context)", "Moonshot", Brand::Kimi),
            ("Google Gemma 3 27B", "Google", Brand::Gemma),
            ("Phi-4", "Microsoft", Brand::Microsoft),
            ("Custom Fine-Tune", "OpenAI", Brand::Openai),
            ("Custom Fine-Tune", "Z.ai", Brand::Glm),
            ("Custom Fine-Tune", "Anthropic", Brand::Claude),
        ];
        for &(model, vendor, expected) in cases {
            assert_eq!(resolve(model, None, vendor, ""), Some(expected), "model={model:?} vendor={vendor:?}");
        }
    }

    #[test]
    fn resolves_wackcode_model_ids_and_hosts() {
        // Model IDs on gateways or generic connections resolve by model family/slug first.
        assert_eq!(resolve("z-ai/glm-5.3", Some("GLM-5.3-Flash"), "Testing", "https://openrouter.ai/api/v1"), Some(Brand::Glm));
        assert_eq!(resolve("qwen/qwen3-coder-30b", None, "Local", "http://localhost:1234/v1"), Some(Brand::Qwen));
        assert_eq!(resolve("qwen3-coder-30b", None, "Local", "http://localhost:1234/v1"), Some(Brand::Qwen));
        assert_eq!(resolve("deepseek-ai/DeepSeek-V4.1-Flash", None, "Testing", "https://openrouter.ai/api/v1"), Some(Brand::Deepseek));
        assert_eq!(resolve("google/gemma-3-27b", None, "OpenRouter", "https://openrouter.ai/api/v1"), Some(Brand::Gemma));
        assert_eq!(resolve("claude_3_5_sonnet", None, "Work", ""), Some(Brand::Claude));
        assert_eq!(resolve("x-ai/grok-4", None, "OpenRouter", "https://openrouter.ai/api/v1"), Some(Brand::Grok));
        assert_eq!(resolve("moonshotai/kimi-k2", None, "OpenRouter", ""), Some(Brand::Kimi));
        assert_eq!(resolve("mistralai/devstral-2", None, "OpenRouter", ""), Some(Brand::Mistral));
        assert_eq!(resolve("01-ai/yi-lightning", None, "OpenRouter", ""), Some(Brand::Yi));
        assert_eq!(resolve("stepfun/step-3", None, "OpenRouter", ""), Some(Brand::Stepfun));
        assert_eq!(resolve("amazon/nova-pro", None, "OpenRouter", ""), Some(Brand::Nova));
        assert_eq!(resolve("perplexity/sonar-pro", None, "OpenRouter", ""), Some(Brand::Perplexity));
        assert_eq!(resolve("cohere/command-a", None, "OpenRouter", ""), Some(Brand::Cohere));
        assert_eq!(resolve("tencent/hunyuan-t1", None, "OpenRouter", ""), Some(Brand::Hunyuan));
        assert_eq!(resolve("baidu/ernie-4.5", None, "OpenRouter", ""), Some(Brand::Ernie));
        assert_eq!(resolve("nvidia/nemotron-70b", None, "OpenRouter", ""), Some(Brand::Nvidia));
        assert_eq!(resolve("bytedance/seed-coder", None, "OpenRouter", ""), Some(Brand::Doubao));
        assert_eq!(resolve("minimax/minimax-m1", None, "OpenRouter", ""), Some(Brand::Minimax));
        assert_eq!(resolve("huggingface/smollm3", None, "OpenRouter", ""), Some(Brand::Huggingface));
        assert_eq!(resolve("amazon-ergo-1.0", None, "Amazon Bedrock", ""), Some(Brand::Ergo));
        assert_eq!(resolve("bedrock/us.amazon.ergo-1.0", None, "Amazon Bedrock", ""), Some(Brand::Ergo));
        assert_eq!(resolve("bedrock/anthropic.claude-opus-5-5-v1:0", None, "Amazon Bedrock", ""), Some(Brand::Claude));
        assert_eq!(resolve("subq-savant-1.4", None, "OpenRouter", "https://openrouter.ai/api/v1"), Some(Brand::Subquadratic));
        assert_eq!(resolve("subquadratic/subq-savant-1.4", None, "OpenRouter", ""), Some(Brand::Subquadratic));

        // Direct provider hosts resolve even for unknown preview model IDs.
        assert_eq!(resolve("internal-preview-v2", None, "Work", "https://api.anthropic.com"), Some(Brand::Claude));
        assert_eq!(resolve("internal-preview-v2", None, "Work", "https://api.openai.com/v1"), Some(Brand::Openai));
        assert_eq!(resolve("internal-preview-v2", None, "Work", "https://api.x.ai/v1"), Some(Brand::Grok));
        assert_eq!(resolve("internal-preview-v2", None, "Work", "https://api.subq.ai/v1"), Some(Brand::Subquadratic));

        // Gateways and unknown custom models return None (nothing drawn).
        assert_eq!(resolve("custom-finetune", None, "OpenRouter", "https://openrouter.ai/api/v1"), None);
        assert_eq!(resolve("Lab Test Model", None, "Test Lab", ""), None);
        assert_eq!(resolve("SWE-bench Verified", None, "Test Lab", ""), None);
        assert_eq!(resolve("o300-custom", None, "Local", "http://localhost:1234/v1"), None);
        assert_eq!(resolve("yielding-model", None, "Local", ""), None);
        assert_eq!(resolve("", None, "", ""), None);
    }

    #[test]
    fn everyday_words_count_only_as_model_names() {
        for (name, brand) in [
            ("hy4:cloud", Brand::Hunyuan),
            ("hy-mt3-7b", Brand::Hunyuan),
            ("lyria-4", Brand::Gemini),
            ("coze-2-2-turbo-261215", Brand::Doubao),
            ("stepaudio-3-chat", Brand::Stepfun),
            ("mai-thinking-1", Brand::Microsoft),
            ("tencent/hy3-preview", Brand::Hunyuan),
            ("ergo:cloud", Brand::Ergo),
            ("amazon-ergo-1.0", Brand::Ergo),
            ("Amazon Ergo 1.0", Brand::Ergo),
            ("us.amazon.ergo-1.0", Brand::Ergo),
            ("ergo-1.0", Brand::Ergo),
            ("subq-savant-1.4", Brand::Subquadratic),
            ("subq-snap-1.3", Brand::Subquadratic),
            ("SubQ Savant 1.5", Brand::Subquadratic),
            ("step-5-preview-free", Brand::Stepfun),
            ("step-1o-turbo-vision", Brand::Stepfun),
            ("muse-spark-1.3-contributor-free", Brand::Meta),
            ("meta/muse-ember-1.1:free", Brand::Meta),
            ("seed-2.1-pro", Brand::Doubao),
            ("mai-code-2-flash", Brand::Microsoft),
            ("voxtral-small-latest", Brand::Mistral),
            ("longcat-2.5-preview-free", Brand::Longcat),
            ("beam:cloud", Brand::Reflection),
            ("reflection/beam-1.0-501b-a23b", Brand::Reflection),
            ("swe-2-max", Brand::Cognition),
            ("devin/claude-opus-5-5", Brand::Claude),
            ("zai-glm-5-3", Brand::Glm),
        ] {
            assert_eq!(for_model(name), Some(brand), "{name}");
        }
        for name in ["ox-alpha", "cat-jam-free", "compactor", "ergonomic-7b", "my-ergo-1", "cogito-ergo", "savant-1.4", "subquery-7b", "beam-search", "reflection-70b", "muse", "bemuse-spark", "seed-data", "first-step-5", "shy4", "mail-code", "lyria", "tale-of-lyria-2", "coze", "shy-mt2", "cosmos-7b", ""] {
            assert_eq!(for_model(name), None, "{name}");
        }
    }

    /// Every model in the built-in catalogue whose maker has a logo gets it from its bare id alone,
    /// which is all many tools record. When a refreshed catalogue fails this, a maker has started a
    /// new line: teach the rules its name, or list it here with the reason.
    #[test]
    fn the_catalogues_models_are_known_without_their_makers() {
        // Named for what they do, not who made them.
        const UNKNOWN: &[&str] =
            &["baidu/unlimited-svg", "google/deep-research-max-preview-04-2026", "google/deep-research-preview-04-2026"];
        let mut checked = 0;
        let mut wrong = Vec::new();
        for model in &wackcore_catalog::bundled_all().models {
            let Some((maker, id)) = model.id.split_once('/') else { continue };
            let Some(brand) = match_text(maker) else { continue };
            checked += 1;
            match for_model(id) {
                None if UNKNOWN.contains(&model.id.as_str()) => {}
                Some(Brand::Gemma) if brand == Brand::Gemini => {}
                // Amazon's Ergo has a mark of its own.
                Some(Brand::Ergo) if brand == Brand::Nova => {}
                // NVIDIA names its versions of other makers' open models after both.
                Some(_) if brand == Brand::Nvidia => {}
                Some(found) if found == brand => {}
                found => wrong.push(format!("{} ({brand:?}) gets {found:?}", model.id)),
            }
        }
        assert!(wrong.is_empty(), "{} names the rules don't know:\n{}", wrong.len(), wrong.join("\n"));
        assert!(checked > 300, "only {checked} models had a maker with a logo");
    }
}
