//! Logos for models and the companies that make them, and which one a model wears.
//!
//! ```
//! use wackcore_logos::{Brand, Ground, for_model};
//!
//! let brand = for_model("anthropic/claude-opus-5.5-high").unwrap();
//! assert_eq!(brand, Brand::Claude);
//! assert!(brand.svg(Ground::Dark).starts_with("<svg "));
//! assert_eq!(for_model("my-own-finetune"), None);
//! ```
//!
//! - **SVG text, nothing else.** Every logo is built in as a complete `<svg>` with a square view
//!   box, for the app to draw however it draws SVG. This crate knows no GUI framework.
//! - **Full colour, except the ink ones.** Marks that are plain black or white in their maker's
//!   own use ([`Brand::is_ink`]) are drawn in `currentColor`, so they take the app's text colour.
//!   Kimi, Yi and LongCat mix a neutral with a colour, and have a version for each [`Ground`].
//! - **No guesses.** A name that says nothing about its maker gives `None`. What to show then is
//!   the app's choice.
//!
//! Most of the drawings are from [Lobe Icons](https://github.com/lobehub/lobe-icons), whose MIT
//! licence ([`LICENSE`]) an app has to ship with them; `logos/SOURCES.md` has the rest. The logos
//! themselves are trademarks of their owners. They are here to say whose model something is, not
//! to suggest that anyone endorses the app showing them.

mod names;

pub use names::{for_model, resolve};

/// The licence of the drawings from Lobe Icons, which an app that shows them has to include.
pub const LICENSE: &str = include_str!("../LICENSE.lobe-icons");

/// What a logo is drawn on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ground {
    Light,
    Dark,
}

/// Who makes a model, or the model line where that has a mark of its own (Gemini, Gemma, Kimi).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Brand {
    Claude,
    Gemini,
    Gemma,
    Openai,
    Glm,
    Deepseek,
    Qwen,
    Grok,
    Kimi,
    Meta,
    Cognition,
    Mistral,
    Microsoft,
    Cohere,
    Minimax,
    Xiaomi,
    Doubao,
    Yi,
    Stepfun,
    Nvidia,
    Nova,
    Perplexity,
    Hunyuan,
    Ernie,
    Huggingface,
    Longcat,
    Reflection,
    Ergo,
    Subquadratic,
}

impl Brand {
    /// Every supported brand, in display order.
    pub const ALL: [Brand; 29] = [
        Brand::Claude,
        Brand::Gemini,
        Brand::Gemma,
        Brand::Openai,
        Brand::Glm,
        Brand::Deepseek,
        Brand::Qwen,
        Brand::Grok,
        Brand::Kimi,
        Brand::Meta,
        Brand::Cognition,
        Brand::Mistral,
        Brand::Microsoft,
        Brand::Cohere,
        Brand::Minimax,
        Brand::Xiaomi,
        Brand::Doubao,
        Brand::Yi,
        Brand::Stepfun,
        Brand::Nvidia,
        Brand::Nova,
        Brand::Perplexity,
        Brand::Hunyuan,
        Brand::Ernie,
        Brand::Huggingface,
        Brand::Longcat,
        Brand::Reflection,
        Brand::Ergo,
        Brand::Subquadratic,
    ];

    /// Its name, as its maker writes it.
    pub fn name(self) -> &'static str {
        match self {
            Brand::Claude => "Claude",
            Brand::Gemini => "Gemini",
            Brand::Gemma => "Gemma",
            Brand::Openai => "OpenAI",
            Brand::Glm => "GLM",
            Brand::Deepseek => "DeepSeek",
            Brand::Qwen => "Qwen",
            Brand::Grok => "Grok",
            Brand::Kimi => "Kimi",
            Brand::Meta => "Meta",
            Brand::Cognition => "Cognition",
            Brand::Mistral => "Mistral",
            Brand::Microsoft => "Microsoft",
            Brand::Cohere => "Cohere",
            Brand::Minimax => "MiniMax",
            Brand::Xiaomi => "Xiaomi",
            Brand::Doubao => "Doubao",
            Brand::Yi => "Yi",
            Brand::Stepfun => "StepFun",
            Brand::Nvidia => "NVIDIA",
            Brand::Nova => "Nova",
            Brand::Perplexity => "Perplexity",
            Brand::Hunyuan => "Hunyuan",
            Brand::Ernie => "ERNIE",
            Brand::Huggingface => "Hugging Face",
            Brand::Longcat => "LongCat",
            Brand::Reflection => "Reflection",
            Brand::Ergo => "Ergo",
            Brand::Subquadratic => "Subquadratic",
        }
    }

    /// The logo, to be drawn on `ground`.
    pub fn svg(self, ground: Ground) -> &'static str {
        match self {
            Brand::Claude => include_str!("../logos/claude.svg"),
            Brand::Gemini => include_str!("../logos/gemini.svg"),
            Brand::Gemma => include_str!("../logos/gemma.svg"),
            Brand::Openai => include_str!("../logos/openai.svg"),
            Brand::Glm => include_str!("../logos/glm.svg"),
            Brand::Deepseek => include_str!("../logos/deepseek.svg"),
            Brand::Qwen => include_str!("../logos/qwen.svg"),
            Brand::Grok => include_str!("../logos/grok.svg"),
            Brand::Kimi => match ground {
                Ground::Light => include_str!("../logos/kimi-light.svg"),
                Ground::Dark => include_str!("../logos/kimi-dark.svg"),
            },
            Brand::Meta => include_str!("../logos/meta.svg"),
            Brand::Cognition => include_str!("../logos/cognition.svg"),
            Brand::Mistral => include_str!("../logos/mistral.svg"),
            Brand::Microsoft => include_str!("../logos/microsoft.svg"),
            Brand::Cohere => include_str!("../logos/cohere.svg"),
            Brand::Minimax => include_str!("../logos/minimax.svg"),
            Brand::Xiaomi => include_str!("../logos/xiaomi.svg"),
            Brand::Doubao => include_str!("../logos/doubao.svg"),
            Brand::Yi => match ground {
                Ground::Light => include_str!("../logos/yi-light.svg"),
                Ground::Dark => include_str!("../logos/yi-dark.svg"),
            },
            Brand::Stepfun => include_str!("../logos/stepfun.svg"),
            Brand::Nvidia => include_str!("../logos/nvidia.svg"),
            Brand::Nova => include_str!("../logos/nova.svg"),
            Brand::Perplexity => include_str!("../logos/perplexity.svg"),
            Brand::Hunyuan => include_str!("../logos/hunyuan.svg"),
            Brand::Ernie => include_str!("../logos/ernie.svg"),
            Brand::Huggingface => include_str!("../logos/huggingface.svg"),
            Brand::Longcat => match ground {
                Ground::Light => include_str!("../logos/longcat-light.svg"),
                Ground::Dark => include_str!("../logos/longcat-dark.svg"),
            },
            Brand::Reflection => include_str!("../logos/reflection.svg"),
            Brand::Ergo => include_str!("../logos/ergo.svg"),
            Brand::Subquadratic => include_str!("../logos/subquadratic.svg"),
        }
    }

    /// Its logo is one plain shape in `currentColor`, to be drawn in the app's text colour.
    pub fn is_ink(self) -> bool {
        matches!(self, Brand::Grok | Brand::Cognition | Brand::Reflection)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_brand_has_a_whole_square_svg() {
        for brand in Brand::ALL {
            for ground in [Ground::Light, Ground::Dark] {
                let svg = brand.svg(ground);
                let name = brand.name();
                assert!(svg.starts_with("<svg ") && svg.trim_end().ends_with("</svg>"), "{name}");
                let view_box = svg.split("viewBox=\"").nth(1).and_then(|rest| rest.split('"').next()).unwrap_or_else(|| panic!("{name} has no viewBox"));
                let sides: Vec<&str> = view_box.split(' ').collect();
                assert!(sides.len() == 4 && sides[2] == sides[3], "{name} isn't square: {view_box}");
                for jsx in ["stopColor", "stopOpacity", "fillRule", "var("] {
                    assert!(!svg.contains(jsx), "{jsx} in {name}");
                }
            }
        }
    }

    /// An ink logo is all `currentColor`; any other names every colour, or an app that can't
    /// tint it would draw part of it black.
    #[test]
    fn only_ink_logos_leave_the_colour_to_the_app() {
        for brand in Brand::ALL {
            for ground in [Ground::Light, Ground::Dark] {
                let svg = brand.svg(ground);
                assert_eq!(svg.contains("currentColor"), brand.is_ink(), "{}", brand.name());
                assert!(!brand.is_ink() || !svg.contains("=\"#"), "{} names a colour", brand.name());
            }
        }
    }
}
