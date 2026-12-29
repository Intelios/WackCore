//! The model catalogue: what is known about models (context window, max output, reasoning efforts,
//! and whether they read pictures, call tools and take a temperature), so nobody has to type it in.
//!
//! ```
//! use wackcore_catalog::bundled;
//!
//! let found = bundled().lookup("claude-opus-5-5", "https://api.anthropic.com").unwrap();
//! assert_eq!(found.listing.context, Some(1_000_000));
//! ```
//!
//! - **Where it comes from.** [models.dev](https://models.dev)'s feed, slimmed by [`import`] to
//!   only those facts. A snapshot ships inside the crate (`data/models.json`, read lazily by
//!   [`bundled`]), so it works offline and never breaks. An app can [`download`] the feed, import
//!   it and keep the newer copy wherever it keeps things ([`Catalog::to_json`],
//!   [`Catalog::parse`]). `cargo catalog` regenerates the snapshot with the same importer.
//! - **Lenient on purpose.** A bad value is unknown, a bad entry is skipped and counted, and only
//!   a feed with nothing usable in it is refused: one odd value must never stop every refresh.
//!   Nothing is read that is not used.
//! - **Facts, never destinations.** A provider's `api` address and the code-owned `hosts` hints
//!   only rank suggestions for the address the user typed. Nothing here is ever contacted except
//!   the feed itself, by [`download`], when the app asks. An app with an HTTP client of its own
//!   can leave the `download` feature out and fetch [`SOURCE`] itself.
//! - **Models that can't call tools** are no use to an agent, so [`bundled`] and [`import`] leave
//!   them out. [`bundled_all`] and [`import_all`] have them, for an app that only talks.
//! - **Prices.** A [`Listing`] has what its own provider charges today. What a model costs at its
//!   maker's, and what it did before, is a list of its own, in [`prices`].

use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};

#[cfg(feature = "download")]
mod download;
mod hosts;
mod import;
pub mod prices;
mod search;

#[cfg(feature = "download")]
pub use download::{Limits, download};
pub use import::{Imported, import, import_all};
pub use search::{Match, SUGGESTIONS, Suggestion};
pub use wackcore_identity::AppIdentity;

/// The feed, and the only address this crate ever contacts.
pub const SOURCE: &str = "https://models.dev/catalog.json";
/// The version of the slim format below. A copy with another version is not read.
pub const VERSION: u32 = 1;

/// The licence of models.dev's data. An app built with the snapshot has to ship this text with it.
pub const DATA_LICENSE: &str = include_str!("../data/LICENSE.models.dev");

/// The snapshot built into the crate.
const BUNDLED: &str = include_str!("../data/models.json");

/// A reasoning effort a model accepts, low to high. `Off` is "can run without reasoning".
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Level {
    Off,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

/// What the catalogue knows, in the slim form an app keeps.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Catalog {
    pub version: u32,
    pub source: String,
    /// When the feed was read, in milliseconds since 1970.
    pub captured: u64,
    /// Each host and the models it serves, under its own ids.
    pub providers: Vec<Provider>,
    /// The makers' own records ("anthropic/claude-opus-5-5"), for addresses no provider matches.
    pub models: Vec<Listing>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Provider {
    pub id: String,
    pub name: String,
    /// The provider's API address as models.dev gives it: used only to match the user's address.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api: Option<String>,
    pub models: Vec<Listing>,
}

/// One model as one provider (or its maker) lists it. Every fact is optional: unknown stays
/// unknown, and filling a row leaves an unknown field as the user had it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Listing {
    pub id: String,
    pub name: String,
    /// The maker's record this listing is a host's copy of ("anthropic/claude-opus-5-5").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical: Option<String>,
    /// The context window, in tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<u64>,
    /// The most it writes in one reply, in tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<u64>,
    /// It can reason at all.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasons: Option<bool>,
    /// The efforts it accepts, low to high. `None` when it reasons but nobody says how.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub efforts: Option<Vec<Level>>,
    /// Its reasoning can be turned off, and that is all anybody says about it: `efforts` is
    /// `None`. A model with efforts that can run without has [`Level::Off`] among them.
    #[serde(default, skip_serializing_if = "is_false")]
    pub switches: bool,
    /// The efforts are the maker's own, borrowed for a host that doesn't list its own: that host
    /// may refuse some.
    #[serde(default, skip_serializing_if = "is_false")]
    pub guessed: bool,
    /// It reads pictures.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision: Option<bool>,
    /// It takes no temperature, nor as a rule the other sampling settings.
    #[serde(default, skip_serializing_if = "is_false")]
    pub no_temperature: bool,
    /// It can't call tools. Only [`bundled_all`] and [`import_all`] have such a model.
    #[serde(default, skip_serializing_if = "is_false")]
    pub no_tools: bool,
    /// Its provider marks it deprecated; it ranks below the others.
    #[serde(default, skip_serializing_if = "is_false")]
    pub deprecated: bool,
    /// When it came out ("2026-11-09"): among equally good matches, the newest comes first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub released: Option<String>,
    /// What this provider charges for it, in US dollars per million tokens. The feed has zero both
    /// for a free model and for one that a subscription pays for, so those are unknown here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub price: Option<prices::Price>,
}

fn is_false(value: &bool) -> bool {
    !*value
}

impl Catalog {
    /// Reads a catalogue in the slim form. `None` for anything else, a different version included.
    pub fn parse(text: &str) -> Option<Self> {
        serde_json::from_str::<Catalog>(text).ok().filter(|catalog| catalog.version == VERSION)
    }

    /// Every model listing, providers' and makers'.
    pub fn listings(&self) -> impl Iterator<Item = &Listing> {
        self.providers.iter().flat_map(|provider| provider.models.iter()).chain(self.models.iter())
    }

    /// Without the models that can't call tools.
    pub fn calling_tools(mut self) -> Self {
        for provider in &mut self.providers {
            provider.models.retain(|listing| !listing.no_tools);
        }
        self.models.retain(|listing| !listing.no_tools);
        self
    }

    /// How many models it knows: the makers' records, plus listings no maker's record covers.
    pub fn model_count(&self) -> usize {
        self.models.len() + self.providers.iter().flat_map(|provider| &provider.models).filter(|listing| listing.canonical.is_none()).count()
    }

    /// How many makers' models this catalogue has that `older` lacked.
    pub fn count_new(&self, older: &Catalog) -> usize {
        let known: std::collections::HashSet<&str> = older.models.iter().map(|model| model.id.as_str()).collect();
        self.models.iter().filter(|model| !known.contains(model.id.as_str())).count()
    }

    /// The catalogue as the app stores it: one listing per line, so a snapshot's diff shows
    /// which models changed.
    pub fn to_json(&self) -> String {
        let line = |listing: &Listing| serde_json::to_string(listing).unwrap_or_default();
        let mut out = format!(
            "{{\"version\":{},\"source\":{},\"captured\":{},\n\"providers\":[\n",
            self.version,
            serde_json::to_string(&self.source).unwrap_or_default(),
            self.captured
        );
        for (index, provider) in self.providers.iter().enumerate() {
            let head = serde_json::json!({ "id": provider.id, "name": provider.name });
            let mut head = serde_json::to_string(&head).unwrap_or_default();
            head.pop();
            out.push_str(&head);
            if let Some(api) = &provider.api {
                out.push_str(&format!(",\"api\":{}", serde_json::to_string(api).unwrap_or_default()));
            }
            out.push_str(",\"models\":[\n");
            let models: Vec<String> = provider.models.iter().map(line).collect();
            out.push_str(&models.join(",\n"));
            out.push_str(if index + 1 == self.providers.len() { "\n]}\n" } else { "\n]},\n" });
        }
        out.push_str("],\n\"models\":[\n");
        let models: Vec<String> = self.models.iter().map(line).collect();
        out.push_str(&models.join(",\n"));
        out.push_str("\n]}\n");
        out
    }
}

/// The snapshot built into the app, read the first time it is asked for. A snapshot that fails
/// to read gives an empty catalogue rather than a crash; a test keeps that from shipping.
///
/// These are the models that can call tools. [`bundled_all`] has every one.
pub fn bundled() -> Arc<Catalog> {
    static BUNDLE: OnceLock<Arc<Catalog>> = OnceLock::new();
    BUNDLE.get_or_init(|| Arc::new(snapshot().calling_tools())).clone()
}

/// [`bundled`] with the models that can't call tools as well, marked ([`Listing::no_tools`]).
pub fn bundled_all() -> Arc<Catalog> {
    static BUNDLE: OnceLock<Arc<Catalog>> = OnceLock::new();
    BUNDLE.get_or_init(|| Arc::new(snapshot())).clone()
}

fn snapshot() -> Catalog {
    Catalog::parse(BUNDLED).unwrap_or_default()
}

/// The app this crate's own tests speak as.
#[cfg(test)]
pub(crate) fn test_app() -> AppIdentity {
    AppIdentity::new("WackCode", "3.3.0")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bundled_snapshot_reads_and_is_sane() {
        let catalog = Catalog::parse(BUNDLED).expect("data/models.json must parse: run `cargo catalog`");
        assert_eq!(catalog.version, VERSION);
        assert_eq!(catalog.source, SOURCE);
        assert!(catalog.captured > 1_700_000_000_000, "captured is in milliseconds");
        assert!(catalog.models.len() > 300, "{} makers' models", catalog.models.len());
        assert!(catalog.providers.len() > 50, "{} providers", catalog.providers.len());
        for listing in catalog.listings() {
            assert!(!listing.id.trim().is_empty() && !listing.name.trim().is_empty());
            for limit in [listing.context, listing.output].into_iter().flatten() {
                assert!((1..=1_000_000_000).contains(&limit), "{}: {limit}", listing.id);
            }
            if let Some(efforts) = &listing.efforts {
                assert!(efforts.iter().any(|level| *level != Level::Off), "{}: efforts above Off", listing.id);
                assert!(efforts.windows(2).all(|pair| pair[0] < pair[1]), "{}: sorted", listing.id);
                assert!(!listing.switches, "{}: Off is an effort", listing.id);
            }
        }
        assert!(bundled().providers.iter().any(|provider| provider.id == "anthropic"));
    }

    #[test]
    fn a_model_without_tools_is_only_in_the_whole_snapshot() {
        let (agents, everyone) = (bundled(), bundled_all());
        assert!(agents.listings().all(|listing| !listing.no_tools));
        assert!(everyone.listings().any(|listing| listing.no_tools));
        // An old favourite for stories, and never one for tools.
        let address = "https://openrouter.ai/api/v1";
        let found = everyone.lookup("gryphe/mythomax-l2-13b", address).unwrap();
        assert!(found.listing.no_tools && found.listing.context.is_some());
        assert_eq!(agents.lookup("gryphe/mythomax-l2-13b", address), None);
    }

    #[test]
    fn the_stored_form_reads_back_exactly() {
        let catalog = Catalog {
            version: VERSION,
            source: SOURCE.into(),
            captured: 1_764_000_000_000,
            providers: vec![
                Provider {
                    id: "a".into(),
                    name: "A \"quoted\"".into(),
                    api: Some("https://a.example/v1".into()),
                    models: vec![
                        Listing { id: "m1".into(), name: "M1".into(), context: Some(200_000), switches: true, no_tools: true, ..Listing::default() },
                        Listing {
                            id: "m2".into(),
                            name: "M2".into(),
                            reasons: Some(true),
                            efforts: Some(vec![Level::Low, Level::High]),
                            guessed: true,
                            vision: Some(false),
                            no_temperature: true,
                            deprecated: true,
                            ..Listing::default()
                        },
                    ],
                },
                Provider { id: "b".into(), name: "B".into(), api: None, models: vec![] },
            ],
            models: vec![Listing { id: "lab/m1".into(), name: "M1".into(), ..Listing::default() }],
        };
        let text = catalog.to_json();
        assert!(text.lines().count() > 6, "one listing per line");
        assert_eq!(Catalog::parse(&text), Some(catalog.clone()));
        let other = Catalog { version: 2, ..catalog };
        assert_eq!(Catalog::parse(&serde_json::to_string(&other).unwrap()), None, "another version is not read");
    }

    #[test]
    fn new_models_are_counted_by_the_makers_ids() {
        let model = |id: &str| Listing { id: id.into(), name: id.into(), ..Listing::default() };
        let old = Catalog { models: vec![model("a/1"), model("a/2")], ..Catalog::default() };
        let new = Catalog { models: vec![model("a/1"), model("a/2"), model("b/3")], ..Catalog::default() };
        assert_eq!(new.count_new(&old), 1);
        assert_eq!(old.count_new(&new), 0);
    }
}
