//! What models cost: list prices from models.dev's feed, by the names models go by, with the
//! prices they had before.
//!
//! ```
//! use wackcore_catalog::prices::{self, forms};
//!
//! let list = prices::bundled();
//! let opus = forms("anthropic/claude-opus-5.5-high").iter().find_map(|name| list.get(name)).unwrap();
//! assert_eq!(opus.now.rates.input, 4.0);
//! ```
//!
//! - **List prices, not bills.** A price is what the model's maker charges on its own API, in US
//!   dollars per million tokens. Where a maker sells no API of its own, it is the price most hosts
//!   agree on, and where they don't agree there is none. Many hosts resell other makers' models
//!   at prices of their own: those only teach this list how a name is spelled.
//! - **Unknown is not free.** A model nobody prices isn't in the list, and a host's free tier
//!   ($0) says nothing about what the model costs.
//! - **Prices are dated.** [`Prices::carry`] keeps what an older list said: calls made before a
//!   change keep the price they ran at, and a model the feed drops keeps its last one.
//! - **Open or closed.** The list also says whose weights can be downloaded
//!   ([`Prices::open_weights`]), priced or not. A model nobody speaks for is unknown, not closed.
//! - **Separate from the [`Catalog`](crate::Catalog).** That lists models an agent can use. This
//!   also covers models without tool support, and is small enough to keep in an app's own storage
//!   ([`Prices::to_json`], [`Prices::parse`]).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};
use serde_json::{Value, value::RawValue};

use crate::AppIdentity;

/// The version of the format below. A copy with another version is not read.
pub const VERSION: u32 = 1;

/// A price that stood for less than this was a mistake or a launch day's guess: the next one
/// replaces it instead of following it.
pub const SETTLES_AFTER_MS: u64 = 14 * 86_400_000;

/// The list built into the crate.
const BUNDLED: &str = include_str!("../data/prices.json");

/// The largest price believed, in dollars per million tokens.
const MAX_RATE: f64 = 10_000.0;

/// The provider a maker sells its models through, where it goes by another id there.
const SELLS_AS: &[(&str, &str)] = &[
    ("amazon", "amazon-bedrock"),
    ("arcee-ai", "arcee"),
    ("meituan", "longcat"),
    ("stepfun", "stepfun-ai"),
    ("subquadratic", "subq"),
    ("tencent", "tencent-tokenhub"),
    ("zhipuai", "zai"),
];

/// Dollars per million tokens. Reads and writes left out are not listed: what they cost then is
/// the app's call (most providers bill them as input).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Rates {
    pub input: f64,
    /// Reasoning included.
    pub output: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write: Option<f64>,
    /// Writes kept for an hour, where the provider charges more for them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_1h: Option<f64>,
}

/// What a whole request costs once its prompt is longer than `over` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Long {
    pub over: u64,
    #[serde(flatten)]
    pub rates: Rates,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Price {
    #[serde(flatten)]
    pub rates: Rates,
    /// Shortest first; empty for a model with one price.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub long: Vec<Long>,
}

impl Price {
    /// The rates for one request whose prompt is `tokens` long, cached tokens included.
    pub fn for_prompt(&self, tokens: u64) -> &Rates {
        self.long.iter().rev().find(|long| tokens > long.over).map_or(&self.rates, |long| &long.rates)
    }
}

/// A price that has ended.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Was {
    /// When, in milliseconds since 1970: calls before this ran at `price`.
    pub until: u64,
    #[serde(flatten)]
    pub price: Price,
}

/// What one name costs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Listed {
    #[serde(flatten)]
    pub now: Price,
    /// The models.dev provider whose price this is. `None` when it is what most hosts charge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
    /// When the model came out ("2026-11-09").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub released: Option<String>,
    /// Earlier prices, oldest first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub was: Vec<Was>,
}

impl Listed {
    /// The price at a moment, in milliseconds since 1970.
    pub fn at(&self, ms: u64) -> &Price {
        self.was.iter().find(|was| ms < was.until).map_or(&self.now, |was| &was.price)
    }

    /// Since when it has cost what it costs now, as far as anyone knows.
    fn since(&self) -> Option<u64> {
        self.was.last().map(|was| was.until).or_else(|| day_ms(self.released.as_deref()?))
    }
}

/// Every price known, under the names [`forms`] gives.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Prices {
    pub version: u32,
    /// When the feed was read, in milliseconds since 1970.
    pub captured: u64,
    pub names: BTreeMap<String, Listed>,
    /// Whether a model's weights are open, under the same names, for models without a price too.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub weights: BTreeMap<String, bool>,
}

impl Prices {
    /// Reads a list in the stored form. `None` for anything else, a different version included.
    pub fn parse(text: &str) -> Option<Self> {
        serde_json::from_str::<Prices>(text).ok().filter(|prices| prices.version == VERSION)
    }

    /// The list as an app stores it: a name to a line, so a snapshot's diff shows what changed.
    pub fn to_json(&self) -> String {
        fn lines<T: Serialize>(map: &BTreeMap<String, T>) -> String {
            let line = |(name, value): (&String, &T)| {
                format!("{}:{}", serde_json::to_string(name).unwrap_or_default(), serde_json::to_string(value).unwrap_or_default())
            };
            map.iter().map(line).collect::<Vec<_>>().join(",\n")
        }
        let weights = if self.weights.is_empty() { String::new() } else { format!(",\"weights\":{{\n{}\n}}", lines(&self.weights)) };
        format!("{{\"version\":{},\"captured\":{},\"names\":{{\n{}\n}}{weights}}}\n", self.version, self.captured, lines(&self.names))
    }

    /// The price under exactly this name, as [`forms`] spells it.
    pub fn get(&self, name: &str) -> Option<&Listed> {
        self.names.get(name)
    }

    /// Whether anyone can download this model's weights, by the closest of its [`forms`] the feed
    /// speaks for. `None` when it says nothing, or its makers' records disagree.
    pub fn open_weights(&self, name: &str) -> Option<bool> {
        forms(name).iter().find_map(|form| self.weights.get(form)).copied()
    }

    /// Takes over what an `older` list knew: the prices before the ones here, and names this one
    /// lacks. A change counts from when this list was read, the closest anyone knows, and a price
    /// that had stood for less than [`SETTLES_AFTER_MS`] is replaced instead. Whose weights are open
    /// has no history: what this list says stands.
    pub fn carry(&mut self, older: &Prices) {
        for (name, open) in &older.weights {
            self.weights.entry(name.clone()).or_insert(*open);
        }
        for (name, old) in &older.names {
            let Some(new) = self.names.get_mut(name) else {
                self.names.insert(name.clone(), old.clone());
                continue;
            };
            if new.now == old.now {
                if old.was.len() > new.was.len() {
                    new.was = old.was.clone();
                }
                continue;
            }
            // Two lists that both kept history: this one may know when the old price ended.
            if new.was.iter().any(|was| was.price == old.now) {
                continue;
            }
            let settled = old.since().is_none_or(|since| self.captured.saturating_sub(since) >= SETTLES_AFTER_MS);
            let mut was = old.was.clone();
            if settled {
                was.push(Was { until: self.captured, price: old.now.clone() });
            } else if was.last().is_some_and(|was| was.price == new.now) {
                // Back to what it was: it never really changed.
                was.pop();
            }
            new.was = was;
        }
    }
}

/// The list built into the crate, read the first time it is asked for. One that fails to read
/// gives an empty list rather than a crash; a test keeps that from shipping.
pub fn bundled() -> Arc<Prices> {
    static BUNDLE: OnceLock<Arc<Prices>> = OnceLock::new();
    BUNDLE.get_or_init(|| Arc::new(Prices::parse(BUNDLED).unwrap_or_default())).clone()
}

// ── names ───────────────────────────────────────────────────────────────────

/// Endings that say how a model was run or served, not which model it is.
const ENDINGS: &[&str] = &[
    "cloud", "contributor", "exp", "free", "high", "low", "max", "medium", "minimal", "none", "preview", "tee", "thinking", "tiered",
    "trial", "xhigh",
];

/// How a model's name is spelled here: lowercase, no vendor, dashes for every separator, and no
/// date or `-latest`. Hosts and tools disagree about all of those. Empty when nothing is left.
pub fn spell(name: &str) -> String {
    let name = name.split('[').next().unwrap_or(name).to_lowercase();
    let words = words(name.trim().rsplit('/').next().unwrap_or(&name));
    words.join("-")
}

fn words(name: &str) -> Vec<&str> {
    let digits = |word: &str, len: usize| word.len() == len && word.bytes().all(|b| b.is_ascii_digit());
    let mut words: Vec<&str> = name.split(|c: char| !c.is_alphanumeric()).filter(|word| !word.is_empty()).collect();
    if words.len() > 1 && words.last() == Some(&"latest") {
        words.pop();
    }
    // -20250514, or -2025-05-14.
    match words.as_slice() {
        [_, .., year, month, day] if digits(year, 4) && year.starts_with("20") && digits(month, 2) && digits(day, 2) => {
            words.truncate(words.len() - 3);
        }
        [_, .., date] if digits(date, 8) && date.starts_with("20") => {
            words.pop();
        }
        _ => {}
    }
    words
}

/// The names to look a model up by, most exact first: as it is spelled, then without the endings
/// that don't change which model it is (an effort, `-free`, `:cloud`, a build like `-1214`).
pub fn forms(name: &str) -> Vec<String> {
    let whole = spell(name);
    let mut left: &str = &whole;
    let mut forms = Vec::new();
    while !left.is_empty() {
        forms.push(left.to_string());
        match left.rsplit_once('-') {
            Some((before, last)) if ENDINGS.contains(&last) || is_build(last) => left = before,
            _ => break,
        }
    }
    forms
}

/// A build named by its month and day, as DeepSeek's are.
fn is_build(word: &str) -> bool {
    word.len() == 4
        && word.bytes().all(|b| b.is_ascii_digit())
        && matches!((word[..2].parse::<u8>(), word[2..].parse::<u8>()), (Ok(1..=12), Ok(1..=31)))
}

// ── the feed ────────────────────────────────────────────────────────────────

/// One provider's listing of a model, as far as prices go.
struct Offer<'a> {
    provider: &'a str,
    id: &'a str,
    price: Option<Price>,
    released: Option<String>,
}

/// Reads the list prices out of models.dev's feed ([`SOURCE`](crate::SOURCE)). Each model is read
/// on its own, so an odd one is passed over and the feed is never held in memory twice. It fails
/// only when the body is not the feed, or holds no prices; each error is a sentence naming
/// models.dev.
pub fn import(app: &AppIdentity, body: &[u8], captured: u64) -> Result<Prices, String> {
    #[derive(Deserialize)]
    struct Feed<'a> {
        #[serde(borrow, default)]
        providers: Option<&'a RawValue>,
        #[serde(borrow, default)]
        models: Option<&'a RawValue>,
    }
    #[derive(Deserialize)]
    struct Provider<'a> {
        #[serde(borrow)]
        models: BTreeMap<String, &'a RawValue>,
    }
    fn object(raw: Option<&RawValue>) -> Option<BTreeMap<String, &RawValue>> {
        serde_json::from_str(raw?.get()).ok()
    }

    let feed: Feed = serde_json::from_slice(body).map_err(|_| "models.dev sent something that isn't its model list.".to_string())?;
    let providers = object(feed.providers).ok_or("models.dev's list has no providers in it, so it can't be read.")?;
    let providers: BTreeMap<String, Provider> =
        providers.into_iter().filter_map(|(id, raw)| Some((id, serde_json::from_str(raw.get()).ok()?))).collect();
    // Each maker's record, and whether it says the weights are open.
    let makers: BTreeMap<String, Option<bool>> = object(feed.models)
        .unwrap_or_default()
        .into_iter()
        .filter(|(id, _)| id.contains('/'))
        .map(|(id, raw)| (id, serde_json::from_str::<Value>(raw.get()).ok().as_ref().and_then(open)))
        .collect();

    // Every offer of each maker's model, and what providers list that no maker's record covers.
    let mut offers: BTreeMap<&str, Vec<Offer>> = BTreeMap::new();
    let mut loose: Vec<Offer> = Vec::new();
    // What hosts say of the weights behind each of their names.
    let mut said: BTreeMap<String, BTreeSet<(&str, bool)>> = BTreeMap::new();
    for (provider, listed) in &providers {
        for (id, raw) in &listed.models {
            let Ok(Value::Object(model)) = serde_json::from_str::<Value>(raw.get()) else { continue };
            let text = |key: &str| model.get(key).and_then(Value::as_str);
            if text("type").is_some_and(|kind| kind != "chat") || spell(id).is_empty() || id.len() > 256 {
                continue;
            }
            let own = format!("{provider}/{id}");
            let maker = text("canonical_model_id").and_then(|id| makers.get_key_value(id)).or_else(|| makers.get_key_value(&own));
            // A name that could be anyone's ("auto") says nothing about a model, as with prices.
            let name = spell(id);
            let means_it = match maker {
                // "gemma4" is a gemma-4 too.
                Some((maker, _)) => name.split('-').any(|word| word.starts_with(&first_word(maker))),
                None => name.contains('-'),
            };
            let opens = maker.and_then(|(_, opens)| *opens).or_else(|| model.get("open_weights").and_then(Value::as_bool));
            if let Some(opens) = opens.filter(|_| means_it) {
                said.entry(name).or_default().insert((provider, opens));
            }
            let released = text("release_date").filter(|date| day_ms(date).is_some()).map(str::to_string);
            let offer = Offer { provider, id, price: price(model.get("cost")), released };
            match maker {
                Some((maker, _)) => offers.entry(maker).or_default().push(offer),
                None => loose.push(offer),
            }
        }
    }

    let mut names: BTreeMap<String, Listed> = BTreeMap::new();
    let mut spellings: BTreeMap<String, BTreeMap<&str, usize>> = BTreeMap::new();
    let mut listed: HashMap<&str, Listed> = HashMap::new();
    for (model, offers) in &offers {
        let (maker, bare) = model.split_once('/').unwrap_or(("", model));
        let shop = sells_as(maker);
        let entry = |offer: &Offer, price: &Price, own: bool| Listed {
            now: if maker == "anthropic" { with_hour_writes(price.clone()) } else { price.clone() },
            from: own.then(|| offer.provider.to_string()),
            released: offer.released.clone(),
            was: Vec::new(),
        };
        let own: Vec<(&Offer, &Price)> =
            offers.iter().filter(|offer| offer.provider == shop).filter_map(|offer| Some((offer, offer.price.as_ref()?))).collect();
        // Under the model's own name, else the cheapest: the others are regions and speeds.
        let best = own.iter().min_by(|a, b| {
            let rank = |(offer, price): &(&Offer, &Price)| (spell(offer.id) != spell(bare), price.rates.input);
            rank(a).partial_cmp(&rank(b)).unwrap_or(std::cmp::Ordering::Equal)
        });
        let Some(price) = best.map(|(offer, price)| entry(offer, price, true)).or_else(|| {
            let (offer, price) = agreed(offers)?;
            Some(entry(offer, price, false))
        }) else {
            continue;
        };
        names.insert(spell(bare), price.clone());
        // Its other names there have prices of their own (a region, or a name that moves on to
        // each new release).
        for (offer, own) in own {
            names.entry(spell(offer.id)).or_insert_with(|| entry(offer, own, true));
        }
        // Hosts also have names that could be anyone's ("auto", "small"): one that stands for this
        // model says so.
        let own_word = first_word(model);
        for offer in offers.iter().filter(|offer| offer.provider != shop) {
            let name = spell(offer.id);
            if name.split('-').any(|word| word == own_word) {
                *spellings.entry(name).or_default().entry(model).or_default() += 1;
            }
        }
        listed.insert(model, price);
    }
    // How hosts spell it, when they mean the same model by it. Shortest first, so a spelling that
    // only adds an ending is seen to be one.
    let mut spellings: Vec<_> = spellings.into_iter().collect();
    spellings.sort_by_key(|(name, _)| name.len());
    for (name, models) in spellings {
        if forms(&name).iter().any(|form| names.contains_key(form)) {
            continue;
        }
        let mut votes: Vec<(&str, usize)> = models.into_iter().collect();
        votes.sort_by_key(|(_, votes)| std::cmp::Reverse(*votes));
        if let [(model, most), rest @ ..] = votes.as_slice()
            && rest.first().is_none_or(|(_, next)| most >= &(next * 3))
        {
            names.insert(name, listed[model].clone());
        }
    }
    // A maker's own listing that has no maker's record yet, as a new model's may not.
    let shops: BTreeSet<&str> = makers.keys().filter_map(|id| Some(sells_as(id.split_once('/')?.0))).collect();
    for offer in loose.iter().filter(|offer| shops.contains(offer.provider) && !offer.id.contains('/')) {
        // One word is too little to go on: "auto" is a router's name everywhere.
        if let Some(price) = offer.price.as_ref().filter(|_| spell(offer.id).contains('-')) {
            names.entry(spell(offer.id)).or_insert_with(|| Listed {
                now: if offer.provider == "anthropic" { with_hour_writes(price.clone()) } else { price.clone() },
                from: Some(offer.provider.to_string()),
                released: offer.released.clone(),
                was: Vec::new(),
            });
        }
    }
    if names.is_empty() {
        return Err(format!("models.dev's list had no prices {} could read.", app.name()));
    }
    Ok(Prices { version: VERSION, captured, names, weights: weights(&makers, said) })
}

/// What a record says about its model's weights.
fn open(record: &Value) -> Option<bool> {
    record.get("open_weights")?.as_bool()
}

/// The word a maker's model goes by: "glm" for `zhipuai/glm-5.3`.
fn first_word(model: &str) -> String {
    spell(model).split('-').next().unwrap_or_default().to_string()
}

/// Whose weights are open: what the makers' records say, then the names only hosts use, where two
/// or more hosts list one and all say the same.
fn weights(makers: &BTreeMap<String, Option<bool>>, said: BTreeMap<String, BTreeSet<(&str, bool)>>) -> BTreeMap<String, bool> {
    // `None` where records spelled alike disagree: "mistral-large" has been both.
    let mut records: BTreeMap<String, Option<bool>> = BTreeMap::new();
    for (id, opens) in makers {
        let Some(opens) = *opens else { continue };
        let known = records.entry(spell(id)).or_insert(Some(opens));
        if *known != Some(opens) {
            *known = None;
        }
    }
    let mut weights = records.clone();
    for (name, hosts) in said {
        if forms(&name).iter().any(|form| records.contains_key(form)) {
            continue;
        }
        let opens = hosts.first().is_some_and(|(_, opens)| *opens);
        if hosts.len() >= 2 && hosts.iter().all(|(_, other)| *other == opens) {
            weights.insert(name, Some(opens));
        }
    }
    weights.into_iter().filter_map(|(name, opens)| Some((name, opens?))).collect()
}

fn sells_as(maker: &str) -> &str {
    SELLS_AS.iter().find(|(id, _)| *id == maker).map_or(maker, |(_, provider)| provider)
}

/// The price most hosts ask, when at least three of them and a third of all agree on it.
fn agreed<'a, 'b>(offers: &'a [Offer<'b>]) -> Option<(&'a Offer<'b>, &'a Price)> {
    let mut hosts: BTreeMap<&str, (&Offer, &Price)> = BTreeMap::new();
    for offer in offers {
        if let Some(price) = &offer.price {
            let best = hosts.entry(offer.provider).or_insert((offer, price));
            if price.rates.input < best.1.rates.input {
                *best = (offer, price);
            }
        }
    }
    let same = |a: &Price, b: &Price| a.rates.input == b.rates.input && a.rates.output == b.rates.output;
    let votes = |price: &Price| hosts.values().filter(|(_, other)| same(price, other)).count();
    let exact = |price: &Price| hosts.values().filter(|(_, other)| *other == price).count();
    let best = hosts.values().copied().max_by_key(|(_, price)| (votes(price), exact(price)))?;
    let agree = votes(best.1);
    (agree >= 3 && agree * 3 >= hosts.len()).then_some(best)
}

/// Anthropic bills a cache write kept for an hour at twice the input price, for every model and
/// prompt length (<https://platform.claude.com/docs/en/about-claude/pricing>). The feed only
/// gives the five-minute one.
fn with_hour_writes(mut price: Price) -> Price {
    for rates in std::iter::once(&mut price.rates).chain(price.long.iter_mut().map(|long| &mut long.rates)) {
        rates.cache_write_1h = rates.cache_write.map(|_| rates.input * 2.0);
    }
    price
}

/// A `cost`, when it says what input and output cost. Anything odd in it is unknown.
fn price(cost: Option<&Value>) -> Option<Price> {
    let cost = cost?;
    let rate = |from: &Value, key: &str| from.get(key).and_then(Value::as_f64).filter(|rate| (0.0..=MAX_RATE).contains(rate));
    let rates = Rates {
        input: rate(cost, "input").filter(|input| *input > 0.0)?,
        output: rate(cost, "output")?,
        cache_read: rate(cost, "cache_read"),
        cache_write: rate(cost, "cache_write"),
        cache_write_1h: None,
    };
    let longer = |from: &Value, over: u64| {
        Some(Long {
            over,
            rates: Rates {
                input: rate(from, "input").filter(|input| *input > 0.0)?,
                output: rate(from, "output")?,
                cache_read: rate(from, "cache_read").or(rates.cache_read),
                cache_write: rate(from, "cache_write").or(rates.cache_write),
                cache_write_1h: None,
            },
        })
    };
    let mut long: Vec<Long> = cost
        .get("tiers")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|tier| {
            let when = tier.get("tier")?;
            let over = when.get("size").and_then(Value::as_u64).filter(|size| *size > 0)?;
            (when.get("type").and_then(Value::as_str) == Some("context")).then(|| longer(tier, over))?
        })
        .collect();
    if long.is_empty() {
        long.extend(cost.get("context_over_200k").and_then(|tier| longer(tier, 200_000)));
    }
    long.sort_by_key(|long| long.over);
    long.dedup_by_key(|long| long.over);
    Some(Price { rates, long })
}

/// Midnight UTC of a `YYYY-MM-DD` day, in milliseconds since 1970. `None` for anything else.
fn day_ms(date: &str) -> Option<u64> {
    let mut parts = date.split('-');
    let mut part = |len: usize| parts.next().filter(|part| part.len() == len)?.parse::<u64>().ok();
    let (year, month, day) = (part(4)?, part(2)?, part(2)?);
    if date.len() != 10 || !(1970..=9999).contains(&year) || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    // Days since 1970-01-01, counting years from March so a leap day comes last.
    let (year, month) = if month > 2 { (year, month - 3) } else { (year - 1, month + 9) };
    let days = year * 365 + year / 4 - year / 100 + year / 400 + (month * 153 + 2) / 5 + day - 1;
    days.checked_sub(719_468)?.checked_mul(86_400_000)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const DAY: u64 = 86_400_000;

    fn chat(maker: &str, cost: Value) -> Value {
        json!({ "name": "x", "canonical_model_id": maker, "release_date": "2026-09-01", "cost": cost })
    }

    fn io(input: f64, output: f64) -> Value {
        json!({ "input": input, "output": output })
    }

    /// Makers, resellers, free tiers and everything odd a feed has held.
    fn feed() -> Value {
        json!({
            "providers": {
                "anthropic": { "models": {
                    "claude-opus-5-5": chat("anthropic/claude-opus-5-5", json!({ "input": 4, "output": 20, "cache_read": 0.2, "cache_write": 5 })),
                    "claude-haiku-5-5": chat("anthropic/claude-haiku-5-5", json!({
                        "input": 0.1, "output": 0.5, "cache_read": 0.01, "cache_write": 0.125,
                        "tiers": [{ "input": 0.5, "output": 2.5, "cache_read": 0.05, "cache_write": 0.625, "tier": { "type": "context", "size": 100000 } },
                                  { "input": 9, "output": 9, "tier": { "type": "hour", "size": 1 } }]
                    })),
                    "claude-next-6": { "name": "No record yet", "cost": io(7.0, 35.0) },
                    "router": { "name": "No record either", "cost": io(7.0, 35.0) }
                } },
                // Makes its own models and resells another maker's, at its own price.
                "mistral": { "models": {
                    "mistral-5-flash": chat("mistral/mistral-5-flash", json!({ "input": 0.21, "output": 0.6, "cache_read": 0.025 })),
                    "zai-glm-5-3": chat("zhipuai/glm-5.3", json!({ "input": 1.4, "output": 4.4, "cache_read": 0.14 })),
                    "someone/elses": { "name": "Not its own", "cost": io(3.0, 3.0) }
                } },
                "zai": { "models": {
                    "glm-5.3": chat("zhipuai/glm-5.3", json!({ "input": 1.4, "output": 4.4, "cache_read": 0.26, "cache_write": 0 }))
                } },
                "deepseek": { "models": {
                    "deepseek-flash": chat("deepseek/deepseek-v4.1-flash-1214", json!({ "input": 0.15, "output": 0.6, "context_over_200k": { "input": 0.3, "output": 1.2 } }))
                } },
                "amazon-bedrock": { "models": {
                    "us.amazon.ergo-1.0": chat("amazon/ergo-1.0", io(1.1, 3.3)),
                    "global.amazon.ergo-1.0": chat("amazon/ergo-1.0", io(1.0, 3.0))
                } },
                "host-a": { "models": {
                    "google/gemma-9": chat("google/gemma-9", io(0.1, 0.4)),
                    "z-ai/glm-5.3:free": chat("zhipuai/glm-5.3", io(0.0, 0.0)),
                    "GLM-5.3-FP8": chat("zhipuai/glm-5.3", io(0.5, 0.5)),
                    "ergo": chat("amazon/ergo-1.0", io(2.0, 2.0)),
                    "ergo-or-glm": chat("amazon/ergo-1.0", io(2.0, 2.0)),
                    "auto": chat("amazon/ergo-1.0", io(2.0, 2.0)),
                    "split-7b": chat("lab/split-7b", io(0.1, 0.1)),
                    "free-only": chat("lab/free-only", io(0.0, 0.0)),
                    "embed": { "type": "embedding", "canonical_model_id": "lab/embed", "cost": io(0.1, 0.1) },
                    "broken-cost": chat("lab/broken", json!("cheap")),
                    "not-a-model": 7,
                    "--": chat("lab/broken", io(1.0, 1.0))
                } },
                "host-b": { "models": {
                    "gemma-9": chat("google/gemma-9", io(0.1, 0.4)),
                    "gemma-9-turbo": chat("google/gemma-9", io(0.9, 0.9)),
                    "ergo-or-glm": chat("zhipuai/glm-5.3", io(2.0, 2.0)),
                    "split-7b": chat("lab/split-7b", io(0.2, 0.2))
                } },
                "host-c": { "models": {
                    "gemma-9-it": chat("google/gemma-9", io(0.1, 0.4)),
                    "split-7b": chat("lab/split-7b", io(0.3, 0.3)),
                    "lab/broken": chat("lab/broken", json!({ "input": -1, "output": 2 }))
                } },
                "broken": { "models": [1, 2] },
                "also-broken": "oops"
            },
            "models": {
                "anthropic/claude-opus-5-5": {}, "anthropic/claude-haiku-5-5": {}, "mistral/mistral-5-flash": {}, "zhipuai/glm-5.3": {},
                "deepseek/deepseek-v4.1-flash-1214": {}, "amazon/ergo-1.0": {}, "google/gemma-9": {}, "lab/split-7b": {}, "lab/free-only": {},
                "lab/embed": {}, "lab/broken": {}, "no-slash": {}
            }
        })
    }

    fn imported() -> Prices {
        import(&crate::test_app(), feed().to_string().as_bytes(), 1_764_000_000_000).unwrap()
    }

    fn input(prices: &Prices, name: &str) -> Option<f64> {
        prices.get(name).map(|listed| listed.now.rates.input)
    }

    #[test]
    fn the_makers_own_price_is_the_list_price() {
        let prices = imported();
        let opus = prices.get("claude-opus-5-5").unwrap();
        assert_eq!(opus.from.as_deref(), Some("anthropic"));
        assert_eq!(opus.now.rates, Rates { input: 4.0, output: 20.0, cache_read: Some(0.2), cache_write: Some(5.0), cache_write_1h: Some(8.0) });
        // Z.ai's own, not Mistral's resale of it, whatever name it goes by.
        for name in ["glm-5-3", "zai-glm-5-3", "glm-5-3-fp8"] {
            let glm = prices.get(name).unwrap_or_else(|| panic!("{name}"));
            assert_eq!((glm.from.as_deref(), glm.now.rates.cache_read), (Some("zai"), Some(0.26)), "{name}");
        }
        assert_eq!(input(&prices, "mistral-5-flash"), Some(0.21));
        assert_eq!(input(&prices, "elses"), None, "another maker's model without a record");
        assert_eq!(input(&prices, "claude-next-6"), Some(7.0), "a maker's model too new to have a record");
        assert_eq!(input(&prices, "router"), None);
    }

    #[test]
    fn a_region_keeps_its_price_and_the_model_gets_the_plain_one() {
        let prices = imported();
        assert_eq!(input(&prices, "ergo-1-0"), Some(1.0));
        assert_eq!(input(&prices, "us-amazon-ergo-1-0"), Some(1.1));
        assert_eq!(input(&prices, "ergo"), Some(1.0), "a host's spelling, at the list price");
        assert_eq!(input(&prices, "ergo-or-glm"), None, "two hosts mean different models by it");
        assert_eq!(input(&prices, "auto"), None, "a name that could be any model's");
    }

    #[test]
    fn hosts_set_a_price_only_when_they_agree() {
        let prices = imported();
        let gemma = prices.get("gemma-9").unwrap();
        assert_eq!((gemma.now.rates.input, gemma.from.as_deref()), (0.1, None));
        assert_eq!(input(&prices, "gemma-9-turbo"), Some(0.1), "a name, never a price");
        assert_eq!(input(&prices, "split-7b"), None);
        assert_eq!(input(&prices, "free-only"), None, "a free tier is not a price");
        assert_eq!(input(&prices, "embed"), None);
        assert_eq!(input(&prices, "broken"), None);
    }

    #[test]
    fn a_long_prompt_moves_the_whole_request_up() {
        let prices = imported();
        let haiku = &prices.get("claude-haiku-5-5").unwrap().now;
        assert_eq!(haiku.long.len(), 1, "only prompt length makes a tier");
        assert_eq!(haiku.for_prompt(100_000).input, 0.1);
        assert_eq!(haiku.for_prompt(100_001), &Rates { input: 0.5, output: 2.5, cache_read: Some(0.05), cache_write: Some(0.625), cache_write_1h: Some(1.0) });
        // The older way the feed said it.
        assert_eq!(prices.get("deepseek-flash").unwrap().now.for_prompt(200_001).input, 0.3);
    }

    #[test]
    fn names_lose_what_hosts_disagree_about() {
        for (name, spelled) in [
            ("anthropic/Claude-Opus-5.5", "claude-opus-5-5"),
            ("claude-opus-5-5-20260922", "claude-opus-5-5"),
            ("gpt-6-sol-2026-09-22", "gpt-6-sol"),
            ("claude-opus-5[1m]", "claude-opus-5"),
            ("gpt-oss:120b", "gpt-oss-120b"),
            ("~google/gemini-helium-latest", "gemini-helium"),
            ("mistral-large-2411", "mistral-large-2411"),
            ("latest", "latest"),
            ("", ""),
        ] {
            assert_eq!(spell(name), spelled, "{name}");
        }
        assert_eq!(forms("deepseek-v4.1-flash:1017-cloud"), ["deepseek-v4-1-flash-1017-cloud", "deepseek-v4-1-flash-1017", "deepseek-v4-1-flash"]);
        assert_eq!(forms("devin/claude-opus-5-5-high"), ["claude-opus-5-5-high", "claude-opus-5-5"]);
        assert_eq!(forms("claude-opus-4-8"), ["claude-opus-4-8"], "a version is not an ending");
        assert_eq!(forms("mistral-large-2411"), ["mistral-large-2411"], "nor is a year and month");
        assert_eq!(forms("free"), ["free"]);
        assert!(forms(" / ").is_empty());
    }

    #[test]
    fn only_a_feed_with_no_prices_is_refused() {
        let app = crate::test_app();
        assert_eq!(import(&app, b"<html>", 0).unwrap_err(), "models.dev sent something that isn't its model list.");
        assert!(import(&app, b"{\"models\":{}}", 0).unwrap_err().contains("no providers"));
        assert!(import(&app, b"{\"providers\":[]}", 0).unwrap_err().contains("no providers"));
        let none = json!({ "providers": { "x": { "models": { "m": { "name": "M" } } } } });
        assert_eq!(import(&app, none.to_string().as_bytes(), 0).unwrap_err(), "models.dev's list had no prices WackCode could read.");
    }

    fn list(day: u64, entries: &[(&str, f64)]) -> Prices {
        let names = entries
            .iter()
            .map(|(name, input)| {
                let now = Price { rates: Rates { input: *input, output: 1.0, ..Rates::default() }, long: vec![] };
                (name.to_string(), Listed { now, released: Some("1970-04-11".into()), ..Listed::default() })
            })
            .collect();
        Prices { version: VERSION, captured: day * DAY, names, weights: BTreeMap::new() }
    }

    /// Each later list, carrying the one before it.
    fn through(lists: Vec<Prices>) -> Prices {
        lists.into_iter().reduce(|older, mut newer| {
            newer.carry(&older);
            newer
        }).unwrap()
    }

    fn history(prices: &Prices, name: &str) -> Vec<(u64, f64)> {
        prices.get(name).unwrap().was.iter().map(|was| (was.until / DAY, was.price.rates.input)).collect()
    }

    #[test]
    fn a_price_change_leaves_earlier_calls_alone() {
        // Released on day 100.
        let prices = through(vec![list(200, &[("a", 1.0), ("b", 1.0)]), list(250, &[("a", 2.0), ("b", 1.0)]), list(300, &[("a", 3.0), ("b", 1.0)])]);
        assert_eq!(history(&prices, "a"), [(250, 1.0), (300, 2.0)]);
        assert!(history(&prices, "b").is_empty());
        let at = |day: u64| prices.get("a").unwrap().at(day * DAY).rates.input;
        assert_eq!((at(0), at(249), at(250), at(299), at(300)), (1.0, 1.0, 2.0, 2.0, 3.0));
    }

    #[test]
    fn a_price_that_never_settled_is_replaced() {
        // Put right four days after release: it always cost 2.
        let launch = through(vec![list(101, &[("a", 1.0)]), list(104, &[("a", 2.0)])]);
        assert!(history(&launch, "a").is_empty());
        // A slip on the feed, noticed and put back two days later: nothing happened.
        let slip = through(vec![list(200, &[("a", 1.0)]), list(210, &[("a", 100.0)]), list(212, &[("a", 1.0)])]);
        assert!(history(&slip, "a").is_empty());
        // A real change whose first figure was wrong keeps its date.
        let change = through(vec![list(200, &[("a", 1.0)]), list(210, &[("a", 20.0)]), list(212, &[("a", 2.0)])]);
        assert_eq!(history(&change, "a"), [(210, 1.0)]);
    }

    #[test]
    fn a_dropped_model_keeps_its_price_and_history() {
        let prices = through(vec![list(200, &[("a", 1.0), ("b", 1.0)]), list(250, &[("a", 2.0), ("b", 1.0)]), list(300, &[("b", 1.0)]), list(301, &[("b", 1.0)])]);
        assert_eq!((input(&prices, "a"), history(&prices, "a")), (Some(2.0), vec![(250, 1.0)]));
    }

    #[test]
    fn two_lists_with_history_agree_on_one() {
        // An app's own copy knows more than the one it shipped with, and the other way round.
        let kept = through(vec![list(200, &[("a", 1.0)]), list(250, &[("a", 2.0)])]);
        let mut shipped = list(260, &[("a", 2.0)]);
        shipped.carry(&kept);
        assert_eq!(history(&shipped, "a"), [(250, 1.0)]);
        let mut newer = through(vec![list(200, &[("a", 1.0)]), list(240, &[("a", 2.0)])]);
        newer.captured = 260 * DAY;
        newer.carry(&list(230, &[("a", 1.0)]));
        assert_eq!(history(&newer, "a"), [(240, 1.0)], "it already knows when the old price ended");
    }

    #[test]
    fn the_stored_form_reads_back_exactly() {
        let mut prices = imported();
        prices.carry(&through(vec![list(200, &[("a", 1.0)]), list(250, &[("a", 2.0)])]));
        let text = prices.to_json();
        assert_eq!(text.lines().count(), prices.names.len() + 2, "a name to a line");
        assert_eq!(Prices::parse(&text), Some(prices.clone()));
        assert_eq!(Prices::parse(&Prices { version: 2, ..prices }.to_json()), None, "another version is not read");
        assert_eq!(Prices::parse("{}"), None);
    }

    /// Maker records that speak up, and hosts that do for names no record covers.
    fn weights_feed() -> Value {
        let says = |open: bool| json!({ "name": "x", "open_weights": open });
        let of = |maker: &str, open: bool| json!({ "name": "x", "canonical_model_id": maker, "open_weights": open });
        json!({
            "providers": {
                "zai": { "models": { "glm-5.3": chat("zhipuai/glm-5.3", io(1.4, 4.4)) } },
                "host-a": { "models": {
                    "glm-5.3:cloud": of("zhipuai/glm-5.3", false), "beam1": of("reflection/beam-1.0-501b", true), "beam": of("reflection/beam-1.0-501b", false),
                    "auto": of("reflection/beam-1.0-501b", true), "house": says(true), "cat-jam-free": says(false),
                    "split-7b": says(true), "lonely-7b": says(true), "big-large": says(true)
                } },
                "host-b": { "models": {
                    "beam": of("reflection/beam-1.0-501b", true), "beam1": of("reflection/beam-1.0-501b", true), "auto": of("reflection/beam-1.0-501b", true), "house": says(true),
                    "cat-jam-free": says(false), "split-7b": says(false), "big-large": says(true)
                } }
            },
            "models": {
                "zhipuai/glm-5.3": says(true), "zhipuai/glm-5.4": says(false), "reflection/beam-1.0-501b": says(true),
                "lab/big-large": says(true), "lab/big-large-2025-01-01": says(false), "lab/silent": {}, "lab/odd": { "open_weights": "yes" }
            }
        })
    }

    #[test]
    fn makers_say_whose_weights_are_open_and_hosts_fill_in() {
        let prices = import(&crate::test_app(), weights_feed().to_string().as_bytes(), 1).unwrap();
        let open = |name: &str| prices.open_weights(name);
        assert_eq!(open("z-ai/GLM-5.3:cloud"), Some(true), "the maker's word, not the host's");
        assert_eq!(open("glm-5.4"), Some(false), "with no price to its name");
        assert_eq!(open("beam:cloud"), Some(true), "a host's name for a model with a record");
        assert_eq!(open("beam1"), Some(true), "run together");
        assert_eq!(open("cat-jam-free"), Some(false), "hosts agree");
        assert_eq!(open("split-7b"), None, "they don't");
        assert_eq!(open("lonely-7b"), None, "one host is not enough");
        assert_eq!(open("big-large"), None, "the maker has meant both by it");
        for name in ["auto", "house", "silent", "odd", "glm-5.5", ""] {
            assert_eq!(open(name), None, "{name}");
        }
    }

    #[test]
    fn what_a_newer_list_says_of_weights_stands() {
        let list = |entries: &[(&str, bool)]| Prices {
            weights: entries.iter().map(|(name, open)| (name.to_string(), *open)).collect(),
            ..list(200, &[("a", 1.0)])
        };
        let mut newer = list(&[("a", true)]);
        newer.carry(&list(&[("a", false), ("gone", true)]));
        assert_eq!((newer.open_weights("a"), newer.open_weights("gone")), (Some(true), Some(true)));
        assert_eq!(Prices::parse(&newer.to_json()), Some(newer));
        // A list stored before it said anything about them.
        let older = r#"{"version":1,"captured":5,"names":{"a":{"input":1.0,"output":2.0}}}"#;
        assert!(Prices::parse(older).unwrap().weights.is_empty());
    }

    #[test]
    fn days_are_counted_from_1970() {
        assert_eq!(day_ms("1970-01-01"), Some(0));
        assert_eq!(day_ms("2024-02-29"), Some(1_709_164_800_000));
        assert_eq!(day_ms("2026-12-01"), Some(1_796_083_200_000));
        for odd in ["2026-12", "2026-13-01", "01-12-2026", "2026-12-011", "soon", ""] {
            assert_eq!(day_ms(odd), None, "{odd}");
        }
    }

    #[test]
    fn the_bundled_list_reads_and_is_sane() {
        let prices = Prices::parse(BUNDLED).expect("data/prices.json must parse: run `cargo catalog`");
        assert!(prices.captured > 1_700_000_000_000, "captured is in milliseconds");
        assert!(prices.names.len() > 1_000, "{} names", prices.names.len());
        for (name, listed) in &prices.names {
            assert_eq!(&spell(name), name, "a name is stored as it is looked up");
            for price in std::iter::once(&listed.now).chain(listed.was.iter().map(|was| &was.price)) {
                assert!(price.rates.input > 0.0 && price.long.windows(2).all(|pair| pair[0].over < pair[1].over), "{name}");
            }
            assert!(listed.was.windows(2).all(|pair| pair[0].until < pair[1].until), "{name}");
        }
        assert!(prices.weights.len() > 600 && prices.weights.keys().all(|name| &spell(name) == name), "{} names", prices.weights.len());
        for (name, open) in [("claude-opus-5.5", false), ("glm-5.3", true), ("glm-5.4", false), ("gpt-oss:120b", true), ("muse-spark-open", true), ("gemma4:31b", true), ("beam:cloud", true)] {
            assert_eq!(prices.open_weights(name), Some(open), "{name}");
        }
        for (name, from) in [("claude-opus-5-5", "anthropic"), ("gpt-6-1-sol", "openai"), ("gemini-4-neon", "google"), ("glm-5-3", "zai")] {
            assert_eq!(prices.get(name).and_then(|listed| listed.from.as_deref()), Some(from), "{name}");
        }
    }
}
