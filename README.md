# WackCore

WackCore is a Rust library for building apps that talk to language models. The idea is to solve provider compatibility, streaming, reasoning, prompt caching and usage accounting once, then let each app decide how to use them.

**Status** — The model engine, model catalogue and compaction basics from WackCode now live here, and WackCode runs on them. The catalogue also has list prices, which TokenTrail 2 is being moved onto. Usage accounting isn't built yet, and nothing is published to crates.io. The [original vision](VISION.md) is in my own words.

## A first conversation

```rust
use wackcore::{AppIdentity, Delta, HttpProvider, Message, Provider, Request, WireFormat};

let app = AppIdentity::new("My App", env!("CARGO_PKG_VERSION"));
let provider = HttpProvider::new(&app, WireFormat::OpenaiChat, "https://openrouter.ai/api/v1", &key)?;

let mut chat = Request::new("anthropic/claude-haiku-5.5")
    .system("Be brief.")
    .message(Message::user("Hello!"));
let reply = provider.stream(&chat, &|delta| if let Delta::Text(text) = delta { print!("{text}") }).await?;

// Send the whole reply back next time. It carries what the provider needs to see again.
chat.messages.push(reply.message);
```

[first_chat.rs](crates/wackcore/examples/first_chat.rs) is the same thing as a complete program. Until WackCore is published, depend on it from Git at a fixed commit:

```toml
wackcore = { git = "https://github.com/Intelios/WackCore", rev = "…" }
```

## Chats

A coding assistant sends one long conversation that only grows. A chat often needs more say over what goes where, so `Provider::answer` takes an `Extras` beside the request:

```rust
use wackcore::{Cache, CachePoint, Extras, Keep, Sampling};

let mut extras = Extras::default()
    .sampling(Sampling { temperature: Some(0.9), ..Sampling::default() })
    // The note below moves down every turn, so only what comes before it is worth keeping.
    .cache(Cache::At(vec![CachePoint::message(3, Keep::Hour)]));
// The fifth message is an instruction from the app, and stays where it is in the conversation.
extras.system.insert(4);

let answer = provider.answer(&chat, &extras, &|delta| if let Delta::Text(text) = delta { print!("{text}") }).await?;
println!("{:?} tokens of thought, ${:?}", answer.details.reasoning_tokens, answer.details.cost);
```

What a model or provider doesn't take is left out rather than sent and refused, so an app can pass a person's settings as they are. `HttpProvider::takes` says which of them do something, and `HttpProvider::body` gives the exact request, to show or keep.

## What it does today

- **Five API formats** behind one request and one reply: Anthropic Messages, OpenAI Responses, Chat Completions, Google Gemini and Mistral. Differences between hosts and model generations are worked out from the address and model id.
- **Prompt caching** wherever a provider offers it, with cache reads and writes counted separately. An app can leave the places to WackCore or choose them, for five minutes or an hour.
- **Reasoning levels**, reasoning switched off or hidden, and reasoning sent back to the models that need to see it again.
- **System messages inside a conversation**, where they stand. A model that would move them to the top, which throws away the cache, gets them as user text instead.
- **Sampling settings** and several replies at once, for the providers that have them.
- **What a reply used and cost**: reasoning tokens, hour-long cache writes, and what the provider says it charged.
- **A person's own headers** on a connection, OpenRouter's choice of hosts, and as much patience as a slow thinker needs.
- **Tool calls**, including the broken JSON models sometimes write, and ids carried over when a chat switches provider.
- **Retries** for rate limits, busy servers and dropped connections, honouring the wait a provider asks for.
- **A model catalogue** from [models.dev](https://models.dev/), built in so it works offline and refreshed when the app asks. Models that can't call tools are in it for the apps that ask for them (`bundled_all`).
- **List prices** from the same feed, under the names models go by, long-prompt prices included. Earlier prices are kept with the date they ended, so a price change never rewrites what past calls cost. The same list says which models have open weights.
- **Logos** for models and their makers as SVG, and which one a model wears, worked out from its name.
- **Compaction** for conversations that outgrow a model, summarised by whatever instructions the app gives.

**Not yet:** working out what a reply cost when the provider doesn't say.

## Why build it?

WackCode already had a working model engine. Rebuilding WackChatter as a native Rust app gives us a chance to reuse that work. TokenTrail needs a smaller piece of the same system, a reliable way to identify models and price their usage.

A developer building an unrelated app should be able to use WackCore too. Someone who only needs a catalogue should be able to use it without pulling in an agent runtime. Someone building a chat app should be able to start with sensible defaults and take control of the exact messages and settings sent to a provider.

## How the apps fit together

| App | What it does | What WackCore provides, or could |
| --- | --- | --- |
| **WackCode** | A native coding assistant with tools, coding agents and sub-agents. | The provider and catalogue code it already used, with no visible change to the app. |
| **WackChatter** | A character-driven chat and roleplay app. Version 3 runs in a browser. Version 4, a standalone native Rust app, is being built on this. | Model access, streaming and cache controls that work with its own characters, lore, presets and story memory. |
| **TokenTrail** | A desktop app that tracks model usage and estimates costs across AI tools. | Model identities and pricing that can refresh independently of app releases. |

The goal is for each app to be a standalone download. Users should be able to install just the app they want. WackCore would compile into each app, with no separate service to install or run.

## What a new model launch could look like

When [models.dev](https://models.dev/) adds a model, each app could refresh its local catalogue through WackCore. WackCode could recognise its capabilities when someone adds it. WackChatter could pick up its context window and reasoning options. TokenTrail could price its usage without waiting for a hand-edited pricing file.

Ordinary catalogue additions should work without an app release. A new API format may still need a provider update. The catalogue should work offline, allow corrections for missing or ambiguous entries, and retain historical rates so today's price changes don't rewrite yesterday's estimates.

## Layout

| Directory | What it holds |
| --- | --- |
| `crates/wackcore/` | The front door. Each part below is a feature, all on by default. |
| `crates/wackcore-providers/` | Provider APIs, streaming, reasoning, caching, tool calls and retries. |
| `crates/wackcore-catalog/` | What is known about each model, and what it costs. |
| `crates/wackcore-agent/` | Compaction, and mending the input of tool calls. The loop that runs an app's tools stays with the app. |
| `crates/wackcore-logos/` | A logo for each model's maker, and the rules that match a name to one. |
| `crates/wackcore-identity/` | Which app is asking, for the requests and errors that name it. |
| `crates/wackcore-usage/` | Empty. Token accounting and costs, once two apps need the same. |
| `examples/lab/` | A small command line app that tries all of it against a real provider. |
| `docs/`, `tests/` | Empty for now: longer documentation, and tests that span several crates. |

An app that only wants the catalogue can say so: `default-features = false, features = ["catalog"]`. One with an HTTP client of its own can depend on `wackcore-catalog` alone, without its `download` feature, and pass it the bytes.

These boundaries are a starting point. The first measure of success is whether the same library can serve all three apps while leaving each one in control of its own behaviour.

## Prices

```rust
use wackcore::catalog::prices::{self, forms};

let list = prices::bundled();
// However a tool wrote the name down: vendor, dots, date, effort and all.
let opus = forms("anthropic/claude-opus-5.5-high").iter().find_map(|name| list.get(name));
```

A price is what the model's maker charges on its own API. A maker that sells none gets the price most hosts agree on, and where they don't agree the model has no price. To keep a list fresh, an app fetches [the feed](https://models.dev/catalog.json), calls `prices::import`, then `carry` with the list it had, which is what keeps earlier prices. models.dev only has today's, so a change is dated when it was noticed, and one within 14 days of a release counts as a correction.

## Logos

```rust
use wackcore::logos::{Ground, for_model};

// However a tool wrote the name down. `None` when the name says nothing about its maker.
if let Some(brand) = for_model("anthropic/claude-opus-5.5-high") {
    let svg = brand.svg(Ground::Dark); // the whole `<svg>…</svg>`
}
```

The library hands over the drawing and the app draws it, so it works with any GUI framework. Logos that are plain black or white (`is_ink`) use `currentColor`, to be drawn in the app's text colour. `cargo run -p wackcore-logos --example sheet` writes a page with all of them.

## Trying it

```sh
cargo test --workspace          # everything, without the internet
cargo lab models claude haiku   # search the catalogue
cargo lab all                   # caching, tools, reasoning and compaction on a real provider
```

`cargo lab` needs an OpenRouter key in `.env` (copy [.env.example](.env.example)) and spends real tokens. Git ignores that file, and the key is never printed.

## Licence

MIT or Apache-2.0, whichever you prefer: [LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE). The model data comes from models.dev under its [MIT licence](crates/wackcore-catalog/data/LICENSE.models.dev), which an app has to ship with the bundled catalogue. Most logos are drawn by Lobe Icons, also under an [MIT licence](crates/wackcore-logos/LICENSE.lobe-icons) to ship with them ([where each came from](crates/wackcore-logos/logos/SOURCES.md)). The logos themselves are trademarks of their owners.
