# Working on WackCore

Read [VISION.md](VISION.md) for the author’s original vision and [README.md](README.md) for the project overview. Preserve the author’s wording in VISION.md unless asked to edit it. The code came from WackCode, which is the first app to run on it.

## Commands

| Command | Purpose |
| --- | --- |
| `cargo test --workspace` | Everything. Nothing reaches the internet. |
| `cargo clippy --workspace --all-targets -- -D warnings` | Lints, as CI runs them. |
| `cargo deny check licenses` | After adding or bumping a dependency. |
| `WACKCORE_RECORD=1 cargo test -p wackcore-providers --test recordings` | Records requests and replies again after an intended change. `--test chat` for what `Provider::answer` sends. |
| `cargo catalog` | Regenerates the built-in model snapshot and price list from models.dev. Review the diff. |
| `cargo run -p wackcore-logos --example sheet` | Draws every logo on light and dark into `target/logos.html`. Look at it after changing one. |
| `cargo lab …` | Tries a real provider (`examples/lab`). Needs a key in `.env` and spends the owner's money, so run it only when asked or when a change needs it. Never print or copy the key. |

## What other apps rely on

- **Requests, to the byte.** `crates/wackcore-providers/tests/recordings` holds what is sent for every format, provider and reasoning level, as WackCode sent it before any of this moved. A change near the front of a request throws away every open chat's prompt cache. Never record again just to make the test pass: read the diff, and say in the commit what changed and why.
- **Chats too.** `tests/chat` holds the same for `Provider::answer`, which WackChatter uses. The two are apart so that work on one can't move the other: nothing in `Extras`, or in the part of `Compat` marked for it, may change what `Provider::stream` sends.
- **What OpenRouter passes on is not what it was sent.** A streamed request with `"debug": {"echo_upstream_body": true}` is answered first with the request the maker gets. That is how we know that it renames, moves and joins a chat's messages for Claude, and caps a reply that names no cap. Look there before blaming a model or its cache.
- **The saved form of messages.** WackCode writes `Message`, `Block`, `Usage` and the rest straight into chat files. Fields can be added if they are optional both ways. Renaming or removing one makes old chats unreadable.
- **Earlier prices.** `data/prices.json` holds what models used to cost, which models.dev forgets. Never start it again from empty: `cargo catalog` reads the file on disk and carries it on.
- **Nothing of one app's in here.** Names, tool groups and the place settings live come in through `AppIdentity`. Coding rules belong to WackCode, story rules to WackChatter.
- **Logos.** An unknown maker is `None`, never a guess: a wrong logo is worse than none. The test over the bundled catalogue fails when a refresh brings a name the rules don't know.
- **Errors are sentences for the person using the app**, and never contain a key.
- **WackCode pins a commit.** After a change here, bump the pin there as its own task and run its tests. To try a branch on it first, take a copy of WackCode, add a `[patch]` for all four crates, and `cargo update -p` each of them. Cargo skips a patch whose version isn't the one in the lock file, and only warns, so the tests would pass without having used the branch.

## Local project map

Paths below are for this Mac. The ecosystem folder is `~/Documents/Projects/Wack Ecosystem`. Quote paths containing spaces in shell commands.

| Project | Path from this repository | Purpose and current stack |
| --- | --- | --- |
| WackCore | `.` | Shared Rust library for LLM applications. |
| WackCode | `../WackCode` | Native macOS coding assistant built with Rust and GPUI. |
| WackChatter | `../WackChatter` | Roleplay and character chat. Version 4 is being built with Rust and Rune on its `4.0` branch. |
| WackChatter 3 | branch `3.0-Legacy` of `../WackChatter` | The version people use, built with Bun, React and TypeScript, to read from. |
| TokenTrail | `../../../GitHub/TokenTrail` | AI usage and cost tracker. The TokenTrail 2 checkout uses Rust and Rune. |

TokenTrail remains at `~/Documents/GitHub/TokenTrail` while work on it continues. Leave it there. The older `~/Documents/GitHub/wackcode-legacy` checkout is a linked Git worktree of WackCode. Use the native WackCode checkout above as the reference for extraction.

Each project has its own Git history and `AGENTS.md`. Read the relevant instructions before working in another checkout. Keep changes scoped to the requested repositories. The paths here are navigation aids for local development. Shared crates should build without these neighbouring checkouts.

## Where to look first

Paths in this section are relative to the named app.

- **WackCode** — Its provider and catalogue crates moved here, where the code still calls them `wack_llm` and `wack_catalog`. `crates/wack-core/src/identity.rs` is how it names itself, and `crates/wack-agent/src/compaction.rs` is its coding summary on top of the shared compaction. Its `crates/wack-core/` is WackCode's application engine, distinct from this project. Coding workflows, sub-agents and project tools belong to WackCode.
- **WackChatter** — In version 3, see `shared/prompt/assemble.ts`, `shared/providers/promptCache.ts`, `shared/providers/request.ts` and `src/lib/generation.ts`. Preserve ordered messages, including system messages within chat history, preset sampling controls, swipes and app-selected cache points. The app owns prompt assembly, SillyTavern compatibility and story memory.
- **TokenTrail** — Prices its history with `wackcore-catalog`'s `prices`, without the `download` feature. `crates/core/src/pricing.rs` puts its own `pricing.json` in front of the list and says what a missing cache price means. A change to `spell`, `forms` or which price is the list price moves figures there: compare a copy of a real database before and after. Its `docs/` directory describes both apps' usage ledgers. TokenTrail should be able to consume catalogue and pricing data independently of generation.

## Design intent

- Move first, improve later. Code arrives from an app unchanged, with tests that hold its behaviour still, and gets better in changes of its own.
- Keep the library independent of GUI frameworks and app-specific storage. Let applications supply their own connections, credentials and policies.
- Let callers choose prompt order, cache placement, cache lifetime and retry behaviour. Coding tool loops and roleplay conversations have different requirements.
- The catalogue keeps models without tool support, marked. `bundled` and `import` leave them out, since WackCode's models have to call tools, and `bundled_all` and `import_all` have everything.
- Distinguish an unknown price from a free model, estimated usage from measured usage, and list-price estimates from provider-reported charges. Preserve historical pricing and keep cache reads and writes separate.
- Use synthetic fixtures for examples and tests. Keep personal libraries, chats and credentials out of this repository.
