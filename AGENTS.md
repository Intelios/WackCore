# Working on WackCore

Read [VISION.md](VISION.md) for the author’s original vision and [README.md](README.md) for the project overview. Preserve the author’s wording in VISION.md unless asked to edit it. This is an independent local Git repository. It currently contains documentation, ignore rules and empty directories. No implementation or migration has started. There is no Cargo workspace to build or test yet.

## Local project map

Paths below are for this Mac. The ecosystem folder is `~/Documents/Projects/Wack Ecosystem`. Quote paths containing spaces in shell commands.

| Project | Path from this repository | Purpose and current stack |
| --- | --- | --- |
| WackCore | `.` | Proposed shared Rust library for LLM applications. |
| WackCode | `../WackCode` | Native macOS coding assistant built with Rust and GPUI. |
| WackChatter | `../WackChatter` | Roleplay and character chat built with Bun, React and TypeScript. A native Rust rewrite is proposed. |
| TokenTrail | `../../../GitHub/TokenTrail` | AI usage and cost tracker. The TokenTrail 2 checkout uses Rust and Rune. |

TokenTrail remains at `~/Documents/GitHub/TokenTrail` while work on it continues. Leave it there. The older `~/Documents/GitHub/wackcode-legacy` checkout is a linked Git worktree of WackCode. Use the native WackCode checkout above as the reference for extraction.

Each project has its own Git history and `AGENTS.md`. Read the relevant instructions before working in another checkout. Keep changes scoped to the requested repositories. The paths here are navigation aids for local development. Shared crates should build without these neighbouring checkouts.

## Where to look first

Paths in this section are relative to the named app.

- **WackCode** — Start with `crates/wack-llm/` for provider formats, streaming, reasoning and retries, and `crates/wack-catalog/` for the models.dev importer and offline snapshot. Its existing `crates/wack-core/` is WackCode's application engine, distinct from this project. Coding workflows, sub-agents and project tools belong to WackCode.
- **WackChatter** — See `shared/prompt/assemble.ts`, `shared/providers/promptCache.ts`, `shared/providers/request.ts` and `src/lib/generation.ts`. Preserve ordered messages, including system messages within chat history, preset sampling controls, swipes and app-selected cache points. The app owns prompt assembly, SillyTavern compatibility and story memory.
- **TokenTrail** — See `crates/core/src/pricing.rs` and `crates/core/pricing/pricing.json` for current matching, dated rates and cache pricing. Its `docs/` directory describes both apps' usage ledgers. TokenTrail should be able to consume catalogue and pricing data independently of generation.

## Design intent

- Extract proven behaviour from WackCode. The target for its first integration is zero visible change. Preserve provider request shapes, streaming behaviour and usage reporting with tests.
- Keep the library independent of GUI frameworks and app-specific storage. Let applications supply their own connections, credentials and policies.
- Let callers choose prompt order, cache placement, cache lifetime and retry behaviour. Coding tool loops and roleplay conversations have different requirements.
- The current WackCode importer omits pricing and filters out models without tool support. Preserve those models in the shared catalogue when useful to other consumers. WackCode can apply its own eligibility rules.
- Distinguish an unknown price from a free model, estimated usage from measured usage, and list-price estimates from provider-reported charges. Preserve historical pricing and keep cache reads and writes separate.
- Use synthetic fixtures for examples and tests. Keep personal libraries, chats and credentials out of this repository.
