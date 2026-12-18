# WackCore

WackCore is a proposed Rust library for building apps that talk to language models. The idea is to solve provider compatibility, streaming, reasoning, prompt caching and usage accounting once, then let each app decide how to use them.

**Status** — This repository contains the [original vision in my own words](VISION.md) and an empty directory structure. There are no Cargo manifests, published crates or integrations yet.

## Why build it?

WackCode already has a working model engine. Rebuilding WackChatter as a native Rust app gives us a chance to reuse that work. TokenTrail needs a smaller piece of the same system, a reliable way to identify models and price their usage.

A developer building an unrelated app should be able to use WackCore too. Someone who only needs a catalogue should be able to use it without pulling in an agent runtime. Someone building a chat app should be able to start with sensible defaults and take control of the exact messages and settings sent to a provider.

## How the apps fit together

| App | What it does | What WackCore could provide |
| --- | --- | --- |
| **WackCode** | A native coding assistant with tools, coding agents and sub-agents. | The provider and catalogue code it already uses, extracted with no visible change to the app. |
| **WackChatter** | A character-driven chat and roleplay app. Today it runs in a browser. The vision for version 4 is a standalone native Rust app. | Model access, streaming and cache controls that work with its own characters, lore, presets and story memory. |
| **TokenTrail** | A desktop app that tracks model usage and estimates costs across AI tools. | Model identities and pricing that can refresh independently of app releases. |

The goal is for each app to be a standalone download. Users should be able to install just the app they want. WackCore would compile into each app, with no separate service to install or run.

## What a new model launch could look like

When [models.dev](https://models.dev/) adds a model, each app could refresh its local catalogue through WackCore. WackCode could recognise its capabilities when someone adds it. WackChatter could pick up its context window and reasoning options. TokenTrail could price its usage without waiting for a hand-edited pricing file.

Ordinary catalogue additions should work without an app release. A new API format may still need a provider update. The catalogue should work offline, allow corrections for missing or ambiguous entries, and retain historical rates so today's price changes don't rewrite yesterday's estimates.

## Proposed layout

| Directory | Intended purpose |
| --- | --- |
| `crates/wackcore/` | Public entry point and defaults for application developers. |
| `crates/wackcore-catalog/` | Model identities, aliases, capabilities, context limits and pricing. |
| `crates/wackcore-providers/` | Provider APIs, streaming, reasoning, cache controls and tool calls. |
| `crates/wackcore-usage/` | Token accounting, cache reads and writes, and cost calculations. |
| `crates/wackcore-agent/` | Optional shared mechanics for running tools across multiple model calls. |
| `docs/`, `examples/`, `tests/` | Documentation, integration examples and shared tests. |

These boundaries are a starting point. The first measure of success is whether the same library can serve all three apps while leaving each one in control of its own behaviour.
