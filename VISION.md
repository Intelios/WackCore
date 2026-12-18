# WackCore

- Turning almost all my main apps I use daily into a real ecosystem helping each other with a 'Core' crate.

- WackChatter to be rewritten in a native Rust app. Joining the Wack ecosystem as fully native Rust apps.

- But with this I'd like to reuse the work WackCode has already built and is tried and true but of course not all of it matters in a roleplaying application. So I propose 'WackCore'

- WackCore is the Rust LLM architecture, the model catalog (from models.dev), provider adapters, streaming, prompt caching, usage accounting, reasoning & tools etc. We make the core LLM interfacing in a specific crate 'WackCore' and WackCode continues to handle it's own coding agents, sub-agents etc. Right now the idea is that WackCode after this sees 0 visible difference, none at all, works the same as it currently does. But under the hood we now have a crate you can plug into any app and have all this features built in instead of having to build out every single time. This means an app like WackChatter which isn't coding, doesn't need all these tools can instead have the crate and then add it's roleplay stuff on top and be up and running quicker than ever but with the incredible prompt caching and interfacing that WackCode has.

- Every improvement made to WackCore benefits the entire ecosystem. Supporting a new provider, improving prompt caching, fixing a streaming issue or supporting a new reasoning format becomes work we do once. As each application grows and requires new capabilities, the others benefit from that development too.

- WackCore should be something anyone can use. A standalone, well-documented Rust crate that allows developers to build their own AI-powered applications without having to spend weeks implementing the underlying LLM infrastructure. Each application remains completely independent, taking only the parts of WackCore it needs and extending them for its own purpose.

- TokenTrail can also benefit from this, eliminating the vast majority of manual pricing updates. Instead WackCore is the catalog provider of pricing which in turn gets it from models.dev which provides pricing info, so my idea is this:

  1. Models.dev adds the new model.
  2. WackCore refreshes its local catalogue.
  3. WackCode recognises its capabilities when adding the model. No change to WackCode works how it currently does.
  4. WackChatter knows its context window and reasoning options without manually having to set it.
  5. TokenTrail knows how to price it.

  - No application release required for ordinary catalogue additions. Fixing the biggest headache that app had.

- Could be a good idea to have a Github action like WackCore automatically testing whether its latest changes still compile against WackCode, WackChatter and TokenTrail before releasing. Since that's the real core of the crates existance is for those 3 apps.
