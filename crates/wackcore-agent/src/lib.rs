//! Mechanics shared by apps that hold long conversations.
//!
//! [`compaction`] keeps one inside a model's context window, and [`coerced`] mends the input of a
//! tool call. The loop that runs an app's tools stays with the app.

mod coerce;
pub mod compaction;

pub use coerce::coerced;
pub use compaction::{Compacted, Compactor};
