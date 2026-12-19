//! Mechanics shared by apps that hold long conversations.
//!
//! Only [`compaction`] lives here so far. The loop that runs an app's tools stays with the app.

pub mod compaction;

pub use compaction::{Compacted, Compactor};
