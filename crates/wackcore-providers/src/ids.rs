//! Tool call ids a provider will take back, for a conversation that began with another one.
//!
//! A chat can change model mid-way, so the ids in its history were made by whichever provider
//! answered then. Anthropic Messages accepts only `[A-Za-z0-9_-]{1,64}` and refuses a request
//! whose tool calls share an id; some servers write ids outside that (Kimi's
//! `functions.read:0`, which it also repeats every turn). So for the formats that check, and for
//! Claude behind a Chat Completions server, each call's id is made safe and unique here, and each
//! result is sent under its call's new id.
//!
//! Invariants:
//! - An id that is already safe and unused goes out unchanged, so a provider's own history is
//!   sent exactly as it was made and the prompt cache holds.
//! - The mapping depends only on the conversation, in order, so the same history always gets the
//!   same ids and a longer one keeps the ids of what came before.
//! - A result goes out under the id given to the latest call with its original id, which is the
//!   call it answers: results always follow their calls.

use std::collections::{HashMap, HashSet};

const MAX_LEN: usize = 64;

#[derive(Default)]
pub(crate) struct CallIds {
    latest: HashMap<String, String>,
    used: HashSet<String>,
}

impl CallIds {
    /// The id to send for a tool call the model made with `raw`.
    pub fn call(&mut self, raw: &str) -> String {
        let safe = safe(raw);
        let mut id = safe.clone();
        let mut count = 2;
        while self.used.contains(&id) {
            let suffix = format!("_{count}");
            id = format!("{}{suffix}", &safe[..safe.len().min(MAX_LEN - suffix.len())]);
            count += 1;
        }
        self.used.insert(id.clone());
        self.latest.insert(raw.to_string(), id.clone());
        id
    }

    /// The id to send for the result answering the call made with `raw`.
    pub fn result(&self, raw: &str) -> String {
        self.latest.get(raw).cloned().unwrap_or_else(|| safe(raw))
    }
}

/// `raw` with every character outside `[A-Za-z0-9_-]` as `_`, at most 64 long, never empty.
fn safe(raw: &str) -> String {
    let safe: String =
        raw.chars().map(|ch| if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' { ch } else { '_' }).take(MAX_LEN).collect();
    if safe.is_empty() { "call".to_string() } else { safe }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_ids_pass_unchanged_and_others_are_made_safe() {
        let mut ids = CallIds::default();
        assert_eq!(ids.call("toolu_01ABC-def"), "toolu_01ABC-def");
        assert_eq!(ids.call("functions.read:0"), "functions_read_0");
        assert_eq!(ids.result("functions.read:0"), "functions_read_0");
        assert_eq!(ids.call(&"x".repeat(80)).len(), 64);
        assert_eq!(ids.call(""), "call");
    }

    #[test]
    fn a_repeated_id_gets_a_new_one_and_its_result_follows_it() {
        let mut ids = CallIds::default();
        assert_eq!(ids.call("functions.read:0"), "functions_read_0");
        assert_eq!(ids.result("functions.read:0"), "functions_read_0");
        // The next turn reuses the id: its call and result get the next free one.
        assert_eq!(ids.call("functions.read:0"), "functions_read_0_2");
        assert_eq!(ids.result("functions.read:0"), "functions_read_0_2");
        // Two raw ids that are made safe alike stay apart.
        assert_eq!(ids.call("functions_read_0"), "functions_read_0_3");
        let long = ids.call(&format!("{}:", "y".repeat(70)));
        let again = ids.call(&format!("{}.", "y".repeat(70)));
        assert!(long.len() <= 64 && again.len() <= 64 && long != again);
    }
}
