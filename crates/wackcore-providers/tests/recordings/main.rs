//! What every request looks like on the wire, and what every reply is read as, byte for byte.
//!
//! The recordings beside this file were made with WackCode's own code at commit 5570786, before
//! any of it moved here. Apps rely on them twice over: a changed byte early in a request throws
//! away a provider's prompt cache, and replies are saved in people's chats.
//!
//! Nothing reaches the internet. The provider is pointed at real addresses, so it behaves exactly
//! as it would for them, through a proxy in this process that answers in their place (`server.rs`).
//!
//! When a change is meant, record it and read the diff before committing:
//!
//! ```text
//! WACKCORE_RECORD=1 cargo test -p wackcore-providers --test recordings
//! ```
//!
//! A new reply needs only a new `.sse` file under `streams/`, in the folder of its format.

mod connect;
mod replies;
mod requests;
mod saved;
mod server;

use std::{collections::BTreeMap, path::PathBuf};

/// The recordings by file name. Each file holds sections that begin with `=== name`.
#[derive(Default)]
pub struct Book {
    files: BTreeMap<String, Vec<(String, String)>>,
}

impl Book {
    pub fn add(&mut self, file: &str, name: &str, text: String) {
        let sections = self.files.entry(file.to_string()).or_default();
        assert!(sections.iter().all(|(known, _)| known != name), "two recordings are called {file} / {name}");
        assert!(!text.lines().any(|line| line.starts_with("=== ")), "{file} / {name} holds a section mark");
        sections.push((name.to_string(), text));
    }

    fn text(sections: &[(String, String)]) -> String {
        sections.iter().map(|(name, text)| format!("=== {name}\n{}\n\n", text.trim_end_matches('\n'))).collect()
    }
}

pub fn folder() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/recordings")
}

#[test]
fn requests_and_replies_match_the_recordings() {
    let server = server::Server::prepare();
    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let book = runtime.block_on(async {
        server.start().await;
        let mut book = Book::default();
        requests::record(&server, &mut book).await;
        replies::record(&server, &mut book).await;
        saved::record(&mut book);
        book
    });

    let folder = folder();
    if std::env::var_os("WACKCORE_RECORD").is_some() {
        for (file, sections) in &book.files {
            let path = folder.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, Book::text(sections)).unwrap();
            println!("recorded {} in {}", sections.len(), path.display());
        }
        return;
    }

    let mut wrong = Vec::new();
    let mut checked = 0;
    for (file, sections) in &book.files {
        let recorded = std::fs::read_to_string(folder.join(file)).unwrap_or_else(|error| panic!("{file}: {error}"));
        checked += sections.len();
        if recorded == Book::text(sections) {
            continue;
        }
        let before = wrong.len();
        let recorded: BTreeMap<&str, &str> = recorded
            .split("=== ")
            .skip(1)
            .map(|section| section.split_once('\n').unwrap())
            .collect();
        for (name, text) in sections {
            match recorded.get(name.as_str()) {
                None => wrong.push(format!("{file} / {name}: not recorded")),
                Some(known) if known.trim_end_matches('\n') == text.trim_end_matches('\n') => {}
                Some(known) => wrong.push(format!("{file} / {name}:\n{}", difference(known, text))),
            }
        }
        for name in recorded.keys().filter(|name| sections.iter().all(|(known, _)| known != *name)) {
            wrong.push(format!("{file} / {name}: recorded, but no longer produced"));
        }
        if wrong.len() == before {
            wrong.push(format!("{file}: the sections are in another order"));
        }
    }
    assert!(wrong.is_empty(), "{} of {checked} recordings differ:\n\n{}", wrong.len(), wrong.join("\n\n"));
    println!("{checked} recordings match");
}

/// The text around the first byte that differs, which a whole request would bury.
fn difference(recorded: &str, now: &str) -> String {
    let same = recorded.bytes().zip(now.bytes()).take_while(|(a, b)| a == b).count();
    let around = |text: &str| {
        let (from, to) = (same.saturating_sub(80), (same + 160).min(text.len()));
        String::from_utf8_lossy(&text.as_bytes()[from.min(text.len())..to]).into_owned()
    };
    format!("  recorded: …{}…\n  now:      …{}…", around(recorded), around(now))
}
