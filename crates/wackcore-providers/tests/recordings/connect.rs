//! How the recordings reach a provider: as WackCode, since it made them.

use std::sync::Arc;

use wackcore_providers::{ChatGptSession, HttpProvider, WireFormat};

pub fn provider(format: WireFormat, base_url: &str, key: &str) -> HttpProvider {
    HttpProvider::new(format, base_url, key).unwrap()
}

pub fn chatgpt(session: Arc<dyn ChatGptSession>) -> HttpProvider {
    HttpProvider::chatgpt(session)
}
