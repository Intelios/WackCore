//! How the recordings reach a provider: as WackCode, which made them.

use std::sync::Arc;

use wackcore_providers::{AppIdentity, ChatGptSession, HttpProvider, WireFormat};

fn wackcode() -> AppIdentity {
    AppIdentity::new("WackCode", "3.3.0")
        .connections_in("Settings › Providers")
        .tools_as("wackcode", "Local WackCode tools. Use tool_search to discover more tools when available.")
}

pub fn provider(format: WireFormat, base_url: &str, key: &str) -> HttpProvider {
    HttpProvider::new(&wackcode(), format, base_url, key).unwrap()
}

pub fn chatgpt(session: Arc<dyn ChatGptSession>) -> HttpProvider {
    HttpProvider::chatgpt(&wackcode(), session)
}
