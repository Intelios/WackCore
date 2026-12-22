//! `cargo catalog`: regenerates what is built into the crate from models.dev, with the same
//! importers a Refresh uses: the models (`data/models.json`) and their list prices
//! (`data/prices.json`). Prices that moved keep what they were, dated today, so run it now and
//! then even when no new model is wanted. `cargo catalog --input catalog.json` reads
//! a feed downloaded earlier instead. Review the diff, then run `cargo test -p wackcore-catalog`.
//! Normal builds never download anything.

use std::time::{SystemTime, UNIX_EPOCH};

use wackcore_catalog::{
    AppIdentity, Imported, Limits, SOURCE, download, import_all,
    prices::{self, Prices},
};

#[tokio::main]
async fn main() {
    if let Err(error) = run().await {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), String> {
    let app = AppIdentity::new("WackCore", env!("CARGO_PKG_VERSION"));
    let args: Vec<String> = std::env::args().skip(1).collect();
    let body = match args.as_slice() {
        [] => download(&app, SOURCE, Limits::default()).await?,
        [flag, path] if flag == "--input" => std::fs::read(path).map_err(|error| format!("Could not read {path}: {error}"))?,
        _ => return Err("Usage: cargo catalog [--input catalog.json]".to_string()),
    };
    let captured = SystemTime::now().duration_since(UNIX_EPOCH).map(|since| since.as_millis() as u64).unwrap_or(0);
    let Imported { catalog, skipped } = import_all(&app, &body, captured)?;
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/data/models.json");
    let text = catalog.to_json();
    std::fs::write(path, &text).map_err(|error| format!("Could not write {path}: {error}"))?;
    let listings = catalog.providers.iter().map(|provider| provider.models.len()).sum::<usize>();
    println!(
        "Read {:.1} MB from models.dev: {} providers, {} listings, {} makers' models, {} without tools, {skipped} entries skipped.",
        body.len() as f64 / 1_000_000.0,
        catalog.providers.len(),
        listings,
        catalog.models.len(),
        catalog.listings().filter(|listing| listing.no_tools).count(),
    );
    println!("Wrote {path} ({:.1} MB). The download cap is {} MB.", text.len() as f64 / 1_000_000.0, Limits::default().cap / (1024 * 1024));
    write_prices(&app, &body, captured)
}

fn write_prices(app: &AppIdentity, body: &[u8], captured: u64) -> Result<(), String> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/data/prices.json");
    let mut prices = prices::import(app, body, captured)?;
    let listed = prices.names.len();
    // The file on disk, not the one compiled in: they differ when this is run twice.
    let older = std::fs::read_to_string(path).ok().and_then(|text| Prices::parse(&text)).ok_or(format!(
        "{path} can't be read, and it holds the prices models used to have. Restore it from Git first."
    ))?;
    prices.carry(&older);
    let moved = prices.names.iter().filter(|(name, now)| older.get(name).is_some_and(|old| old.now != now.now)).count();
    let text = prices.to_json();
    std::fs::write(path, &text).map_err(|error| format!("Could not write {path}: {error}"))?;
    println!(
        "Prices for {listed} names, {moved} changed, {} kept that models.dev no longer lists. Wrote {path} ({:.0} KB).",
        prices.names.len() - listed,
        text.len() as f64 / 1_000.0,
    );
    Ok(())
}
