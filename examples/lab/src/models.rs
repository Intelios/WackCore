//! The catalogue: what ships with WackCore, a newer copy when asked, and a search that needs no
//! connection.

use std::time::{SystemTime, UNIX_EPOCH};

use wackcore::{
    AppIdentity,
    catalog::{Catalog, Imported, Limits, SOURCE, bundled, download, import},
};

use crate::{Outcome, repository};

/// The newest catalogue on this computer: the copy a refresh saved, or the one built in.
pub fn newest() -> Catalog {
    std::fs::read_to_string(saved())
        .ok()
        .and_then(|text| Catalog::parse(&text))
        .filter(|saved| saved.captured > bundled().captured)
        .unwrap_or_else(|| bundled().as_ref().clone())
}

fn saved() -> std::path::PathBuf {
    repository().join("target/lab/models.json")
}

pub async fn run(app: &AppIdentity, words: &str, url: &str, refresh: bool) -> Outcome {
    if refresh {
        let before = newest();
        let body = download(app, SOURCE, Limits::default()).await?;
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |since| since.as_millis() as u64);
        let Imported { catalog, skipped } = import(app, &body, now)?;
        let path = saved();
        let failed = |error: std::io::Error| format!("Could not save {}: {error}", path.display());
        std::fs::create_dir_all(path.parent().expect("the path has a folder")).map_err(failed)?;
        std::fs::write(&path, catalog.to_json()).map_err(failed)?;
        println!(
            "Read {:.1} MB from models.dev: {} models, {} of them new, {skipped} entries skipped.",
            body.len() as f64 / 1_000_000.0,
            catalog.model_count(),
            catalog.count_new(&before)
        );
    }
    let catalog = newest();
    println!("{} models from {} providers.", catalog.model_count(), catalog.providers.len());
    if words.is_empty() {
        return Ok(());
    }
    let found = catalog.search(words, url, 8);
    if found.is_empty() {
        return Err(format!("Nothing matches {words}."));
    }
    for model in found {
        let tokens = |count: Option<u64>| count.map_or("?".into(), |count| if count >= 1_000_000 { format!("{}M", count / 1_000_000) } else { format!("{}k", count / 1_000) });
        let efforts = match (&model.listing.efforts, model.listing.reasons) {
            (Some(levels), _) => levels.iter().map(|level| format!("{level:?}").to_lowercase()).collect::<Vec<_>>().join(" "),
            (None, Some(false)) => "no reasoning".into(),
            (None, _) => "levels not listed".into(),
        };
        println!("{:<44} {:>5} context {:>5} out  {efforts}  [{}]", model.id, tokens(model.listing.context), tokens(model.listing.output), model.source);
    }
    Ok(())
}
