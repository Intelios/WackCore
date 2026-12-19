//! Every logo on light and dark, large and at the size of a line of text, as one HTML page:
//!
//! ```sh
//! cargo run -p wackcore-logos --example sheet -- target/logos.html
//! ```

use std::fmt::Write;

use wackcore_logos::{Brand, Ground};

fn main() -> std::io::Result<()> {
    let path = std::env::args().nth(1).unwrap_or_else(|| "target/logos.html".into());
    let mut page = String::from(
        "<!doctype html><meta charset=\"utf-8\"><title>WackCore logos</title><style>\
         body{margin:0;font:13px system-ui;display:grid;grid-template-columns:1fr 1fr}\
         div{display:flex;align-items:center;gap:18px;padding:10px 24px}\
         .Light{background:#fff;color:#1f2328}.Dark{background:#000;color:#f0f2f5}b{width:90px;font-weight:500}</style>",
    );
    let mut drawn = 0;
    for brand in Brand::ALL {
        for ground in [Ground::Light, Ground::Dark] {
            let _ = write!(page, "<div class=\"{ground:?}\"><b>{}</b>", brand.name());
            for size in [16, 32, 128] {
                // Gradients are found by id across the whole page, so each copy needs its own.
                drawn += 1;
                let svg = brand.svg(ground).replace("id=\"", &format!("id=\"n{drawn}-")).replace("url(#", &format!("url(#n{drawn}-"));
                page.push_str(&svg.replacen("width=\"32\" height=\"32\"", &format!("width=\"{size}\" height=\"{size}\""), 1));
            }
            page.push_str("</div>");
        }
    }
    std::fs::write(&path, page)?;
    println!("Wrote {path}");
    Ok(())
}
