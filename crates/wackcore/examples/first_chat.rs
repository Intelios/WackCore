//! The least an app needs for a conversation: who it is, a provider, and the messages so far.
//!
//! ```text
//! OPENROUTER_API_KEY=… cargo run --example first_chat
//! ```

use std::io::{BufRead, Write};

use wackcore::{AppIdentity, Delta, HttpProvider, Message, Request, WireFormat, stream_with_retry};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let key = std::env::var("OPENROUTER_API_KEY").map_err(|_| "Set OPENROUTER_API_KEY first.")?;
    let app = AppIdentity::new("First Chat", env!("CARGO_PKG_VERSION"));
    let provider = HttpProvider::new(&app, WireFormat::OpenaiChat, "https://openrouter.ai/api/v1", &key)?;

    let mut chat = Request::new("anthropic/claude-haiku-5.5").system("You are good company. Keep replies short.");
    print!("> ");
    std::io::stdout().flush()?;
    for line in std::io::stdin().lock().lines() {
        chat.messages.push(Message::user(line?));
        let show = |delta| {
            if let Delta::Text(text) = delta {
                print!("{text}");
                let _ = std::io::stdout().flush();
            }
        };
        let waiting = |notice: wackcore::providers::RetryNotice| println!("{} Trying again in {:?}.", notice.reason, notice.wait);
        let reply = stream_with_retry(&provider, &chat, &show, &waiting).await?;
        // The whole reply goes back next time, so the model remembers it and the cache still fits.
        chat.messages.push(reply.message);
        print!("\n> ");
        std::io::stdout().flush()?;
    }
    Ok(())
}
