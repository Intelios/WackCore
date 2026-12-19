//! A proxy that answers in the place of every provider, and keeps what each was sent.
//!
//! The HTTP client finds it through `https_proxy` and trusts it through `SSL_CERT_FILE`, both of
//! which an app's client honours anyway, so the code under test runs unchanged.

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt},
    net::TcpListener,
};
use tokio_rustls::{TlsAcceptor, rustls};

/// Every `https` host a recording uses.
const HOSTS: &[&str] = &[
    "ai-gateway.vercel.sh",
    "aiplatform.googleapis.com",
    "api.anthropic.com",
    "api.deepseek.com",
    "api.fireworks.ai",
    "api.mistral.ai",
    "api.moonshot.ai",
    "api.openai.com",
    "api.z.ai",
    "dashscope-intl.aliyuncs.com",
    "elsewhere.example",
    "generativelanguage.googleapis.com",
    "opencode.ai",
    "openrouter.ai",
    "proxy.example",
    "resource.cognitiveservices.azure.com",
    "resource.openai.azure.com",
    "us-central1-aiplatform.googleapis.com",
];

/// How a reply ends.
#[derive(Clone, Copy, PartialEq)]
pub enum End {
    Complete,
    /// The connection drops before the body is finished.
    Dropped,
}

#[derive(Clone)]
pub struct Reply {
    pub status: &'static str,
    pub headers: Vec<(&'static str, String)>,
    pub body: Vec<u8>,
    /// Bytes per network chunk. Each arrives on its own, so a split can fall anywhere.
    pub chunk: usize,
    pub end: End,
}

impl Reply {
    pub fn new(status: &'static str, body: impl Into<Vec<u8>>) -> Self {
        Self { status, headers: Vec::new(), body: body.into(), chunk: usize::MAX, end: End::Complete }
    }

    pub fn stream(body: impl Into<Vec<u8>>) -> Self {
        Self::new("200 OK", body).header("content-type", "text/event-stream")
    }

    pub fn header(mut self, name: &'static str, value: impl Into<String>) -> Self {
        self.headers.push((name, value.into()));
        self
    }
}

#[derive(Clone)]
pub struct Server {
    acceptor: TlsAcceptor,
    listener: Arc<Mutex<Option<std::net::TcpListener>>>,
    script: Arc<Mutex<VecDeque<Reply>>>,
    seen: Arc<Mutex<Vec<String>>>,
    /// Held for the length of the test: the client reads it when it is first built.
    _certificate: Arc<tempfile::NamedTempFile>,
}

impl Server {
    /// Points this process's HTTP client at the proxy. Call before any runtime or client exists.
    pub fn prepare() -> Self {
        let names: Vec<String> = HOSTS.iter().map(|host| host.to_string()).collect();
        let made = rcgen::generate_simple_self_signed(names).unwrap();
        let certificate = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(certificate.path(), made.cert.pem()).unwrap();
        let key = rustls::pki_types::PrivateKeyDer::try_from(made.signing_key.serialize_der()).unwrap();
        // The same cryptography reqwest uses, so the test builds nothing else. It is deprecated only
        // for lacking post-quantum key exchange, which a connection to this process can do without.
        #[allow(deprecated)]
        let crypto = rustls::crypto::ring::default_provider();
        let config = rustls::ServerConfig::builder_with_provider(Arc::new(crypto))
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![made.cert.der().clone()], key)
            .unwrap();

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let proxy = format!("http://{}", listener.local_addr().unwrap());
        for name in ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy", "SSL_CERT_DIR"] {
            // SAFETY: this binary holds one test, and nothing else is running yet.
            unsafe { std::env::remove_var(name) };
        }
        for (name, value) in
            [("http_proxy", proxy.as_str()), ("https_proxy", &proxy), ("SSL_CERT_FILE", certificate.path().to_str().unwrap())]
        {
            // SAFETY: as above.
            unsafe { std::env::set_var(name, value) };
        }
        Self {
            acceptor: TlsAcceptor::from(Arc::new(config)),
            listener: Arc::new(Mutex::new(Some(listener))),
            script: Arc::default(),
            seen: Arc::default(),
            _certificate: Arc::new(certificate),
        }
    }

    pub async fn start(&self) {
        let listener = TcpListener::from_std(self.listener.lock().unwrap().take().unwrap()).unwrap();
        let server = self.clone();
        tokio::spawn(async move {
            loop {
                let (socket, _) = listener.accept().await.unwrap();
                socket.set_nodelay(true).unwrap();
                let server = server.clone();
                tokio::spawn(async move { server.serve(socket).await });
            }
        });
    }

    /// What the next requests are answered with, in order.
    pub fn script(&self, replies: Vec<Reply>) {
        *self.script.lock().unwrap() = replies.into();
    }

    /// The requests sent since the last call. Every scripted reply must have been used.
    pub fn take(&self) -> Vec<String> {
        let left = std::mem::take(&mut *self.script.lock().unwrap()).len();
        let seen = std::mem::take(&mut *self.seen.lock().unwrap());
        assert_eq!(left, 0, "{left} scripted replies were never asked for, after {} requests", seen.len());
        seen
    }

    async fn serve(&self, mut socket: tokio::net::TcpStream) {
        let head = read_head(&mut socket).await;
        let Some(head) = head else { return };
        match head.strip_prefix("CONNECT ") {
            Some(target) => {
                let host = target.split([':', ' ']).next().unwrap().to_string();
                socket.write_all(b"HTTP/1.1 200 OK\r\n\r\n").await.unwrap();
                let Ok(mut secure) = self.acceptor.accept(socket).await else {
                    self.seen.lock().unwrap().push(format!("refused a secure connection to {host}"));
                    return;
                };
                if let Some(head) = read_head(&mut secure).await {
                    self.answer(&mut secure, head, &format!("https://{host}")).await;
                }
            }
            // Plain http goes through a proxy with the whole address in its first line.
            None => self.answer(&mut socket, head, "").await,
        }
    }

    async fn answer(&self, socket: &mut (impl AsyncRead + AsyncWrite + Unpin), head: String, origin: &str) {
        let length = head
            .lines()
            .find_map(|line| line.to_ascii_lowercase().strip_prefix("content-length:").map(|value| value.trim().parse().unwrap()))
            .unwrap_or(0);
        let mut body = vec![0; length];
        socket.read_exact(&mut body).await.unwrap();
        let (method, rest) = head.trim_end().split_once(' ').unwrap();
        let sent = format!("{method} {origin}{}\n\n{}", rest.replace("\r\n", "\n"), String::from_utf8(body).unwrap());
        self.seen.lock().unwrap().push(sent);

        let Some(reply) = self.script.lock().unwrap().pop_front() else {
            // Nothing scripted: hang up, as a provider that fell over would.
            return;
        };
        let mut head = format!("HTTP/1.1 {}\r\nconnection: close\r\ntransfer-encoding: chunked\r\n", reply.status);
        for (name, value) in &reply.headers {
            head.push_str(&format!("{name}: {value}\r\n"));
        }
        head.push_str("\r\n");
        // The client may hang up as soon as it has what it needs, so a failed write is its choice.
        let _ = socket.write_all(head.as_bytes()).await;
        for piece in reply.body.chunks(reply.chunk.min(reply.body.len()).max(1)) {
            let mut framed = format!("{:x}\r\n", piece.len()).into_bytes();
            framed.extend_from_slice(piece);
            framed.extend_from_slice(b"\r\n");
            if socket.write_all(&framed).await.is_err() {
                return;
            }
        }
        if reply.end == End::Complete {
            let _ = socket.write_all(b"0\r\n\r\n").await;
        }
        let _ = socket.shutdown().await;
    }
}

/// The request line and headers, without the blank line that ends them.
async fn read_head(socket: &mut (impl AsyncRead + Unpin)) -> Option<String> {
    let mut head = Vec::new();
    while !head.ends_with(b"\r\n\r\n") {
        head.push(socket.read_u8().await.ok()?);
    }
    head.truncate(head.len() - 4);
    Some(String::from_utf8(head).unwrap())
}
