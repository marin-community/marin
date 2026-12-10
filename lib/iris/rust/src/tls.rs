// Copyright The Marin Authors
// SPDX-License-Identifier: Apache-2.0

//! TLS termination and hot-reloading certificate resolver for the native proxy.
//!
//! Short-lived OpenBao PKI certificates (72h TTL) are rotated in-place by
//! cert-manager via Kubernetes Secret volume symlink swaps. A background Tokio
//! task polls file metadata (including Unix `(dev, ino)`) off the handshake hot
//! path and atomically swaps the active `CertifiedKey` without restarting the
//! controller or dropping connections.

use std::fmt;
use std::future::Future;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::{Duration, SystemTime};

use axum::extract::ConnectInfo;
use axum::Router;
use hyper::body::Incoming;
use hyper::Request;
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto::Builder as AutoBuilder;
use hyper_util::server::graceful::GracefulShutdown;
use hyper_util::service::TowerToHyperService;
use rustls::crypto::ring::default_provider;
use rustls::crypto::CryptoProvider;
use rustls::server::{ClientHello, ResolvesServerCert};
use rustls::sign::CertifiedKey;
use rustls::ServerConfig;
use rustls_pki_types::pem::PemObject;
use rustls_pki_types::{CertificateDer, PrivateKeyDer};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tokio_rustls::TlsAcceptor;
use tower_service::Service;

const CERT_RELOAD_INTERVAL: Duration = Duration::from_secs(30);
const TLS_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const ACCEPT_ERROR_BACKOFF: Duration = Duration::from_millis(100);

#[derive(Clone, Debug)]
pub struct TlsConfig {
    pub cert_path: PathBuf,
    pub key_path: PathBuf,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct FileStamp {
    modified: Option<SystemTime>,
    len: u64,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
}

fn file_stamp(path: &Path) -> Result<FileStamp, String> {
    let meta = std::fs::metadata(path)
        .map_err(|error| format!("failed to stat {}: {error}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Ok(FileStamp {
            modified: meta.modified().ok(),
            len: meta.len(),
            dev: meta.dev(),
            ino: meta.ino(),
        })
    }
    #[cfg(not(unix))]
    {
        Ok(FileStamp {
            modified: meta.modified().ok(),
            len: meta.len(),
        })
    }
}

fn load_certified_key(
    cert_path: &Path,
    key_path: &Path,
    provider: &CryptoProvider,
) -> Result<Arc<CertifiedKey>, String> {
    let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_file_iter(cert_path)
        .map_err(|error| format!("failed to open TLS cert {}: {error}", cert_path.display()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("failed to parse TLS cert {}: {error}", cert_path.display()))?;
    if certs.is_empty() {
        return Err(format!(
            "TLS cert file {} contains no certificates",
            cert_path.display()
        ));
    }
    let key = PrivateKeyDer::from_pem_file(key_path)
        .map_err(|error| format!("failed to load TLS key {}: {error}", key_path.display()))?;
    let certified = CertifiedKey::from_der(certs, key, provider)
        .map_err(|error| format!("TLS cert/key mismatch or invalid key: {error}"))?;
    Ok(Arc::new(certified))
}

struct ReloadState {
    cert_stamp: FileStamp,
    key_stamp: FileStamp,
}

pub struct ReloadingCertResolver {
    cert_path: PathBuf,
    key_path: PathBuf,
    provider: Arc<CryptoProvider>,
    current: RwLock<Arc<CertifiedKey>>,
    reload_state: RwLock<ReloadState>,
}

impl fmt::Debug for ReloadingCertResolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReloadingCertResolver")
            .field("cert_path", &self.cert_path)
            .field("key_path", &self.key_path)
            .finish()
    }
}

impl ReloadingCertResolver {
    fn new(
        cert_path: PathBuf,
        key_path: PathBuf,
        provider: Arc<CryptoProvider>,
    ) -> Result<Self, String> {
        let cert_stamp = file_stamp(&cert_path)?;
        let key_stamp = file_stamp(&key_path)?;
        let certified_key = load_certified_key(&cert_path, &key_path, &provider)?;
        Ok(Self {
            cert_path,
            key_path,
            provider,
            current: RwLock::new(certified_key),
            reload_state: RwLock::new(ReloadState {
                cert_stamp,
                key_stamp,
            }),
        })
    }

    /// Check file metadata and reload the active `CertifiedKey` if changed.
    /// Runs off the Tokio worker thread (via `spawn_blocking`) so TLS handshakes
    /// never perform filesystem I/O.
    fn reload_if_changed(&self) -> bool {
        let (Ok(cert_stamp), Ok(key_stamp)) =
            (file_stamp(&self.cert_path), file_stamp(&self.key_path))
        else {
            tracing::warn!(
                cert = %self.cert_path.display(),
                key = %self.key_path.display(),
                "failed to stat TLS certificate files during reload check; keeping current cert"
            );
            return false;
        };

        {
            let state = self
                .reload_state
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if cert_stamp == state.cert_stamp && key_stamp == state.key_stamp {
                return false;
            }
        }

        match load_certified_key(&self.cert_path, &self.key_path, &self.provider) {
            Ok(new_key) => {
                tracing::info!(
                    cert = %self.cert_path.display(),
                    "reloaded TLS certificate after file update"
                );
                let mut current = self
                    .current
                    .write()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                *current = new_key;
                let mut state = self
                    .reload_state
                    .write()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                state.cert_stamp = cert_stamp;
                state.key_stamp = key_stamp;
                true
            }
            Err(error) => {
                tracing::warn!(
                    cert = %self.cert_path.display(),
                    error = %error,
                    "failed to reload updated TLS certificate; keeping previous valid cert"
                );
                false
            }
        }
    }
}

impl ResolvesServerCert for ReloadingCertResolver {
    fn resolve(&self, _client_hello: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        let guard = self
            .current
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Some(Arc::clone(&guard))
    }
}

#[derive(Clone)]
pub struct TlsServer {
    acceptor: TlsAcceptor,
    resolver: Arc<ReloadingCertResolver>,
}

pub fn build_tls_acceptor(config: &TlsConfig) -> Result<TlsServer, String> {
    let provider = Arc::new(default_provider());
    let resolver = Arc::new(ReloadingCertResolver::new(
        config.cert_path.clone(),
        config.key_path.clone(),
        Arc::clone(&provider),
    )?);
    let mut server_config = ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|error| format!("failed to configure TLS protocol versions: {error}"))?
        .with_no_client_auth()
        .with_cert_resolver(Arc::clone(&resolver) as Arc<dyn ResolvesServerCert>);
    server_config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    Ok(TlsServer {
        acceptor: TlsAcceptor::from(Arc::new(server_config)),
        resolver,
    })
}

#[derive(Clone)]
struct InjectConnectInfo {
    inner: Router,
    remote_addr: SocketAddr,
}

impl Service<Request<Incoming>> for InjectConnectInfo {
    type Response = axum::response::Response;
    type Error = std::convert::Infallible;
    type Future = axum::routing::future::RouteFuture<std::convert::Infallible>;

    fn poll_ready(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Result<(), Self::Error>> {
        <Router as Service<Request<Incoming>>>::poll_ready(&mut self.inner, cx)
    }

    fn call(&mut self, mut req: Request<Incoming>) -> Self::Future {
        req.extensions_mut().insert(ConnectInfo(self.remote_addr));
        <Router as Service<Request<Incoming>>>::call(&mut self.inner, req)
    }
}

pub async fn serve_tls(
    listener: TcpListener,
    app: Router,
    tls_server: TlsServer,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<(), String> {
    serve_tls_with_reload_interval(listener, app, tls_server, CERT_RELOAD_INTERVAL, shutdown).await
}

async fn wait_for_shutdown(rx: &mut watch::Receiver<bool>) {
    while !*rx.borrow_and_update() {
        if rx.changed().await.is_err() {
            return;
        }
    }
}

fn spawn_cert_reloader(
    resolver: Arc<ReloadingCertResolver>,
    reload_interval: Duration,
    mut shutdown_rx: watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(reload_interval);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        // Skip the immediate first tick (cert was just loaded at startup).
        interval.tick().await;
        loop {
            tokio::select! {
                _ = wait_for_shutdown(&mut shutdown_rx) => break,
                _ = interval.tick() => {
                    let resolver = Arc::clone(&resolver);
                    let _ = tokio::task::spawn_blocking(move || resolver.reload_if_changed()).await;
                }
            }
        }
    })
}

async fn serve_tls_connection(
    stream: tokio::net::TcpStream,
    remote_addr: SocketAddr,
    acceptor: TlsAcceptor,
    router: Router,
    builder: Arc<AutoBuilder<TokioExecutor>>,
    watcher: hyper_util::server::graceful::Watcher,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let tls_stream = tokio::select! {
        _ = wait_for_shutdown(&mut shutdown_rx) => return,
        result = tokio::time::timeout(TLS_HANDSHAKE_TIMEOUT, acceptor.accept(stream)) => {
            match result {
                Ok(Ok(stream)) => stream,
                Ok(Err(error)) => {
                    tracing::debug!(peer = %remote_addr, error = %error, "TLS handshake failed");
                    return;
                }
                Err(_) => {
                    tracing::debug!(peer = %remote_addr, "TLS handshake timed out");
                    return;
                }
            }
        }
    };
    let io = TokioIo::new(tls_stream);
    let service = TowerToHyperService::new(InjectConnectInfo {
        inner: router,
        remote_addr,
    });
    let conn = builder.serve_connection_with_upgrades(io, service);
    if let Err(error) = watcher.watch(conn).await {
        tracing::debug!(peer = %remote_addr, error = %error, "TLS connection closed with error");
    }
}

async fn serve_tls_with_reload_interval(
    listener: TcpListener,
    app: Router,
    tls_server: TlsServer,
    reload_interval: Duration,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<(), String> {
    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
    tokio::spawn(async move {
        shutdown.await;
        let _ = shutdown_tx.send(true);
    });

    let reload_handle = spawn_cert_reloader(
        Arc::clone(&tls_server.resolver),
        reload_interval,
        shutdown_rx.clone(),
    );
    let graceful = GracefulShutdown::new();
    let builder = Arc::new(AutoBuilder::new(TokioExecutor::new()));

    loop {
        tokio::select! {
            _ = wait_for_shutdown(&mut shutdown_rx) => break,
            accepted = listener.accept() => {
                let (stream, remote_addr) = match accepted {
                    Ok(pair) => pair,
                    Err(error) => {
                        tracing::warn!(error = %error, "TLS listener accept failed");
                        tokio::time::sleep(ACCEPT_ERROR_BACKOFF).await;
                        continue;
                    }
                };
                if let Err(error) = stream.set_nodelay(true) {
                    tracing::debug!(peer = %remote_addr, error = %error, "failed to set TCP_NODELAY");
                }
                tokio::spawn(serve_tls_connection(
                    stream,
                    remote_addr,
                    tls_server.acceptor.clone(),
                    app.clone(),
                    Arc::clone(&builder),
                    graceful.watcher(),
                    shutdown_rx.clone(),
                ));
            }
        }
    }

    let _ = reload_handle.await;
    graceful.shutdown().await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::process::Command;

    use axum::routing::get;
    use rustls::ClientConfig;
    use rustls::RootCertStore;
    use rustls_pki_types::ServerName;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;
    use tokio::sync::oneshot;
    use tokio_rustls::TlsConnector;

    fn generate_self_signed_pem(dir: &Path, prefix: &str, cn: &str) -> (PathBuf, PathBuf) {
        let cert_path = dir.join(format!("{prefix}.crt"));
        let key_path = dir.join(format!("{prefix}.key"));
        let status = Command::new("openssl")
            .args([
                "req",
                "-x509",
                "-newkey",
                "ec",
                "-pkeyopt",
                "ec_paramgen_curve:prime256v1",
                "-nodes",
                "-keyout",
                key_path.to_str().unwrap(),
                "-out",
                cert_path.to_str().unwrap(),
                "-days",
                "1",
                "-subj",
                &format!("/CN={cn}"),
                "-addext",
                "basicConstraints=critical,CA:FALSE",
                "-addext",
                "keyUsage=critical,digitalSignature",
                "-addext",
                "extendedKeyUsage=serverAuth",
                "-addext",
                "subjectAltName=IP:127.0.0.1,DNS:localhost",
            ])
            .output()
            .expect("openssl must be available for TLS unit tests");
        assert!(
            status.status.success(),
            "openssl failed: {}",
            String::from_utf8_lossy(&status.stderr)
        );
        (cert_path, key_path)
    }

    fn tls_connector_for_cert(cert_path: &Path) -> TlsConnector {
        let mut roots = RootCertStore::empty();
        for cert in CertificateDer::pem_file_iter(cert_path).unwrap() {
            roots.add(cert.unwrap()).unwrap();
        }
        let client_config = ClientConfig::builder_with_provider(Arc::new(default_provider()))
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_root_certificates(roots)
            .with_no_client_auth();
        TlsConnector::from(Arc::new(client_config))
    }

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "iris-tls-test-{label}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[tokio::test]
    async fn serve_tls_handles_https_connect_info_and_graceful_shutdown_with_keepalive() {
        let dir = unique_temp_dir("graceful");
        let (cert_path, key_path) = generate_self_signed_pem(&dir, "srv", "localhost");
        let tls_server = build_tls_acceptor(&TlsConfig {
            cert_path: cert_path.clone(),
            key_path,
        })
        .unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let router = Router::new().route(
            "/health",
            get(|ConnectInfo(peer): ConnectInfo<SocketAddr>| async move { format!("ok:{peer}") }),
        );
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let server_task = tokio::spawn(serve_tls(listener, router, tls_server, async move {
            let _ = shutdown_rx.await;
        }));

        // Open a persistent HTTP/1.1 keep-alive TLS connection and leave it open across shutdown.
        let connector = tls_connector_for_cert(&cert_path);
        let tcp = TcpStream::connect(addr).await.unwrap();
        let mut tls = connector
            .connect(ServerName::try_from("localhost").unwrap(), tcp)
            .await
            .unwrap();
        tls.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n")
            .await
            .unwrap();
        let mut buf = [0u8; 512];
        let n = tls.read(&mut buf).await.unwrap();
        let response = String::from_utf8_lossy(&buf[..n]);
        assert!(
            response.starts_with("HTTP/1.1 200 OK"),
            "unexpected response: {response}"
        );
        assert!(
            response.contains("ok:127.0.0.1:"),
            "ConnectInfo missing: {response}"
        );

        // Trigger graceful shutdown while the idle keep-alive connection is still open.
        // Without hyper_util::server::graceful::GracefulShutdown this would hang indefinitely.
        shutdown_tx.send(()).unwrap();
        let result = tokio::time::timeout(Duration::from_secs(3), server_task)
            .await
            .expect("serve_tls hung during graceful shutdown with idle keep-alive connection")
            .unwrap();
        assert!(result.is_ok(), "serve_tls returned error: {result:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn background_reloader_picks_up_rotated_cert_and_ignores_corrupt_updates() {
        let dir = unique_temp_dir("reload");
        let (cert1, key1) = generate_self_signed_pem(&dir, "v1", "localhost");
        let (cert2, key2) = generate_self_signed_pem(&dir, "v2", "localhost");

        let active_cert = dir.join("tls.crt");
        let active_key = dir.join("tls.key");
        std::fs::copy(&cert1, &active_cert).unwrap();
        std::fs::copy(&key1, &active_key).unwrap();

        let tls_server = build_tls_acceptor(&TlsConfig {
            cert_path: active_cert.clone(),
            key_path: active_key.clone(),
        })
        .unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let router = Router::new().route("/ping", get(|| async { "pong" }));
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let server_task = tokio::spawn(serve_tls_with_reload_interval(
            listener,
            router,
            tls_server,
            Duration::from_millis(50),
            async move {
                let _ = shutdown_rx.await;
            },
        ));

        // Initial handshake verifies against cert1 and fails against cert2.
        let conn1 = tls_connector_for_cert(&cert1);
        let conn2 = tls_connector_for_cert(&cert2);
        assert!(conn1
            .connect(
                ServerName::try_from("localhost").unwrap(),
                TcpStream::connect(addr).await.unwrap(),
            )
            .await
            .is_ok());
        assert!(conn2
            .connect(
                ServerName::try_from("localhost").unwrap(),
                TcpStream::connect(addr).await.unwrap(),
            )
            .await
            .is_err());

        // Write a corrupt cert and confirm the server keeps serving cert1.
        std::fs::write(&active_cert, b"not-a-valid-pem").unwrap();
        tokio::time::sleep(Duration::from_millis(120)).await;
        assert!(conn1
            .connect(
                ServerName::try_from("localhost").unwrap(),
                TcpStream::connect(addr).await.unwrap(),
            )
            .await
            .is_ok());

        // Atomically replace cert+key with cert2 via rename (like K8s Secret rotation).
        let tmp_cert = dir.join("tls.crt.next");
        let tmp_key = dir.join("tls.key.next");
        std::fs::copy(&cert2, &tmp_cert).unwrap();
        std::fs::copy(&key2, &tmp_key).unwrap();
        std::fs::rename(&tmp_cert, &active_cert).unwrap();
        std::fs::rename(&tmp_key, &active_key).unwrap();

        // Wait for background reloader to swap in cert2.
        let mut rotated = false;
        for _ in 0..20 {
            if conn2
                .connect(
                    ServerName::try_from("localhost").unwrap(),
                    TcpStream::connect(addr).await.unwrap(),
                )
                .await
                .is_ok()
            {
                rotated = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(rotated, "background reloader did not swap to rotated cert2");

        shutdown_tx.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(3), server_task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
