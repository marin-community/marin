// Copyright The Marin Authors
// SPDX-License-Identifier: Apache-2.0

//! Native public listener for the Iris controller.
//!
//! The listener keeps client and endpoint bodies on Rust's Tokio runtime. Python
//! remains the control plane behind a private controller listener. Rust parses
//! and authenticates every public endpoint request, resolves local endpoints,
//! and streams request bodies. Federation uses a capability-authenticated,
//! normalized control-plane decision. Non-proxy requests are forwarded unchanged.

mod auth;
mod metrics;

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use axum::body::{to_bytes, Body};
use axum::extract::{ConnectInfo, Request, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Uri};
use axum::response::Response;
use axum::routing::any;
use axum::Router;
use hyper_rustls::HttpsConnector;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::{TokioExecutor, TokioTimer};
use percent_encoding::{percent_decode_str, utf8_percent_encode, NON_ALPHANUMERIC};
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;
use tokio_stream::StreamExt;

pub const DECISION_PATH: &str = "/_iris/internal/proxy-decision";
pub const DECISION_SECRET_HEADER: &str = "x-iris-decision-secret";
pub const IDENTITY_HEADER: &str = "x-iris-verified-identity";
pub const UPSTREAM_URL_HEADER: &str = "x-iris-upstream-url";
pub const UPSTREAM_AUTHORIZATION_HEADER: &str = "x-iris-upstream-authorization";
pub const PROXY_PREFIX_HEADER: &str = "x-iris-proxy-prefix";
pub const PROXY_TIMEOUT_HEADER: &str = "x-iris-proxy-timeout";
pub const DEFAULT_PROXY_TIMEOUT_SECONDS: u64 = 120;
pub const PROXY_METHODS: [&str; 7] = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"];

pub use auth::NativeAuthConfig;
use auth::{
    CacheStats, NativeVerifier, VerifyOutcome, CF_ACCESS_ASSERTION_HEADER, IAP_ASSERTION_HEADER,
};
pub use metrics::{ProxyMetricSeries, ProxyMetricsSnapshot, RpcMetricSeries, RpcMetricsSnapshot};
use metrics::{ProxyMetrics, ProxyRequestTimer, RpcMetrics, RpcRequestTimer};

const MAX_DECISION_BODY_BYTES: usize = 64 * 1024;
const INTERNAL_PATH_ROOT: &str = "/_iris";
const INTERNAL_PATH_PREFIX: &str = "/_iris/";
const PROXY_PATH_PREFIX: &str = "/proxy/";
const RPC_PATH_PREFIX: &str = "/iris.";
const LOG_SERVER_ENDPOINT_NAME: &str = "/system/log-server";
// Cloudflare Access client credentials. Each one is a bearer credential for
// the whole Access application, so they must not reach proxied endpoints.
const CF_ACCESS_CLIENT_CREDENTIAL_HEADERS: [&str; 3] = [
    "cf-access-token",
    "cf-access-client-id",
    "cf-access-client-secret",
];
// Non-admin callers proxying to /system/log-server get read-only Finelog access
// (the web SPA, health/introspection GETs, and read-only ConnectRPC queries).
const LOG_SERVER_READ_ONLY_POST_PATHS: &[&str] = &[
    "finelog.logging.LogService/FetchLogs",
    "iris.logging.LogService/FetchLogs",
    "finelog.stats.StatsService/Query",
    "finelog.stats.StatsService/ListNamespaces",
    "finelog.stats.StatsService/GetTableSchema",
    "finelog.stats.StatsService/GetTableStatus",
    "finelog.stats.StatsService/ListRelayStatus",
];
const REGISTRY_LOCK_POISONED: &str = "native proxy registry lock is poisoned";
const RPC_METRICS_LOCK_POISONED: &str = "native proxy RPC metrics lock is poisoned";
const PROXY_METRICS_LOCK_POISONED: &str = "native proxy transport metrics lock is poisoned";
const DEFAULT_PROXY_TIMEOUT: Duration = Duration::from_secs(DEFAULT_PROXY_TIMEOUT_SECONDS);
// Eval traffic can hold thousands of upstream requests in flight. Reuse the
// connections that complete instead of reconnecting for every next request.
const UPSTREAM_IDLE_CONNECTIONS_PER_HOST: usize = 256;
const IDLE_CONNECTION_TIMEOUT: Duration = Duration::from_secs(90);
const X_FORWARDED_FOR: HeaderName = HeaderName::from_static("x-forwarded-for");
const X_FORWARDED_HOST: HeaderName = HeaderName::from_static("x-forwarded-host");
const X_FORWARDED_PREFIX: HeaderName = HeaderName::from_static("x-forwarded-prefix");
const X_FORWARDED_PROTO: HeaderName = HeaderName::from_static("x-forwarded-proto");

type HttpsClient = Client<HttpsConnector<HttpConnector>, Body>;
type DecisionResult = Result<ProxyDecision, Box<Response<Body>>>;

#[derive(Clone)]
pub struct ProxyConfig {
    pub controller_url: String,
    pub decision_secret: String,
    pub auth: NativeAuthConfig,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct EndpointMapping {
    pub endpoint_id: String,
    pub name: String,
    pub address: String,
    pub link_access: bool,
    pub peer_id: Option<String>,
    pub task_id: Option<String>,
    pub timeout_seconds: Option<f64>,
    pub lease_deadline_epoch_ms: Option<i64>,
}

#[derive(Debug, Deserialize)]
pub struct RegistrySnapshot {
    pub generation: u64,
    pub endpoints: Vec<EndpointMapping>,
}

#[derive(Debug, Deserialize)]
pub struct MappingDelta {
    pub base_generation: u64,
    pub next_generation: u64,
    pub upserts: Vec<EndpointMapping>,
    pub deletes: Vec<String>,
}

#[derive(Default)]
struct RegistryState {
    generation: u64,
    by_id: HashMap<String, EndpointMapping>,
    by_name: HashMap<String, HashSet<String>>,
}

#[derive(Clone, Default)]
pub struct ProxyControl {
    registry: Arc<RwLock<RegistryState>>,
    ready: Arc<AtomicBool>,
    stats: Arc<CacheStats>,
    rpc_metrics: Arc<std::sync::Mutex<RpcMetrics>>,
    proxy_metrics: Arc<std::sync::Mutex<ProxyMetrics>>,
}

#[derive(Debug, Serialize)]
pub struct ProxyStats {
    pub registry_generation: u64,
    pub endpoint_count: usize,
    pub jwt_cache_hits: u64,
    pub jwt_cache_misses: u64,
}

impl ProxyControl {
    pub fn stats(&self) -> Result<ProxyStats, String> {
        let registry = self
            .registry
            .read()
            .map_err(|_| REGISTRY_LOCK_POISONED.to_string())?;
        let (jwt_cache_hits, jwt_cache_misses) = self.stats.snapshot();
        Ok(ProxyStats {
            registry_generation: registry.generation,
            endpoint_count: registry.by_id.len(),
            jwt_cache_hits,
            jwt_cache_misses,
        })
    }

    pub fn rpc_metrics(&self) -> Result<RpcMetricsSnapshot, String> {
        self.rpc_metrics
            .lock()
            .map(|metrics| metrics.snapshot())
            .map_err(|_| RPC_METRICS_LOCK_POISONED.to_string())
    }

    pub fn proxy_metrics(&self) -> Result<ProxyMetricsSnapshot, String> {
        self.proxy_metrics
            .lock()
            .map(|metrics| metrics.snapshot())
            .map_err(|_| PROXY_METRICS_LOCK_POISONED.to_string())
    }

    pub fn pause_registry(&self) {
        self.ready.store(false, Ordering::Release);
    }

    pub fn replace_registry(&self, snapshot: RegistrySnapshot) -> Result<(), String> {
        let mut next = RegistryState {
            generation: snapshot.generation,
            ..RegistryState::default()
        };
        for mapping in snapshot.endpoints {
            validate_mapping(&mapping)?;
            if next.by_id.contains_key(&mapping.endpoint_id) {
                return Err(format!(
                    "duplicate endpoint id in registry snapshot: {}",
                    mapping.endpoint_id
                ));
            }
            index_mapping(&mut next, mapping);
        }
        *self
            .registry
            .write()
            .map_err(|_| REGISTRY_LOCK_POISONED.to_string())? = next;
        self.ready.store(true, Ordering::Release);
        Ok(())
    }

    pub fn update_mappings(&self, delta: MappingDelta) -> Result<(), String> {
        if delta.next_generation != delta.base_generation + 1 {
            return Err(format!(
                "mapping delta must advance exactly one generation: {} -> {}",
                delta.base_generation, delta.next_generation
            ));
        }
        let mut touched = HashSet::new();
        for endpoint_id in &delta.deletes {
            if !touched.insert(endpoint_id.as_str()) {
                return Err(format!(
                    "duplicate endpoint id in mapping delta: {endpoint_id}"
                ));
            }
        }
        for mapping in &delta.upserts {
            validate_mapping(mapping)?;
            if !touched.insert(mapping.endpoint_id.as_str()) {
                return Err(format!(
                    "duplicate endpoint id in mapping delta: {}",
                    mapping.endpoint_id
                ));
            }
        }

        let mut registry = self
            .registry
            .write()
            .map_err(|_| REGISTRY_LOCK_POISONED.to_string())?;
        if registry.generation != delta.base_generation {
            return Err(format!(
                "mapping generation mismatch: native={}, delta base={}",
                registry.generation, delta.base_generation
            ));
        }
        for endpoint_id in delta.deletes {
            remove_mapping(&mut registry, &endpoint_id);
        }
        for mapping in delta.upserts {
            remove_mapping(&mut registry, &mapping.endpoint_id);
            index_mapping(&mut registry, mapping);
        }
        registry.generation = delta.next_generation;
        Ok(())
    }

    fn resolve(&self, encoded_name: &str) -> Result<Option<EndpointMapping>, String> {
        let decoded = encoded_name.replace('.', "/");
        let candidates = [format!("/{decoded}"), decoded];
        let now = unix_time_millis();
        let registry = self
            .registry
            .read()
            .map_err(|_| REGISTRY_LOCK_POISONED.to_string())?;
        for name in candidates {
            let Some(endpoint_ids) = registry.by_name.get(&name) else {
                continue;
            };
            let mut mappings = endpoint_ids
                .iter()
                .filter_map(|endpoint_id| registry.by_id.get(endpoint_id))
                .filter(|mapping| {
                    mapping
                        .lease_deadline_epoch_ms
                        .is_none_or(|deadline| deadline > now)
                })
                .collect::<Vec<_>>();
            if mappings.is_empty() {
                continue;
            }
            if mappings
                .iter()
                .map(|mapping| mapping.peer_id.as_deref())
                .collect::<HashSet<_>>()
                .len()
                > 1
            {
                return Err(format!("endpoint {name:?} resolves to multiple peers"));
            }
            mappings.sort_unstable_by_key(|mapping| mapping.endpoint_id.as_str());
            return Ok(Some(mappings[0].clone()));
        }
        Ok(None)
    }

    fn is_ready(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }
}

fn unix_time_millis() -> i64 {
    use std::time::{SystemTime, UNIX_EPOCH};

    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock is before the Unix epoch")
        .as_millis()
        .try_into()
        .unwrap_or(i64::MAX)
}

fn validate_mapping(mapping: &EndpointMapping) -> Result<(), String> {
    if mapping.endpoint_id.is_empty() {
        return Err("endpoint id must not be empty".to_string());
    }
    if mapping.name.is_empty() {
        return Err(format!(
            "endpoint {} has an empty name",
            mapping.endpoint_id
        ));
    }
    let address = endpoint_uri(&mapping.address, "", None).map_err(|error| {
        format!(
            "endpoint {} has an invalid address: {error}",
            mapping.endpoint_id
        )
    })?;
    if !matches!(address.scheme_str(), Some("http" | "https")) || address.authority().is_none() {
        return Err(format!(
            "endpoint {} address must be an absolute HTTP(S) URL",
            mapping.endpoint_id
        ));
    }
    if mapping
        .timeout_seconds
        .is_some_and(|timeout| timeout <= 0.0)
    {
        return Err(format!(
            "endpoint {} timeout must be positive",
            mapping.endpoint_id
        ));
    }
    Ok(())
}

fn endpoint_uri(address: &str, sub_path: &str, query: Option<&str>) -> Result<Uri, String> {
    let base = if address.contains("://") {
        address.trim_end_matches('/').to_string()
    } else {
        format!("http://{}", address.trim_end_matches('/'))
    };
    let mut upstream = format!("{base}/{sub_path}");
    if let Some(query) = query {
        upstream.push('?');
        upstream.push_str(query);
    }
    upstream
        .parse()
        .map_err(|error| format!("invalid endpoint upstream URL: {error}"))
}

fn index_mapping(registry: &mut RegistryState, mapping: EndpointMapping) {
    registry
        .by_name
        .entry(mapping.name.clone())
        .or_default()
        .insert(mapping.endpoint_id.clone());
    registry.by_id.insert(mapping.endpoint_id.clone(), mapping);
}

fn remove_mapping(registry: &mut RegistryState, endpoint_id: &str) {
    let Some(previous) = registry.by_id.remove(endpoint_id) else {
        return;
    };
    let remove_name = if let Some(endpoint_ids) = registry.by_name.get_mut(&previous.name) {
        endpoint_ids.remove(endpoint_id);
        endpoint_ids.is_empty()
    } else {
        false
    };
    if remove_name {
        registry.by_name.remove(&previous.name);
    }
}

struct AppState {
    controller_url: String,
    decision_secret: HeaderValue,
    decision_client: HttpsClient,
    controller_client: HttpsClient,
    upstream_client: HttpsClient,
    control: ProxyControl,
    verifier: NativeVerifier,
}

struct ProxyDecision {
    upstream: Uri,
    proxy_prefix: Option<HeaderValue>,
    upstream_authorization: Option<HeaderValue>,
    timeout: Duration,
}

enum ForwardMode {
    Controller {
        identity: Option<HeaderValue>,
    },
    Proxy {
        proxy_prefix: Option<HeaderValue>,
        upstream_authorization: Option<HeaderValue>,
        timeout: Duration,
    },
}

struct ProxyRoute {
    encoded_name: String,
    sub_path: String,
    token: Option<String>,
    proxy_prefix: String,
    redirect: bool,
    // Set when the route is a federation relay (`/proxy/t/cluster=<peer>/...`):
    // the peer whose proxy receives the capability URL, verbatim and unverified.
    relay_peer: Option<String>,
}

enum NativeDecision {
    Proxy(ProxyDecision),
    Response(Box<Response<Body>>),
    Federation(FederationDecision),
    ControllerProxy,
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum FederationDirection {
    Inbound,
    Outbound,
    Relay,
    LogServer,
}

#[derive(Serialize)]
struct FederationDecision {
    direction: FederationDirection,
    encoded_name: String,
    sub_path: String,
    query: String,
    proxy_prefix: String,
    peer_id: String,
    task_id: Option<String>,
    // The capability token, carried only on a relay so the controller can rebuild
    // the child-side `/proxy/t/<token>/<name>` path. None on inbound/outbound.
    token: Option<String>,
    local_upstream: Option<String>,
    timeout_seconds: Option<f64>,
}

#[derive(Serialize)]
struct ErrorBody<'a> {
    error: &'a str,
}

fn https_connector() -> HttpsConnector<HttpConnector> {
    let mut connector = HttpConnector::new();
    connector.enforce_http(false);
    connector.set_connect_timeout(Some(Duration::from_secs(30)));
    hyper_rustls::HttpsConnectorBuilder::new()
        .with_webpki_roots()
        .https_or_http()
        .enable_http1()
        .enable_http2()
        .wrap_connector(connector)
}

fn client(max_idle_per_host: usize) -> HttpsClient {
    Client::builder(TokioExecutor::new())
        .pool_max_idle_per_host(max_idle_per_host)
        .pool_idle_timeout(IDLE_CONNECTION_TIMEOUT)
        .pool_timer(TokioTimer::new())
        .build(https_connector())
}

fn error_response(status: StatusCode, message: &str) -> Response<Body> {
    let body = serde_json::to_vec(&ErrorBody { error: message })
        .expect("serializing a string error cannot fail");
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body))
        .expect("static error response is valid")
}

fn controller_uri(controller_url: &str, request_uri: &Uri) -> Result<Uri, Box<Response<Body>>> {
    let path_and_query = request_uri
        .path_and_query()
        .map(|value| value.as_str())
        .filter(|value| value.starts_with('/'))
        .ok_or_else(|| {
            Box::new(error_response(
                StatusCode::BAD_REQUEST,
                "invalid controller request path",
            ))
        })?;
    format!("{controller_url}{path_and_query}")
        .parse()
        .map_err(|error| {
            Box::new(error_response(
                StatusCode::BAD_REQUEST,
                &format!("invalid private controller URI: {error}"),
            ))
        })
}

/// Percent-decode a request URI path once as UTF-8, matching ASGI/Uvicorn's
/// `urllib.parse.unquote(raw_path)` so Rust and Python route classification
/// agree on encoded control paths. Rejects invalid UTF-8 and NUL bytes.
fn decode_request_path(raw_path: &str) -> Result<String, Box<Response<Body>>> {
    let decoded = percent_decode_str(raw_path).decode_utf8().map_err(|_| {
        Box::new(error_response(
            StatusCode::BAD_REQUEST,
            "request path is not valid UTF-8",
        ))
    })?;
    if decoded.contains('\0') {
        return Err(Box::new(error_response(
            StatusCode::BAD_REQUEST,
            "request path contains null byte",
        )));
    }
    Ok(decoded.into_owned())
}

fn is_internal_path(decoded_path: &str) -> bool {
    decoded_path == DECISION_PATH
        || decoded_path == INTERNAL_PATH_ROOT
        || decoded_path.starts_with(INTERNAL_PATH_PREFIX)
}

fn decision_uri(controller_url: &str) -> Result<Uri, Box<Response<Body>>> {
    format!("{controller_url}{DECISION_PATH}")
        .parse()
        .map_err(|error| {
            Box::new(error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("invalid proxy decision URI: {error}"),
            ))
        })
}

fn remove_connection_headers(headers: &mut HeaderMap) {
    let named_by_connection = headers
        .get(header::CONNECTION)
        .and_then(|value| value.to_str().ok())
        .map(|value| {
            value
                .split(',')
                .filter_map(|name| HeaderName::from_bytes(name.trim().as_bytes()).ok())
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    for name in named_by_connection {
        headers.remove(name);
    }
    for name in [
        header::CONNECTION,
        HeaderName::from_static("keep-alive"),
        header::PROXY_AUTHENTICATE,
        header::PROXY_AUTHORIZATION,
        header::TE,
        header::TRAILER,
        header::TRANSFER_ENCODING,
        header::UPGRADE,
    ] {
        headers.remove(name);
    }
}

fn remove_internal_headers(headers: &mut HeaderMap) {
    for name in [
        DECISION_SECRET_HEADER,
        IDENTITY_HEADER,
        UPSTREAM_URL_HEADER,
        UPSTREAM_AUTHORIZATION_HEADER,
        PROXY_PREFIX_HEADER,
        PROXY_TIMEOUT_HEADER,
    ] {
        headers.remove(name);
    }
}

fn prepare_public_headers(headers: &mut HeaderMap, peer: SocketAddr) {
    remove_internal_headers(headers);
    if !headers.contains_key(&X_FORWARDED_FOR) {
        headers.insert(
            X_FORWARDED_FOR,
            HeaderValue::from_str(&peer.ip().to_string())
                .expect("IP addresses are valid header values"),
        );
    }
}

async fn decision(state: &AppState, decision: &FederationDecision) -> DecisionResult {
    let uri = decision_uri(&state.controller_url)?;
    let payload = serde_json::to_vec(decision).map_err(|error| {
        Box::new(error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("failed to encode federation decision: {error}"),
        ))
    })?;
    let mut decision_request = Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(payload))
        .expect("decision request is valid");
    decision_request
        .headers_mut()
        .insert(DECISION_SECRET_HEADER, state.decision_secret.clone());

    let response = state
        .decision_client
        .request(decision_request)
        .await
        .map_err(|error| {
            Box::new(error_response(
                StatusCode::BAD_GATEWAY,
                &format!("proxy decision service error: {error}"),
            ))
        })?;
    if !response.status().is_success() {
        let (mut parts, response_body) = response.into_parts();
        remove_connection_headers(&mut parts.headers);
        remove_internal_headers(&mut parts.headers);
        let body = to_bytes(Body::new(response_body), MAX_DECISION_BODY_BYTES)
            .await
            .map_err(|error| {
                Box::new(error_response(
                    StatusCode::BAD_GATEWAY,
                    &format!("proxy decision response error: {error}"),
                ))
            })?;
        return Err(Box::new(Response::from_parts(parts, Body::from(body))));
    }

    let upstream = response
        .headers()
        .get(UPSTREAM_URL_HEADER)
        .ok_or_else(|| {
            Box::new(error_response(
                StatusCode::BAD_GATEWAY,
                "proxy decision omitted its upstream URL",
            ))
        })?
        .to_str()
        .map_err(|_| {
            Box::new(error_response(
                StatusCode::BAD_GATEWAY,
                "proxy decision returned a non-ASCII upstream URL",
            ))
        })?
        .parse::<Uri>()
        .map_err(|error| {
            Box::new(error_response(
                StatusCode::BAD_GATEWAY,
                &format!("proxy decision returned an invalid upstream URL: {error}"),
            ))
        })?;
    if !matches!(upstream.scheme_str(), Some("http" | "https")) || upstream.authority().is_none() {
        return Err(Box::new(error_response(
            StatusCode::BAD_GATEWAY,
            "proxy decision returned a non-HTTP upstream URL",
        )));
    }
    Ok(ProxyDecision {
        upstream,
        proxy_prefix: response.headers().get(PROXY_PREFIX_HEADER).cloned(),
        upstream_authorization: response
            .headers()
            .get(UPSTREAM_AUTHORIZATION_HEADER)
            .cloned(),
        timeout: response
            .headers()
            .get(PROXY_TIMEOUT_HEADER)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse::<f64>().ok())
            .filter(|value| value.is_finite() && *value > 0.0)
            .map(Duration::from_secs_f64)
            .unwrap_or(DEFAULT_PROXY_TIMEOUT),
    })
}

fn prepare_proxy_request(
    headers: &mut HeaderMap,
    proxy_prefix: Option<HeaderValue>,
    upstream_authorization: Option<HeaderValue>,
) {
    let forwarded_host = headers
        .get(&X_FORWARDED_HOST)
        .cloned()
        .or_else(|| headers.get(header::HOST).cloned());
    remove_connection_headers(headers);
    headers.remove(header::AUTHORIZATION);
    headers.remove(header::COOKIE);
    headers.remove(IAP_ASSERTION_HEADER);
    headers.remove(CF_ACCESS_ASSERTION_HEADER);
    for name in CF_ACCESS_CLIENT_CREDENTIAL_HEADERS {
        headers.remove(name);
    }
    headers.remove(header::HOST);
    remove_internal_headers(headers);

    if let Some(host) = forwarded_host {
        headers.insert(X_FORWARDED_HOST, host);
    }
    if !headers.contains_key(&X_FORWARDED_PROTO) {
        headers.insert(X_FORWARDED_PROTO, HeaderValue::from_static("http"));
    }
    if let Some(prefix) = proxy_prefix {
        if prefix.is_empty() {
            headers.remove(&X_FORWARDED_PREFIX);
        } else {
            headers.insert(X_FORWARDED_PREFIX, prefix);
        }
    }
    if let Some(authorization) = upstream_authorization {
        headers.insert(header::AUTHORIZATION, authorization);
    }
}

fn prepare_proxy_response(
    headers: &mut HeaderMap,
    upstream: &Uri,
    proxy_prefix: Option<&HeaderValue>,
) {
    remove_connection_headers(headers);
    headers.remove(header::SET_COOKIE);
    let prefix = proxy_prefix
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();
    for name in [
        header::LOCATION,
        HeaderName::from_static("content-location"),
    ] {
        let Some(value) = headers.get(&name).and_then(|value| value.to_str().ok()) else {
            continue;
        };
        if let Some(rewritten) = rewrite_location(value, upstream, prefix) {
            if let Ok(rewritten) = HeaderValue::from_str(&rewritten) {
                headers.insert(name, rewritten);
            }
        }
    }
}

fn rewrite_location(location: &str, upstream: &Uri, proxy_prefix: &str) -> Option<String> {
    if location.starts_with('/') && !location.starts_with("//") {
        return Some(format!("{proxy_prefix}{location}"));
    }
    let protocol_relative = location.starts_with("//");
    let parsed = if protocol_relative {
        url::Url::parse(&format!("{}:{location}", upstream.scheme_str()?)).ok()?
    } else {
        url::Url::parse(location).ok()?
    };
    let upstream_authority = upstream.authority()?.as_str();
    let parsed_authority = match parsed.port() {
        Some(port) => format!("{}:{port}", parsed.host_str()?),
        None => parsed.host_str()?.to_string(),
    };
    if parsed_authority != upstream_authority
        || (!protocol_relative && Some(parsed.scheme()) != upstream.scheme_str())
    {
        return None;
    }
    let mut rewritten = format!("{proxy_prefix}{}", parsed.path());
    if let Some(query) = parsed.query() {
        rewritten.push('?');
        rewritten.push_str(query);
    }
    if let Some(fragment) = parsed.fragment() {
        rewritten.push('#');
        rewritten.push_str(fragment);
    }
    Some(rewritten)
}

fn prepare_controller_request(headers: &mut HeaderMap, identity: Option<HeaderValue>) {
    remove_connection_headers(headers);
    headers.remove(header::AUTHORIZATION);
    headers.remove(header::COOKIE);
    headers.remove(IAP_ASSERTION_HEADER);
    headers.remove(CF_ACCESS_ASSERTION_HEADER);
    headers.remove(header::HOST);
    remove_internal_headers(headers);
    if let Some(identity) = identity {
        headers.insert(IDENTITY_HEADER, identity);
    }
}

fn parse_proxy_route(uri: &Uri) -> Result<ProxyRoute, Box<Response<Body>>> {
    let remainder = uri.path().strip_prefix(PROXY_PATH_PREFIX).ok_or_else(|| {
        Box::new(error_response(
            StatusCode::BAD_REQUEST,
            "invalid proxy route",
        ))
    })?;
    // Keep relays inside the existing capability namespace so an edge can open
    // only `/proxy/t/*`. The explicit `cluster=` discriminator cannot collide
    // with a minted JWT token and ensures no other child auth mode is relayed.
    let (relay_peer, token_route, prefix_head) =
        if let Some(relay_route) = remainder.strip_prefix("t/cluster=") {
            let (peer, token_route) = relay_route.split_once('/').ok_or_else(|| {
                Box::new(error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid federation relay route",
                ))
            })?;
            if peer.is_empty() {
                return Err(Box::new(error_response(
                    StatusCode::BAD_REQUEST,
                    "federation relay cluster is empty",
                )));
            }
            (
                Some(decode_path_segment(peer)?),
                Some(token_route),
                format!("/proxy/t/cluster={peer}"),
            )
        } else if let Some(token_route) = remainder.strip_prefix("t/") {
            (None, Some(token_route), "/proxy/t".to_string())
        } else {
            (None, None, "/proxy".to_string())
        };
    let (token, endpoint_and_path, token_prefix) = if let Some(token_route) = token_route {
        let (token, rest) = token_route.split_once('/').ok_or_else(|| {
            Box::new(error_response(
                StatusCode::BAD_REQUEST,
                "invalid token proxy route",
            ))
        })?;
        (
            Some(decode_path_segment(token)?),
            rest,
            format!("{prefix_head}/{token}"),
        )
    } else {
        (None, remainder, prefix_head)
    };
    let (encoded_name, sub_path, redirect) =
        if let Some((name, path)) = endpoint_and_path.split_once('/') {
            (name, path, false)
        } else {
            (endpoint_and_path, "", true)
        };
    if encoded_name.is_empty() {
        return Err(Box::new(error_response(
            StatusCode::BAD_REQUEST,
            "proxy endpoint name is empty",
        )));
    }
    let encoded_name = decode_path_segment(encoded_name)?;
    Ok(ProxyRoute {
        proxy_prefix: format!("{token_prefix}/{encoded_name}"),
        encoded_name,
        sub_path: sub_path.to_string(),
        token,
        redirect,
        relay_peer,
    })
}

fn proxy_subdomain(headers: &HeaderMap) -> Option<String> {
    let host = headers
        .get(&X_FORWARDED_HOST)
        .or_else(|| headers.get(header::HOST))?
        .to_str()
        .ok()?
        .split(',')
        .next()?
        .split(':')
        .next()?
        .trim()
        .to_ascii_lowercase();
    let labels = host.split('.').collect::<Vec<_>>();
    let proxy_index = labels.iter().position(|label| *label == "proxy")?;
    (proxy_index > 0).then(|| labels[..proxy_index].join("."))
}

fn subdomain_proxy_route(headers: &HeaderMap, uri: &Uri) -> Option<ProxyRoute> {
    let encoded_name = proxy_subdomain(headers)?;
    Some(ProxyRoute {
        encoded_name,
        sub_path: uri.path().trim_start_matches('/').to_string(),
        token: None,
        proxy_prefix: String::new(),
        redirect: false,
        relay_peer: None,
    })
}

fn decode_path_segment(value: &str) -> Result<String, Box<Response<Body>>> {
    percent_decode_str(value)
        .decode_utf8()
        .map(|value| value.into_owned())
        .map_err(|_| {
            Box::new(error_response(
                StatusCode::BAD_REQUEST,
                "proxy route is not valid UTF-8",
            ))
        })
}

fn method_allowed(method: &Method) -> bool {
    PROXY_METHODS.contains(&method.as_str())
}

fn proxy_route_for_request(
    headers: &HeaderMap,
    uri: &Uri,
) -> Result<Option<ProxyRoute>, Box<Response<Body>>> {
    if uri.path().starts_with(PROXY_PATH_PREFIX) {
        return parse_proxy_route(uri).map(Some);
    }
    Ok(subdomain_proxy_route(headers, uri))
}

async fn verified_identity(
    state: &AppState,
    headers: &HeaderMap,
    route: &ProxyRoute,
    peer: SocketAddr,
    direct_connection: bool,
) -> Result<auth::VerifiedIdentity, Box<Response<Body>>> {
    match state
        .verifier
        .verify_request(
            headers,
            route.token.as_deref(),
            peer.ip(),
            direct_connection,
        )
        .await
    {
        VerifyOutcome::Verified(identity) => Ok(identity),
        VerifyOutcome::Anonymous => Ok(anonymous_identity()),
        VerifyOutcome::Invalid | VerifyOutcome::Missing => Err(Box::new(error_response(
            StatusCode::UNAUTHORIZED,
            "authentication required",
        ))),
    }
}

fn anonymous_identity() -> auth::VerifiedIdentity {
    auth::VerifiedIdentity {
        user_id: "anonymous".to_string(),
        role: auth::ADMIN_ROLE.to_string(),
        audience: None,
        job_id: None,
        attempt_uid: None,
        endpoint: None,
        federation_peer: None,
        expires_at: u64::MAX,
    }
}

fn identity_header(identity: &auth::VerifiedIdentity) -> Result<HeaderValue, Box<Response<Body>>> {
    let payload = serde_json::to_string(identity).map_err(|error| {
        Box::new(error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("failed to encode verified identity: {error}"),
        ))
    })?;
    HeaderValue::from_str(&utf8_percent_encode(&payload, NON_ALPHANUMERIC).to_string()).map_err(
        |error| {
            Box::new(error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("failed to prepare verified identity: {error}"),
            ))
        },
    )
}

fn controller_identity(outcome: VerifyOutcome) -> Result<Option<HeaderValue>, Box<Response<Body>>> {
    match outcome {
        VerifyOutcome::Verified(identity) => Ok(Some(identity_header(&identity)?)),
        VerifyOutcome::Anonymous => Ok(Some(identity_header(&anonymous_identity())?)),
        VerifyOutcome::Missing => Ok(None),
        VerifyOutcome::Invalid => Err(Box::new(error_response(
            StatusCode::UNAUTHORIZED,
            "authentication failed",
        ))),
    }
}

fn authorize_mapping(
    mapping: &EndpointMapping,
    identity: &auth::VerifiedIdentity,
) -> Result<(), Box<Response<Body>>> {
    if mapping.link_access {
        if identity
            .endpoint
            .as_ref()
            .is_some_and(|endpoint| endpoint != &mapping.name)
        {
            return Err(Box::new(error_response(
                StatusCode::FORBIDDEN,
                "token not valid for this endpoint",
            )));
        }
    } else if identity.endpoint.is_some() {
        return Err(Box::new(error_response(
            StatusCode::FORBIDDEN,
            "endpoint-scoped token cannot access this endpoint",
        )));
    }
    Ok(())
}

fn redirect_decision(route: &ProxyRoute, query: Option<&str>) -> NativeDecision {
    let query = query.map(|value| format!("?{value}")).unwrap_or_default();
    let location = format!("{}/{query}", route.proxy_prefix);
    let response = Response::builder()
        .status(StatusCode::TEMPORARY_REDIRECT)
        .header(header::LOCATION, location)
        .body(Body::empty())
        .expect("proxy redirect is valid");
    NativeDecision::Response(Box::new(response))
}

fn federation_decision(
    direction: FederationDirection,
    route: ProxyRoute,
    mapping: EndpointMapping,
    peer_id: String,
    query: Option<&str>,
    local_upstream: Option<String>,
) -> NativeDecision {
    NativeDecision::Federation(FederationDecision {
        direction,
        encoded_name: route.encoded_name,
        sub_path: route.sub_path,
        query: query.unwrap_or_default().to_string(),
        proxy_prefix: route.proxy_prefix,
        peer_id,
        task_id: mapping.task_id,
        token: None,
        local_upstream,
        timeout_seconds: mapping.timeout_seconds,
    })
}

/// A cluster-tagged capability URL (`/proxy/t/cluster=<peer>/<token>/<name>/...`): the
/// parent forwards it to the named peer's proxy without resolving or authenticating
/// it locally. The child owns and validates the token exactly as for a direct call.
fn relay_decision(route: ProxyRoute, peer_id: String, query: Option<&str>) -> NativeDecision {
    NativeDecision::Federation(FederationDecision {
        direction: FederationDirection::Relay,
        encoded_name: route.encoded_name,
        sub_path: route.sub_path,
        query: query.unwrap_or_default().to_string(),
        proxy_prefix: route.proxy_prefix,
        peer_id,
        task_id: None,
        token: route.token,
        local_upstream: None,
        timeout_seconds: None,
    })
}

fn local_proxy_decision(
    route: ProxyRoute,
    mapping: EndpointMapping,
    query: Option<&str>,
) -> NativeDecision {
    let upstream = match endpoint_uri(&mapping.address, &route.sub_path, query) {
        Ok(upstream) => upstream,
        Err(error) => {
            return NativeDecision::Response(Box::new(error_response(
                StatusCode::BAD_GATEWAY,
                &error,
            )))
        }
    };
    let proxy_prefix = match HeaderValue::from_str(&route.proxy_prefix) {
        Ok(proxy_prefix) => proxy_prefix,
        Err(error) => {
            return NativeDecision::Response(Box::new(error_response(
                StatusCode::BAD_REQUEST,
                &format!("invalid proxy prefix: {error}"),
            )))
        }
    };
    NativeDecision::Proxy(ProxyDecision {
        upstream,
        proxy_prefix: Some(proxy_prefix),
        upstream_authorization: None,
        timeout: mapping
            .timeout_seconds
            .filter(|timeout| timeout.is_finite() && *timeout > 0.0)
            .map(Duration::from_secs_f64)
            .unwrap_or(DEFAULT_PROXY_TIMEOUT),
    })
}

fn is_log_server_read_only_allowed(method: &Method, sub_path: &str) -> bool {
    let Ok(decoded) = decode_request_path(sub_path) else {
        return false;
    };
    let normalized = decoded.trim_start_matches('/');
    if normalized == "debug"
        || normalized.starts_with("debug/")
        || normalized.split('/').any(|segment| segment == "..")
    {
        return false;
    }
    if method == Method::GET || method == Method::HEAD {
        return true;
    }
    if method == Method::POST {
        return LOG_SERVER_READ_ONLY_POST_PATHS.contains(&normalized);
    }
    false
}

fn mapping_decision(
    method: &Method,
    route: ProxyRoute,
    mapping: EndpointMapping,
    identity: auth::VerifiedIdentity,
    query: Option<&str>,
) -> NativeDecision {
    if let Some(peer_id) = identity.federation_peer {
        if mapping.peer_id.is_some() {
            return NativeDecision::Response(Box::new(error_response(
                StatusCode::FORBIDDEN,
                "federation peers cannot traverse a mirrored endpoint",
            )));
        }
        let local_upstream = match endpoint_uri(&mapping.address, &route.sub_path, query) {
            Ok(upstream) => Some(upstream.to_string()),
            Err(error) => {
                return NativeDecision::Response(Box::new(error_response(
                    StatusCode::BAD_GATEWAY,
                    &error,
                )))
            }
        };
        return federation_decision(
            FederationDirection::Inbound,
            route,
            mapping,
            peer_id,
            query,
            local_upstream,
        );
    }
    if let Err(response) = authorize_mapping(&mapping, &identity) {
        return NativeDecision::Response(response);
    }
    if route.redirect {
        return redirect_decision(&route, query);
    }
    if let Some(peer_id) = mapping.peer_id.clone() {
        if route.proxy_prefix.is_empty() {
            return NativeDecision::Response(Box::new(error_response(
                StatusCode::BAD_GATEWAY,
                "federated endpoints require a path-style proxy URL",
            )));
        }
        return federation_decision(
            FederationDirection::Outbound,
            route,
            mapping,
            peer_id,
            query,
            None,
        );
    }
    if mapping.name == LOG_SERVER_ENDPOINT_NAME {
        if identity.role != auth::ADMIN_ROLE
            && !is_log_server_read_only_allowed(method, &route.sub_path)
        {
            return NativeDecision::Response(Box::new(error_response(
                StatusCode::FORBIDDEN,
                "log server proxy is read-only",
            )));
        }
        let local_upstream = match endpoint_uri(&mapping.address, &route.sub_path, query) {
            Ok(upstream) => Some(upstream.to_string()),
            Err(error) => {
                return NativeDecision::Response(Box::new(error_response(
                    StatusCode::BAD_GATEWAY,
                    &error,
                )))
            }
        };
        return federation_decision(
            FederationDirection::LogServer,
            route,
            mapping,
            String::new(),
            query,
            local_upstream,
        );
    }
    local_proxy_decision(route, mapping, query)
}

async fn native_decision(
    state: &AppState,
    request_headers: &HeaderMap,
    request_method: &Method,
    request_uri: &Uri,
    peer: SocketAddr,
    direct_connection: bool,
) -> NativeDecision {
    if !state.control.is_ready() {
        return if request_uri.path().starts_with(PROXY_PATH_PREFIX)
            || proxy_subdomain(request_headers).is_some()
        {
            NativeDecision::Response(Box::new(error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "endpoint registry unavailable",
            )))
        } else {
            NativeDecision::ControllerProxy
        };
    }
    if !method_allowed(request_method) {
        return NativeDecision::Response(Box::new(error_response(
            StatusCode::METHOD_NOT_ALLOWED,
            "proxy method not allowed",
        )));
    }
    let route = match proxy_route_for_request(request_headers, request_uri) {
        Ok(Some(route)) => route,
        Ok(None) => return NativeDecision::ControllerProxy,
        Err(response) => return NativeDecision::Response(response),
    };
    if let Some(peer_id) = route.relay_peer.clone() {
        // A cluster-tagged capability URL. Do not resolve or authenticate it here:
        // the child owns and validates the token. A tagless leading segment (no
        // trailing sub-path) still redirects to the canonical slashed form, keeping
        // the external `cluster=<peer>` prefix so the follow-up request relays.
        if route.redirect {
            return redirect_decision(&route, request_uri.query());
        }
        return relay_decision(route, peer_id, request_uri.query());
    }
    let resolved = match state.control.resolve(&route.encoded_name) {
        Ok(resolved) => resolved,
        Err(error) => {
            return NativeDecision::Response(Box::new(error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                &error,
            )))
        }
    };
    let identity =
        match verified_identity(state, request_headers, &route, peer, direct_connection).await {
            Ok(identity) => identity,
            Err(response) => return NativeDecision::Response(response),
        };
    let Some(mapping) = resolved else {
        return NativeDecision::Response(Box::new(error_response(
            StatusCode::NOT_FOUND,
            &format!("No endpoint '{}'", route.encoded_name),
        )));
    };
    mapping_decision(
        request_method,
        route,
        mapping,
        identity,
        request_uri.query(),
    )
}

async fn send(
    client: &HttpsClient,
    mut request: Request,
    uri: Uri,
    mode: ForwardMode,
) -> Response<Body> {
    let upstream_uri = uri.clone();
    *request.uri_mut() = uri;
    let (is_proxy, response_proxy_prefix, timeout) = match mode {
        ForwardMode::Controller { identity } => {
            prepare_controller_request(request.headers_mut(), identity);
            (false, None, None)
        }
        ForwardMode::Proxy {
            proxy_prefix,
            upstream_authorization,
            timeout,
        } => {
            prepare_proxy_request(
                request.headers_mut(),
                proxy_prefix.clone(),
                upstream_authorization,
            );
            (true, proxy_prefix, Some(timeout))
        }
    };

    let response = if let Some(timeout) = timeout {
        match tokio::time::timeout(timeout, client.request(request)).await {
            Ok(response) => response,
            Err(_) => {
                return error_response(
                    StatusCode::GATEWAY_TIMEOUT,
                    &format!("upstream timeout after {}s", timeout.as_secs_f64()),
                )
            }
        }
    } else {
        client.request(request).await
    };
    match response {
        Ok(response) => {
            if is_proxy && response.status() == StatusCode::UNAUTHORIZED {
                return error_response(
                    StatusCode::BAD_GATEWAY,
                    "upstream refused the controller (401)",
                );
            }
            let (mut parts, body) = response.into_parts();
            if is_proxy {
                prepare_proxy_response(
                    &mut parts.headers,
                    &upstream_uri,
                    response_proxy_prefix.as_ref(),
                );
            } else {
                remove_connection_headers(&mut parts.headers);
                remove_internal_headers(&mut parts.headers);
            }
            let body = if let Some(timeout) = timeout {
                let stream = Body::new(body)
                    .into_data_stream()
                    .timeout(timeout)
                    .map(move |item| match item {
                        Ok(Ok(bytes)) => Ok(bytes),
                        Ok(Err(error)) => Err(std::io::Error::other(error)),
                        Err(_) => Err(std::io::Error::new(
                            std::io::ErrorKind::TimedOut,
                            format!("upstream stream idle for {}s", timeout.as_secs_f64()),
                        )),
                    });
                Body::from_stream(stream)
            } else {
                Body::new(body)
            };
            Response::from_parts(parts, body)
        }
        Err(error) => error_response(
            StatusCode::BAD_GATEWAY,
            &format!("upstream transport error: {error}"),
        ),
    }
}

async fn forward_controller(
    state: &AppState,
    request: Request,
    decoded_path: &str,
    peer: SocketAddr,
    direct_connection: bool,
) -> Response<Body> {
    let auth = state
        .verifier
        .verify_request(request.headers(), None, peer.ip(), direct_connection)
        .await;
    if matches!(auth, VerifyOutcome::Missing) && decoded_path.starts_with(RPC_PATH_PREFIX) {
        return error_response(StatusCode::UNAUTHORIZED, "authentication required");
    }
    let identity = match controller_identity(auth) {
        Ok(identity) => identity,
        Err(response) => return *response,
    };
    let uri = match controller_uri(&state.controller_url, request.uri()) {
        Ok(uri) => uri,
        Err(response) => return *response,
    };
    send(
        &state.controller_client,
        request,
        uri,
        ForwardMode::Controller { identity },
    )
    .await
}

async fn ingress(
    State(state): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    request: Request,
) -> Response<Body> {
    let rpc_timer = RpcRequestTimer::begin(&state.control.rpc_metrics, &request);
    let proxy_timer = ProxyRequestTimer::begin(&state.control.proxy_metrics, &request);
    // Count request bytes as the upstream reads the wrapped body.
    let request = match &proxy_timer {
        Some(timer) => timer.wrap_request_body(request),
        None => request,
    };
    let response = ingress_inner(state, peer, request).await;
    if let Some(timer) = rpc_timer {
        timer.finish(response.status());
    }
    // Record status/latency and wrap the response body to count response bytes.
    match proxy_timer {
        Some(timer) => timer.finish(response),
        None => response,
    }
}

async fn ingress_inner(
    state: Arc<AppState>,
    peer: SocketAddr,
    mut request: Request,
) -> Response<Body> {
    let direct_connection = !request.headers().contains_key(&X_FORWARDED_FOR);
    let raw_proxy_path = request.uri().path().starts_with(PROXY_PATH_PREFIX);
    let decoded_path = if raw_proxy_path {
        None
    } else {
        match decode_request_path(request.uri().path()) {
            Ok(path) => Some(path),
            Err(response) => return *response,
        }
    };
    if let Some(decoded) = decoded_path.as_deref() {
        if is_internal_path(decoded) {
            return error_response(StatusCode::NOT_FOUND, "route not found");
        }
        // Reject percent-encoded `/proxy/` prefixes (e.g. `/%70roxy/...` or
        // `/proxy%2f...`) instead of letting them fall through to the controller.
        if decoded.starts_with(PROXY_PATH_PREFIX) {
            return error_response(StatusCode::BAD_REQUEST, "invalid proxy route");
        }
    }
    let proxy_request = raw_proxy_path || proxy_subdomain(request.headers()).is_some();
    prepare_public_headers(request.headers_mut(), peer);

    if proxy_request {
        match native_decision(
            &state,
            request.headers(),
            request.method(),
            request.uri(),
            peer,
            direct_connection,
        )
        .await
        {
            NativeDecision::Proxy(decision) => {
                return send(
                    &state.upstream_client,
                    request,
                    decision.upstream,
                    ForwardMode::Proxy {
                        proxy_prefix: decision.proxy_prefix,
                        upstream_authorization: decision.upstream_authorization,
                        timeout: decision.timeout,
                    },
                )
                .await;
            }
            NativeDecision::Response(response) => return *response,
            NativeDecision::ControllerProxy => {
                let path = decoded_path.unwrap_or_else(|| request.uri().path().to_string());
                return forward_controller(&state, request, &path, peer, direct_connection).await;
            }
            NativeDecision::Federation(federation) => {
                let decision = decision(&state, &federation).await;
                return match decision {
                    Ok(decision) => {
                        send(
                            &state.upstream_client,
                            request,
                            decision.upstream,
                            ForwardMode::Proxy {
                                proxy_prefix: decision.proxy_prefix,
                                upstream_authorization: decision.upstream_authorization,
                                timeout: decision.timeout,
                            },
                        )
                        .await
                    }
                    Err(response) => *response,
                };
            }
        }
    }

    let path = decoded_path.unwrap_or_else(|| request.uri().path().to_string());
    forward_controller(&state, request, &path, peer, direct_connection).await
}

pub fn app(config: ProxyConfig, control: ProxyControl) -> Result<Router, String> {
    let decision_secret = HeaderValue::from_str(&config.decision_secret)
        .map_err(|error| format!("decision secret is not a valid header value: {error}"))?;
    let verifier = NativeVerifier::new(config.auth, Arc::clone(&control.stats))?;
    let state = Arc::new(AppState {
        controller_url: config.controller_url.trim_end_matches('/').to_string(),
        decision_secret,
        decision_client: client(8),
        controller_client: client(64),
        upstream_client: client(UPSTREAM_IDLE_CONNECTIONS_PER_HOST),
        control,
        verifier,
    });
    Ok(Router::new().fallback(any(ingress)).with_state(state))
}

pub async fn serve(
    listener: TcpListener,
    config: ProxyConfig,
    control: ProxyControl,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<(), String> {
    let app = app(config, control)?;
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown)
    .await
    .map_err(|error| format!("native proxy server failed: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mapping(endpoint_id: &str, name: &str) -> EndpointMapping {
        EndpointMapping {
            endpoint_id: endpoint_id.to_string(),
            name: name.to_string(),
            address: "http://127.0.0.1:8080".to_string(),
            link_access: false,
            peer_id: None,
            task_id: Some("/job/task".to_string()),
            timeout_seconds: None,
            lease_deadline_epoch_ms: Some(4_000_000_000_000),
        }
    }

    #[test]
    fn mapping_delta_is_atomic_and_generation_checked() {
        let control = ProxyControl::default();
        control
            .replace_registry(RegistrySnapshot {
                generation: 7,
                endpoints: vec![mapping("a", "/a"), mapping("b", "/b")],
            })
            .unwrap();

        control
            .update_mappings(MappingDelta {
                base_generation: 6,
                next_generation: 7,
                upserts: vec![mapping("c", "/c")],
                deletes: vec!["a".to_string()],
            })
            .unwrap_err();
        assert_eq!(control.stats().unwrap().registry_generation, 7);
        assert_eq!(control.resolve("a").unwrap().unwrap().endpoint_id, "a");
        assert!(control.resolve("c").unwrap().is_none());

        control
            .update_mappings(MappingDelta {
                base_generation: 7,
                next_generation: 8,
                upserts: vec![mapping("c", "/c")],
                deletes: vec!["a".to_string()],
            })
            .unwrap();
        assert_eq!(control.stats().unwrap().registry_generation, 8);
        assert!(control.resolve("a").unwrap().is_none());
        assert_eq!(control.resolve("b").unwrap().unwrap().endpoint_id, "b");
        assert_eq!(control.resolve("c").unwrap().unwrap().endpoint_id, "c");
    }

    #[test]
    fn proxy_request_strips_caller_credentials() {
        let mut headers = HeaderMap::new();
        for (name, value) in [
            ("authorization", "Bearer caller"),
            ("cookie", "session=caller"),
            ("cf-access-jwt-assertion", "edge-assertion"),
            ("cf-access-token", "caller-access-jwt"),
            ("cf-access-client-id", "svc.access"),
            ("cf-access-client-secret", "svc-secret"),
            ("x-session-id", "conversation-123"),
        ] {
            headers.insert(name, HeaderValue::from_static(value));
        }

        prepare_proxy_request(&mut headers, None, None);

        let mut forwarded: Vec<&str> = headers.keys().map(HeaderName::as_str).collect();
        forwarded.sort_unstable();
        assert_eq!(forwarded, vec!["x-forwarded-proto", "x-session-id"]);
    }

    fn route(path: &str) -> ProxyRoute {
        parse_proxy_route(&path.parse::<Uri>().unwrap()).unwrap()
    }

    #[test]
    fn relay_route_parses_the_cluster_tag_and_keeps_the_capability_path() {
        let r = route("/proxy/t/cluster=cw-rno2a/tok123/serve.model/v1/models");
        assert_eq!(r.relay_peer.as_deref(), Some("cw-rno2a"));
        assert_eq!(r.token.as_deref(), Some("tok123"));
        assert_eq!(r.encoded_name, "serve.model");
        assert_eq!(r.sub_path, "v1/models");
        assert!(!r.redirect);
        // The external prefix keeps the cluster tag so a redirect round-trips.
        assert_eq!(
            r.proxy_prefix,
            "/proxy/t/cluster=cw-rno2a/tok123/serve.model"
        );
    }

    #[test]
    fn relay_route_without_a_subpath_redirects_to_the_slashed_form() {
        let r = route("/proxy/t/cluster=cw-rno2a/tok123/serve.model");
        assert_eq!(r.relay_peer.as_deref(), Some("cw-rno2a"));
        assert!(r.redirect);
    }

    #[test]
    fn relay_route_requires_a_cluster_and_token_path() {
        assert!(parse_proxy_route(
            &"/proxy/t/cluster=/tok123/serve.model"
                .parse::<Uri>()
                .unwrap()
        )
        .is_err());
        assert!(parse_proxy_route(&"/proxy/t/cluster=cw-rno2a".parse::<Uri>().unwrap()).is_err());
    }

    #[test]
    fn a_local_capability_route_is_not_a_relay() {
        let r = route("/proxy/t/tok123/serve.model/v1");
        assert_eq!(r.relay_peer, None);
        assert_eq!(r.token.as_deref(), Some("tok123"));
        assert_eq!(r.encoded_name, "serve.model");
    }

    #[test]
    fn a_tagless_endpoint_route_is_not_a_relay() {
        // A `<cluster>/<name>` shape with no `t/` marker stays a local endpoint
        // lookup, so the relay never exposes non-capability access to the child.
        let r = route("/proxy/cw-rno2a/v1/models");
        assert_eq!(r.relay_peer, None);
        assert_eq!(r.encoded_name, "cw-rno2a");
        assert_eq!(r.sub_path, "v1/models");
    }

    #[test]
    fn mapping_delta_rejects_duplicate_ids_without_mutation() {
        let control = ProxyControl::default();
        control
            .replace_registry(RegistrySnapshot {
                generation: 1,
                endpoints: vec![mapping("a", "/a")],
            })
            .unwrap();
        control
            .update_mappings(MappingDelta {
                base_generation: 1,
                next_generation: 2,
                upserts: vec![mapping("a", "/new")],
                deletes: vec!["a".to_string()],
            })
            .unwrap_err();
        assert_eq!(control.stats().unwrap().registry_generation, 1);
        assert_eq!(control.resolve("a").unwrap().unwrap().name, "/a");
    }

    #[test]
    fn log_server_read_only_policy_allows_reads_and_blocks_writes_and_debug() {
        assert!(is_log_server_read_only_allowed(&Method::GET, ""));
        assert!(is_log_server_read_only_allowed(&Method::GET, "health"));
        assert!(is_log_server_read_only_allowed(&Method::GET, "api/server"));
        assert!(is_log_server_read_only_allowed(
            &Method::POST,
            "finelog.logging.LogService/FetchLogs"
        ));
        assert!(is_log_server_read_only_allowed(
            &Method::POST,
            "finelog.stats.StatsService/Query"
        ));
        assert!(is_log_server_read_only_allowed(
            &Method::POST,
            "finelog.stats.StatsService/ListNamespaces"
        ));

        assert!(!is_log_server_read_only_allowed(
            &Method::POST,
            "finelog.logging.LogService/PushLogs"
        ));
        assert!(!is_log_server_read_only_allowed(
            &Method::POST,
            "finelog.stats.StatsService/WriteRows"
        ));
        assert!(!is_log_server_read_only_allowed(
            &Method::POST,
            "finelog.stats.StatsService/RegisterTable"
        ));
        assert!(!is_log_server_read_only_allowed(
            &Method::POST,
            "finelog.stats.StatsService/DropTable"
        ));
        assert!(!is_log_server_read_only_allowed(
            &Method::POST,
            "v1/telemetry"
        ));
        assert!(!is_log_server_read_only_allowed(
            &Method::GET,
            "debug/segments"
        ));
        assert!(!is_log_server_read_only_allowed(
            &Method::DELETE,
            "api/server"
        ));
        assert!(!is_log_server_read_only_allowed(
            &Method::GET,
            "%64ebug/segments"
        ));
        assert!(!is_log_server_read_only_allowed(
            &Method::GET,
            "debug%2fsegments"
        ));
        assert!(!is_log_server_read_only_allowed(
            &Method::GET,
            "foo/../debug/segments"
        ));
        assert!(!is_log_server_read_only_allowed(&Method::GET, "%ff"));
    }

    #[test]
    fn controller_uri_requires_leading_slash_and_preserves_query() {
        let uri = controller_uri("http://127.0.0.1:8080", &"/health?a=1".parse().unwrap()).unwrap();
        assert_eq!(uri, "http://127.0.0.1:8080/health?a=1");
        assert!(controller_uri("http://127.0.0.1:8080", &"*".parse().unwrap()).is_err());
    }

    #[test]
    fn proxy_route_preserves_raw_subpath_percent_encoding() {
        let r = route("/proxy/serve.model/items/a%2Fb");
        assert_eq!(r.encoded_name, "serve.model");
        assert_eq!(r.sub_path, "items/a%2Fb");
    }

    fn enforcing_auth_config() -> NativeAuthConfig {
        NativeAuthConfig {
            mode: auth::NativeAuthMode::Enforcing,
            issuers: vec!["test-cluster".to_string()],
            jwks: jsonwebtoken::jwk::JwkSet { keys: vec![] },
            leeway_seconds: 0,
            cache_capacity: 16,
            cache_ttl_seconds: 60,
            trusted_cidrs: vec![],
            control_audience: "iris".to_string(),
            proxy_audience: "iris-proxy".to_string(),
            proxy_scope: "proxy".to_string(),
            federation_audience: "federation".to_string(),
            session_cookie: "iris_session".to_string(),
            iap_public_keys_url: "https://example.invalid/keys".to_string(),
            iap_issuer: "https://cloud.google.com/iap".to_string(),
            iap_audience: None,
            cf_access_team_domain: None,
            cf_access_audience: None,
            cf_access_allowed_domains: vec![],
            cf_access_domain_role: "user".to_string(),
            cf_access_service_tokens: HashMap::new(),
            cf_access_unprovisioned_role: None,
            federation_keys: HashMap::new(),
            admin_users: vec![],
            user_roles: HashMap::new(),
            default_user_role: "user".to_string(),
        }
    }

    async fn send_raw_http_request(
        addr: SocketAddr,
        method: &str,
        raw_target: &str,
        extra_headers: &[(&str, &str)],
    ) -> (u16, String) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpStream;

        let mut stream = TcpStream::connect(addr).await.unwrap();
        let mut req =
            format!("{method} {raw_target} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n");
        for (name, value) in extra_headers {
            req.push_str(&format!("{name}: {value}\r\n"));
        }
        req.push_str("\r\n");
        stream.write_all(req.as_bytes()).await.unwrap();

        let mut raw_response = Vec::new();
        stream.read_to_end(&mut raw_response).await.unwrap();
        let text = String::from_utf8_lossy(&raw_response).into_owned();
        let status_line = text.lines().next().unwrap();
        let status = status_line
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse::<u16>()
            .unwrap();
        (status, text)
    }

    #[tokio::test]
    async fn ingress_blocks_percent_encoded_rpc_decision_and_proxy_paths() {
        use std::sync::atomic::AtomicUsize;

        let controller_hits = Arc::new(AtomicUsize::new(0));
        let recorded_identity = Arc::new(std::sync::Mutex::new(Vec::<Option<String>>::new()));
        let recorded_decision_secret =
            Arc::new(std::sync::Mutex::new(Vec::<Option<String>>::new()));
        let hits_clone = Arc::clone(&controller_hits);
        let identity_clone = Arc::clone(&recorded_identity);
        let secret_clone = Arc::clone(&recorded_decision_secret);

        let controller_app = Router::new().fallback(any(move |request: Request| {
            let hits = Arc::clone(&hits_clone);
            let identities = Arc::clone(&identity_clone);
            let secrets = Arc::clone(&secret_clone);
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                let identity = request
                    .headers()
                    .get(IDENTITY_HEADER)
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_string);
                identities.lock().unwrap().push(identity);
                let decision_secret = request
                    .headers()
                    .get(DECISION_SECRET_HEADER)
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_string);
                secrets.lock().unwrap().push(decision_secret);
                Response::builder()
                    .status(StatusCode::OK)
                    .header(UPSTREAM_AUTHORIZATION_HEADER, "Bearer leaked")
                    .body(Body::from("ok"))
                    .unwrap()
            }
        }));
        let controller_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let controller_addr = controller_listener.local_addr().unwrap();
        let controller_task = tokio::spawn(async move {
            axum::serve(controller_listener, controller_app)
                .await
                .unwrap();
        });

        let control = ProxyControl::default();
        control
            .replace_registry(RegistrySnapshot {
                generation: 1,
                endpoints: vec![mapping("svc", "/svc")],
            })
            .unwrap();
        let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_addr = proxy_listener.local_addr().unwrap();
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        let proxy_task = tokio::spawn(async move {
            serve(
                proxy_listener,
                ProxyConfig {
                    controller_url: format!("http://{controller_addr}"),
                    decision_secret: "test-secret".to_string(),
                    auth: enforcing_auth_config(),
                },
                control,
                async move {
                    let _ = shutdown_rx.await;
                },
            )
            .await
            .unwrap();
        });

        let forwarded = [("X-Forwarded-For", "203.0.113.10")];

        // Percent-encoded RPC paths with missing credentials must fail with 401
        // and never reach the private controller listener.
        for encoded_rpc in [
            "/%69ris.cluster.ControllerService/ListJobs",
            "/%69%72%69%73.cluster.EndpointService/ListEndpoints",
            "/iris.cluster.ControllerService%2fListJobs",
        ] {
            let (status, _) =
                send_raw_http_request(proxy_addr, "POST", encoded_rpc, &forwarded).await;
            assert_eq!(status, 401, "expected 401 for {encoded_rpc}");
        }

        // Invalid UTF-8 in request path must be rejected with 400.
        let (status, _) = send_raw_http_request(
            proxy_addr,
            "POST",
            "/%69ris.cluster.ControllerService/%ff",
            &forwarded,
        )
        .await;
        assert_eq!(status, 400);

        // Literal and percent-encoded internal decision paths must return 404
        // even on a direct loopback connection (no X-Forwarded-For).
        for decision_path in [
            DECISION_PATH,
            "/%5firis/internal/proxy-decision",
            "/_iris%2finternal/proxy-decision",
            "/_iris/internal/proxy%2ddecision",
            "/%5Firis%2Finternal%2Fproxy-decision",
        ] {
            let (status, _) = send_raw_http_request(proxy_addr, "POST", decision_path, &[]).await;
            assert_eq!(status, 404, "expected 404 for {decision_path}");
        }

        // Percent-encoded /proxy/ prefixes must be rejected with 400 rather than
        // falling through to the controller, and literal /proxy/ with missing
        // credentials must return 401.
        for encoded_proxy in ["/%70roxy/svc/echo", "/proxy%2fsvc/echo"] {
            let (status, _) =
                send_raw_http_request(proxy_addr, "GET", encoded_proxy, &forwarded).await;
            assert_eq!(status, 400, "expected 400 for {encoded_proxy}");
        }
        let (status, _) =
            send_raw_http_request(proxy_addr, "GET", "/proxy/svc/echo", &forwarded).await;
        assert_eq!(status, 401);

        assert_eq!(
            controller_hits.load(Ordering::SeqCst),
            0,
            "blocked requests must never reach the private controller"
        );

        // Public routes still reach the controller without an identity header
        // or the internal decision secret (even if the caller tries to spoof it),
        // and internal response headers are stripped before leaving the proxy.
        let (status, raw_response) = send_raw_http_request(
            proxy_addr,
            "GET",
            "/health",
            &[
                ("X-Forwarded-For", "203.0.113.10"),
                (DECISION_SECRET_HEADER, "caller-spoof"),
            ],
        )
        .await;
        assert_eq!(status, 200);
        assert!(!raw_response
            .to_ascii_lowercase()
            .contains(UPSTREAM_AUTHORIZATION_HEADER));
        assert_eq!(controller_hits.load(Ordering::SeqCst), 1);
        assert_eq!(recorded_identity.lock().unwrap().as_slice(), &[None]);
        assert_eq!(recorded_decision_secret.lock().unwrap().as_slice(), &[None]);

        let _ = shutdown_tx.send(());
        let _ = proxy_task.await;
        controller_task.abort();
    }
}
