// Copyright The Marin Authors
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use std::{net::IpAddr, str::FromStr};

use axum::http::{header, HeaderMap, HeaderName};
use ipnet::IpNet;
use jsonwebtoken::jwk::{Jwk, JwkSet};
use jsonwebtoken::{decode, decode_header, Algorithm, DecodingKey, Validation};
use moka::sync::Cache;
use serde::Deserialize;
use tokio::sync::Mutex;

const IAP_KEYS_TTL: Duration = Duration::from_secs(3600);
const IAP_FETCH_TIMEOUT: Duration = Duration::from_secs(10);
pub(crate) const ADMIN_ROLE: &str = "admin";
pub(crate) const IAP_ASSERTION_HEADER: HeaderName =
    HeaderName::from_static("x-goog-iap-jwt-assertion");
pub(crate) const CF_ACCESS_ASSERTION_HEADER: HeaderName =
    HeaderName::from_static("cf-access-jwt-assertion");
const CF_ACCESS_COOKIE_NAME: &str = "CF_Authorization";

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeAuthMode {
    Permissive,
    Optional,
    Enforcing,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct CfAccessServiceToken {
    pub user_id: String,
    pub role: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct NativeAuthConfig {
    pub mode: NativeAuthMode,
    pub issuers: Vec<String>,
    pub jwks: JwkSet,
    pub leeway_seconds: u64,
    pub cache_capacity: u64,
    pub cache_ttl_seconds: u64,
    #[serde(default)]
    pub trusted_cidrs: Vec<String>,
    pub control_audience: String,
    pub proxy_audience: String,
    pub proxy_scope: String,
    pub federation_audience: String,
    pub session_cookie: String,
    pub iap_public_keys_url: String,
    pub iap_issuer: String,
    #[serde(default)]
    pub iap_audience: Option<String>,
    #[serde(default)]
    pub cf_access_team_domain: Option<String>,
    #[serde(default)]
    pub cf_access_audience: Option<String>,
    #[serde(default)]
    pub cf_access_allowed_domains: Vec<String>,
    #[serde(default = "default_user_role")]
    pub cf_access_domain_role: String,
    #[serde(default)]
    pub cf_access_service_tokens: HashMap<String, CfAccessServiceToken>,
    #[serde(default)]
    pub cf_access_unprovisioned_role: Option<String>,
    #[serde(default)]
    pub federation_keys: HashMap<String, String>,
    #[serde(default)]
    pub admin_users: Vec<String>,
    #[serde(default)]
    pub user_roles: HashMap<String, String>,
    pub default_user_role: String,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct VerifiedIdentity {
    pub user_id: String,
    pub role: String,
    pub audience: Option<String>,
    /// The job_id which owns this token, or None.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    /// The attempt_uid bound to this task token, or None.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attempt_uid: Option<String>,
    #[serde(skip)]
    pub endpoint: Option<String>,
    #[serde(skip)]
    pub federation_peer: Option<String>,
    #[serde(skip)]
    pub(crate) expires_at: u64,
}

#[derive(Debug)]
pub enum VerifyOutcome {
    Verified(VerifiedIdentity),
    Invalid,
    Missing,
    Anonymous,
}

#[derive(Default)]
pub(crate) struct CacheStats {
    hits: AtomicU64,
    misses: AtomicU64,
}

pub struct NativeVerifier {
    config: NativeAuthConfig,
    keys: Vec<(Option<String>, DecodingKey)>,
    federation_keys: Vec<(String, DecodingKey)>,
    iap: Option<IapVerifier>,
    cf_access: Option<CfAccessVerifier>,
    cache: Cache<[u8; 32], VerifiedIdentity>,
    stats: Arc<CacheStats>,
    trusted_networks: Vec<IpNet>,
}

#[derive(Debug, Deserialize)]
struct Claims {
    aud: String,
    exp: u64,
    sub: String,
    #[serde(default = "default_user_role")]
    role: String,
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    endpoint: Option<String>,
    #[serde(default)]
    job_id: Option<String>,
    #[serde(default)]
    attempt_uid: Option<String>,
}

#[derive(Debug, Deserialize)]
struct UnverifiedClaims {
    #[serde(default)]
    aud: String,
    #[serde(default)]
    iss: String,
}

#[derive(Debug, Deserialize)]
struct FederationClaims {
    #[serde(rename = "aud")]
    _aud: String,
    exp: u64,
    #[serde(rename = "iss")]
    _iss: String,
    sub: String,
}

#[derive(Debug, Deserialize)]
struct IapClaims {
    #[serde(rename = "aud")]
    _aud: String,
    exp: u64,
    email: String,
    #[serde(rename = "iss")]
    _iss: String,
}

#[derive(Debug, Deserialize)]
struct CfAccessClaims {
    exp: u64,
    #[serde(default)]
    email: Option<String>,
    #[serde(default)]
    common_name: Option<String>,
}

fn default_user_role() -> String {
    "user".to_string()
}

struct IapKeyCache {
    expires_at: Instant,
    keys: HashMap<String, DecodingKey>,
}

struct IapVerifier {
    audience: String,
    public_keys_url: String,
    issuer: String,
    admin_users: Vec<String>,
    user_roles: HashMap<String, String>,
    default_user_role: String,
    client: reqwest::Client,
    cache: Mutex<IapKeyCache>,
}

struct CfAccessVerifier {
    audience: String,
    certs_url: String,
    issuer: String,
    allowed_domains: Vec<String>,
    domain_role: String,
    service_tokens: HashMap<String, CfAccessServiceToken>,
    unprovisioned_role: Option<String>,
    admin_users: Vec<String>,
    user_roles: HashMap<String, String>,
    client: reqwest::Client,
    cache: Mutex<IapKeyCache>,
}

impl NativeVerifier {
    pub(crate) fn new(config: NativeAuthConfig, stats: Arc<CacheStats>) -> Result<Self, String> {
        let keys = config
            .jwks
            .keys
            .iter()
            .map(key_entry)
            .collect::<Result<Vec<_>, _>>()?;
        let cache = Cache::builder()
            .max_capacity(config.cache_capacity)
            .time_to_live(Duration::from_secs(config.cache_ttl_seconds))
            .build();
        let trusted_networks = config
            .trusted_cidrs
            .iter()
            .map(|cidr| {
                IpNet::from_str(cidr)
                    .map_err(|error| format!("invalid trusted CIDR {cidr:?}: {error}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let federation_keys = config
            .federation_keys
            .iter()
            .map(|(peer_id, pem)| {
                DecodingKey::from_ed_pem(pem.as_bytes())
                    .map(|key| (peer_id.clone(), key))
                    .map_err(|error| format!("invalid federation key for {peer_id:?}: {error}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let iap = config
            .iap_audience
            .as_ref()
            .map(|audience| {
                IapVerifier::new(
                    audience.clone(),
                    config.iap_public_keys_url.clone(),
                    config.iap_issuer.clone(),
                    config.admin_users.clone(),
                    config.user_roles.clone(),
                    config.default_user_role.clone(),
                )
            })
            .transpose()?;
        let cf_access = match (
            config.cf_access_team_domain.as_ref(),
            config.cf_access_audience.as_ref(),
        ) {
            (Some(team_domain), Some(audience)) => Some(CfAccessVerifier::new(
                team_domain.clone(),
                audience.clone(),
                config.cf_access_allowed_domains.clone(),
                config.cf_access_domain_role.clone(),
                config.cf_access_service_tokens.clone(),
                config.cf_access_unprovisioned_role.clone(),
                config.admin_users.clone(),
                config.user_roles.clone(),
            )?),
            _ => None,
        };
        Ok(Self {
            config,
            keys,
            federation_keys,
            iap,
            cf_access,
            cache,
            stats,
            trusted_networks,
        })
    }

    pub(crate) fn trusts_direct_peer(&self, peer_ip: IpAddr) -> bool {
        peer_ip.is_loopback()
            || self
                .trusted_networks
                .iter()
                .any(|network| network.contains(&peer_ip))
    }

    pub async fn verify_request(
        &self,
        headers: &HeaderMap,
        explicit_token: Option<&str>,
        peer_ip: IpAddr,
        direct_connection: bool,
    ) -> VerifyOutcome {
        let token = explicit_token
            .map(str::to_string)
            .or_else(|| bearer_token(headers))
            .or_else(|| session_cookie(headers, &self.config.session_cookie));
        if let Some(token) = token {
            return self.verify_cached(&token, || self.verify_token(&token));
        }
        if let Some(assertion) = headers
            .get(&IAP_ASSERTION_HEADER)
            .and_then(|value| value.to_str().ok())
        {
            let key = *blake3::hash(assertion.as_bytes()).as_bytes();
            if let Some(identity) = self.cached_identity(&key) {
                return VerifyOutcome::Verified(identity);
            }
            self.stats.misses.fetch_add(1, Ordering::Relaxed);
            let verified = match &self.iap {
                Some(iap) => iap.verify(assertion, self.config.leeway_seconds).await,
                None => Err("IAP assertion verification is not configured".to_string()),
            };
            return self.cache_result(key, verified);
        }
        let cf_assertion = headers
            .get(&CF_ACCESS_ASSERTION_HEADER)
            .and_then(|value| value.to_str().ok())
            .map(str::to_string)
            .or_else(|| {
                self.cf_access
                    .as_ref()
                    .and_then(|_| session_cookie(headers, CF_ACCESS_COOKIE_NAME))
            });
        if let Some(assertion) = cf_assertion {
            let key = *blake3::hash(assertion.as_bytes()).as_bytes();
            if let Some(identity) = self.cached_identity(&key) {
                return VerifyOutcome::Verified(identity);
            }
            self.stats.misses.fetch_add(1, Ordering::Relaxed);
            let verified = match &self.cf_access {
                Some(cf) => cf.verify(&assertion, self.config.leeway_seconds).await,
                None => Err("CF Access assertion verification is not configured".to_string()),
            };
            return self.cache_result(key, verified);
        }
        if direct_connection && self.trusts_direct_peer(peer_ip) {
            return VerifyOutcome::Anonymous;
        }
        if matches!(
            self.config.mode,
            NativeAuthMode::Permissive | NativeAuthMode::Optional
        ) {
            VerifyOutcome::Anonymous
        } else {
            VerifyOutcome::Missing
        }
    }

    fn verify_cached(
        &self,
        token: &str,
        verify: impl FnOnce() -> Result<VerifiedIdentity, String>,
    ) -> VerifyOutcome {
        let key = *blake3::hash(token.as_bytes()).as_bytes();
        if let Some(identity) = self.cached_identity(&key) {
            return VerifyOutcome::Verified(identity);
        }
        self.stats.misses.fetch_add(1, Ordering::Relaxed);
        self.cache_result(key, verify())
    }

    fn cached_identity(&self, key: &[u8; 32]) -> Option<VerifiedIdentity> {
        let identity = self.cache.get(key)?;
        if unix_time()
            <= identity
                .expires_at
                .saturating_add(self.config.leeway_seconds)
        {
            self.stats.hits.fetch_add(1, Ordering::Relaxed);
            return Some(identity);
        }
        self.cache.invalidate(key);
        None
    }

    fn cache_result(
        &self,
        key: [u8; 32],
        result: Result<VerifiedIdentity, String>,
    ) -> VerifyOutcome {
        match result {
            Ok(identity) => {
                self.cache.insert(key, identity.clone());
                VerifyOutcome::Verified(identity)
            }
            Err(_) if matches!(self.config.mode, NativeAuthMode::Permissive) => {
                VerifyOutcome::Anonymous
            }
            Err(_) => VerifyOutcome::Invalid,
        }
    }
}

impl CacheStats {
    pub(crate) fn snapshot(&self) -> (u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
        )
    }
}

impl NativeVerifier {
    fn verify_token(&self, token: &str) -> Result<VerifiedIdentity, String> {
        let unverified = jsonwebtoken::dangerous::insecure_decode::<UnverifiedClaims>(token)
            .map_err(|error| format!("invalid JWT claims: {error}"))?;
        if unverified.claims.aud == self.config.federation_audience {
            return self.verify_federation_token(token, &unverified.claims.iss);
        }
        if self.keys.is_empty() {
            return Err("native JWT verifier has no keys".to_string());
        }
        let header =
            decode_header(token).map_err(|error| format!("invalid JWT header: {error}"))?;
        let matched_keys = self
            .keys
            .iter()
            .filter(|(kid, _)| header.kid.is_some() && kid.as_ref() == header.kid.as_ref())
            .collect::<Vec<_>>();
        let candidate_keys = if matched_keys.is_empty() {
            self.keys.iter().collect::<Vec<_>>()
        } else {
            matched_keys
        };
        let mut last_error = None;
        for (_, key) in candidate_keys {
            let mut validation = Validation::new(Algorithm::EdDSA);
            validation.set_audience(&[&self.config.control_audience, &self.config.proxy_audience]);
            validation.set_issuer(&self.config.issuers);
            validation.leeway = self.config.leeway_seconds;
            validation.set_required_spec_claims(&["exp", "iat", "iss", "aud"]);
            match decode::<Claims>(token, key, &validation) {
                Ok(token_data) => return self.identity_from_claims(token_data.claims),
                Err(error) => last_error = Some(error),
            }
        }
        Err(format!("JWT verification failed: {last_error:?}"))
    }

    fn verify_federation_token(
        &self,
        token: &str,
        unverified_issuer: &str,
    ) -> Result<VerifiedIdentity, String> {
        let mut last_error = None;
        for (peer_id, key) in self
            .federation_keys
            .iter()
            .filter(|(peer_id, _)| peer_id == unverified_issuer)
        {
            let mut validation = Validation::new(Algorithm::EdDSA);
            validation.set_audience(&[&self.config.federation_audience]);
            validation.set_issuer(&[peer_id]);
            validation.leeway = self.config.leeway_seconds;
            validation.set_required_spec_claims(&["exp", "iat", "iss", "aud", "sub"]);
            match decode::<FederationClaims>(token, key, &validation) {
                Ok(token_data) if token_data.claims.sub == *peer_id => {
                    return Ok(VerifiedIdentity {
                        user_id: peer_id.clone(),
                        role: "federation-peer".to_string(),
                        audience: None,
                        job_id: None,
                        attempt_uid: None,
                        endpoint: None,
                        federation_peer: Some(peer_id.clone()),
                        expires_at: token_data.claims.exp,
                    })
                }
                Ok(_) => return Err("federation JWT subject does not match issuer".to_string()),
                Err(error) => last_error = Some(error),
            }
        }
        Err(format!(
            "federation JWT verification failed: {last_error:?}"
        ))
    }

    fn identity_from_claims(&self, claims: Claims) -> Result<VerifiedIdentity, String> {
        let proxy_audience = claims.aud == self.config.proxy_audience;
        let proxy_scope = claims.scope.as_deref() == Some(self.config.proxy_scope.as_str());
        if proxy_audience != proxy_scope {
            return Err("JWT audience/scope mismatch".to_string());
        }
        if claims.aud != self.config.control_audience && !proxy_audience {
            return Err("JWT audience is not accepted".to_string());
        }
        if proxy_scope && claims.endpoint.is_none() {
            return Err("proxy JWT has no endpoint claim".to_string());
        }
        Ok(VerifiedIdentity {
            user_id: claims.sub,
            role: claims.role,
            audience: claims.endpoint.clone().filter(|_| proxy_scope),
            job_id: claims.job_id.filter(|_| !proxy_scope),
            attempt_uid: claims.attempt_uid.filter(|_| !proxy_scope),
            endpoint: claims.endpoint.filter(|_| proxy_scope),
            federation_peer: None,
            expires_at: claims.exp,
        })
    }
}

fn key_entry(jwk: &Jwk) -> Result<(Option<String>, DecodingKey), String> {
    let key =
        DecodingKey::from_jwk(jwk).map_err(|error| format!("invalid JWT public key: {error}"))?;
    Ok((jwk.common.key_id.clone(), key))
}

fn bearer_token(headers: &HeaderMap) -> Option<String> {
    let value = headers.get(header::AUTHORIZATION)?.to_str().ok()?;
    let (scheme, token) = value.split_once(' ')?;
    (scheme.eq_ignore_ascii_case("bearer") && !token.is_empty()).then(|| token.to_string())
}

fn session_cookie(headers: &HeaderMap, cookie_name: &str) -> Option<String> {
    let cookies = headers.get(header::COOKIE)?.to_str().ok()?;
    cookies.split(';').find_map(|cookie| {
        let (name, value) = cookie.trim().split_once('=')?;
        (name == cookie_name).then(|| value.to_string())
    })
}

fn unix_time() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock is before the Unix epoch")
        .as_secs()
}

impl IapVerifier {
    fn new(
        audience: String,
        public_keys_url: String,
        issuer: String,
        admin_users: Vec<String>,
        user_roles: HashMap<String, String>,
        default_user_role: String,
    ) -> Result<Self, String> {
        if audience.is_empty() || public_keys_url.is_empty() || issuer.is_empty() {
            return Err("IAP audience, public-key URL, and issuer must not be empty".to_string());
        }
        let client = reqwest::Client::builder()
            .timeout(IAP_FETCH_TIMEOUT)
            .build()
            .map_err(|error| format!("failed to build IAP key client: {error}"))?;
        Ok(Self {
            audience,
            public_keys_url,
            issuer,
            admin_users,
            user_roles,
            default_user_role,
            client,
            cache: Mutex::new(IapKeyCache {
                expires_at: Instant::now(),
                keys: HashMap::new(),
            }),
        })
    }

    async fn verify(&self, token: &str, leeway_seconds: u64) -> Result<VerifiedIdentity, String> {
        let header =
            decode_header(token).map_err(|error| format!("invalid IAP JWT header: {error}"))?;
        if header.alg != Algorithm::ES256 {
            return Err("IAP JWT must use ES256".to_string());
        }
        let kid = header
            .kid
            .ok_or_else(|| "IAP JWT has no key id".to_string())?;
        let mut cache = self.cache.lock().await;
        if cache.expires_at <= Instant::now() || cache.keys.is_empty() {
            let keys = self
                .client
                .get(&self.public_keys_url)
                .send()
                .await
                .map_err(|error| format!("failed to fetch IAP public keys: {error}"))?
                .error_for_status()
                .map_err(|error| format!("IAP public-key endpoint failed: {error}"))?
                .json::<HashMap<String, String>>()
                .await
                .map_err(|error| format!("invalid IAP public-key response: {error}"))?
                .into_iter()
                .map(|(kid, pem)| {
                    DecodingKey::from_ec_pem(pem.as_bytes())
                        .map(|key| (kid, key))
                        .map_err(|error| format!("invalid IAP public key: {error}"))
                })
                .collect::<Result<HashMap<_, _>, _>>()?;
            cache.keys = keys;
            cache.expires_at = Instant::now() + IAP_KEYS_TTL;
        }
        let key = cache
            .keys
            .get(&kid)
            .ok_or_else(|| format!("IAP JWT key {kid:?} is unavailable"))?;
        let mut validation = Validation::new(Algorithm::ES256);
        validation.set_audience(&[&self.audience]);
        validation.set_issuer(&[&self.issuer]);
        validation.leeway = leeway_seconds;
        validation.set_required_spec_claims(&["exp", "iss", "aud"]);
        let claims = decode::<IapClaims>(token, key, &validation)
            .map_err(|error| format!("IAP JWT verification failed: {error}"))?
            .claims;
        Ok(VerifiedIdentity {
            user_id: claims.email.clone(),
            role: if let Some(role) = self.user_roles.get(&claims.email) {
                role.clone()
            } else if self.admin_users.contains(&claims.email) {
                ADMIN_ROLE.to_string()
            } else {
                self.default_user_role.clone()
            },
            audience: None,
            job_id: None,
            attempt_uid: None,
            endpoint: None,
            federation_peer: None,
            expires_at: claims.exp,
        })
    }
}

impl CfAccessVerifier {
    #[allow(clippy::too_many_arguments)]
    fn new(
        team_domain: String,
        audience: String,
        allowed_domains: Vec<String>,
        domain_role: String,
        service_tokens: HashMap<String, CfAccessServiceToken>,
        unprovisioned_role: Option<String>,
        admin_users: Vec<String>,
        user_roles: HashMap<String, String>,
    ) -> Result<Self, String> {
        let normalized_domain = team_domain
            .trim()
            .trim_start_matches("https://")
            .trim_end_matches('/')
            .to_string();
        if normalized_domain.is_empty() || audience.is_empty() {
            return Err("CF Access team_domain and audience must not be empty".to_string());
        }
        for (common_name, entry) in &service_tokens {
            if entry.user_id.trim().is_empty() || entry.role.trim().is_empty() {
                return Err(format!(
                    "CF Access service token {common_name:?} requires non-empty user_id and role"
                ));
            }
        }
        let issuer = format!("https://{normalized_domain}");
        let certs_url = format!("{issuer}/cdn-cgi/access/certs");
        let normalized_domains = allowed_domains
            .into_iter()
            .map(|d| {
                d.trim()
                    .to_ascii_lowercase()
                    .trim_start_matches('@')
                    .to_string()
            })
            .filter(|d| !d.is_empty())
            .collect();
        let client = reqwest::Client::builder()
            .timeout(IAP_FETCH_TIMEOUT)
            .build()
            .map_err(|error| format!("failed to build CF Access key client: {error}"))?;
        Ok(Self {
            audience,
            certs_url,
            issuer,
            allowed_domains: normalized_domains,
            domain_role,
            service_tokens,
            unprovisioned_role,
            admin_users,
            user_roles,
            client,
            cache: Mutex::new(IapKeyCache {
                expires_at: Instant::now(),
                keys: HashMap::new(),
            }),
        })
    }

    async fn fetch_keys(&self) -> Result<HashMap<String, DecodingKey>, String> {
        let jwk_set = self
            .client
            .get(&self.certs_url)
            .send()
            .await
            .map_err(|error| format!("failed to fetch CF Access JWKS: {error}"))?
            .error_for_status()
            .map_err(|error| format!("CF Access JWKS endpoint failed: {error}"))?
            .json::<JwkSet>()
            .await
            .map_err(|error| format!("invalid CF Access JWKS response: {error}"))?;
        let mut keys = HashMap::new();
        for jwk in &jwk_set.keys {
            if let Some(kid) = &jwk.common.key_id {
                let key = DecodingKey::from_jwk(jwk)
                    .map_err(|error| format!("invalid CF Access JWK {kid:?}: {error}"))?;
                keys.insert(kid.clone(), key);
            }
        }
        Ok(keys)
    }

    async fn verify(&self, token: &str, leeway_seconds: u64) -> Result<VerifiedIdentity, String> {
        let header = decode_header(token)
            .map_err(|error| format!("invalid CF Access JWT header: {error}"))?;
        if header.alg != Algorithm::RS256 {
            return Err("CF Access JWT must use RS256".to_string());
        }
        let kid = header
            .kid
            .ok_or_else(|| "CF Access JWT has no key id".to_string())?;
        let key = {
            let mut cache = self.cache.lock().await;
            if cache.expires_at <= Instant::now() || !cache.keys.contains_key(&kid) {
                let keys = self.fetch_keys().await?;
                cache.keys = keys;
                cache.expires_at = Instant::now() + IAP_KEYS_TTL;
            }
            cache
                .keys
                .get(&kid)
                .cloned()
                .ok_or_else(|| format!("CF Access JWT key {kid:?} is unavailable"))?
        };
        let mut validation = Validation::new(Algorithm::RS256);
        validation.set_audience(&[&self.audience]);
        validation.set_issuer(&[&self.issuer]);
        validation.leeway = leeway_seconds;
        validation.set_required_spec_claims(&["exp", "iss", "aud"]);
        let claims = decode::<CfAccessClaims>(token, &key, &validation)
            .map_err(|error| format!("CF Access JWT verification failed: {error}"))?
            .claims;

        if let Some(raw_email) = claims.email.as_deref() {
            let email = raw_email.trim().to_ascii_lowercase();
            if !email.is_empty() {
                let role = if let Some(role) = self.user_roles.get(&email) {
                    Some(role.clone())
                } else if self.admin_users.contains(&email) {
                    Some(ADMIN_ROLE.to_string())
                } else if email
                    .rsplit_once('@')
                    .is_some_and(|(_, domain)| self.allowed_domains.iter().any(|d| d == domain))
                {
                    Some(self.domain_role.clone())
                } else {
                    self.unprovisioned_role.clone()
                };
                let role = role.ok_or_else(|| "caller not authorized".to_string())?;
                return Ok(VerifiedIdentity {
                    user_id: email,
                    role,
                    audience: None,
                    job_id: None,
                    attempt_uid: None,
                    endpoint: None,
                    federation_peer: None,
                    expires_at: claims.exp,
                });
            }
        }

        if let Some(raw_cn) = claims.common_name.as_deref() {
            let common_name = raw_cn.trim();
            if !common_name.is_empty() {
                if let Some(entry) = self.service_tokens.get(common_name) {
                    return Ok(VerifiedIdentity {
                        user_id: entry.user_id.clone(),
                        role: entry.role.clone(),
                        audience: None,
                        job_id: None,
                        attempt_uid: None,
                        endpoint: None,
                        federation_peer: None,
                        expires_at: claims.exp,
                    });
                }
                let role = if let Some(role) = self.user_roles.get(common_name) {
                    Some(role.clone())
                } else if self.admin_users.iter().any(|u| u == common_name) {
                    Some(ADMIN_ROLE.to_string())
                } else {
                    None
                };
                let role = role.ok_or_else(|| "service token not authorized".to_string())?;
                return Ok(VerifiedIdentity {
                    user_id: common_name.to_string(),
                    role,
                    audience: None,
                    job_id: None,
                    attempt_uid: None,
                    endpoint: None,
                    federation_peer: None,
                    expires_at: claims.exp,
                });
            }
        }

        Err("CF Access assertion missing email and common_name".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jsonwebtoken::{encode, EncodingKey, Header};

    const TEST_IAP_ISSUER: &str = "https://cloud.google.com/iap";
    use serde::Serialize;

    const PRIVATE_KEY: &[u8] = br#"-----BEGIN PRIVATE KEY-----
MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQgWTFfCGljY6aw3Hrt
kHmPRiazukxPLb6ilpRAewjW8nihRANCAATDskChT+Altkm9X7MI69T3IUmrQU0L
950IxEzvw/x5BMEINRMrXLBJhqzO9Bm+d6JbqA21YQmd1Kt4RzLJR1W+
-----END PRIVATE KEY-----"#;
    const PUBLIC_KEY: &[u8] = br#"-----BEGIN PUBLIC KEY-----
MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEw7JAoU/gJbZJvV+zCOvU9yFJq0FN
C/edCMRM78P8eQTBCDUTK1ywSYaszvQZvneiW6gNtWEJndSreEcyyUdVvg==
-----END PUBLIC KEY-----"#;

    #[derive(Serialize)]
    struct TestClaims<'a> {
        aud: &'a str,
        exp: u64,
        iss: &'a str,
        email: &'a str,
    }

    async fn verifier() -> IapVerifier {
        let verifier = IapVerifier::new(
            "iap-audience".to_string(),
            "https://unused.example/iap-keys".to_string(),
            TEST_IAP_ISSUER.to_string(),
            vec![],
            HashMap::new(),
            "dashboard".to_string(),
        )
        .unwrap();
        let mut cache = verifier.cache.lock().await;
        cache.keys.insert(
            "test-key".to_string(),
            DecodingKey::from_ec_pem(PUBLIC_KEY).unwrap(),
        );
        cache.expires_at = Instant::now() + Duration::from_secs(60);
        drop(cache);
        verifier
    }

    fn token(audience: &str) -> String {
        let mut header = Header::new(Algorithm::ES256);
        header.kid = Some("test-key".to_string());
        encode(
            &header,
            &TestClaims {
                aud: audience,
                exp: unix_time() + 60,
                iss: TEST_IAP_ISSUER,
                email: "alice@example.com",
            },
            &EncodingKey::from_ec_pem(PRIVATE_KEY).unwrap(),
        )
        .unwrap()
    }

    const RSA_PRIVATE_KEY: &[u8] = br#"-----BEGIN PRIVATE KEY-----
MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQCzjwe1Pilr3HNh
mMFEZUIl4vDFeCKYuT6xVKG7sdeUIcS7OJUG1TjKVqKaNvjpYaUS7ovgJO8OXysY
h7bxXCpHTDRI52GXDgD9DglNpV1Ew+rgStyQcpRhk9SoXZWZONs+S99FCZmLPb4G
mFWI0TStksA+AHGl5+B0KmWf/7UwxcVypWkwjfGK72RF5+SP1O4iLD4aC9JaUUfx
UON25dZK4yAk/ydwDvv3Pg9ncenigyf0kro9jGAsARPs1+BC+FojiFY0/ljtay/E
fWQUc0WB5dXr+1KLngfdAfteliGDHtnlpHyOWHPpsGNECcdNwYS0W6k5o5WoB+Zm
PkAVkpA5AgMBAAECggEAAU+HFoA3iG9lorXdHEkSbmkdiY120C9S+TOlUhPKX20P
LPAs6025YkW3XmGOF9MEA9M8r2RJn+zbKUzNTa3264oPfCQ/Or1qDa7Ra9EMER1O
fLhjK4VAlsU/2UJEnieTdx0R6kS3i5QF6/Gm9y6SwD0Y3OL/MV8zzNlF4GD7Eznt
NYa6YDLjh6LACz9LO2EOqbs9y3dY96vW0ybzZItCHdc3t3OjXtJaDuIiTpFwsx8g
9W0L5mZrchkQauyFKeWJ0O/FRFAebTUaLXAszJVhYV66j8GJVtlMYQvq6wS71tgb
PGb8z+JcCEVTnPcrKqH4Dacr+i8x7JHUnxOygGqSoQKBgQDZ88Y+D/rNwa19LsT6
2UBVP3VHac1yIfTXIu/dqgMqJw3Fk2IVQ/QjsEUNqqIZZFTZJexFuBQ3eenhEl+T
WOpMbub6xu0aAAeNTXHsv/thcKE0YIfwpFNQlhTeFG7sag7rWI6tuCMjOcvFE39y
i+rmnVleieQittYPMYyV8lBBoQKBgQDS53WYvMMuNVc2XDCjHYILlixY1+bqRwwa
pwg7QDH9GDdBMUxb+hVshTbZF5ZX/DuCfICv0TjTqkJE/OLhmGdxUqcARty9g+If
zRTWg6pqHv1cDQmBrBWudpiUmCLeXNqkXKszC10HCO+3p0I3bjdhFcBVEKaS16OX
K/YN4an3mQKBgAEkBHqYrNBc3iKUlxVVA8Aud9eq1xds1BI4LZc0Z5XV5H2POukv
lNyG9KWQqg6F9ue4CheHUhvEOJQj+3oS8g76WZ0gY2dKbr+vkxQRISiuZTmX874v
rfvy/SL4amg0WeWjbgO8vfpWOBnM81LPJqiUVD5pbFc+K7qioMC8Ju1hAoGBAIqT
BISP+prA94XDOz3h5JGiYY8ahSIH/p8AgvsTagUHRT7zml2Qy0TbnrcztVgoZh2N
mqxrBzCkXRihJJ3gGo+uJAadiOqI3inRAVEVgAJsTEKQWl+2ZySTzhtMfxSl5A88
yEwouj4mFAQSxQJQy9hhh1cdMqWnRFjOzMRAMwJ5AoGAasu6tnwP/YLh2MQdbLeY
Kjd6MjEAYuFcKabTyK+GKyOAmPyIjZrVLVqCCbn3DX5PARQpBYAxBgzbqK6O9UyO
fMEmvcF9qoYs5SC67tMJ2NO3LOXuNiUXicxYOslbYbdwptt16N6dBJt+k8RhAgky
g23g7FY0B7vYQ+P0/sLsEK0=
-----END PRIVATE KEY-----"#;
    const RSA_PUBLIC_KEY: &[u8] = br#"-----BEGIN PUBLIC KEY-----
MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEAs48HtT4pa9xzYZjBRGVC
JeLwxXgimLk+sVShu7HXlCHEuziVBtU4ylaimjb46WGlEu6L4CTvDl8rGIe28Vwq
R0w0SOdhlw4A/Q4JTaVdRMPq4ErckHKUYZPUqF2VmTjbPkvfRQmZiz2+BphViNE0
rZLAPgBxpefgdCpln/+1MMXFcqVpMI3xiu9kRefkj9TuIiw+GgvSWlFH8VDjduXW
SuMgJP8ncA779z4PZ3Hp4oMn9JK6PYxgLAET7NfgQvhaI4hWNP5Y7WsvxH1kFHNF
geXV6/tSi54H3QH7XpYhgx7Z5aR8jlhz6bBjRAnHTcGEtFupOaOVqAfmZj5AFZKQ
OQIDAQAB
-----END PUBLIC KEY-----"#;

    #[derive(Serialize)]
    struct TestCfServiceTokenClaims<'a> {
        aud: [&'a str; 1],
        exp: u64,
        iss: &'a str,
        common_name: &'a str,
    }

    #[tokio::test]
    async fn iap_verifier_checks_signature_and_audience() {
        let verifier = verifier().await;

        let identity = verifier.verify(&token("iap-audience"), 0).await.unwrap();
        assert_eq!(identity.user_id, "alice@example.com");
        assert_eq!(identity.role, "dashboard");
        assert_eq!(identity.audience, None);
        assert!(verifier.verify(&token("wrong-audience"), 0).await.is_err());
    }

    #[tokio::test]
    async fn cf_access_verifier_maps_service_token_common_name_to_friendly_user_id() {
        let mut service_tokens = HashMap::new();
        service_tokens.insert(
            "b0e517057fc3832af4f804ee2c1e0c2f.access".to_string(),
            CfAccessServiceToken {
                user_id: "iris-ci".to_string(),
                role: "user".to_string(),
            },
        );
        let verifier = CfAccessVerifier::new(
            "openathena-ai-pages.cloudflareaccess.com".to_string(),
            "cf-aud".to_string(),
            vec!["openathena.ai".to_string()],
            "user".to_string(),
            service_tokens,
            None,
            vec![],
            HashMap::new(),
        )
        .unwrap();
        {
            let mut cache = verifier.cache.lock().await;
            cache.keys.insert(
                "cf-key".to_string(),
                DecodingKey::from_rsa_pem(RSA_PUBLIC_KEY).unwrap(),
            );
            cache.expires_at = Instant::now() + Duration::from_secs(60);
        }

        let sign = |common_name: &str| {
            let mut header = Header::new(Algorithm::RS256);
            header.kid = Some("cf-key".to_string());
            encode(
                &header,
                &TestCfServiceTokenClaims {
                    aud: ["cf-aud"],
                    exp: unix_time() + 60,
                    iss: "https://openathena-ai-pages.cloudflareaccess.com",
                    common_name,
                },
                &EncodingKey::from_rsa_pem(RSA_PRIVATE_KEY).unwrap(),
            )
            .unwrap()
        };

        let identity = verifier
            .verify(&sign("b0e517057fc3832af4f804ee2c1e0c2f.access"), 0)
            .await
            .unwrap();
        assert_eq!(identity.user_id, "iris-ci");
        assert_eq!(identity.role, "user");

        assert!(verifier.verify(&sign("unknown.access"), 0).await.is_err());
    }

    #[test]
    fn native_auth_config_deserializes_cf_access_service_tokens() {
        let json = r#"{
            "mode": "enforcing",
            "issuers": [],
            "jwks": {"keys": []},
            "leeway_seconds": 0,
            "cache_capacity": 16,
            "cache_ttl_seconds": 60,
            "control_audience": "iris",
            "proxy_audience": "iris-proxy",
            "proxy_scope": "proxy",
            "federation_audience": "federation",
            "session_cookie": "iris_session",
            "iap_public_keys_url": "https://www.gstatic.com/iap/verify/public_key",
            "iap_issuer": "https://cloud.google.com/iap",
            "cf_access_service_tokens": {
                "b0e517057fc3832af4f804ee2c1e0c2f.access": {"user_id": "iris-ci", "role": "user"},
                "852955793d8c6ddb3704dde1aff513eb.access": {"user_id": "iris-grafana", "role": "dashboard"}
            },
            "default_user_role": "user"
        }"#;
        let config: NativeAuthConfig = serde_json::from_str(json).unwrap();
        assert_eq!(
            config
                .cf_access_service_tokens
                .get("b0e517057fc3832af4f804ee2c1e0c2f.access"),
            Some(&CfAccessServiceToken {
                user_id: "iris-ci".to_string(),
                role: "user".to_string(),
            })
        );
        assert_eq!(
            config
                .cf_access_service_tokens
                .get("852955793d8c6ddb3704dde1aff513eb.access"),
            Some(&CfAccessServiceToken {
                user_id: "iris-grafana".to_string(),
                role: "dashboard".to_string(),
            })
        );
    }

    #[test]
    fn identity_from_claims_preserves_attempt_uid_on_control_tokens_only() {
        let config: NativeAuthConfig = serde_json::from_str(
            r#"{
            "mode": "enforcing",
            "issuers": ["cw-rno2a"],
            "jwks": {"keys": []},
            "leeway_seconds": 0,
            "cache_capacity": 16,
            "cache_ttl_seconds": 60,
            "control_audience": "iris",
            "proxy_audience": "iris-proxy",
            "proxy_scope": "proxy",
            "federation_audience": "federation",
            "session_cookie": "iris_session",
            "iap_public_keys_url": "https://www.gstatic.com/iap/verify/public_key",
            "iap_issuer": "https://cloud.google.com/iap",
            "default_user_role": "user"
        }"#,
        )
        .unwrap();
        let verifier = NativeVerifier::new(config, Arc::default()).unwrap();

        let control = verifier
            .identity_from_claims(Claims {
                aud: "iris".to_string(),
                exp: unix_time() + 60,
                sub: "alice".to_string(),
                role: "task".to_string(),
                scope: None,
                endpoint: None,
                job_id: Some("/alice/job-1".to_string()),
                attempt_uid: Some("att-1234".to_string()),
            })
            .unwrap();
        assert_eq!(control.attempt_uid.as_deref(), Some("att-1234"));
        let serialized: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&control).unwrap()).unwrap();
        assert_eq!(serialized["attempt_uid"], "att-1234");
        assert_eq!(serialized["job_id"], "/alice/job-1");

        let proxy = verifier
            .identity_from_claims(Claims {
                aud: "iris-proxy".to_string(),
                exp: unix_time() + 60,
                sub: "endpoint:ep".to_string(),
                role: "endpoint-token".to_string(),
                scope: Some("proxy".to_string()),
                endpoint: Some("ep".to_string()),
                job_id: Some("/alice/job-1".to_string()),
                attempt_uid: Some("att-1234".to_string()),
            })
            .unwrap();
        assert_eq!(proxy.attempt_uid, None);
        assert_eq!(proxy.job_id, None);
    }
}
