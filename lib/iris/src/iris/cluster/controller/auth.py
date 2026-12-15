# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Auth setup for the controller — verifier creation and JWT key management.

All service tokens are asymmetric EdDSA (Ed25519) JWTs. The controller is its
own signing authority: it mints with a per-cluster private key (sourced from a
``SecretSpec``, never stored in the DB) and verifies against the matching public
key. :class:`JwtTokenManager` is a thin policy wrapper over
:mod:`rigging.token_authority` — it owns role/claim semantics and the per-plane
audience discipline. Verification is fully stateless: a pure crypto check plus
the audience/scope binding, with no database access at all. Tokens are never
revoked. Authorization is config-driven and resolved entirely in memory: cluster
config is the sole source of truth for roles. A :class:`RolePolicy` — a frozen map
built from :class:`AuthConfig` at controller start (explicit ``auth.user_roles``,
``auth.admin_users``, and a provider-derived default) — answers ``role_for`` with no DB
projection and no reconciliation. IAP users hold no minted token: their role is
resolved per request from the verified assertion, so deprovisioning is
edit-config-and-reload (rebuild the map) and takes effect on the next request.

Per-plane audience discipline (RFC 8725) is the load-bearing security invariant:
every minted token names exactly one ``aud`` (plane), and the control-plane
verifier requires its ``aud`` to be one of :data:`CONTROL_PLANE_AUDIENCES`. A
foreign-plane audience replayed at this controller's RPC surface therefore never
becomes a control-plane identity. A federation (``aud="federation"``) token from a
trusted peer does authenticate, via the separate
:class:`FederationTokenVerifier` — as a ``federation-peer`` identity that
:func:`~iris.rpc.auth.authorize_method` admits only on the federation RPC subset.
"""

import dataclasses
import json
import logging
import secrets
from collections.abc import Mapping, Sequence
from enum import StrEnum
from urllib.parse import unquote

from rigging.auth import RefreshingTokenProvider, TokenProvider
from rigging.openbao import OPENBAO_AUDIENCE, OPENBAO_TASK_JWT_TTL_SECONDS, TASK_SECRETS_ROLE
from rigging.openbao_secrets import validate_openbao_user_segment
from rigging.server_auth import (
    ANONYMOUS_ADMIN,
    IAP_ISSUER,
    IAP_PUBLIC_KEYS_URL,
    AuthDecision,
    AuthOutcome,
    AuthRequest,
    CfAccessAssertionVerifier,
    CfAccessServiceToken,
    IapAssertionVerifier,
    RequestAuthPolicy,
    TokenVerifier,
    VerifiedIdentity,
)
from rigging.token_authority import (
    DEFAULT_LEEWAY_SECONDS,
    JwksVerifier,
    JwtSigner,
    generate_ed25519_keypair,
    signing_key_from_private_pem,
)

from iris.cluster.config import AuthConfig, CfAccessAuthConfig, PeerConfig, StorageCredentialsBrokerConfig
from iris.cluster.types import JobName
from iris.rpc.auth import FEDERATION_PEER_ROLE, SESSION_COOKIE, authorize_resource_owner

logger = logging.getLogger(__name__)

WORKER_USER = "system:worker"
VERIFIED_IDENTITY_HEADER = "x-iris-verified-identity"
INVALID_VERIFIED_IDENTITY_REASON = "Invalid verified identity"

# Role for an authenticated non-admin on a gcp cluster (and the fallback default
# anywhere config carries no more specific rule). "user" is the ordinary
# job-submitting identity.
DEFAULT_USER_ROLE = "user"
# Role of the internal worker machine identity.
WORKER_ROLE = "worker"
# Role granted to a config-listed admin.
ADMIN_ROLE = "admin"
# Role of the token a task's own client presents. Its subject is the job's owner,
# so owner-gated RPCs (child jobs, exec, endpoints) behave as for that user; it
# never carries admin authority.
TASK_ROLE = "task"

# TTL for the control-plane admin token LocalCluster mints in-process for its
# auto-login (aud="iris"). Short-lived and non-refreshable. Deployed clusters
# authenticate users via IAP and mint no user tokens, so this is dev-only.
SESSION_TOKEN_TTL_SECONDS = 3600  # 1 hour
# Worker machine identity (aud="iris", role="worker"). Workers renew while
# their credential remains valid via RefreshingTokenProvider; the controller
# also renews its bootstrap credential before provisioning.
WORKER_TOKEN_TTL_SECONDS = 86400  # 24 hours
# Task token lifetime. Not revocable; a fresh token is minted for each dispatch,
# so a retried or rescheduled attempt starts a new lifetime. It must outlive one
# attempt of a long training task.
TASK_TOKEN_TTL_SECONDS = 86400 * 30  # 30 days

# Provider name when trusted_cidrs alone enables auth: in-network callers get
# identity by location, everything else needs a token.
CIDR_PROVIDER = "cidr"

# ---------------------------------------------------------------------------
# Per-plane audience discipline (RFC 8725). Each ``aud`` names exactly one
# recipient plane — a bounded, static set — never a per-resource value.
# ---------------------------------------------------------------------------
# Control-plane user/worker tokens.
CONTROL_PLANE_AUDIENCE = "iris"
# Endpoint/`/proxy` tokens: a FIXED plane value (NOT the endpoint name). The
# specific endpoint rides in the ``endpoint`` claim the /proxy gate matches.
PROXY_PLANE_AUDIENCE = "iris-proxy"
# The control-plane verifier's fixed allowed-audience set. Endpoint names are
# dynamic and cannot be enumerated, so binding to the endpoint name moves to the
# ``endpoint`` claim; this set still rejects a replayed peer token.
CONTROL_PLANE_AUDIENCES = frozenset({CONTROL_PLANE_AUDIENCE, PROXY_PLANE_AUDIENCE})

# The control-plane issuer every cluster minted under before ``name`` existed.
#
# A control-plane token is verified only by the controller that minted it, so this
# string carries no information and an unnamed dev/local cluster stays internally
# consistent under it. It is also accepted, transitionally, by a *named* cluster's
# control-plane verifier: a worker token minted before that cluster gained its name
# carries this issuer and stays valid for WORKER_TOKEN_TTL_SECONDS. Both issuers
# resolve to this controller's own key, so accepting it admits exactly the tokens
# this controller itself minted — no widening.
_LEGACY_ISSUER = "iris"

# Role carried by an endpoint-scoped proxy token. It has zero RPC authority
# (authorize_method denies any audience-bearing identity); it exists only so the
# token has a role claim and so audit rows read sensibly.
ENDPOINT_TOKEN_ROLE = "endpoint"
# Scope claim marking a token as endpoint-scoped; verify() surfaces its bound
# endpoint as the identity's audience only when this scope is present.
ENDPOINT_TOKEN_SCOPE = "proxy"
DEFAULT_ENDPOINT_TOKEN_TTL_SECONDS = 3600  # 1 hour
# Ceiling on a requested endpoint-token TTL. Set to a week so a long-running
# agentic datagen/eval job can hold one capability URL for its whole run instead
# of hitting 401s when a shorter token expires under a still-healthy endpoint. The
# token stays narrowly scoped — one endpoint, /proxy access only, zero RPC
# authority (see authorize_method) — so a week-long, non-revocable lifetime widens
# nothing: a leak exposes only that one endpoint until it ages out. Callers opt
# into a long TTL explicitly; the default stays short.
MAX_ENDPOINT_TOKEN_TTL_SECONDS = 86400 * 7  # 7 days
NATIVE_PROXY_JWT_CACHE_CAPACITY = 4096
NATIVE_PROXY_JWT_CACHE_TTL_SECONDS = 60
NATIVE_PROXY_JWT_LEEWAY_SECONDS = DEFAULT_LEEWAY_SECONDS

# Federation plane: the token a parent controller presents on RPCs to this cluster,
# verified against the parent's published key by a dedicated verifier. Kept OUT of
# CONTROL_PLANE_AUDIENCES so a federation bearer can never become a full RPC identity;
# authorize_method restricts FEDERATION_PEER_ROLE to the federation RPC subset.
FEDERATION_AUDIENCE = "federation"
# Short-lived and unrevocable: a fresh token is minted per outgoing RPC, so replay is
# bounded by the TTL plus the IP allowlist and the issuer/aud/requester binding.
FEDERATION_TOKEN_TTL_SECONDS = 300  # 5 minutes
# Finelog plane: EdDSA JWT with aud="finelog" presented by the controller's LogClient
# to an authenticated Finelog server. Kept distinct from CONTROL_PLANE_AUDIENCE so a
# finelog token cannot authenticate against controller RPCs.
FINELOG_AUDIENCE = "finelog"
FINELOG_TOKEN_TTL_SECONDS = 3600  # 1 hour
FINELOG_TOKEN_REFRESH_MARGIN_SECONDS = 600  # 10 minutes
# OpenBao task-secrets plane constants (OPENBAO_AUDIENCE, TASK_SECRETS_ROLE,
# OPENBAO_TASK_JWT_TTL_SECONDS) are imported from rigging.openbao and kept strictly
# OUT of CONTROL_PLANE_AUDIENCES so they have zero Iris RPC authority.


class NativeProxyAuthMode(StrEnum):
    """How the native listener handles missing or invalid credentials."""

    PERMISSIVE = "permissive"
    OPTIONAL = "optional"
    ENFORCING = "enforcing"


@dataclasses.dataclass(frozen=True, slots=True)
class NativeProxyAuthConfig:
    """Public verification policy passed to the native listener."""

    mode: NativeProxyAuthMode
    issuers: tuple[str, ...]
    jwks: dict
    leeway_seconds: int
    cache_capacity: int
    cache_ttl_seconds: int
    trusted_cidrs: tuple[str, ...]
    control_audience: str = CONTROL_PLANE_AUDIENCE
    proxy_audience: str = PROXY_PLANE_AUDIENCE
    proxy_scope: str = ENDPOINT_TOKEN_SCOPE
    federation_audience: str = FEDERATION_AUDIENCE
    session_cookie: str = SESSION_COOKIE
    iap_public_keys_url: str = IAP_PUBLIC_KEYS_URL
    iap_issuer: str = IAP_ISSUER
    iap_audience: str | None = None
    cf_access_team_domain: str | None = None
    cf_access_audience: str | None = None
    cf_access_allowed_domains: tuple[str, ...] = ()
    cf_access_domain_role: str = DEFAULT_USER_ROLE
    cf_access_service_tokens: dict[str, CfAccessServiceToken] = dataclasses.field(default_factory=dict)
    cf_access_unprovisioned_role: str | None = None
    federation_keys: dict[str, str] = dataclasses.field(default_factory=dict)
    admin_users: tuple[str, ...] = ()
    user_roles: dict[str, str] = dataclasses.field(default_factory=dict)
    default_user_role: str = DEFAULT_USER_ROLE


@dataclasses.dataclass(frozen=True)
class NativeProxyIdentityAuthenticator:
    """Trust the private listener and use its verified identity stamp when present."""

    def authenticate(self, request: AuthRequest) -> AuthOutcome:
        encoded_identity = request.headers.get(VERIFIED_IDENTITY_HEADER)
        if encoded_identity is None:
            return AuthOutcome(AuthDecision.AUTHENTICATED, identity=ANONYMOUS_ADMIN)
        try:
            payload = json.loads(unquote(encoded_identity))
        except (json.JSONDecodeError, TypeError):
            return AuthOutcome(AuthDecision.REJECTED, reason=INVALID_VERIFIED_IDENTITY_REASON)
        if not isinstance(payload, dict):
            return AuthOutcome(AuthDecision.REJECTED, reason=INVALID_VERIFIED_IDENTITY_REASON)

        user_id = payload.get("user_id")
        role = payload.get("role")
        audience = payload.get("audience")
        job_id = payload.get("job_id")
        attempt_uid = payload.get("attempt_uid")
        if not isinstance(user_id, str) or not user_id or not isinstance(role, str) or not role:
            return AuthOutcome(AuthDecision.REJECTED, reason=INVALID_VERIFIED_IDENTITY_REASON)
        if audience is not None and not isinstance(audience, str):
            return AuthOutcome(AuthDecision.REJECTED, reason=INVALID_VERIFIED_IDENTITY_REASON)
        if job_id is not None and not isinstance(job_id, str):
            return AuthOutcome(AuthDecision.REJECTED, reason=INVALID_VERIFIED_IDENTITY_REASON)
        if attempt_uid is not None and not isinstance(attempt_uid, str):
            return AuthOutcome(AuthDecision.REJECTED, reason=INVALID_VERIFIED_IDENTITY_REASON)
        return AuthOutcome(
            AuthDecision.AUTHENTICATED,
            identity=VerifiedIdentity(
                user_id=user_id, role=role, audience=audience, job_id=job_id, attempt_uid=attempt_uid
            ),
        )


def native_proxy_auth_policy(external_policy: RequestAuthPolicy) -> RequestAuthPolicy:
    """Trust private ingress and retain the external verifier for session login."""
    return RequestAuthPolicy(
        authenticators=(NativeProxyIdentityAuthenticator(),),
        verifier=external_policy.verifier,
    )


# ---------------------------------------------------------------------------
# JWT token manager
# ---------------------------------------------------------------------------


class JwtTokenManager:
    """Mints and verifies EdDSA service tokens — the iris policy over rigging.

    Wraps a :class:`rigging.token_authority.JwtSigner` (minting) and a
    control-plane :class:`rigging.token_authority.JwksVerifier` (verification,
    ``expected_audiences={"iris", "iris-proxy"}``). Every mint names exactly one
    plane's ``aud``. It owns the sole iris-specific verification policy: the
    aud↔scope binding and the endpoint-scope → identity-audience surfacing (see
    :meth:`verify`).
    """

    def __init__(
        self,
        signer: JwtSigner,
        verifier: JwksVerifier,
        *,
        previous_public_keys: Sequence[str] = (),
    ):
        self._signer = signer
        self._verifier = verifier
        # Retained previous public-key PEMs, served on JWKS during a rotation
        # overlap so verifiers accept tokens minted by the prior key.
        self._previous_public_keys: tuple[str, ...] = tuple(previous_public_keys)

    @property
    def signer(self) -> JwtSigner:
        """The signing authority. Public views only — never exposes the private key."""
        return self._signer

    def public_jwks(self) -> dict:
        """Public JWKS for ``/.well-known/jwks.json`` (current + retained-previous keys)."""
        return self._signer.public_jwks(also=self._previous_public_keys)

    def native_proxy_verification_material(self) -> tuple[tuple[str, ...], dict]:
        """Return accepted issuers and public keys for the native listener."""
        return tuple(sorted({self._signer.issuer, _LEGACY_ISSUER})), self.public_jwks()

    def create_token(
        self,
        user_id: str,
        role: str,
        key_id: str,
        ttl_seconds: int,
    ) -> str:
        """Mint a control-plane (``aud="iris"``) user/worker token.

        ``ttl_seconds`` is required: a session token uses
        :data:`SESSION_TOKEN_TTL_SECONDS` and a worker token
        :data:`WORKER_TOKEN_TTL_SECONDS`; there is no default (an over-long token
        is not revocable, so the caller must pick the right lifetime).
        """
        return self._signer.mint(
            {"sub": user_id, "role": role, "jti": key_id},
            audience=CONTROL_PLANE_AUDIENCE,
            ttl_seconds=ttl_seconds,
        )

    def create_task_token(self, job_id: JobName, attempt_uid: str | None) -> str:
        """Mint the control-plane token a task of ``job_id`` presents as its owner.

        The ``job_id`` claim binds the token to ``job_id``, so the controller lets
        it pass the parent's elevated band or profile only to ``job_id``'s children.
        An ``attempt_uid`` claim binds the token to one attempt, which a later job
        of the same name cannot reuse.
        """
        claims = {
            "sub": job_id.user,
            "role": TASK_ROLE,
            "jti": f"iris_task_{secrets.token_urlsafe(8)}",
            "job_id": job_id.to_wire(),
        }
        if attempt_uid is not None:
            claims["attempt_uid"] = attempt_uid
        return self._signer.mint(
            claims,
            audience=CONTROL_PLANE_AUDIENCE,
            ttl_seconds=TASK_TOKEN_TTL_SECONDS,
        )

    def create_endpoint_token(
        self,
        endpoint_name: str,
        key_id: str,
        ttl_seconds: int = DEFAULT_ENDPOINT_TOKEN_TTL_SECONDS,
    ) -> str:
        """Mint a scoped bearer token authorizing only ``endpoint_name``'s /proxy path.

        Carries the fixed proxy-plane ``aud="iris-proxy"``, ``scope="proxy"``, and
        an ``endpoint`` claim naming the wire name. ``verify`` surfaces that
        endpoint as the identity's audience; the /proxy gate matches it against
        the resolved route, and the RPC/HTTP auth arms treat any audience-bearing
        identity as endpoint-scoped (no RPC authority).
        """
        return self._signer.mint(
            {
                "sub": f"endpoint:{endpoint_name}",
                "role": ENDPOINT_TOKEN_ROLE,
                "scope": ENDPOINT_TOKEN_SCOPE,
                "endpoint": endpoint_name,
                "jti": key_id,
            },
            audience=PROXY_PLANE_AUDIENCE,
            ttl_seconds=ttl_seconds,
        )

    def create_federation_token(
        self,
        requester_id: str,
        key_id: str,
        ttl_seconds: int = FEDERATION_TOKEN_TTL_SECONDS,
    ) -> str:
        """Mint the federation bearer this controller presents on outgoing peer RPCs.

        Carries ``aud="federation"``, ``role="federation-peer"``, and this cluster's id
        as ``sub``/``iss`` (the requester), which the peer verifies against this
        controller's published key. The ``aud`` sits outside every control-plane
        verifier's audience set, so the token cannot authenticate a general RPC.
        """
        return self._signer.mint(
            {"sub": requester_id, "role": FEDERATION_PEER_ROLE, "jti": key_id},
            audience=FEDERATION_AUDIENCE,
            ttl_seconds=ttl_seconds,
        )

    def create_openbao_task_token(
        self,
        user_id: str,
        job_id: JobName,
        *,
        secret_groups: Sequence[str] = (),
    ) -> str:
        """Mint a 5-minute EdDSA JWT for OpenBao task secret login (``aud="openbao"``).

        The ``aud="openbao"`` audience is kept outside :data:`CONTROL_PLANE_AUDIENCES`,
        so this token carries zero Iris RPC authority. OpenBao binds ``sub`` to
        ``secret/tasks/users/<email>/*`` and ``secret_groups`` to external team groups.
        """
        validated_user = validate_openbao_user_segment(user_id)
        return self._signer.mint(
            {
                "sub": validated_user,
                "role": TASK_SECRETS_ROLE,
                "job_id": job_id.to_wire(),
                "secret_groups": list(secret_groups),
                "jti": f"iris_bao_{secrets.token_urlsafe(8)}",
            },
            audience=OPENBAO_AUDIENCE,
            ttl_seconds=OPENBAO_TASK_JWT_TTL_SECONDS,
        )

    def verify(self, token: str) -> VerifiedIdentity:
        """Verify a control-plane token and apply the aud↔scope policy.

        The verifier raises ``ValueError`` on a bad signature / expiry / unknown
        issuer / an ``aud`` outside :data:`CONTROL_PLANE_AUDIENCES` (the
        cross-plane replay guard) — propagated unchanged. On success it applies
        the aud↔scope binding and surfaces an endpoint-scoped token's bound
        endpoint as the identity's audience. This is a pure function of the token:
        it performs NO database access and there is no revocation check.
        """
        claims = self._verifier.verify(token)

        # Bind the proxy plane to its scope so the per-plane discipline is enforced
        # by audience, not left to the scope claim alone: aud="iris-proxy" is ONLY
        # ever a well-formed endpoint token (scope="proxy" + endpoint claim), and a
        # control aud="iris" token must NOT carry a proxy scope. Reject either
        # mismatch — otherwise an aud="iris-proxy" token lacking scope would surface
        # as a full identity (a latent authz-escalation footgun).
        is_proxy_audience = claims.aud == PROXY_PLANE_AUDIENCE
        is_proxy_scope = claims.scope == ENDPOINT_TOKEN_SCOPE
        if is_proxy_audience != is_proxy_scope:
            raise ValueError("Token audience/scope mismatch (proxy plane requires proxy scope and vice versa)")
        endpoint = claims.claims.get("endpoint") if is_proxy_scope else None
        if is_proxy_scope and not endpoint:
            raise ValueError("Proxy-scoped token is missing its endpoint claim")

        return VerifiedIdentity(
            user_id=claims.sub,
            role=claims.claims.get("role", "user"),
            audience=endpoint,
            job_id=None if is_proxy_scope else claims.claims.get("job_id"),
            attempt_uid=None if is_proxy_scope else claims.claims.get("attempt_uid"),
        )


# ---------------------------------------------------------------------------
# Federation trust — a dedicated verifier for inbound peer handoffs
# ---------------------------------------------------------------------------


class FederationTokenVerifier:
    """Verifies inbound federation tokens against the configured peer public keys.

    Issuers are the trusted peer clusters and the sole audience is ``"federation"``.
    Held separate from the control-plane verifier so a federation token cannot
    authenticate a general RPC; the ``federation-peer`` identity it yields is
    method-scoped by :func:`~iris.rpc.auth.authorize_method`.
    """

    def __init__(self, federation_peers: Mapping[str, str]):
        self._verifier = JwksVerifier(
            issuers={peer_id: [pem] for peer_id, pem in federation_peers.items()},
            expected_audiences=frozenset({FEDERATION_AUDIENCE}),
        )

    def verify(self, token: str) -> VerifiedIdentity:
        """Return a method-scoped federation-peer identity for a valid token.

        ``user_id`` is the verified requester (the peer cluster, from the token's
        ``iss``), so a peer cannot assert a requester id other than its own.
        """
        claims = self._verifier.verify(token)
        return VerifiedIdentity(user_id=claims.iss, role=FEDERATION_PEER_ROLE)


class FederationTokenProvider:
    """Mints this cluster's federation bearer for outgoing peer RPCs.

    A ``rigging.auth.TokenProvider``: each call mints a fresh short-lived
    ``aud="federation"`` token asserting this cluster as the requester, which the peer
    verifies against this cluster's published key.
    """

    def __init__(self, requester_id: str, jwt_manager: JwtTokenManager):
        self._requester_id = requester_id
        self._jwt_manager = jwt_manager

    def get_token(self) -> str | None:
        return self._jwt_manager.create_federation_token(self._requester_id, secrets.token_hex(8))


class _ControlPlaneOrFederationVerifier:
    """Routes a bearer to the control-plane verifier, falling back to federation.

    A control-plane token (``aud`` in ``{iris, iris-proxy}``) verifies via the JWT
    manager; a federation token (``aud="federation"``) is rejected there and verified
    by the federation verifier instead, yielding a method-scoped federation-peer
    identity. No token satisfies both audiences, so the fallback never crosses planes.
    """

    def __init__(self, control_plane: JwtTokenManager, federation: FederationTokenVerifier):
        self._control_plane = control_plane
        self._federation = federation

    def verify(self, token: str) -> VerifiedIdentity:
        try:
            return self._control_plane.verify(token)
        except ValueError:
            return self._federation.verify(token)


# ---------------------------------------------------------------------------
# Role policy — config-authoritative, resolved in memory
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class RolePolicy:
    """The controller's config-derived role map, resolved entirely in memory.

    Built from :class:`AuthConfig` at controller start and carried on
    :class:`ControllerAuth`. Cluster config is the sole source of truth: there is
    no ``users`` table and no reconciliation, so deprovisioning is
    edit-config-and-reload (see module docstring).

    ``user_roles`` overrides ``auth.admin_users`` and the provider-derived
    ``default_role`` for exact authenticated identities. The internal worker
    retains its reserved role. null-auth/cidr identities are assigned by the
    auth chain (anonymous/loopback admin) and never go through :meth:`role_for`.
    """

    admins: frozenset[str]
    default_role: str | None
    user_roles: Mapping[str, str] = dataclasses.field(default_factory=dict)

    def explicit_role_for(self, user_id: str) -> str | None:
        if user_id == WORKER_USER:
            return WORKER_ROLE
        if user_id in self.user_roles:
            return self.user_roles[user_id]
        if user_id in self.admins:
            return ADMIN_ROLE
        return None

    def role_for(self, user_id: str) -> str | None:
        explicit = self.explicit_role_for(user_id)
        if explicit is not None:
            return explicit
        return self.default_role


def _build_role_policy(auth_config: AuthConfig | None, provider: str | None) -> RolePolicy:
    """Build the in-memory :class:`RolePolicy` from ``auth_config``.

    ``default_role`` is the IAP or CF Access ``unprovisioned_role`` for those
    providers (``None`` for CF Access by default, failing closed) and ``"user"``
    otherwise (cidr, null-auth).
    """
    admins = frozenset(auth_config.admin_users) if auth_config is not None else frozenset()
    default_role: str | None
    if provider == "iap" and auth_config is not None and auth_config.iap is not None:
        default_role = auth_config.iap.unprovisioned_role
    elif provider == "cf_access" and auth_config is not None and auth_config.cf_access is not None:
        default_role = auth_config.cf_access.unprovisioned_role
    else:
        default_role = DEFAULT_USER_ROLE
    user_roles = dict(auth_config.user_roles) if auth_config is not None else {}
    return RolePolicy(admins=admins, default_role=default_role, user_roles=user_roles)


# ---------------------------------------------------------------------------
# Controller auth configuration
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ControllerAuth:
    """Resolved auth configuration for a controller instance."""

    verifier: TokenVerifier | None = None
    provider: str | None = None
    worker_token_provider: TokenProvider | None = None
    # Mints this controller's Finelog JWTs (``aud="finelog"``, ``sub`` = cluster name).
    finelog_token_provider: TokenProvider | None = None
    jwt_manager: JwtTokenManager | None = None
    optional: bool = False
    # Verifies IAP's signed-header assertion to authenticate tokenless callers
    # behind IAP (only when an IAP signed_header_audience is set).
    iap_assertion_verifier: IapAssertionVerifier | None = None
    # Verifies Cloudflare Access's signed JWT assertion (header or cookie) when
    # auth.cf_access is configured.
    cf_access_assertion_verifier: CfAccessAssertionVerifier | None = None
    # Direct transport peers inside these CIDRs authenticate as anonymous
    # admin (network-location trust; forwarded requests never match).
    trusted_cidrs: tuple[str, ...] = ()
    role_policy: RolePolicy | None = None
    # Which submitters this cluster admits via an inbound federation handoff, matched
    # against the proto's asserted submitting_user (allow-policy syntax). Empty admits
    # none (fail closed). The federation token itself only proves the requester; the
    # verifier that checks it is folded into ``verifier``.
    allowed_submitters: tuple[str, ...] = ()
    iap_audience: str | None = None
    cf_access_config: CfAccessAuthConfig | None = None
    federation_keys: dict[str, str] = dataclasses.field(default_factory=dict)
    storage_credentials_broker: StorageCredentialsBrokerConfig | None = None
    openbao_api_addr: str = ""
    cluster_name: str = ""
    secret_group_members: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)

    @property
    def worker_token(self) -> str | None:
        return self.worker_token_provider.get_token() if self.worker_token_provider is not None else None


def authorize_owner_if_configured(auth: ControllerAuth, owner: str) -> None:
    if auth.provider:
        authorize_resource_owner(owner)


def request_auth_policy(auth: ControllerAuth | None) -> RequestAuthPolicy:
    """Build the request-auth policy the controller's surfaces apply.

    Delegates to rigging's canonical stack builders (both compile the shared
    declarative :class:`~rigging.auth_config.AuthStackConfig`): null-auth (no
    provider) is the permissive chain — every request admitted, but a worker JWT
    still attributes the caller — while an IAP provider or cidr trust is the
    enforcing chain, highest-trust first (``[jwt?, iap_assertion?, cidr?,
    loopback]``, with an anonymous tail iff ``optional``). The controller's
    request verifier is always the JWT manager, so a cidr-only cluster still
    admits its worker JWTs presented from outside the trusted network.
    """
    if auth is None or auth.provider is None:
        return RequestAuthPolicy.permissive(verifier=auth.verifier if auth is not None else None)
    return RequestAuthPolicy.enforcing(
        verifier=auth.verifier,
        iap_assertion_verifier=auth.iap_assertion_verifier,
        cf_access_assertion_verifier=auth.cf_access_assertion_verifier,
        trusted_cidrs=auth.trusted_cidrs,
        optional=auth.optional,
    )


def _build_jwt_token_manager(
    *,
    cluster_name: str,
    signing_key_pem: str | None,
    previous_public_keys: Sequence[str],
) -> JwtTokenManager:
    """Construct the control-plane :class:`JwtTokenManager` for this controller.

    Loads the Ed25519 signing key from ``signing_key_pem``; when it is ``None``
    (no key configured — dev / null-auth), mints an EPHEMERAL in-process keypair,
    warning that tokens will not survive a restart. Every token this controller mints
    is issued under ``cluster_name`` — the cluster's identity, which a federation peer
    keys its trust on. The verifier trusts this controller's own public key under that
    issuer and under :data:`_LEGACY_ISSUER`, with the fixed control-plane audience set
    (the cross-plane replay guard).
    """
    issuer = cluster_name or _LEGACY_ISSUER
    if signing_key_pem is not None:
        key = signing_key_from_private_pem(signing_key_pem)
    else:
        key = signing_key_from_private_pem(generate_ed25519_keypair().private_pem)
        logger.warning(
            "No auth.signing_key configured — minting an EPHEMERAL in-process Ed25519 keypair "
            "(issuer=%s). Tokens will NOT survive a controller restart; configure auth.signing_key "
            "for a persistent key.",
            issuer,
        )
    signer = JwtSigner(key, issuer=issuer)
    # Trust the current key plus any retained previous public keys, so control-plane
    # tokens minted under the prior key still verify during a rotation overlap (the
    # same set served on JWKS). Accepting an old key is fail-closed: it cannot mint,
    # only verify, and the overlap window is bounded by the token TTL.
    #
    # Both issuers map to the same key set. _LEGACY_ISSUER covers the worker tokens a
    # cluster minted before it carried a `name`, which outlive a restart by up to
    # WORKER_TOKEN_TTL_SECONDS; it never reaches the federation plane, whose verifier
    # keys each peer's own name. Drop it once no such token can still be unexpired.
    trusted_keys = [key.public_pem, *previous_public_keys]
    verifier = JwksVerifier(
        issuers={candidate: trusted_keys for candidate in (issuer, _LEGACY_ISSUER)},
        expected_audiences=CONTROL_PLANE_AUDIENCES,
    )
    return JwtTokenManager(signer, verifier, previous_public_keys=previous_public_keys)


def require_persistent_signing_key(peers: Mapping[str, PeerConfig], signing_key_pem: str | None) -> None:
    """Fail fast if a controller that calls federation peers has no persistent key.

    A federation token (``aud="federation"``) is the only token an external verifier pins
    to this controller's published public key: each peer's ``federation_peers`` map holds
    this cluster's public key to verify the bearer on an incoming ``FederationSync``. An
    ephemeral key rotates on every restart and breaks that trust anchor, so a controller
    with ``peers`` set must anchor a persistent ``auth.signing_key``. Inbound trust
    (``federation_peers``) imposes no such requirement: a cluster that only *receives*
    federated calls verifies with its peers' keys and signs nothing anyone else pins.

    The key also signs worker tokens and endpoint-scoped ``/proxy`` tokens, but the issuing
    controller verifies those itself, so an ephemeral key is fine for them — a restart just
    expires any outstanding proxy share-links early. Only a federation token is pinned by an
    external verifier, so only outgoing federation makes persistence a correctness
    requirement. IAP authenticates each user request and the controller mints no user tokens.
    So the ephemeral fallback in :func:`create_controller_auth` is fine for every cluster
    that hands off no jobs, including dev (``LocalCluster``).
    """
    if not peers or signing_key_pem is not None:
        return
    raise ValueError(
        "peers is set, so this controller calls federation peers with tokens they verify against "
        "this controller's published public key; that requires a persistent auth.signing_key. "
        "Run 'iris cluster init-keys --gcp-secret … --accessor <controller-sa>' and set "
        "auth.signing_key to the printed reference."
    )


def create_controller_auth(
    auth_config: AuthConfig | None,
    *,
    cluster_name: str,
    signing_key_pem: str | None = None,
) -> ControllerAuth:
    """Build a ``ControllerAuth`` from the auth config.

    Mints EdDSA JWTs with this controller's per-cluster Ed25519 key (``iss`` =
    ``cluster_name``), loaded from ``signing_key_pem`` — resolved from a
    ``SecretSpec`` on the serve path, never stored in the DB. When
    ``signing_key_pem`` is ``None`` an ephemeral keypair is used — for in-process
    dev (``LocalCluster``) and null-auth; tokens do not survive a restart. A
    deployed authed cluster must supply a persistent key; that requirement is
    enforced at the serve entrypoint (``controller.main``), not here, so the
    in-process dev path can still run authed against an ephemeral key.

    Roles come from an in-memory :class:`RolePolicy` built here from ``auth_config``.
    A ``None`` config (or one with no provider selected and no trusted CIDRs) runs in
    null-auth mode. ``trusted_cidrs`` alone enables auth: identity by network location
    for direct in-network peers, tokens for everything else.
    """
    if auth_config is not None:
        auth_config.require_resolved_identities()
    previous_public_keys = tuple(auth_config.previous_public_keys) if auth_config is not None else ()
    jwt_mgr = _build_jwt_token_manager(
        cluster_name=cluster_name,
        signing_key_pem=signing_key_pem,
        previous_public_keys=previous_public_keys,
    )
    worker_token_provider = RefreshingTokenProvider(
        mint_worker_token(jwt_mgr), lambda _token: mint_worker_token(jwt_mgr)
    )
    finelog_token_provider = _finelog_token_provider(jwt_mgr, cluster_name=cluster_name)

    # Inbound federation trust: a dedicated verifier over the configured peer keys.
    # When present, the request verifier accepts both control-plane tokens and (via
    # the composite) federation tokens; the federation token stays method-scoped.
    federation_peers = dict(auth_config.federation_peers) if auth_config is not None else {}
    federation_verifier = FederationTokenVerifier(federation_peers) if federation_peers else None
    allowed_submitters = tuple(auth_config.allowed_submitters) if auth_config is not None else ()
    storage_credentials_broker = auth_config.storage_credentials_broker if auth_config is not None else None
    openbao_api_addr = auth_config.openbao_api_addr if auth_config is not None else ""
    secret_group_members = (
        {group: tuple(members) for group, members in auth_config.secret_group_members.items()}
        if auth_config is not None
        else {}
    )
    request_verifier: TokenVerifier = (
        _ControlPlaneOrFederationVerifier(jwt_mgr, federation_verifier) if federation_verifier is not None else jwt_mgr
    )

    # Null-auth: no login-provider arm and no trusted CIDRs. The anonymous/loopback
    # admin identity is assigned by the permissive auth chain, not resolved here.
    if auth_config is None or (auth_config.provider_kind() is None and not auth_config.trusted_cidrs):
        logger.info("Authentication disabled — null-auth mode (workers use JWT)")
        return ControllerAuth(
            verifier=request_verifier,
            worker_token_provider=worker_token_provider,
            finelog_token_provider=finelog_token_provider,
            jwt_manager=jwt_mgr,
            role_policy=_build_role_policy(auth_config, None),
            allowed_submitters=allowed_submitters,
            federation_keys=federation_peers,
            storage_credentials_broker=storage_credentials_broker,
            openbao_api_addr=openbao_api_addr,
            cluster_name=cluster_name,
            secret_group_members=secret_group_members,
        )

    provider = auth_config.provider_kind() or CIDR_PROVIDER
    role_policy = _build_role_policy(auth_config, provider)

    # IAP is the sole login provider and never mints a controller token: the IAP
    # GCLB authenticates every user request at the edge and forwards a signed
    # assertion the controller verifies. A tokenless request carrying a valid IAP
    # assertion is authenticated as the asserted email, resolved to its role by the
    # in-memory RolePolicy (explicit roles, then admins, then unprovisioned_role).
    # No DB, no cache.
    iap_assertion_verifier: IapAssertionVerifier | None = None
    signed_header_audience: str | None = None
    if provider == "iap":
        assert auth_config.iap is not None
        signed_header_audience = auth_config.iap.signed_header_audience
        if not signed_header_audience:
            raise ValueError("IAP auth config requires signed_header_audience (the IAP assertion audience)")
        iap_assertion_verifier = IapAssertionVerifier(signed_header_audience, role_resolver=role_policy.role_for)

    cf_access_assertion_verifier: CfAccessAssertionVerifier | None = None
    if provider == "cf_access":
        assert auth_config.cf_access is not None
        cf = auth_config.cf_access
        if not cf.team_domain:
            raise ValueError("CF Access auth config requires team_domain")
        if not cf.audience:
            raise ValueError("CF Access auth config requires audience")
        allowed_domains = frozenset(d.strip().lower().lstrip("@") for d in cf.allowed_domains if d.strip())

        def _cf_role_resolver(identity: str) -> str | None:
            explicit = role_policy.explicit_role_for(identity)
            if explicit is not None:
                return explicit
            if "@" in identity:
                _, _, domain = identity.rpartition("@")
                if domain in allowed_domains:
                    return cf.domain_role
                return cf.unprovisioned_role
            return None

        cf_access_assertion_verifier = CfAccessAssertionVerifier(
            team_domain=cf.team_domain,
            audience=cf.audience,
            role_resolver=_cf_role_resolver,
            allowed_domains=cf.allowed_domains,
            service_tokens={
                common_name: CfAccessServiceToken(user_id=entry.user_id, role=entry.role)
                for common_name, entry in cf.service_tokens.items()
            },
            domain_role=cf.domain_role,
        )

    optional = auth_config.optional
    # Only the CIDR count is logged: CodeQL's sensitive-data heuristics treat
    # any value read off auth_config as a potential secret, and the cluster
    # config file is the authoritative place to read the ranges anyway.
    logger.info(
        "Auth enabled: provider=%s, jwt=%s, optional=%s, trusted_cidrs=%d (loopback always trusted as admin)",
        provider,
        "yes" if jwt_mgr else "no",
        optional,
        len(auth_config.trusted_cidrs),
    )
    return ControllerAuth(
        verifier=request_verifier,
        provider=provider,
        worker_token_provider=worker_token_provider,
        finelog_token_provider=finelog_token_provider,
        jwt_manager=jwt_mgr,
        optional=optional,
        iap_assertion_verifier=iap_assertion_verifier,
        cf_access_assertion_verifier=cf_access_assertion_verifier,
        trusted_cidrs=tuple(auth_config.trusted_cidrs),
        role_policy=role_policy,
        allowed_submitters=allowed_submitters,
        iap_audience=signed_header_audience if provider == "iap" else None,
        cf_access_config=auth_config.cf_access if provider == "cf_access" else None,
        federation_keys=federation_peers,
        storage_credentials_broker=storage_credentials_broker,
        openbao_api_addr=openbao_api_addr,
        cluster_name=cluster_name,
        secret_group_members=secret_group_members,
    )


def mint_worker_token(jwt_mgr: JwtTokenManager) -> str:
    """Mint a worker-identity JWT for bootstrap or authenticated renewal.

    A fresh ``jti`` is minted for log correlation only; it is never
    persisted or revocable. The worker role is known from the :class:`RolePolicy`
    (``WORKER_USER`` -> ``worker``), so no DB row is created. Old worker tokens
    expire at their TTL; workers must renew while their credential is valid.
    """
    key_id = f"iris_k_worker_{secrets.token_hex(8)}"
    jwt_token = jwt_mgr.create_token(WORKER_USER, WORKER_ROLE, key_id, ttl_seconds=WORKER_TOKEN_TTL_SECONDS)
    logger.info("New worker JWT generated (key_id=%s)", key_id)
    return jwt_token


def _finelog_token_provider(jwt_mgr: JwtTokenManager, *, cluster_name: str) -> RefreshingTokenProvider:
    """Mint and refresh short-lived EdDSA JWTs (``aud="finelog"``) for Finelog RPCs."""

    def _mint(_previous: str = "") -> str:
        return jwt_mgr.signer.mint(
            {"sub": cluster_name},
            audience=FINELOG_AUDIENCE,
            ttl_seconds=FINELOG_TOKEN_TTL_SECONDS,
        )

    return RefreshingTokenProvider(
        _mint(),
        _mint,
        refresh_margin=FINELOG_TOKEN_REFRESH_MARGIN_SECONDS,
    )
