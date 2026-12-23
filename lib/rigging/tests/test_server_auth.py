# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import time
from dataclasses import dataclass
from unittest.mock import Mock, patch

import jwt
import pytest
from connectrpc._headers import Headers
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from cryptography.hazmat.primitives.asymmetric import rsa
from rigging.server_auth import (
    ANONYMOUS_ADMIN,
    CF_ACCESS_ASSERTION_HEADER,
    CF_ACCESS_COOKIE_NAME,
    AuthRequest,
    CfAccessAssertionVerifier,
    CfAccessServiceToken,
    CidrAuthenticator,
    IapAssertionVerifier,
    PolicyAuthInterceptor,
    RequestAuthPolicy,
    VerifiedIdentity,
    _extract_cookie,
    _verified_identity,
    get_verified_identity,
    is_trusted_loopback,
    require_identity,
    resolve_auth,
)
from rigging.testing import MockVerifier


@dataclass(frozen=True)
class FakeMethodInfo:
    name: str


def _make_ctx(headers: dict | None = None, client_address: str | None = None):
    """Create a fake RequestContext with optional headers."""

    class FakeCtx:
        def __init__(self):
            self._request_headers = Headers(headers or {})

        def method(self):
            return FakeMethodInfo(name="TestMethod")

        def request_headers(self):
            return self._request_headers

        def client_address(self):
            return client_address

    return FakeCtx()


@pytest.fixture
def verifier():
    return MockVerifier({"valid-token-alice": "alice", "valid-token-bob": "bob"})


@pytest.fixture
def interceptor(verifier):
    return PolicyAuthInterceptor(RequestAuthPolicy.enforcing(verifier=verifier), cookie_name="iris_session")


def test_policy_interceptor_passes_valid_token(interceptor):
    ctx = _make_ctx({"authorization": "Bearer valid-token-alice"})
    captured_user = []

    def handler(req, ctx):
        captured_user.append(get_verified_identity().user_id)
        return "ok"

    result = interceptor.intercept_unary_sync(handler, "request", ctx)
    assert result == "ok"
    assert captured_user == ["alice"]


def test_policy_interceptor_accepts_session_cookie(interceptor):
    ctx = _make_ctx({"cookie": "iris_session=valid-token-bob"})
    captured_user = []

    def handler(req, ctx):
        captured_user.append(get_verified_identity().user_id)
        return "ok"

    result = interceptor.intercept_unary_sync(handler, "request", ctx)
    assert result == "ok"
    assert captured_user == ["bob"]


def test_policy_interceptor_prefers_bearer_over_cookie(interceptor):
    ctx = _make_ctx(
        {
            "authorization": "Bearer valid-token-alice",
            "cookie": "iris_session=valid-token-bob",
        }
    )
    captured_user = []

    def handler(req, ctx):
        captured_user.append(get_verified_identity().user_id)
        return "ok"

    interceptor.intercept_unary_sync(handler, "request", ctx)
    assert captured_user == ["alice"]


def test_policy_interceptor_rejects_missing_header(interceptor):
    ctx = _make_ctx({})
    with pytest.raises(ConnectError) as exc_info:
        interceptor.intercept_unary_sync(lambda r, c: "ok", "request", ctx)
    assert exc_info.value.code == Code.UNAUTHENTICATED


def test_policy_interceptor_rejects_invalid_token(interceptor):
    ctx = _make_ctx({"authorization": "Bearer wrong-token"})
    with pytest.raises(ConnectError) as exc_info:
        interceptor.intercept_unary_sync(lambda r, c: "ok", "request", ctx)
    assert exc_info.value.code == Code.UNAUTHENTICATED
    assert exc_info.value.message == "Authentication failed"
    assert "Invalid token" not in exc_info.value.message


def test_policy_interceptor_rejects_malformed_header(interceptor):
    ctx = _make_ctx({"authorization": "Basic user:pass"})
    with pytest.raises(ConnectError) as exc_info:
        interceptor.intercept_unary_sync(lambda r, c: "ok", "request", ctx)
    assert exc_info.value.code == Code.UNAUTHENTICATED


def test_policy_interceptor_cleans_up_context_on_handler_error(interceptor):
    ctx = _make_ctx({"authorization": "Bearer valid-token-alice"})

    def failing_handler(req, ctx):
        assert get_verified_identity().user_id == "alice"
        raise RuntimeError("handler failed")

    with pytest.raises(RuntimeError, match="handler failed"):
        interceptor.intercept_unary_sync(failing_handler, "request", ctx)

    assert get_verified_identity() is None


# --- IAP signed-header assertion -> implicit read-only dashboard identity -----

_ASSERTION_HEADERS = {"x-goog-iap-jwt-assertion": "signed.assertion.jwt"}


def test_iap_assertion_verifier_grants_dashboard_role():
    verifier = IapAssertionVerifier(
        "/projects/1/global/backendServices/2",
        role_resolver=lambda _email: "dashboard",
    )
    payload = {"aud": "/projects/1/global/backendServices/2", "email": "alice@example.com"}
    with patch("google.oauth2.id_token.verify_token", Mock(return_value=payload)):
        identity = verifier.identity_from_headers(_ASSERTION_HEADERS)
    assert identity == VerifiedIdentity(user_id="alice@example.com", role="dashboard")


def test_iap_assertion_verifier_resolves_provisioned_role():
    # With a role resolver injected (as the controller does), a provisioned email
    # resolves to its real role instead of the read-only dashboard default — the
    # path that lets an admin behind IAP act without running `iris login`.
    roles = {"admin@example.com": "admin"}
    verifier = IapAssertionVerifier(
        "/projects/1/global/backendServices/2",
        role_resolver=lambda email: roles.get(email, "dashboard"),
    )
    payload = {"aud": "/projects/1/global/backendServices/2", "email": "admin@example.com"}
    with patch("google.oauth2.id_token.verify_token", Mock(return_value=payload)):
        identity = verifier.identity_from_headers(_ASSERTION_HEADERS)
    assert identity == VerifiedIdentity(user_id="admin@example.com", role="admin")


def test_iap_assertion_verifier_returns_none_without_header():
    verifier = IapAssertionVerifier(
        "/projects/1/global/backendServices/2",
        role_resolver=lambda _email: "dashboard",
    )
    # No assertion header -> not an IAP request; the caller falls through to
    # loopback/optional/reject instead of getting a dashboard identity.
    assert verifier.identity_from_headers({}) is None


def test_iap_assertion_verifier_rejects_forged_assertion():
    verifier = IapAssertionVerifier(
        "/projects/1/global/backendServices/2",
        role_resolver=lambda _email: "dashboard",
    )
    with patch("google.oauth2.id_token.verify_token", side_effect=ValueError("Wrong recipient")):
        with pytest.raises(ValueError, match="IAP assertion verification failed"):
            verifier.identity_from_headers(_ASSERTION_HEADERS)


def test_iap_assertion_verifier_rejects_missing_email():
    verifier = IapAssertionVerifier(
        "/projects/1/global/backendServices/2",
        role_resolver=lambda _email: "dashboard",
    )
    with patch("google.oauth2.id_token.verify_token", Mock(return_value={"aud": "x"})):
        with pytest.raises(ValueError, match="no email"):
            verifier.identity_from_headers(_ASSERTION_HEADERS)


class _FakeAssertionVerifier:
    """Stand-in mirroring IapAssertionVerifier's header contract.

    Returns a dashboard identity when the signed-header is present and valid,
    None when it is absent, and raises when present but forged.
    """

    def identity_from_headers(self, headers):
        value = headers.get("x-goog-iap-jwt-assertion")
        if not value:
            return None
        if value == "forged":
            raise ValueError("IAP assertion verification failed")
        return VerifiedIdentity(user_id="alice@example.com", role="dashboard")


def test_resolve_auth_iap_assertion_grants_dashboard_when_tokenless():
    identity = resolve_auth(
        AuthRequest(token=None, headers={"x-goog-iap-jwt-assertion": "valid"}),
        RequestAuthPolicy.enforcing(
            verifier=MockVerifier({}), iap_assertion_verifier=_FakeAssertionVerifier()
        ).authenticators,
    )
    assert identity == VerifiedIdentity(user_id="alice@example.com", role="dashboard")


def test_resolve_auth_iris_jwt_wins_over_iap_assertion():
    # A present Iris JWT outranks the implicit IAP path: a logged-in user keeps
    # their real role even though IAP also injected an assertion.
    identity = resolve_auth(
        AuthRequest(token="valid-token-alice", headers={"x-goog-iap-jwt-assertion": "valid"}),
        RequestAuthPolicy.enforcing(
            verifier=MockVerifier({"valid-token-alice": "alice"}), iap_assertion_verifier=_FakeAssertionVerifier()
        ).authenticators,
    )
    assert identity == VerifiedIdentity(user_id="alice", role="user")


def test_resolve_auth_rejects_tokenless_without_assertion():
    # Behind IAP with optional=false, a tokenless call that carries no valid
    # assertion (i.e. did not pass IAP) is rejected — never anonymous-admin.
    with pytest.raises(ValueError, match="Missing authentication"):
        resolve_auth(
            AuthRequest(token=None, headers={}),
            RequestAuthPolicy.enforcing(
                verifier=MockVerifier({}), iap_assertion_verifier=_FakeAssertionVerifier()
            ).authenticators,
        )


def test_resolve_auth_rejects_forged_assertion():
    with pytest.raises(ValueError, match="IAP assertion verification failed"):
        resolve_auth(
            AuthRequest(token=None, headers={"x-goog-iap-jwt-assertion": "forged"}),
            RequestAuthPolicy.enforcing(
                verifier=MockVerifier({}), iap_assertion_verifier=_FakeAssertionVerifier()
            ).authenticators,
        )


def test_resolve_auth_loopback_admin_when_no_assertion():
    # A genuine loopback peer (SSH tunnel) with no assertion still resolves to
    # the admin identity even when the assertion verifier is configured.
    identity = resolve_auth(
        AuthRequest(token=None, headers={}, client_address="127.0.0.1:54321"),
        RequestAuthPolicy.enforcing(
            verifier=MockVerifier({}), iap_assertion_verifier=_FakeAssertionVerifier()
        ).authenticators,
    )
    assert identity == ANONYMOUS_ADMIN


# --- Loopback trust: the SSH-tunnel path (lib/iris/docs/auth-loopback-transition.md) ---


@pytest.mark.parametrize(
    "client_address,headers,expected",
    [
        # Genuine direct loopback peer (SSH tunnel / on-host): nonzero port, no XFF.
        ("127.0.0.1:54321", {}, True),
        ("::1:54321", {}, True),
        # Forwarded value: uvicorn zeroes the port when it derives the client
        # from X-Forwarded-For, so a public client spoofing 127.0.0.1 lands here.
        ("127.0.0.1:0", {"x-forwarded-for": "127.0.0.1"}, False),
        # Port 0 alone (forwarded) is disqualifying even without the header check.
        ("127.0.0.1:0", {}, False),
        # A genuine loopback peer that nonetheless carries XFF (a proxy in front)
        # is not trusted: trust means "no proxy between caller and controller".
        ("127.0.0.1:54321", {"x-forwarded-for": "203.0.113.7"}, False),
        # Non-loopback peers are never trusted.
        ("203.0.113.7:443", {}, False),
        ("10.0.0.5:8080", {}, False),
        # Missing / malformed addresses.
        (None, {}, False),
        ("garbage", {}, False),
    ],
)
def test_is_trusted_loopback(client_address, headers, expected):
    assert is_trusted_loopback(client_address, headers) is expected


def test_resolve_auth_token_wins_over_loopback():
    """A present token is verified even on a loopback connection."""
    verifier = MockVerifier({"tok": "alice"})
    identity = resolve_auth(
        AuthRequest(token="tok", headers={}, client_address="127.0.0.1:54321"),
        RequestAuthPolicy.enforcing(verifier=verifier).authenticators,
    )
    assert identity is not None
    assert identity.user_id == "alice"


def test_resolve_auth_spoofed_loopback_rejected():
    """A public caller spoofing X-Forwarded-For: 127.0.0.1 must not be trusted.

    uvicorn rewrites scope["client"] to ("127.0.0.1", 0) and the X-Forwarded-For
    header is present — both disqualify the connection from loopback trust.
    """
    with pytest.raises(ValueError, match="Missing authentication"):
        resolve_auth(
            AuthRequest(token=None, headers={"x-forwarded-for": "127.0.0.1"}, client_address="127.0.0.1:0"),
            RequestAuthPolicy.enforcing(verifier=MockVerifier({})).authenticators,
        )


# --- CIDR network-location trust ---------------------------------------------


def _cidr_stack(trusted_cidrs, tokens=None):
    return RequestAuthPolicy.enforcing(verifier=MockVerifier(tokens or {}), trusted_cidrs=trusted_cidrs).authenticators


def test_cidr_admits_direct_peer_inside_cidr():
    identity = resolve_auth(
        AuthRequest(token=None, headers={}, client_address="10.4.5.6:41234"),
        _cidr_stack(["10.0.0.0/8"]),
    )
    assert identity == ANONYMOUS_ADMIN


def test_cidr_rejects_peer_outside_cidr():
    with pytest.raises(ValueError, match="Missing authentication"):
        resolve_auth(
            AuthRequest(token=None, headers={}, client_address="192.0.2.7:41234"),
            _cidr_stack(["10.0.0.0/8"]),
        )


def test_cidr_matches_ipv6_peer():
    identity = resolve_auth(
        AuthRequest(token=None, headers={}, client_address="fd12:3456::1:41234"),
        _cidr_stack(["fd00::/8"]),
    )
    assert identity == ANONYMOUS_ADMIN


def test_cidr_refuses_forwarded_request():
    # The socket peer IS inside the CIDR, but it is a proxy hop: the request
    # carries X-Forwarded-For, so an in-network ingress must not lend its
    # address to the (anonymous, external) client it forwards for.
    with pytest.raises(ValueError, match="Missing authentication"):
        resolve_auth(
            AuthRequest(
                token=None,
                headers={"x-forwarded-for": "10.9.9.9"},
                client_address="10.4.5.6:41234",
            ),
            _cidr_stack(["10.0.0.0/8"]),
        )


def test_cidr_refuses_port_zero_peer():
    # Port 0 marks a scope["client"] uvicorn rewrote from a forwarded header —
    # not a genuine socket peer, so no network-location trust.
    with pytest.raises(ValueError, match="Missing authentication"):
        resolve_auth(
            AuthRequest(token=None, headers={}, client_address="10.4.5.6:0"),
            _cidr_stack(["10.0.0.0/8"]),
        )


@pytest.mark.parametrize("bad", ["10.0.0.0/33", "not-a-cidr", "10.0.0.1/8", ""])
def test_cidr_authenticator_rejects_malformed_cidr_at_construction(bad):
    # Fail-fast contract: a bad CIDR is a config error surfaced at startup,
    # never a silently-never-matching rule at request time.
    with pytest.raises(ValueError):
        CidrAuthenticator([bad])


def test_cidr_trust_never_masks_a_presented_bad_token():
    # A present-but-invalid credential is rejected, not downgraded to ambient
    # network trust, even when the peer is inside a trusted CIDR.
    with pytest.raises(ValueError):
        resolve_auth(
            AuthRequest(token="wrong", headers={}, client_address="10.4.5.6:41234"),
            _cidr_stack(["10.0.0.0/8"], tokens={"tok": "alice"}),
        )


def test_enforcing_policy_with_cidrs_alone():
    # Trusted CIDRs alone (no verifier) still enforce: in-network peers resolve
    # to the trusted identity, everything else is rejected.
    policy = RequestAuthPolicy.enforcing(trusted_cidrs=["10.0.0.0/8"])
    assert not policy.allows_anonymous
    assert policy.resolve(None, client_address="10.1.2.3:5000", headers={}) == ANONYMOUS_ADMIN
    with pytest.raises(ValueError, match="Missing authentication"):
        policy.resolve(None, client_address="192.0.2.7:5000", headers={})


def test_different_users_get_different_identities(interceptor):
    users = []

    def capture_handler(req, ctx):
        users.append(get_verified_identity().user_id)
        return "ok"

    ctx_alice = _make_ctx({"authorization": "Bearer valid-token-alice"})
    interceptor.intercept_unary_sync(capture_handler, "request", ctx_alice)

    ctx_bob = _make_ctx({"authorization": "Bearer valid-token-bob"})
    interceptor.intercept_unary_sync(capture_handler, "request", ctx_bob)

    assert users == ["alice", "bob"]


# ---------------------------------------------------------------------------
# Permissive (null-auth) chain
# ---------------------------------------------------------------------------


def test_permissive_policy_admits_everyone_as_anonymous_admin():
    interceptor = PolicyAuthInterceptor(RequestAuthPolicy.permissive())
    captured = []

    def handler(req, ctx):
        captured.append(get_verified_identity())
        return "ok"

    result = interceptor.intercept_unary_sync(handler, "request", _make_ctx())
    assert result == "ok"
    assert captured == [ANONYMOUS_ADMIN]
    # Context is reset after the handler exits.
    assert get_verified_identity() is None


def test_permissive_policy_attributes_valid_token_and_ignores_invalid():
    # Null-auth with a verifier (worker tokens): a valid token attributes the
    # caller; an invalid/stale one falls through to anonymous admin instead of
    # failing the request.
    policy = RequestAuthPolicy.permissive(verifier=MockVerifier({"worker-tok": "system:worker"}))
    assert policy.allows_anonymous
    assert policy.resolve("worker-tok", headers={}).user_id == "system:worker"
    assert policy.resolve("stale-token", headers={}) == ANONYMOUS_ADMIN
    assert policy.resolve(None, headers={}) == ANONYMOUS_ADMIN


def test_optional_enforcing_policy_admits_anonymous_but_rejects_bad_token():
    policy = RequestAuthPolicy.enforcing(verifier=MockVerifier({"tok": "alice"}), optional=True)
    assert policy.allows_anonymous
    assert policy.resolve(None, headers={}) == ANONYMOUS_ADMIN
    with pytest.raises(ValueError):
        policy.resolve("wrong", headers={})


# ---------------------------------------------------------------------------
# _extract_cookie helper
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cookie_header, name, expected",
    [
        ("iris_session=abc123", "iris_session", "abc123"),
        ("other=x; iris_session=abc123", "iris_session", "abc123"),
        ("iris_session=abc123; other=y", "iris_session", "abc123"),
        ("other=x", "iris_session", None),
        ("", "iris_session", None),
    ],
)
def test_extract_cookie(cookie_header, name, expected):
    assert _extract_cookie(cookie_header, name) == expected


# ---------------------------------------------------------------------------
# require_identity
# ---------------------------------------------------------------------------


def test_require_identity_returns_identity():
    reset = _verified_identity.set(VerifiedIdentity(user_id="alice", role="user"))
    try:
        identity = require_identity()
        assert identity.user_id == "alice"
    finally:
        _verified_identity.reset(reset)


def test_require_identity_raises_unauthenticated():
    with pytest.raises(ConnectError) as exc_info:
        require_identity()
    assert exc_info.value.code == Code.UNAUTHENTICATED


# ---------------------------------------------------------------------------
# Cloudflare Access RS256 assertion verification
# ---------------------------------------------------------------------------

_CF_TEAM_DOMAIN = "openathena.cloudflareaccess.com"
_CF_ISSUER = f"https://{_CF_TEAM_DOMAIN}"
_CF_AUDIENCE = "test-cf-access-aud-tag"


class _StaticJwkClient(jwt.PyJWKClient):
    """In-memory PyJWKClient serving a fixed RS256 public key by kid (no network)."""

    def __init__(self, keys: dict[str, rsa.RSAPublicKey]):
        self._keys = keys

    def get_signing_key_from_jwt(self, token: bytes | str) -> jwt.PyJWK:
        header = jwt.get_unverified_header(token)
        kid = header.get("kid")
        if kid not in self._keys:
            raise jwt.PyJWKClientError(f"unknown kid: {kid!r}")
        return jwt.PyJWK.from_dict(
            {**jwt.algorithms.RSAAlgorithm.to_jwk(self._keys[kid], as_dict=True), "kid": kid, "alg": "RS256"}
        )


@pytest.fixture(scope="module")
def cf_rsa_keys():
    primary = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    rogue = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return primary, rogue


def _sign_cf_jwt(
    private_key: rsa.RSAPrivateKey,
    *,
    claims: dict,
    kid: str = "k1",
) -> str:
    now = int(time.time())
    payload = {
        "iss": _CF_ISSUER,
        "aud": [_CF_AUDIENCE],
        "iat": now - 10,
        "exp": now + 600,
        **claims,
    }
    return jwt.encode(payload, private_key, algorithm="RS256", headers={"kid": kid})


def _make_cf_verifier(
    public_key: rsa.RSAPublicKey,
    *,
    user_roles: dict[str, str] | None = None,
    allowed_domains: tuple[str, ...] = (),
    service_tokens: dict[str, CfAccessServiceToken] | None = None,
    domain_role: str = "user",
) -> CfAccessAssertionVerifier:
    roles = user_roles or {}
    return CfAccessAssertionVerifier(
        team_domain=_CF_TEAM_DOMAIN,
        audience=_CF_AUDIENCE,
        role_resolver=lambda identity: roles.get(identity),
        jwks_client=_StaticJwkClient({"k1": public_key}),
        allowed_domains=allowed_domains,
        service_tokens=service_tokens,
        domain_role=domain_role,
    )


def test_cf_access_verifier_accepts_email_in_user_roles_and_normalizes_case(cf_rsa_keys):
    primary, _ = cf_rsa_keys
    verifier = _make_cf_verifier(primary.public_key(), user_roles={"alice@example.com": "admin"})
    token = _sign_cf_jwt(primary, claims={"email": "Alice@Example.COM"})
    identity = verifier.identity_from_headers({CF_ACCESS_ASSERTION_HEADER: token})
    assert identity == VerifiedIdentity(user_id="alice@example.com", role="admin")


def test_cf_access_verifier_accepts_email_in_allowed_domains(cf_rsa_keys):
    primary, _ = cf_rsa_keys
    verifier = _make_cf_verifier(
        primary.public_key(),
        allowed_domains=("openathena.ai",),
        domain_role="user",
    )
    token = _sign_cf_jwt(primary, claims={"email": "bob@OpenAthena.ai"})
    identity = verifier.identity_from_headers({CF_ACCESS_ASSERTION_HEADER: token})
    assert identity == VerifiedIdentity(user_id="bob@openathena.ai", role="user")


def test_cf_access_verifier_rejects_unauthorized_email_fail_closed(cf_rsa_keys):
    primary, _ = cf_rsa_keys
    verifier = _make_cf_verifier(primary.public_key(), allowed_domains=("openathena.ai",))
    token = _sign_cf_jwt(primary, claims={"email": "stranger@untrusted.example"})
    with pytest.raises(ValueError, match="caller not authorized"):
        verifier.identity_from_headers({CF_ACCESS_ASSERTION_HEADER: token})


def test_cf_access_verifier_accepts_known_service_token_and_rejects_unknown(cf_rsa_keys):
    primary, _ = cf_rsa_keys
    verifier = _make_cf_verifier(
        primary.public_key(),
        allowed_domains=("openathena.ai",),
        service_tokens={
            "b0e517057fc3832af4f804ee2c1e0c2f.access": CfAccessServiceToken(user_id="iris-ci", role="admin")
        },
    )
    valid_token = _sign_cf_jwt(primary, claims={"common_name": "b0e517057fc3832af4f804ee2c1e0c2f.access"})
    assert verifier.identity_from_headers({CF_ACCESS_ASSERTION_HEADER: valid_token}) == VerifiedIdentity(
        user_id="iris-ci", role="admin"
    )

    unknown_token = _sign_cf_jwt(primary, claims={"common_name": "rogue-bot"})
    with pytest.raises(ValueError, match="service token not authorized"):
        verifier.identity_from_headers({CF_ACCESS_ASSERTION_HEADER: unknown_token})


def test_cf_access_verifier_rejects_missing_email_and_common_name(cf_rsa_keys):
    primary, _ = cf_rsa_keys
    verifier = _make_cf_verifier(primary.public_key(), allowed_domains=("openathena.ai",))
    token = _sign_cf_jwt(primary, claims={"sub": "opaque-subject"})
    with pytest.raises(ValueError, match="missing email and common_name"):
        verifier.identity_from_headers({CF_ACCESS_ASSERTION_HEADER: token})


def test_cf_access_verifier_supports_cookie_fallback(cf_rsa_keys):
    primary, _ = cf_rsa_keys
    verifier = _make_cf_verifier(primary.public_key(), user_roles={"alice@openathena.ai": "user"})
    token = _sign_cf_jwt(primary, claims={"email": "alice@openathena.ai"})
    identity = verifier.identity_from_headers({"cookie": f"other=1; {CF_ACCESS_COOKIE_NAME}={token}"})
    assert identity == VerifiedIdentity(user_id="alice@openathena.ai", role="user")


@pytest.mark.parametrize(
    "case",
    ["expired", "wrong_aud", "wrong_iss", "forged_sig"],
)
def test_cf_access_verifier_rejects_invalid_jwt(cf_rsa_keys, case):
    primary, rogue = cf_rsa_keys
    verifier = _make_cf_verifier(primary.public_key(), allowed_domains=("openathena.ai",))
    if case == "expired":
        token = _sign_cf_jwt(primary, claims={"email": "alice@openathena.ai", "exp": int(time.time()) - 60})
    elif case == "wrong_aud":
        token = _sign_cf_jwt(primary, claims={"email": "alice@openathena.ai", "aud": ["wrong-aud"]})
    elif case == "wrong_iss":
        token = _sign_cf_jwt(
            primary, claims={"email": "alice@openathena.ai", "iss": "https://evil.cloudflareaccess.com"}
        )
    else:
        token = _sign_cf_jwt(rogue, claims={"email": "alice@openathena.ai"})
    with pytest.raises(ValueError, match="CF Access assertion verification failed"):
        verifier.identity_from_headers({CF_ACCESS_ASSERTION_HEADER: token})


def test_resolve_auth_cf_access_enforcing_chain(cf_rsa_keys):
    primary, _ = cf_rsa_keys
    cf_verifier = _make_cf_verifier(primary.public_key(), allowed_domains=("openathena.ai",))
    policy = RequestAuthPolicy.enforcing(
        verifier=MockVerifier({"worker-jwt": "system:worker"}),
        cf_access_assertion_verifier=cf_verifier,
    )
    valid_token = _sign_cf_jwt(primary, claims={"email": "alice@openathena.ai"})
    assert policy.resolve(None, headers={CF_ACCESS_ASSERTION_HEADER: valid_token}) == VerifiedIdentity(
        user_id="alice@openathena.ai", role="user"
    )
    # Unauthorized CF assertion rejects even on loopback (never downgraded).
    unauthorized_token = _sign_cf_jwt(primary, claims={"email": "mallory@evil.example"})
    with pytest.raises(ValueError, match="caller not authorized"):
        policy.resolve(
            None,
            headers={CF_ACCESS_ASSERTION_HEADER: unauthorized_token},
            client_address="127.0.0.1:54321",
        )
    # Absent assertion on non-loopback is rejected.
    with pytest.raises(ValueError, match="Missing authentication"):
        policy.resolve(None, headers={})
