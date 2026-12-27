# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Transport-generic, client-side authentication for Connect RPC.

This module owns only the *client* side of auth: acquiring a bearer token and
attaching it as a request header. It carries no knowledge of any particular
service — no JWT minting/verification, no role semantics, no token store. Those
service-specific concerns live with the service (e.g. iris).

Token sources are provided against ambient Google credentials:
``GcpAccessTokenProvider`` mints OAuth2 *access* tokens (for Google APIs and
loopback-trust services). Two providers mint the Google-signed OIDC *ID* token
an IAP-fronted service requires, differing only in where the credential comes
from: ``IapRefreshTokenProvider`` re-mints from a cached desktop-OAuth refresh
token (the human path; obtain the initial token once with
``run_iap_desktop_login``); ``IapServiceAccountTokenProvider`` mints from the
ambient service-account credentials the standard resolver finds — a key file,
GCE metadata, an impersonated ADC from ``gcloud auth application-default login
--impersonate-service-account``, or a Workload Identity Federation external-account
ADC that impersonates a service account (e.g. GitHub Actions via
``google-github-actions/auth``) (the unattended path). Both cache the token
until shortly before expiry and only touch the network inside ``get_token``.

A single ``BearerTokenInjector`` attaches the token to outgoing requests under a
caller-chosen header — ``authorization`` for app auth, ``proxy-authorization``
for the IAP edge token. It is a Connect *metadata* interceptor (the ``on_start``
hook), so the header rides on every RPC shape — unary and streaming alike — for
both sync and async clients.
"""

import logging
import os
import subprocess
import tempfile
import threading
import time
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import google.auth
import google.auth.credentials
import google.auth.exceptions
import google.auth.external_account
import google.auth.impersonated_credentials
import google.auth.jwt
import google.auth.transport.requests
import google.oauth2.credentials
import google.oauth2.id_token
import jwt
from connectrpc.code import Code
from connectrpc.errors import ConnectError

from rigging.secrets import get_secret
from rigging.token_authority import JwtSigner

_REFRESH_MARGIN_SECONDS = 300
_RENEWAL_RETRY_INTERVAL = 30.0
FINELOG_JWT_AUDIENCE = "finelog"
FINELOG_JWT_TTL_SECONDS = 300
FINELOG_JWT_REFRESH_MARGIN_SECONDS = 60

# Impersonation mints the ID token through the IAM Credentials API, which needs
# the cloud-platform scope on the source (user) credentials.
_IMPERSONATION_SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]

# OAuth scopes for the IAP desktop-login flow. "openid" makes the token endpoint
# return an OIDC ID token (the credential IAP requires); "email" puts the user's
# address in the token so the service can attribute the identity.
IAP_LOGIN_SCOPES = ["openid", "email"]
_GOOGLE_TOKEN_URI = "https://oauth2.googleapis.com/token"
_GOOGLE_AUTH_URI = "https://accounts.google.com/o/oauth2/auth"


class IapCredentialsUnavailable(Exception):
    """No usable source credentials to mint an IAP token for the cluster.

    Raised when the ambient path finds no credentials it can turn into an IAP OIDC
    token — the caller has neither a cached interactive login nor service-account
    credentials the resolver can use. Carries an actionable message; the CLI
    catches it to render cleanly.
    """


_NO_IAP_CREDENTIALS_MESSAGE = (
    "No credentials to authenticate to this IAP-protected cluster. Authenticate "
    "interactively, or for an unattended caller configure application-default "
    "credentials for a service account on the cluster's IAP allowlist — e.g. "
    "`gcloud auth application-default login --impersonate-service-account=<sa>` "
    "(needs roles/iam.serviceAccountTokenCreator on the SA)."
)


def _monotonic_expiry(expiry_wall: float | None) -> float:
    """The ``time.monotonic`` deadline to cache a token until.

    Converts a wall-clock expiry to a monotonic deadline and subtracts the
    refresh margin, falling back to ``margin`` from now when the expiry is
    unknown. Caching keys off ``monotonic`` so a wall-clock step can't extend a
    token's lifetime.
    """
    now_mono = time.monotonic()
    if expiry_wall is None:
        return now_mono + _REFRESH_MARGIN_SECONDS
    return now_mono + (expiry_wall - time.time()) - _REFRESH_MARGIN_SECONDS


class IapLoginRequired(RuntimeError):
    """No usable IAP credentials are available for the human (desktop-OAuth) path.

    Raised when nothing is cached yet, or when the cached refresh token has
    expired or been revoked so the silent ID-token re-mint failed. The message is
    self-contained — it names the remedy (log in again) — so a
    CLI can surface ``str(exc)`` directly instead of synthesising its own remedy.
    """


CF_ACCESS_CLIENT_ID_ENV = "CF_ACCESS_CLIENT_ID"
CF_ACCESS_CLIENT_SECRET_ENV = "CF_ACCESS_CLIENT_SECRET"
CF_ACCESS_CLIENT_ID_HEADER = "cf-access-client-id"
CF_ACCESS_CLIENT_SECRET_HEADER = "cf-access-client-secret"
# Client-facing header accepted by Cloudflare Access edge for CLI JWTs.
CF_ACCESS_TOKEN_HEADER = "cf-access-token"
# Origin-facing header injected by Cloudflare Access after edge verification.
CF_ACCESS_JWT_ASSERTION_HEADER = "cf-access-jwt-assertion"
_CLOUDFLARED_TOKEN_TIMEOUT = 30.0


class CfAccessLoginRequired(RuntimeError):
    """No usable Cloudflare Access credentials are available for the cluster.

    Raised when ``cloudflared access token -app=<url>`` fails or returns an
    expired/missing token. The message names the remedy
    (``cloudflared access login <url>``) so a CLI can surface ``str(exc)``
    directly.
    """


def cf_access_service_token_credentials() -> tuple[str, str] | None:
    """Return ``(client_id, client_secret)`` when both CF Access secrets are available."""
    client_id = get_secret(CF_ACCESS_CLIENT_ID_ENV)
    client_secret = get_secret(CF_ACCESS_CLIENT_SECRET_ENV)
    if client_id and client_secret:
        return client_id, client_secret
    return None


class TokenProvider(Protocol):
    """Provides a bearer token for outgoing requests."""

    def get_token(self) -> str | None:
        """Return a token string, or None to skip auth."""
        ...


class StaticTokenProvider:
    """Returns a fixed token for credentials managed by the caller."""

    def __init__(self, token: str):
        self._token = token

    def get_token(self) -> str | None:
        return self._token


class RefreshingTokenProvider:
    """Renew a JWT before expiry, serializing concurrent callers.

    ``refresh`` exchanges the current credential for a replacement. The issuer
    verifies credentials; decoded expiry claims here only schedule renewal.
    A private cache preserves renewed credentials across process restarts.
    """

    def __init__(
        self,
        token: str,
        refresh: Callable[[str], str],
        *,
        refresh_margin: float = _REFRESH_MARGIN_SECONDS,
        cache_path: Path | None = None,
        now: Callable[[], float] = time.time,
    ):
        self._refresh = refresh
        self._margin = refresh_margin
        self._cache_path = cache_path
        self._now = now
        self._lock = threading.Lock()
        self._retry_at = 0.0
        claims = google.auth.jwt.decode(token, verify=False)
        if cache_path is not None and cache_path.exists():
            cached = cache_path.read_text().strip()
            cached_claims = google.auth.jwt.decode(cached, verify=False)
            if all(cached_claims.get(k) == claims.get(k) for k in ("iss", "aud", "sub")):
                if cached_claims["exp"] > claims["exp"]:
                    token, claims = cached, cached_claims
        self._token = token
        self._expires_at = float(claims["exp"])

    def get_token(self) -> str:
        with self._lock:
            now = self._now()
            if now < self._expires_at - self._margin or now < min(self._retry_at, self._expires_at):
                return self._token
            try:
                token = self._refresh(self._token)
            except (ConnectError, OSError) as exc:
                retryable = not isinstance(exc, ConnectError) or exc.code in (
                    Code.UNAVAILABLE,
                    Code.INTERNAL,
                    Code.DEADLINE_EXCEEDED,
                    Code.RESOURCE_EXHAUSTED,
                )
                if not retryable or self._now() >= self._expires_at:
                    raise
                # Keep serving the still-valid credential during a short issuer
                # outage, without making every concurrent RPC retry renewal.
                self._retry_at = self._now() + _RENEWAL_RETRY_INTERVAL
                logging.getLogger(__name__).warning(
                    "Token renewal failed; retrying while current token is valid: %s", type(exc).__name__
                )
                return self._token
            expires_at = float(google.auth.jwt.decode(token, verify=False)["exp"])
            if expires_at <= max(self._expires_at, self._now() + self._margin):
                raise ValueError("Token renewal did not extend the credential beyond its refresh window")
            if self._cache_path is not None:
                self._cache_path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(mode="w", dir=self._cache_path.parent, delete=False) as stream:
                    temporary = Path(stream.name)
                    try:
                        stream.write(token)
                        stream.flush()
                        os.fsync(stream.fileno())
                        temporary.replace(self._cache_path)
                    finally:
                        temporary.unlink(missing_ok=True)
            self._token = token
            self._expires_at = expires_at
            self._retry_at = 0.0
            return token

    def run(self, stop: threading.Event) -> None:
        """Renew even when the client has no outgoing application requests."""
        while not stop.is_set():
            try:
                self.get_token()
            except (ConnectError, OSError):
                logging.getLogger(__name__).exception("Credential renewal failed")
            stop.wait(_RENEWAL_RETRY_INTERVAL)


def finelog_token_provider(
    signer: JwtSigner,
    subject: str,
    *,
    ttl_seconds: int = FINELOG_JWT_TTL_SECONDS,
    refresh_margin: float = FINELOG_JWT_REFRESH_MARGIN_SECONDS,
    now: Callable[[], float] = time.time,
) -> RefreshingTokenProvider:
    """Mint and refresh short-lived EdDSA JWTs (``aud="finelog"``) for Finelog RPCs."""
    if not subject:
        raise ValueError("finelog_token_provider requires a non-empty subject")

    def _mint(_previous: str = "") -> str:
        return signer.mint(
            {"sub": subject},
            audience=FINELOG_JWT_AUDIENCE,
            ttl_seconds=ttl_seconds,
        )

    return RefreshingTokenProvider(
        _mint(),
        _mint,
        refresh_margin=refresh_margin,
        now=now,
    )


class GcpAccessTokenProvider:
    """Mints OAuth2 access tokens from ambient Google credentials.

    Works for all credential types: user accounts (from ``gcloud auth
    application-default login``), service accounts, and GCE metadata. Tokens are
    cached until five minutes before expiry. Credential discovery and refresh
    happen only inside ``get_token``.
    """

    def __init__(self):
        self._creds = None
        self._cached_token: str | None = None
        self._expires_at: float = 0.0

    def get_token(self) -> str | None:
        if self._cached_token is not None and time.monotonic() < self._expires_at:
            return self._cached_token

        if self._creds is None:
            self._creds, _ = google.auth.default()
        self._creds.refresh(google.auth.transport.requests.Request())

        expiry = self._creds.expiry.timestamp() if self._creds.expiry is not None else None
        self._cached_token = self._creds.token
        self._expires_at = _monotonic_expiry(expiry)
        return self._cached_token


def _impersonated_source(
    source: google.auth.credentials.Credentials,
) -> google.auth.impersonated_credentials.Credentials | None:
    """The impersonated-service-account credential to mint an IAP ID token through.

    Two ambient ADC shapes carry service-account impersonation and can produce an
    IAP OIDC token, both reducing to an ``impersonated_credentials.Credentials``
    that :class:`google.auth.impersonated_credentials.IDTokenCredentials` wraps:

    - the impersonated ADC from ``gcloud auth application-default login
      --impersonate-service-account``, which the resolver already returns as an
      ``impersonated_credentials.Credentials``; and
    - a Workload Identity Federation external-account ADC (e.g. GitHub Actions via
      ``google-github-actions/auth``) whose config sets a
      ``service_account_impersonation_url``. Its raw federated identity holds
      ``roles/iam.serviceAccountTokenCreator`` on the target SA, so it — not the
      impersonated SA — signs the ID-token request.

    Returns ``None`` for anything else (a bare end-user login, or an external
    account with no impersonation configured): neither carries a service-account
    identity IAP would authorize, so the caller hard-fails.
    """
    if isinstance(source, google.auth.impersonated_credentials.Credentials):
        return source
    if isinstance(source, google.auth.external_account.Credentials) and source.service_account_email:
        # No public accessor exposes the impersonated credential an external
        # account builds internally; this is the same construction google-auth
        # itself performs when the credential mints tokens, and it yields a
        # non-impersonating source that does the signing (no double-impersonation).
        return source._initialize_impersonated_credentials()
    return None


class IapServiceAccountTokenProvider:
    """Mints OIDC ID tokens for IAP from ambient *service-account* credentials.

    Works with any non-interactive service-account credential: a key file (via
    ``GOOGLE_APPLICATION_CREDENTIALS``), GCE/Cloud Run metadata, an impersonated
    ADC written by ``gcloud auth application-default login
    --impersonate-service-account``, or a Workload Identity Federation
    external-account ADC that impersonates a service account (e.g. GitHub Actions).
    An explicit impersonating ADC file scopes the credential to this provider.
    Bare end-user ``gcloud`` credentials cannot produce an IAP token and raise
    :class:`IapCredentialsUnavailable`. The audience is the OAuth client id of the
    IAP-protected resource. The token is cached until five minutes before its
    ``exp`` claim; credential access happens only inside ``get_token``.
    """

    def __init__(self, audience: str, *, credentials_file: str | None = None):
        self._audience = audience
        self._credentials_file = credentials_file
        self._cached_token: str | None = None
        self._expires_at: float = 0.0

    def get_token(self) -> str | None:
        if self._cached_token is not None and time.monotonic() < self._expires_at:
            return self._cached_token

        token = self._mint_id_token()
        claims = google.auth.jwt.decode(token, verify=False)
        self._cached_token = token
        self._expires_at = _monotonic_expiry(claims.get("exp"))
        return self._cached_token

    def _mint_id_token(self) -> str:
        request = google.auth.transport.requests.Request()
        # fetch_id_token covers a service-account key (GOOGLE_APPLICATION_CREDENTIALS)
        # and the GCE/Cloud Run metadata server.
        if self._credentials_file is None:
            try:
                return cast(str, google.oauth2.id_token.fetch_id_token(request, self._audience))
            except google.auth.exceptions.DefaultCredentialsError:
                pass
        # fetch_id_token never reads the well-known ADC file, so an impersonating
        # ADC lands here: the `gcloud auth application-default login
        # --impersonate-service-account` ADC, or a Workload Identity Federation
        # external-account ADC (e.g. GitHub Actions) that impersonates a service
        # account. Both reduce to an impersonated credential we mint through; bare
        # user creds or no ADC cannot.
        try:
            if self._credentials_file is None:
                source, _ = google.auth.default(scopes=_IMPERSONATION_SCOPES)
            else:
                source, _ = google.auth.load_credentials_from_file(self._credentials_file, scopes=_IMPERSONATION_SCOPES)
        except google.auth.exceptions.DefaultCredentialsError as exc:
            raise IapCredentialsUnavailable(_NO_IAP_CREDENTIALS_MESSAGE) from exc
        signing_credentials = _impersonated_source(source)
        if signing_credentials is None:
            raise IapCredentialsUnavailable(_NO_IAP_CREDENTIALS_MESSAGE)
        id_creds = google.auth.impersonated_credentials.IDTokenCredentials(
            signing_credentials, target_audience=self._audience, include_email=True
        )
        id_creds.refresh(request)
        return cast(str, id_creds.token)


class IapRefreshTokenProvider:
    """Re-mints an OIDC ID token for IAP from a cached desktop-OAuth refresh token.

    IAP requires an ID token (not an access token); this silently re-mints it
    from the user's long-lived refresh token with no browser prompt. Obtain the
    initial refresh token once via the desktop login flow. The token's ``aud``
    is the desktop client id, which must be on the cluster's IAP audience
    allowlist.
    """

    def __init__(self, client_id: str, client_secret: str, refresh_token: str, *, login_hint: str | None = None):
        # login_hint is appended to the IapLoginRequired raised when the refresh
        # token is expired/revoked, so the caller's "log in again" remedy (which
        # depends on the logical endpoint name) travels with the error.
        self._login_hint = login_hint
        self._creds = google.oauth2.credentials.Credentials(
            token=None,
            refresh_token=refresh_token,
            client_id=client_id,
            client_secret=client_secret,
            token_uri=_GOOGLE_TOKEN_URI,
            scopes=IAP_LOGIN_SCOPES,
        )

    def get_token(self) -> str | None:
        # creds.valid is False until the first refresh and once the access token
        # (minted alongside the ID token) expires; refreshing repopulates both.
        if self._creds.id_token is None or not self._creds.valid:
            try:
                self._creds.refresh(google.auth.transport.requests.Request())
            except google.auth.exceptions.RefreshError as exc:
                message = "cached IAP credentials are no longer valid (token refresh failed)"
                if self._login_hint:
                    message = f"{message}; {self._login_hint}"
                raise IapLoginRequired(message) from exc
        return self._creds.id_token


@dataclass(frozen=True)
class OAuthClient:
    """A Google OAuth client identity (client id + secret)."""

    client_id: str
    client_secret: str


# The Marin desktop ("installed") OAuth client that drives the IAP browser-login
# flow. For an installed app the "client secret" is not confidential — it is part
# of the app's public identity, not a credential (RFC 8252 §8.5) — so it ships in
# source: a login needs no Console download, and the same refresh token is usable
# from any tool. It only names the app to Google's OAuth endpoint; IAP still
# authorizes each user individually against its per-backend allowlist. A cluster
# that fronts a different desktop client overrides this via config.
MARIN_DESKTOP_OAUTH_CLIENT = OAuthClient(
    client_id="748532799086-qf8m6mvovtdmd71npm07gk1ohijsr3q5.apps.googleusercontent.com",
    client_secret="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",
)


def run_iap_desktop_login(
    client_id: str, client_secret: str, *, port: int = 0, headless: bool = False
) -> tuple[str, str]:
    """Run the installed-app OAuth flow; return (id_token, refresh_token).

    With ``headless=False`` (default) opens the system browser and catches the
    redirect on a localhost port — the right choice on a workstation. With
    ``headless=True`` (no local browser, e.g. an SSH session) it instead prints
    the authorization URL and reads back the pasted redirect URL or code, so no
    browser or port-forward on the box is required. Even with ``headless=False``
    we fall back to that paste flow automatically when no browser is registered,
    since ``run_local_server``'s localhost redirect is unreachable from wherever
    the user would otherwise open the URL.

    Returns the freshly minted OIDC ID token and the long-lived refresh token to
    cache for silent re-minting via :class:`IapRefreshTokenProvider`.
    """
    # Lazy import: google-auth-oauthlib pulls in requests-oauthlib and is only
    # needed for the interactive login path, never by a server or a worker.
    try:
        from google_auth_oauthlib.flow import Flow, InstalledAppFlow  # noqa: PLC0415  # optional dep
    except ImportError as exc:
        raise RuntimeError(
            "IAP desktop login requires google-auth-oauthlib; install it with `pip install marin-rigging[iap]`"
        ) from exc

    # Both loopback paths trip oauthlib's strict defaults, and both are expected
    # and safe here: the redirect is http://localhost (not real transport), and
    # Google expands the requested "email" scope to its full userinfo URL, which
    # otherwise raises "Scope has changed". Relax both before either flow runs.
    os.environ.setdefault("OAUTHLIB_INSECURE_TRANSPORT", "1")
    os.environ.setdefault("OAUTHLIB_RELAX_TOKEN_SCOPE", "1")

    client_config = {
        "installed": {
            "client_id": client_id,
            "client_secret": client_secret,
            "auth_uri": _GOOGLE_AUTH_URI,
            "token_uri": _GOOGLE_TOKEN_URI,
        }
    }

    if headless or not _browser_available():
        creds = _console_oauth(Flow, client_config)
    else:
        flow = InstalledAppFlow.from_client_config(client_config, scopes=IAP_LOGIN_SCOPES)
        creds = flow.run_local_server(port=port, open_browser=True)

    if not creds.id_token:
        raise RuntimeError("OAuth flow returned no ID token (the 'openid' scope must be granted)")
    if not creds.refresh_token:
        raise RuntimeError("OAuth flow returned no refresh token (request offline access)")
    # google-auth types these as object; the guards above prove they are non-empty strings.
    return cast(str, creds.id_token), cast(str, creds.refresh_token)


def _browser_available() -> bool:
    """True when a usable web browser is registered for ``webbrowser.open``.

    ``webbrowser.get()`` raises ``webbrowser.Error`` on a box with no browser
    (a headless server or a bare SSH session), which is exactly where the
    localhost-redirect flow cannot work and the paste-the-code flow must run.
    """
    try:
        webbrowser.get()
        return True
    except webbrowser.Error:
        return False


def _console_oauth(flow_cls, client_config: dict):
    """Manual loopback OAuth: print the URL, read back the pasted redirect/code.

    Works without a local browser or a reachable localhost port — the user opens
    the URL on any machine and pastes the resulting ``http://localhost/?code=...``
    URL (which the browser fails to load, but whose address bar holds the code).
    Callers must relax OAUTHLIB_INSECURE_TRANSPORT / OAUTHLIB_RELAX_TOKEN_SCOPE
    first (``run_iap_desktop_login`` does), since the http loopback redirect and
    Google's scope expansion both trip oauthlib's strict defaults.
    """
    flow = flow_cls.from_client_config(client_config, scopes=IAP_LOGIN_SCOPES, redirect_uri="http://localhost")
    auth_url, _ = flow.authorization_url(access_type="offline", prompt="consent")
    print(
        "\nOpen this URL in a browser, authorize, then paste the FULL redirected URL\n"
        "(it looks like http://localhost/?...code=...; the page itself will not load):\n\n"
        f"{auth_url}\n"
    )
    response = input("Redirected URL (or just the code): ").strip()
    if response.startswith("http"):
        flow.fetch_token(authorization_response=response)
    else:
        flow.fetch_token(code=response)
    return flow.credentials


class BearerTokenInjector:
    """Metadata interceptor that attaches ``<header>: Bearer <token>``.

    Implemented against Connect's metadata interceptor protocol (``on_start`` /
    ``on_start_sync``) rather than the unary hooks, so ``connectrpc`` applies it
    to every RPC shape — unary, client-stream, server-stream, and bidi — for
    both sync and async clients. No header is set when the provider returns None
    (the loopback / SSH-tunnel-trust case).

    The header is the lever between app auth and edge auth: app tokens ride in
    ``authorization``, the IAP edge token in ``proxy-authorization`` (so the
    app-level header stays free for the service's own JWT).
    """

    def __init__(self, provider: TokenProvider, header: str):
        self._provider = provider
        self.header = header

    def _apply(self, ctx) -> None:
        token = self._provider.get_token()
        if token:
            ctx.request_headers()[self.header] = f"Bearer {token}"

    def on_start_sync(self, ctx):
        self._apply(ctx)

    def on_end_sync(self, token, ctx, error) -> None:
        return

    async def on_start(self, ctx):
        self._apply(ctx)

    async def on_end(self, token, ctx, error) -> None:
        return


class CfAccessTokenProvider:
    """Acquires a Cloudflare Access JWT via ``cloudflared access token -app=<url>``.

    Caches the token until shortly before its ``exp`` claim. Raises
    :class:`CfAccessLoginRequired` with an actionable remedy telling the user to
    run ``cloudflared access login <url>`` when ``cloudflared`` is missing, the
    user has not logged in, or the token is expired.
    """

    def __init__(
        self,
        url: str,
        *,
        login_hint: str | None = None,
        refresh_margin: float = _REFRESH_MARGIN_SECONDS,
    ):
        if not url:
            raise ValueError("CfAccessTokenProvider requires a non-empty app URL")
        self._url = url
        self._login_hint = login_hint
        self._refresh_margin = refresh_margin
        self._lock = threading.Lock()
        self._cached_token: str | None = None
        self._expires_at: float = 0.0

    @property
    def url(self) -> str:
        return self._url

    def _remedy(self, detail: str) -> str:
        hint = self._login_hint or f"run `cloudflared access login {self._url}`"
        return f"{detail}; {hint}"

    def get_token(self) -> str | None:
        with self._lock:
            if self._cached_token is not None and time.monotonic() < self._expires_at:
                return self._cached_token
            token = self._fetch_token()
            try:
                claims = jwt.decode(token, options={"verify_signature": False})
            except jwt.PyJWTError as exc:
                raise CfAccessLoginRequired(
                    self._remedy(f"cloudflared returned an invalid Cloudflare Access token ({exc})")
                ) from exc
            exp = claims.get("exp")
            now_wall = time.time()
            if isinstance(exp, (int, float)) and float(exp) <= now_wall:
                raise CfAccessLoginRequired(self._remedy("cached Cloudflare Access token has expired"))
            self._cached_token = token
            if isinstance(exp, (int, float)):
                self._expires_at = time.monotonic() + (float(exp) - now_wall) - self._refresh_margin
            else:
                self._expires_at = time.monotonic() + self._refresh_margin
            return self._cached_token

    def _fetch_token(self) -> str:
        try:
            result = subprocess.run(
                ["cloudflared", "access", "token", f"-app={self._url}"],
                capture_output=True,
                text=True,
                check=False,
                timeout=_CLOUDFLARED_TOKEN_TIMEOUT,
            )
        except FileNotFoundError as exc:
            raise CfAccessLoginRequired(
                self._remedy("`cloudflared` CLI not found on PATH; install cloudflared and authenticate")
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise CfAccessLoginRequired(self._remedy("`cloudflared access token` timed out")) from exc
        token = result.stdout.strip()
        if result.returncode != 0 or not token:
            stderr = result.stderr.strip()
            detail = (
                f"failed to acquire Cloudflare Access token ({stderr})"
                if stderr
                else "no cached Cloudflare Access token"
            )
            raise CfAccessLoginRequired(self._remedy(detail))
        return token


def run_cf_access_login(url: str) -> None:
    """Run ``cloudflared access login <url>`` to authenticate interactively."""
    if not url:
        raise ValueError("run_cf_access_login requires a non-empty app URL")
    try:
        result = subprocess.run(["cloudflared", "access", "login", url], check=False)
    except FileNotFoundError as exc:
        raise CfAccessLoginRequired(
            f"`cloudflared` CLI not found on PATH; install cloudflared and run `cloudflared access login {url}`"
        ) from exc
    if result.returncode != 0:
        raise CfAccessLoginRequired(f"`cloudflared access login {url}` failed with exit code {result.returncode}")


class CfAccessServiceTokenInjector:
    """Metadata interceptor attaching Cloudflare Access service-token headers.

    Resolves ``CF_ACCESS_CLIENT_ID`` and ``CF_ACCESS_CLIENT_SECRET`` from
    explicit arguments or ``rigging.secrets.get_secret`` and attaches
    ``cf-access-client-id`` and ``cf-access-client-secret`` when both are
    present.
    """

    def __init__(self, client_id: str | None = None, client_secret: str | None = None):
        self._client_id = client_id
        self._client_secret = client_secret

    def headers(self) -> dict[str, str]:
        client_id = self._client_id if self._client_id is not None else get_secret(CF_ACCESS_CLIENT_ID_ENV)
        client_secret = (
            self._client_secret if self._client_secret is not None else get_secret(CF_ACCESS_CLIENT_SECRET_ENV)
        )
        if not client_id or not client_secret:
            return {}
        return {
            CF_ACCESS_CLIENT_ID_HEADER: client_id,
            CF_ACCESS_CLIENT_SECRET_HEADER: client_secret,
        }

    def _apply(self, ctx) -> None:
        headers = self.headers()
        if headers:
            req_headers = ctx.request_headers()
            for name, value in headers.items():
                req_headers[name] = value

    def on_start_sync(self, ctx):
        self._apply(ctx)

    def on_end_sync(self, token, ctx, error) -> None:
        return

    async def on_start(self, ctx):
        self._apply(ctx)

    async def on_end(self, token, ctx, error) -> None:
        return


class CfAccessTokenInjector:
    """Metadata interceptor attaching ``cf-access-token: <token>`` for Cloudflare Access edge."""

    header: str = CF_ACCESS_TOKEN_HEADER

    def __init__(self, provider: TokenProvider):
        self._provider = provider

    def _apply(self, ctx) -> None:
        token = self._provider.get_token()
        if token:
            ctx.request_headers()[self.header] = token

    def on_start_sync(self, ctx):
        self._apply(ctx)

    def on_end_sync(self, token, ctx, error) -> None:
        return

    async def on_start(self, ctx):
        self._apply(ctx)

    async def on_end(self, token, ctx, error) -> None:
        return
