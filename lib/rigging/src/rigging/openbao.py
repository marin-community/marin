# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared hardened OpenBao HTTP client and Iris↔OpenBao workload-identity contract.

Provides:
- Canonical Iris-to-OpenBao JWT contract constants shared by ``lib/iris``,
  ``lib/rigging``, and ``infra/openbao-config``.
- No-redirect, size-bounded, retryable JSON transport (``openbao_request``) that
  keeps tokens, JWTs, and secret payloads out of exception strings and retry logs.
- Address and local token resolution (``resolve_openbao_addr``,
  ``validate_openbao_addr``, ``read_local_openbao_token``, ``infer_openbao_token_user``).
- :class:`OpenBaoClient` for authenticated KV v2, token lifecycle, and Identity
  OIDC operations.
"""

import http.client
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from rigging.secrets import SecretResolutionError
from rigging.timing import ExponentialBackoff, retry_with_backoff

DEFAULT_REQUEST_TIMEOUT = 15.0
DEFAULT_MAX_ATTEMPTS = 4
DEFAULT_RETRY_BACKOFF = ExponentialBackoff(initial=0.25, maximum=2.0, factor=2.0, jitter=0.25)
BAO_ADDR_ENV = "BAO_ADDR"
BAO_TOKEN_ENV = "BAO_TOKEN"
DEFAULT_OPENBAO_ADDR = "https://openbao.oa.dev"
OPENBAO_TOKEN_FILENAMES: tuple[str, ...] = (".vault-token", ".bao-token")

# Canonical Iris↔OpenBao workload-identity JWT contract.
OPENBAO_AUDIENCE = "openbao"
TASK_SECRETS_ROLE = "task-secrets"
IRIS_TASK_OPENBAO_ROLE = "iris-task"
IRIS_JWT_GROUPS_CLAIM = "secret_groups"
IRIS_JWT_AUTH_PATH_PREFIX = "iris-jwt-"
OPENBAO_TASK_JWT_TTL_SECONDS = 300

_RETRYABLE_HTTP_STATUSES = frozenset({429, 502, 503, 504})
_USER_AGENT = "marin-openbao/1.0"
_AUTH_PATH_RE = re.compile(r"[a-z0-9][a-z0-9-]*\Z")
_KV_MOUNT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
_ROLE_NAME_RE = re.compile(r"[a-z0-9][a-z0-9-]*\Z")
_GENERIC_TOKEN_DISPLAY_NAMES = frozenset({"token", "root", "me"})
_ERROR_SUMMARY_MAX_CHARS = 300
MAX_RESPONSE_BYTES = 1024 * 1024
_MAX_ERROR_BODY_BYTES = 4096
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class OpenBaoError(SecretResolutionError):
    """Raised when an OpenBao HTTP or token operation fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class OpenBaoTokenMissingError(OpenBaoError):
    """Raised when no local OpenBao token is configured in the environment or token files."""


def has_control_or_whitespace(value: str) -> bool:
    """Return True if ``value`` contains ASCII control characters or whitespace."""
    return any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in value)


def iris_jwt_auth_path(cluster_name: str) -> str:
    """Return the OpenBao JWT auth mount path for an Iris cluster."""
    path = f"{IRIS_JWT_AUTH_PATH_PREFIX}{cluster_name}"
    if not cluster_name or not _AUTH_PATH_RE.fullmatch(path):
        raise ValueError(f"invalid OpenBao JWT cluster name {cluster_name!r}")
    return path


def validate_openbao_addr(bao_addr: str, *, allow_http: bool = False) -> str:
    """Validate and normalize an OpenBao base URL.

    By default requires ``https://`` for all non-loopback hosts (``http://`` is
    permitted only for explicit loopback hosts ``127.0.0.1``, ``localhost``, ``::1``).
    Pass ``allow_http=True`` only for trusted in-cluster service addresses such as
    ``http://openbao-active.openbao.svc.cluster.local:8200``.
    """
    if not bao_addr or has_control_or_whitespace(bao_addr):
        raise ValueError(
            f"invalid OpenBao address {bao_addr!r}: must not be empty or contain whitespace/control characters"
        )
    if any(ch in bao_addr for ch in ("#", "?", ";")):
        raise ValueError(f"invalid OpenBao address {bao_addr!r}: params, query strings, and fragments are not permitted")
    parsed = urllib.parse.urlparse(bao_addr)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"invalid OpenBao address {bao_addr!r}: expected https:// URL")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError(f"invalid OpenBao address {bao_addr!r}: userinfo is not permitted")
    if parsed.path not in {"", "/"} or parsed.params or parsed.query or parsed.fragment:
        raise ValueError(f"invalid OpenBao address {bao_addr!r}: base URL must not contain a path, query, or fragment")
    hostname = parsed.hostname
    if not hostname:
        raise ValueError(f"invalid OpenBao address {bao_addr!r}: missing hostname")
    if scheme == "http" and not allow_http and hostname not in _LOOPBACK_HOSTS:
        raise ValueError(f"invalid OpenBao address {bao_addr!r}: https:// is required for non-loopback hosts")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"invalid OpenBao address {bao_addr!r}: invalid port") from exc
    host_literal = f"[{hostname}]" if ":" in hostname else hostname
    if port is not None:
        return f"{scheme}://{host_literal}:{port}"
    return f"{scheme}://{host_literal}"


def resolve_openbao_addr(
    *,
    explicit: str | None = None,
    config_addr: str | None = None,
    default: str | None = None,
    allow_http: bool = False,
) -> str:
    """Resolve and validate an OpenBao base URL.

    Precedence: ``explicit`` > ``config_addr`` > ``BAO_ADDR`` env var > ``default``.
    Raises ``ValueError`` when no address is configured or validation fails.
    """
    candidates = (explicit, config_addr, os.environ.get(BAO_ADDR_ENV), default)
    raw_addr = next((item.strip() for item in candidates if isinstance(item, str) and item.strip()), "")
    if not raw_addr:
        raise ValueError("No OpenBao address configured")
    return validate_openbao_addr(raw_addr, allow_http=allow_http)


def read_local_openbao_token(*, home: Path | None = None) -> str | None:
    """Read an OpenBao token from ``BAO_TOKEN`` or ``~/.vault-token`` / ``~/.bao-token``.

    Returns:
        The stripped token string, or ``None`` if neither the environment variable
        nor any token file provides a non-empty token.

    Raises:
        OpenBaoError: If an existing token file cannot be read or decoded.
    """
    env_token = os.environ.get(BAO_TOKEN_ENV, "").strip()
    if env_token:
        return env_token

    home_dir = home if home is not None else Path.home()
    for filename in OPENBAO_TOKEN_FILENAMES:
        token_path = home_dir / filename
        try:
            file_token = token_path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise OpenBaoError(f"failed to read OpenBao token file {token_path}: {exc}") from None
        except UnicodeError:
            raise OpenBaoError(f"OpenBao token file {token_path} is not valid UTF-8") from None
        if file_token:
            return file_token
    return None


def infer_openbao_token_user(token_info: Mapping[str, object]) -> str | None:
    """Infer the user identity (typically email) from ``auth/token/lookup-self`` data.

    Returns:
        The inferred user identifier, or ``None`` when the token metadata carries
        no usable user identity (for example, root or generic service tokens).
    """
    meta = token_info.get("meta")
    if isinstance(meta, Mapping):
        for key in ("email", "username"):
            raw = meta.get(key)
            if isinstance(raw, str):
                candidate = raw.strip()
                if candidate and candidate not in _GENERIC_TOKEN_DISPLAY_NAMES:
                    return candidate

    display_name = token_info.get("display_name")
    if not isinstance(display_name, str):
        return None
    cleaned = display_name.strip()
    if not cleaned:
        return None

    mount_prefix: str | None = None
    path = token_info.get("path")
    if isinstance(path, str) and path.startswith("auth/"):
        parts = path.split("/")
        if len(parts) >= 2 and parts[1]:
            mount_prefix = f"{parts[1]}-"

    if mount_prefix and cleaned.startswith(mount_prefix):
        candidate = cleaned[len(mount_prefix) :]
        if candidate not in _GENERIC_TOKEN_DISPLAY_NAMES:
            return candidate
    if cleaned.startswith("oidc-"):
        candidate = cleaned[len("oidc-") :]
        if candidate not in _GENERIC_TOKEN_DISPLAY_NAMES:
            return candidate
    if "@" in cleaned and cleaned not in _GENERIC_TOKEN_DISPLAY_NAMES:
        return cleaned
    return None


def _format_openbao_error_body(raw_body: bytes) -> str:
    """Extract only OpenBao's structured ``errors`` messages without echoing secrets."""
    try:
        parsed = json.loads(raw_body.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return ""
    if isinstance(parsed, dict):
        errors = parsed.get("errors")
        if isinstance(errors, list):
            parts = [str(item) for item in errors if isinstance(item, str) and item]
            if parts:
                return "; ".join(parts)[:_ERROR_SUMMARY_MAX_CHARS]
    return ""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse all HTTP redirects so tokens and JWTs are never forwarded to another host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        del req, fp, code, msg, headers, newurl
        raise OpenBaoError("unexpected HTTP redirect from OpenBao")


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


class _RetryableOpenBaoError(Exception):
    """Sanitized wrapper for transient OpenBao errors passed to ``retry_with_backoff``.

    Keeps the string representation free of request URLs, headers, or secret paths
    so retry log lines cannot emit sensitive strings.
    """

    def __init__(self, summary: str, cause: Exception) -> None:
        super().__init__(summary)
        self.cause = cause


def _is_retryable_openbao_error(exc: Exception) -> bool:
    return isinstance(exc, _RetryableOpenBaoError)


def _build_openbao_headers(
    *,
    method: str,
    api_path: str,
    token: str | None,
    has_payload: bool,
) -> dict[str, str]:
    headers: dict[str, str] = {"Accept": "application/json", "User-Agent": _USER_AGENT}
    if token is not None:
        if not token.strip():
            raise OpenBaoError(f"{method} {api_path}: OpenBao token is empty")
        if has_control_or_whitespace(token):
            raise OpenBaoError("OpenBao token contains invalid characters")
        headers["X-Vault-Token"] = token
    if has_payload:
        headers["Content-Type"] = "application/json"
    return headers


def _decode_openbao_response(
    raw_body: bytes,
    *,
    method: str,
    clean_path: str,
    status: int | None,
    allow_empty_response: bool,
) -> dict[str, object]:
    if len(raw_body) > MAX_RESPONSE_BYTES:
        raise OpenBaoError(f"OpenBao {method} {clean_path} response exceeded maximum size of {MAX_RESPONSE_BYTES} bytes")
    if status is not None and not (200 <= status < 300):
        raise OpenBaoError(f"OpenBao {method} {clean_path} failed with HTTP {status}", status_code=status)
    if not raw_body.strip():
        if allow_empty_response or status == 204:
            return {}
        raise OpenBaoError(f"OpenBao {method} {clean_path} returned an empty response body")
    try:
        parsed_body = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise OpenBaoError(f"OpenBao {method} {clean_path} returned invalid JSON") from None
    if not isinstance(parsed_body, dict):
        raise OpenBaoError(f"OpenBao {method} {clean_path} returned unexpected JSON response")
    return parsed_body


def openbao_request(
    bao_addr: str,
    api_path: str,
    *,
    method: str,
    token: str | None,
    payload: Mapping[str, object] | None = None,
    timeout: float = DEFAULT_REQUEST_TIMEOUT,
    allow_empty_response: bool = False,
    allow_http: bool = False,
) -> dict[str, object]:
    """Send a JSON request to OpenBao without leaking tokens, JWTs, or payloads."""
    base_url = validate_openbao_addr(bao_addr, allow_http=allow_http)
    clean_path = api_path if api_path.startswith("/") else f"/{api_path}"
    url = f"{base_url}{clean_path}"
    headers = _build_openbao_headers(method=method, api_path=api_path, token=token, has_payload=payload is not None)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None

    def _attempt() -> tuple[int | None, bytes]:
        request = urllib.request.Request(url, data=data, headers=dict(headers), method=method)
        try:
            with _NO_REDIRECT_OPENER.open(request, timeout=timeout) as response:
                status = getattr(response, "status", None)
                if status is None:
                    status = response.getcode()
                return status, response.read(MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            if exc.code in _RETRYABLE_HTTP_STATUSES:
                raise _RetryableOpenBaoError(f"HTTP {exc.code}", exc) from None
            raise
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException) as exc:
            raise _RetryableOpenBaoError(type(exc).__name__, exc) from None

    def _close_before_retry(exc: Exception, attempt: int) -> None:
        cause = exc.cause if isinstance(exc, _RetryableOpenBaoError) else exc
        if attempt + 1 < DEFAULT_MAX_ATTEMPTS and isinstance(cause, urllib.error.HTTPError):
            cause.close()

    try:
        try:
            status, raw_body = retry_with_backoff(
                _attempt,
                retryable=_is_retryable_openbao_error,
                max_attempts=DEFAULT_MAX_ATTEMPTS,
                backoff=DEFAULT_RETRY_BACKOFF,
                on_retry=_close_before_retry,
                operation="OpenBao request",
            )
        except _RetryableOpenBaoError as wrapper:
            raise wrapper.cause from None
    except OpenBaoError:
        raise
    except urllib.error.HTTPError as exc:
        try:
            detail = _format_openbao_error_body(exc.read(_MAX_ERROR_BODY_BYTES))
        finally:
            exc.close()
        suffix = f": {detail}" if detail else ""
        raise OpenBaoError(
            f"OpenBao {method} {clean_path} failed with HTTP {exc.code}{suffix}",
            status_code=exc.code,
        ) from None
    except urllib.error.URLError as exc:
        raise OpenBaoError(f"OpenBao {method} {clean_path} failed: {exc.reason}") from None
    except TimeoutError:
        raise OpenBaoError(f"OpenBao {method} {clean_path} timed out after {timeout}s") from None
    except http.client.HTTPException as exc:
        raise OpenBaoError(f"OpenBao {method} {clean_path} failed: {type(exc).__name__}") from None

    return _decode_openbao_response(
        raw_body,
        method=method,
        clean_path=clean_path,
        status=status,
        allow_empty_response=allow_empty_response,
    )


def jwt_login_openbao(
    bao_addr: str,
    *,
    auth_path: str,
    jwt_token: str,
    role: str = IRIS_TASK_OPENBAO_ROLE,
    timeout: float = DEFAULT_REQUEST_TIMEOUT,
    allow_http: bool = False,
) -> str:
    """Exchange a JWT (Iris workload-identity or Kubernetes SA) for an OpenBao client token."""
    clean_auth_path = auth_path.strip("/")
    if not _AUTH_PATH_RE.fullmatch(clean_auth_path):
        raise ValueError(f"invalid OpenBao JWT auth path {auth_path!r}")
    if not _ROLE_NAME_RE.fullmatch(role):
        raise ValueError(f"invalid OpenBao JWT role {role!r}")
    if not jwt_token or has_control_or_whitespace(jwt_token):
        raise OpenBaoError("OpenBao JWT is empty or contains invalid characters")
    response = openbao_request(
        bao_addr,
        f"/v1/auth/{clean_auth_path}/login",
        method="POST",
        token=None,
        payload={"role": role, "jwt": jwt_token},
        timeout=timeout,
        allow_http=allow_http,
    )
    auth = response.get("auth")
    client_token = auth.get("client_token") if isinstance(auth, dict) else None
    if not isinstance(client_token, str) or not client_token:
        raise OpenBaoError(f"OpenBao JWT login for role {role!r} omitted auth.client_token")
    return client_token


def _validate_kv_v2_mount(mount: str) -> str:
    clean_mount = mount.strip("/")
    if not _KV_MOUNT_RE.fullmatch(clean_mount):
        raise ValueError(f"invalid OpenBao KV mount {mount!r}")
    return clean_mount


def _quote_kv_v2_subpath(subpath: str) -> str:
    if has_control_or_whitespace(subpath) or "?" in subpath or "#" in subpath:
        raise ValueError(f"invalid OpenBao KV path {subpath!r}")
    clean_subpath = subpath.strip("/")
    if not clean_subpath:
        return ""
    segments = clean_subpath.split("/")
    if any(seg in {"", ".", ".."} for seg in segments):
        raise ValueError(f"invalid OpenBao KV path {subpath!r}: empty or traversal segments are not permitted")
    return urllib.parse.quote(clean_subpath, safe="/@+")


def split_kv_ref(ref: str) -> tuple[str, str]:
    """Split ``<mount>/<subpath>`` into validated ``(mount, subpath)``."""
    cleaned = ref.strip("/")
    if "/" not in cleaned:
        raise ValueError(f"invalid OpenBao KV ref {ref!r}: expected '<mount>/<subpath>'")
    mount, subpath = cleaned.split("/", 1)
    return _validate_kv_v2_mount(mount), subpath


def _split_kv_prefix(prefix: str) -> tuple[str, str]:
    cleaned = prefix.strip("/")
    if not cleaned:
        raise ValueError(f"invalid OpenBao KV prefix {prefix!r}: mount is required")
    if "/" not in cleaned:
        return _validate_kv_v2_mount(cleaned), ""
    mount, subpath = cleaned.split("/", 1)
    return _validate_kv_v2_mount(mount), subpath


def _kv_v2_data_path(mount: str, subpath: str) -> str:
    clean_mount = _validate_kv_v2_mount(mount)
    quoted = _quote_kv_v2_subpath(subpath)
    if not quoted:
        raise ValueError("OpenBao KV subpath must be non-empty")
    return f"/v1/{clean_mount}/data/{quoted}"


def _kv_v2_metadata_path(mount: str, subpath: str) -> str:
    clean_mount = _validate_kv_v2_mount(mount)
    quoted = _quote_kv_v2_subpath(subpath)
    if not quoted:
        raise ValueError("OpenBao KV subpath must be non-empty")
    return f"/v1/{clean_mount}/metadata/{quoted}"


def _kv_v2_list_path(mount: str, prefix: str) -> str:
    clean_mount = _validate_kv_v2_mount(mount)
    quoted = _quote_kv_v2_subpath(prefix)
    if not quoted:
        return f"/v1/{clean_mount}/metadata?list=true"
    return f"/v1/{clean_mount}/metadata/{quoted}?list=true"


@dataclass(frozen=True)
class OpenBaoClient:
    """Authenticated HTTPS client for OpenBao KV v2, token, and Identity OIDC APIs."""

    addr: str
    token: str = field(repr=False)
    timeout: float = DEFAULT_REQUEST_TIMEOUT
    allow_http: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "addr", validate_openbao_addr(self.addr, allow_http=self.allow_http))
        if not self.token or has_control_or_whitespace(self.token):
            raise OpenBaoError("OpenBao token is empty or contains invalid characters")

    @classmethod
    def from_local_token(
        cls,
        addr: str,
        *,
        home: Path | None = None,
        timeout: float = DEFAULT_REQUEST_TIMEOUT,
        allow_http: bool = False,
    ) -> "OpenBaoClient":
        """Build a client using ``BAO_TOKEN`` or ``~/.vault-token`` / ``~/.bao-token``."""
        token = read_local_openbao_token(home=home)
        if not token:
            raise OpenBaoTokenMissingError(
                f"Not logged in to OpenBao (no {BAO_TOKEN_ENV}, ~/.vault-token, or ~/.bao-token)"
            )
        return cls(addr=addr, token=token, timeout=timeout, allow_http=allow_http)

    @classmethod
    def from_jwt(
        cls,
        addr: str,
        *,
        auth_path: str,
        jwt_token: str,
        role: str = IRIS_TASK_OPENBAO_ROLE,
        timeout: float = DEFAULT_REQUEST_TIMEOUT,
        allow_http: bool = False,
    ) -> "OpenBaoClient":
        """Log in with a JWT and return a client holding the minted token."""
        token = jwt_login_openbao(
            addr,
            auth_path=auth_path,
            jwt_token=jwt_token,
            role=role,
            timeout=timeout,
            allow_http=allow_http,
        )
        return cls(addr=addr, token=token, timeout=timeout, allow_http=allow_http)

    def request(
        self,
        api_path: str,
        *,
        method: str,
        payload: Mapping[str, object] | None = None,
        allow_empty_response: bool = False,
    ) -> dict[str, object]:
        """Send an authenticated JSON request to OpenBao."""
        return openbao_request(
            self.addr,
            api_path,
            method=method,
            token=self.token,
            payload=payload,
            timeout=self.timeout,
            allow_empty_response=allow_empty_response,
            allow_http=self.allow_http,
        )

    def lookup_self(self) -> dict[str, object]:
        """Return metadata for the active token via ``GET /v1/auth/token/lookup-self``."""
        response = self.request("/v1/auth/token/lookup-self", method="GET")
        data = response.get("data")
        if not isinstance(data, dict):
            raise OpenBaoError("OpenBao auth/token/lookup-self response omitted data object")
        return data

    def infer_user(self) -> str | None:
        """Infer the user identity for the active token, or ``None`` if unavailable."""
        return infer_openbao_token_user(self.lookup_self())

    def is_token_valid(self) -> bool:
        """Return ``True`` if the active token passes ``lookup-self``, ``False`` on HTTP 403."""
        try:
            self.lookup_self()
        except OpenBaoError as exc:
            if exc.status_code == 403:
                return False
            raise
        return True

    def revoke_self(self) -> None:
        """Revoke the active token via ``POST /v1/auth/token/revoke-self``."""
        self.request("/v1/auth/token/revoke-self", method="POST", allow_empty_response=True)

    def oidc_token(self, role: str) -> str:
        """Fetch a signed OpenBao Identity OIDC JWT for ``role``."""
        quoted_role = urllib.parse.quote(role, safe="")
        api_path = f"/v1/identity/oidc/token/{quoted_role}"
        response = self.request(api_path, method="GET")
        data = response.get("data")
        oidc_jwt = data.get("token") if isinstance(data, dict) else None
        if not isinstance(oidc_jwt, str) or not oidc_jwt:
            raise OpenBaoError(f"OpenBao OIDC token endpoint {api_path} did not return data.token")
        return oidc_jwt

    def kv_read(self, ref: str) -> dict[str, object]:
        """Read the latest KV v2 secret data map at ``<mount>/<subpath>``."""
        mount, subpath = split_kv_ref(ref)
        response = self.request(_kv_v2_data_path(mount, subpath), method="GET")
        outer = response.get("data")
        inner = outer.get("data") if isinstance(outer, dict) else None
        if not isinstance(inner, dict):
            raise OpenBaoError(f"OpenBao response for {mount}/{subpath.strip('/')} did not contain a secret map")
        return inner

    def kv_write(self, ref: str, data: Mapping[str, str]) -> dict[str, object]:
        """Write a KV v2 secret version at ``<mount>/<subpath>`` and return version metadata."""
        mount, subpath = split_kv_ref(ref)
        response = self.request(
            _kv_v2_data_path(mount, subpath),
            method="POST",
            payload={"data": dict(data)},
        )
        metadata = response.get("data")
        return metadata if isinstance(metadata, dict) else {}

    def _kv_list_direct(self, mount: str, subpath: str) -> tuple[str, ...]:
        try:
            response = self.request(_kv_v2_list_path(mount, subpath), method="GET")
        except OpenBaoError as exc:
            if exc.status_code == 404:
                return ()
            raise
        data = response.get("data")
        keys = data.get("keys") if isinstance(data, dict) else None
        if not isinstance(keys, list) or any(not isinstance(item, str) for item in keys):
            raise OpenBaoError(f"OpenBao list response for {mount}/{subpath.strip('/')} omitted keys list")
        return tuple(keys)

    def _kv_list_recursive(self, mount: str, subpath: str, *, seen: set[str]) -> list[str]:
        normalized = subpath.strip("/")
        if normalized in seen:
            return []
        seen.add(normalized)

        found: list[str] = []
        for entry in sorted(self._kv_list_direct(mount, normalized)):
            if entry.endswith("/"):
                child_subpath = f"{normalized}/{entry.rstrip('/')}" if normalized else entry.rstrip("/")
                for child in self._kv_list_recursive(mount, child_subpath, seen=seen):
                    found.append(f"{entry}{child}")
            else:
                found.append(entry)
        return found

    def kv_list(self, prefix: str, *, recursive: bool = False) -> tuple[str, ...]:
        """List KV v2 secret keys under ``<mount>[/<prefix>]`` (returns empty tuple on 404)."""
        mount, subpath = _split_kv_prefix(prefix)
        if not recursive:
            return self._kv_list_direct(mount, subpath)
        return tuple(self._kv_list_recursive(mount, subpath, seen=set()))

    def kv_delete(self, ref: str) -> None:
        """Permanently delete a KV v2 secret's metadata and all versions at ``<mount>/<subpath>``."""
        mount, subpath = split_kv_ref(ref)
        self.request(_kv_v2_metadata_path(mount, subpath), method="DELETE", allow_empty_response=True)
