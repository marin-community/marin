# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""OpenBao task secret helpers using Iris workload-identity JWT authentication.

Provides stdlib-only HTTP helpers for Marin's workload-identity secret delivery:
- Validating scoped KV v2 secret refs under ``secret/tasks/users/<email>/*`` and
  ``secret/tasks/teams/<group>/*``.
- Exchanging short-lived Iris workload-identity JWTs for 5-minute OpenBao tokens via
  ``POST /v1/auth/<auth_path>/login`` against the single ``iris-task`` role.
- Fetching KV v2 secrets, materializing them atomically to ``/run/rigging/secrets``,
  and revoking the short-lived OpenBao token on exit.

Tokens, JWTs, and secret values are never included in logs or exception messages.
"""

import http.client
import json
import logging
import os
import re
import secrets
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path

from rigging.secrets import (
    SECRETS_DIR,
    SecretResolutionError,
    list_secret_names,
    secret_file_contents,
    secret_file_environment,
    validate_secret_name,
)
from rigging.timing import ExponentialBackoff, retry_with_backoff

logger = logging.getLogger(__name__)

DEFAULT_REQUEST_TIMEOUT = 15.0
DEFAULT_MAX_ATTEMPTS = 4
DEFAULT_RETRY_BACKOFF = ExponentialBackoff(initial=0.25, maximum=2.0, factor=2.0, jitter=0.25)

TASK_USERS_REF_PREFIX = "secret/tasks/users/"
TASK_TEAMS_REF_PREFIX = "secret/tasks/teams/"
TASK_USER_ME_PREFIX = "secret/tasks/users/me/"

IRIS_TASK_OPENBAO_ROLE = "iris-task"
IRIS_JWT_AUTH_PATH_PREFIX = "iris-jwt-"
ALLOWED_SECRET_GROUPS = frozenset({"research"})

_RETRYABLE_HTTP_STATUSES = frozenset({429, 502, 503, 504})
_USER_AGENT = "marin-openbao-secrets/1.0"
_TEAM_NAME_RE = re.compile(r"[a-z0-9][a-z0-9-]*\Z")
_USER_SEGMENT_RE = re.compile(r"[A-Za-z0-9_.@+-]+\Z")
_REF_SEGMENT_RE = re.compile(r"[A-Za-z0-9_.-]+\Z")
_AUTH_PATH_RE = re.compile(r"[a-z0-9][a-z0-9-]*\Z")
_ROLE_NAME_RE = re.compile(r"[a-z0-9][a-z0-9-]*\Z")
_ERROR_SUMMARY_MAX_CHARS = 300
MAX_RESPONSE_BYTES = 1024 * 1024
_MAX_ERROR_BODY_BYTES = 4096
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class OpenBaoSecretError(SecretResolutionError):
    """Raised when an OpenBao secret or token operation fails."""


def _has_control_or_whitespace(value: str) -> bool:
    return any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in value)


def validate_team_name(team: str) -> str:
    """Validate a shared team secret group name (lowercase alphanumeric + hyphens)."""
    if not _TEAM_NAME_RE.fullmatch(team):
        raise ValueError(f"invalid secret team name {team!r}: expected lowercase letters, digits, and hyphens")
    return team


def validate_secret_group(group: str) -> str:
    """Validate a team secret group name and require membership in ``ALLOWED_SECRET_GROUPS``."""
    validated = validate_team_name(group)
    if validated not in ALLOWED_SECRET_GROUPS:
        raise ValueError(
            f"unsupported OpenBao secret group {validated!r}; " f"allowed groups: {sorted(ALLOWED_SECRET_GROUPS)}"
        )
    return validated


def iris_jwt_auth_path(cluster_name: str) -> str:
    """Return the OpenBao JWT auth mount path for an Iris cluster."""
    path = f"{IRIS_JWT_AUTH_PATH_PREFIX}{cluster_name}"
    if not cluster_name or not _AUTH_PATH_RE.fullmatch(path):
        raise ValueError(f"invalid OpenBao JWT cluster name {cluster_name!r}")
    return path


def validate_openbao_user_segment(user: str) -> str:
    """Validate a user identity used as a single OpenBao ACL/KV path segment.

    Rejects empty strings, path separators, wildcards (``*``, bare ``+``),
    traversal segments (``.``, ``..``), and whitespace/control characters.
    """
    if not user or user in {".", "..", "+"} or not _USER_SEGMENT_RE.fullmatch(user):
        raise ValueError(f"invalid OpenBao user segment {user!r}")
    return user


def validate_secret_ref(ref: str) -> str:
    """Validate a scoped OpenBao KV v2 secret ref allowed for Iris tasks.

    Permits only ``secret/tasks/users/<user>/<path>`` and
    ``secret/tasks/teams/<team>/<path>`` with clean path segments (no traversal,
    leading/trailing slashes, control characters, query strings, or fragments).
    """
    if (
        not ref
        or _has_control_or_whitespace(ref)
        or ref.startswith("/")
        or ref.endswith("/")
        or "?" in ref
        or "#" in ref
    ):
        raise ValueError(
            f"invalid OpenBao secret ref {ref!r}: "
            "expected 'secret/tasks/users/<user>/<path>' or 'secret/tasks/teams/<team>/<path>'"
        )
    segments = ref.split("/")
    if len(segments) < 5 or segments[0] != "secret" or segments[1] != "tasks" or segments[2] not in {"users", "teams"}:
        raise ValueError(
            f"unsupported OpenBao secret ref {ref!r}: "
            "only 'secret/tasks/users/<user>/<path>' and 'secret/tasks/teams/<team>/<path>' are permitted"
        )
    if segments[2] == "users":
        validate_openbao_user_segment(segments[3])
    else:
        validate_team_name(segments[3])
    for seg in segments[4:]:
        if seg in {"", ".", ".."} or not _REF_SEGMENT_RE.fullmatch(seg):
            raise ValueError(f"invalid path segment {seg!r} in OpenBao secret ref {ref!r}")
    return ref


def user_owner_for_secret_ref(ref: str) -> str | None:
    """Return ``<user>`` for ``secret/tasks/users/<user>/<path>``, or ``None`` for team refs."""
    validated = validate_secret_ref(ref)
    if not validated.startswith(TASK_USERS_REF_PREFIX):
        return None
    return validated.split("/", 4)[3]


def expand_user_secret_ref(ref: str, user_email: str) -> str:
    """Expand ``secret/tasks/users/me/<path>`` to ``secret/tasks/users/<user_email>/<path>``."""
    validated = validate_secret_ref(ref)
    if not validated.startswith(TASK_USER_ME_PREFIX):
        return validated
    owner = validate_openbao_user_segment(user_email)
    if owner == "me":
        raise ValueError("cannot expand secret/tasks/users/me/ shorthand without a concrete user identity")
    subpath = validated[len(TASK_USER_ME_PREFIX) :]
    return validate_secret_ref(f"{TASK_USERS_REF_PREFIX}{owner}/{subpath}")


def secret_groups_for_refs(refs: Sequence[str]) -> tuple[str, ...]:
    """Validate ``refs`` and extract deduplicated team secret groups they require."""
    groups: set[str] = set()
    for ref in refs:
        validated = validate_secret_ref(ref)
        if validated.startswith(TASK_TEAMS_REF_PREFIX):
            team = validated.split("/", 4)[3]
            groups.add(validate_secret_group(team))
    return tuple(sorted(groups))


def validate_openbao_addr(bao_addr: str) -> str:
    """Validate and normalize an OpenBao base URL.

    Requires ``https://`` for all non-loopback hosts; ``http://`` is permitted
    only for explicit loopback hosts (``127.0.0.1``, ``localhost``, ``::1``).
    Rejects non-root paths, params, query strings, fragments, userinfo, and
    whitespace or control characters.
    """
    if not bao_addr or _has_control_or_whitespace(bao_addr):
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
    if scheme == "http" and hostname not in _LOOPBACK_HOSTS:
        raise ValueError(f"invalid OpenBao address {bao_addr!r}: https:// is required for non-loopback hosts")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"invalid OpenBao address {bao_addr!r}: invalid port") from exc
    host_literal = f"[{hostname}]" if ":" in hostname else hostname
    if port is not None:
        return f"{scheme}://{host_literal}:{port}"
    return f"{scheme}://{host_literal}"


def _format_openbao_error_body(raw_body: bytes) -> str:
    """Extract only OpenBao's structured `errors` messages without echoing secrets."""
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
        raise OpenBaoSecretError("unexpected HTTP redirect from OpenBao")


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
            raise OpenBaoSecretError(f"{method} {api_path}: OpenBao token is empty")
        if _has_control_or_whitespace(token):
            raise OpenBaoSecretError("OpenBao token contains invalid characters")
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
        raise OpenBaoSecretError(
            f"OpenBao {method} {clean_path} response exceeded maximum size of {MAX_RESPONSE_BYTES} bytes"
        )
    if status is not None and not (200 <= status < 300):
        raise OpenBaoSecretError(f"OpenBao {method} {clean_path} failed with HTTP {status}")
    if not raw_body.strip():
        if allow_empty_response or status == 204:
            return {}
        raise OpenBaoSecretError(f"OpenBao {method} {clean_path} returned an empty response body")
    try:
        parsed_body = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise OpenBaoSecretError(f"OpenBao {method} {clean_path} returned invalid JSON") from None
    if not isinstance(parsed_body, dict):
        raise OpenBaoSecretError(f"OpenBao {method} {clean_path} returned unexpected JSON response")
    return parsed_body


def _openbao_request(
    bao_addr: str,
    api_path: str,
    *,
    method: str,
    token: str | None,
    payload: Mapping[str, object] | None = None,
    timeout: float,
    allow_empty_response: bool = False,
) -> dict[str, object]:
    """Send a JSON request to OpenBao without leaking tokens, JWTs, or payloads."""
    base_url = validate_openbao_addr(bao_addr)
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
    except OpenBaoSecretError:
        raise
    except urllib.error.HTTPError as exc:
        try:
            detail = _format_openbao_error_body(exc.read(_MAX_ERROR_BODY_BYTES))
        finally:
            exc.close()
        suffix = f": {detail}" if detail else ""
        raise OpenBaoSecretError(f"OpenBao {method} {clean_path} failed with HTTP {exc.code}{suffix}") from None
    except urllib.error.URLError as exc:
        raise OpenBaoSecretError(f"OpenBao {method} {clean_path} failed: {exc.reason}") from None
    except TimeoutError:
        raise OpenBaoSecretError(f"OpenBao {method} {clean_path} timed out after {timeout}s") from None
    except http.client.HTTPException as exc:
        raise OpenBaoSecretError(f"OpenBao {method} {clean_path} failed: {type(exc).__name__}") from None

    return _decode_openbao_response(
        raw_body,
        method=method,
        clean_path=clean_path,
        status=status,
        allow_empty_response=allow_empty_response,
    )


def _kv_v2_data_api_path(secret_ref: str) -> str:
    validated = validate_secret_ref(secret_ref)
    mount, subpath = validated.split("/", 1)
    return f"/v1/{mount}/data/{urllib.parse.quote(subpath, safe='/@+')}"


def _extract_string_secret_map(raw_data: object, *, label: str) -> dict[str, str]:
    if not isinstance(raw_data, dict):
        raise OpenBaoSecretError(f"OpenBao response for {label} did not contain a secret map")
    extracted: dict[str, str] = {}
    for key, value in raw_data.items():
        if not isinstance(key, str):
            raise OpenBaoSecretError(f"OpenBao secret map for {label} contains a non-string key")
        validate_secret_name(key)
        if not isinstance(value, str):
            raise OpenBaoSecretError(f"OpenBao secret {key!r} at {label} must be a string")
        extracted[key] = value
    return extracted


def jwt_login_openbao(
    bao_addr: str,
    *,
    auth_path: str,
    jwt_token: str,
    role: str = IRIS_TASK_OPENBAO_ROLE,
    timeout: float = DEFAULT_REQUEST_TIMEOUT,
) -> str:
    """Exchange an Iris workload-identity JWT for a short-lived OpenBao client token."""
    if not _AUTH_PATH_RE.fullmatch(auth_path):
        raise ValueError(f"invalid OpenBao JWT auth path {auth_path!r}")
    if not _ROLE_NAME_RE.fullmatch(role):
        raise ValueError(f"invalid OpenBao JWT role {role!r}")
    if not jwt_token or _has_control_or_whitespace(jwt_token):
        raise OpenBaoSecretError("OpenBao JWT is empty or contains invalid characters")
    response = _openbao_request(
        bao_addr,
        f"/v1/auth/{auth_path}/login",
        method="POST",
        token=None,
        payload={"role": role, "jwt": jwt_token},
        timeout=timeout,
    )
    auth = response.get("auth")
    client_token = auth.get("client_token") if isinstance(auth, dict) else None
    if not isinstance(client_token, str) or not client_token:
        raise OpenBaoSecretError(f"OpenBao JWT login for role {role!r} omitted auth.client_token")
    return client_token


def revoke_self_token(bao_addr: str, token: str, *, timeout: float = DEFAULT_REQUEST_TIMEOUT) -> None:
    """Revoke ``token`` itself in OpenBao via ``POST /v1/auth/token/revoke-self``."""
    _openbao_request(
        bao_addr,
        "/v1/auth/token/revoke-self",
        method="POST",
        token=token,
        timeout=timeout,
        allow_empty_response=True,
    )


def fetch_openbao_secrets(
    bao_addr: str,
    token: str,
    secret_refs: Sequence[str],
    *,
    timeout: float = DEFAULT_REQUEST_TIMEOUT,
) -> dict[str, str]:
    """Fetch KV v2 secret refs in order and merge them (later refs win on duplicate keys)."""
    if not secret_refs:
        raise ValueError("secret_refs must be non-empty")
    merged: dict[str, str] = {}
    for ref in secret_refs:
        validated = validate_secret_ref(ref)
        response = _openbao_request(
            bao_addr,
            _kv_v2_data_api_path(validated),
            method="GET",
            token=token,
            timeout=timeout,
        )
        outer = response.get("data")
        inner = outer.get("data") if isinstance(outer, dict) else None
        merged.update(_extract_string_secret_map(inner, label=validated))
    return merged


def read_secret_dir(directory: Path) -> dict[str, str]:
    """Read named secret files from ``directory`` without logging values."""
    values: dict[str, str] = {}
    for name in list_secret_names(directory=directory):
        try:
            values[name] = (directory / name).read_text(encoding="utf-8")
        except OSError:
            raise OpenBaoSecretError(f"failed to read merged secret {name!r}") from None
    return values


def _atomic_write_secret_file(path: Path, content: str, *, mode: int) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    fd = os.open(tmp_path, flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            os.fchmod(handle.fileno(), mode)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    os.replace(tmp_path, path)


def materialize_secrets_to_dir(
    secrets_map: Mapping[str, str],
    *,
    output_dir: Path = SECRETS_DIR,
    base_secrets: Mapping[str, str] | None = None,
    file_mode: int = 0o400,
) -> dict[str, str]:
    """Write ``secrets_map`` (merged over optional ``base_secrets``) atomically to ``output_dir``.

    Returns native credential environment variables from
    :func:`rigging.secrets.secret_file_environment` for the materialized keys.
    """
    merged: dict[str, str] = dict(base_secrets or {})
    merged.update(secrets_map)
    for name in merged:
        validate_secret_name(name)

    output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    files = secret_file_contents(merged)
    for filename, value in files.items():
        _atomic_write_secret_file(output_dir / filename, value, mode=file_mode)

    return secret_file_environment(merged.keys(), directory=output_dir)


def fetch_and_materialize_with_jwt(
    bao_addr: str,
    *,
    auth_path: str,
    jwt_token: str,
    secret_refs: Sequence[str],
    role: str = IRIS_TASK_OPENBAO_ROLE,
    output_dir: Path = SECRETS_DIR,
    base_secrets: Mapping[str, str] | None = None,
    file_mode: int = 0o400,
    timeout: float = DEFAULT_REQUEST_TIMEOUT,
) -> dict[str, str]:
    """Exchange ``jwt_token``, fetch ``secret_refs``, materialize files, and revoke the 5m token."""
    client_token = jwt_login_openbao(
        bao_addr,
        auth_path=auth_path,
        role=role,
        jwt_token=jwt_token,
        timeout=timeout,
    )
    try:
        fetched = fetch_openbao_secrets(bao_addr, client_token, secret_refs, timeout=timeout)
        env = materialize_secrets_to_dir(
            fetched,
            output_dir=output_dir,
            base_secrets=base_secrets,
            file_mode=file_mode,
        )
        logger.info("Materialized %d secret key(s) from %d OpenBao ref(s)", len(fetched), len(secret_refs))
        return env
    finally:
        try:
            revoke_self_token(bao_addr, client_token, timeout=timeout)
        except OpenBaoSecretError:
            logger.warning("Failed to revoke ephemeral OpenBao task token; it will expire within its 5m TTL")
