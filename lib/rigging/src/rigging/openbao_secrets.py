# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""OpenBao task secret helpers using Iris workload-identity JWT authentication.

Provides stdlib-only helpers for Marin's workload-identity secret delivery:
- Validating scoped KV v2 secret refs under ``secret/tasks/users/<email>/*`` and
  ``secret/tasks/teams/<group>/*``.
- Fetching KV v2 secrets, materializing them atomically to ``/run/rigging/secrets``,
  and revoking the short-lived OpenBao token on exit.

Tokens, JWTs, and secret values are never included in logs or exception messages.
"""

import logging
import os
import re
import secrets
import urllib.parse
from collections.abc import Mapping, Sequence
from pathlib import Path

from rigging.openbao import (
    DEFAULT_REQUEST_TIMEOUT,
    IRIS_TASK_OPENBAO_ROLE,
    MAX_RESPONSE_BYTES,
    OpenBaoError,
    has_control_or_whitespace,
    iris_jwt_auth_path,
    jwt_login_openbao,
    openbao_request,
    revoke_self_token,
    validate_openbao_addr,
)
from rigging.secrets import (
    OPENBAO_MANAGED_SECRET_NAMES_FILENAME,
    SECRETS_DIR,
    CredentialProcessHelper,
    list_secret_names,
    secret_file_contents,
    secret_file_environment,
    validate_secret_name,
)

logger = logging.getLogger(__name__)

TASK_USERS_REF_PREFIX = "secret/tasks/users/"
TASK_TEAMS_REF_PREFIX = "secret/tasks/teams/"
TASK_USER_ME_PREFIX = "secret/tasks/users/me/"

_TEAM_NAME_RE = re.compile(r"[a-z0-9][a-z0-9-]*\Z")
_USER_SEGMENT_RE = re.compile(r"[A-Za-z0-9_.@+-]+\Z")
_REF_SEGMENT_RE = re.compile(r"[A-Za-z0-9_.-]+\Z")

# Alias kept for clear callers; all transport and secret errors share one base.
OpenBaoSecretError = OpenBaoError


def validate_secret_group(group: str) -> str:
    """Validate a shared team secret group name (lowercase alphanumeric + hyphens)."""
    if not _TEAM_NAME_RE.fullmatch(group):
        raise ValueError(f"invalid secret group name {group!r}: expected lowercase letters, digits, and hyphens")
    return group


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
    if not ref or has_control_or_whitespace(ref) or ref.startswith("/") or ref.endswith("/") or "?" in ref or "#" in ref:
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
        validate_secret_group(segments[3])
    for seg in segments[4:]:
        if seg in {"", ".", ".."} or not _REF_SEGMENT_RE.fullmatch(seg):
            raise ValueError(f"invalid path segment {seg!r} in OpenBao secret ref {ref!r}")
    return ref


def user_owner_for_secret_ref(ref: str) -> str | None:
    """Return ``<user>`` for ``secret/tasks/users/<user>/<path>``, or ``None`` for team refs."""
    if not ref.startswith(TASK_USERS_REF_PREFIX):
        return None
    return ref.split("/", 4)[3]


def expand_user_secret_ref(ref: str, user_email: str) -> str:
    """Validate ``ref`` and expand ``secret/tasks/users/me/<path>`` to ``<user_email>``."""
    validated = validate_secret_ref(ref)
    if not validated.startswith(TASK_USER_ME_PREFIX):
        return validated
    owner = validate_openbao_user_segment(user_email)
    if owner == "me":
        raise ValueError("cannot expand secret/tasks/users/me/ shorthand without a concrete user identity")
    subpath = validated[len(TASK_USER_ME_PREFIX) :]
    return f"{TASK_USERS_REF_PREFIX}{owner}/{subpath}"


def secret_groups_for_refs(refs: Sequence[str]) -> tuple[str, ...]:
    """Extract deduplicated team secret groups referenced by validated ``refs``."""
    groups: set[str] = set()
    for ref in refs:
        if ref.startswith(TASK_TEAMS_REF_PREFIX):
            groups.add(validate_secret_group(ref.split("/", 4)[3]))
    return tuple(sorted(groups))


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
        response = openbao_request(
            bao_addr,
            _kv_v2_data_api_path(ref),
            method="GET",
            token=token,
            timeout=timeout,
        )
        outer = response.get("data")
        inner = outer.get("data") if isinstance(outer, dict) else None
        merged.update(_extract_string_secret_map(inner, label=ref))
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
    credential_helper: CredentialProcessHelper | None = None,
) -> dict[str, str]:
    """Write ``secrets_map`` (merged over optional ``base_secrets``) atomically to ``output_dir``.

    ``credential_helper`` is passed to :func:`rigging.secrets.secret_file_contents`.
    Returns native credential environment variables from
    :func:`rigging.secrets.secret_file_environment` for the materialized keys.
    """
    merged: dict[str, str] = dict(base_secrets or {})
    merged.update(secrets_map)
    for name in merged:
        validate_secret_name(name)

    output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    files = secret_file_contents(merged, directory=output_dir, credential_helper=credential_helper)
    for filename, value in files.items():
        _atomic_write_secret_file(output_dir / filename, value, mode=file_mode)

    managed_names_path = output_dir / OPENBAO_MANAGED_SECRET_NAMES_FILENAME
    if secrets_map:
        _atomic_write_secret_file(
            managed_names_path,
            "\n".join(sorted(secrets_map)) + "\n",
            mode=file_mode,
        )
    else:
        managed_names_path.unlink(missing_ok=True)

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
    credential_helper: CredentialProcessHelper | None = None,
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
            credential_helper=credential_helper,
        )
        logger.info("Materialized %d secret key(s) from %d OpenBao ref(s)", len(fetched), len(secret_refs))
        return env
    finally:
        try:
            revoke_self_token(bao_addr, client_token, timeout=timeout)
        except OpenBaoSecretError:
            logger.warning("Failed to revoke ephemeral OpenBao task token; it will expire within its 5m TTL")


__all_reexports_note = (MAX_RESPONSE_BYTES, iris_jwt_auth_path, validate_openbao_addr)
del __all_reexports_note
