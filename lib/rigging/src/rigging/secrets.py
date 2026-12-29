# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Ordered, reference-based secret resolution shared across Marin services.

A secret-bearing config field is a reference (or an ordered list of them)
rather than an inlined value, so plaintext never reaches a rendered ConfigMap or
GCE startup-metadata (#6873). Each reference names where a secret lives:

    secret:NAME  (Rigging file, then environment)
    env:NAME
    file:/abs/path
    gcp-secret://projects/<p>/secrets/<n>/versions/<v>

`resolve_secret_spec` walks the ordered list first-present-wins with an
absent-vs-failed discipline that mirrors the request-auth chain: an absent
source (unset env / missing file / secret NOT_FOUND) skips to the next; a
configured-but-erroring one (denied IAM, unreachable, unreadable, malformed)
raises immediately and never silently shadows to a staler/weaker source.

Kubernetes Secrets and CSI providers project files; applications need no
Kubernetes API access. Named lookups prefer files and fall back to env for absent keys.
"""

import json
import logging
import os
import re
import secrets
import shlex
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

logger = logging.getLogger(__name__)

NAMED_SCHEME = "secret:"
ENV_SCHEME = "env:"
FILE_SCHEME = "file:"
GCP_SECRET_SCHEME = "gcp-secret://"
SECRETS_DIR = Path("/run/rigging/secrets")
SECRETS_DIR_ENV = "RIGGING_SECRETS_DIR"
COREWEAVE_KEY_ID_SECRET_NAME = "CW_KEY_ID"
COREWEAVE_KEY_SECRET_SECRET_NAME = "CW_KEY_SECRET"
COREWEAVE_KEY_PAIR = (COREWEAVE_KEY_ID_SECRET_NAME, COREWEAVE_KEY_SECRET_SECRET_NAME)
CW_KEY_EXPIRATION = "CW_KEY_EXPIRATION"
CW_SESSION_TOKEN = "CW_SESSION_TOKEN"
COREWEAVE_SECRET_NAMES = frozenset((*COREWEAVE_KEY_PAIR, CW_KEY_EXPIRATION, CW_SESSION_TOKEN))
AWS_CREDENTIALS_FILENAME = ".aws-credentials"
AWS_CREDENTIAL_PROCESS_FILENAME = ".aws-credential-process.json"
OPENBAO_MANAGED_SECRET_NAMES_FILENAME = ".openbao-secret-names"
AWS_SHARED_CREDENTIALS_FILE_ENV = "AWS_SHARED_CREDENTIALS_FILE"
AWS_CONFIG_FILE_ENV = "AWS_CONFIG_FILE"
# CoreWeave rejects path-style S3 requests, and botocore reads addressing_style only from the profile.
_VIRTUAL_HOSTED_S3_PROFILE_LINES = "s3 =\n    addressing_style = virtual\n"
_FORWARDED_SECRET_NAMES = ("HF_TOKEN", "WANDB_API_KEY")
_SECRET_NAME_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\Z")

# A scheme-shaped prefix (``foo:``): used to tell an unknown-scheme reference
# (raise) apart from a bare literal secret (also raise, different message).
_SCHEME_SHAPED_RE = re.compile(r"^[a-z0-9+-]+:")

# An ordered list of references; a bare string normalizes to a one-element tuple.
SecretSpec = tuple[str, ...]


class SecretResolutionError(RuntimeError):
    """A configured secret source failed to read (as distinct from being absent)."""


class SecretBehavior(StrEnum):
    """Inherit available credentials or use only explicitly supplied secrets."""

    INHERIT = "inherit"
    ISOLATE = "isolate"


@dataclass(frozen=True)
class ResolvedSecret:
    """A resolved secret whose value is excluded from its representation."""

    value: str = field(repr=False)
    source: str


def secret_path(name: str, *, directory: Path | None = None) -> Path:
    """Return a named secret's path without reading its value."""
    validate_secret_name(name)
    root = directory if directory is not None else Path(os.environ.get(SECRETS_DIR_ENV, SECRETS_DIR))
    return root / name


def validate_secret_name(name: str) -> None:
    """Reject names that could escape a secret directory."""
    if not _SECRET_NAME_RE.fullmatch(name):
        raise ValueError("secret names must contain only letters, digits, underscores, dots, and hyphens")


def list_secret_names(*, directory: Path | None = None) -> tuple[str, ...]:
    """List mounted secret names without reading values or guessing env names.

    Kubernetes projection metadata and subdirectories are excluded. A missing
    directory has no mounted secrets; other filesystem errors propagate.
    """
    root = directory if directory is not None else Path(os.environ.get(SECRETS_DIR_ENV, SECRETS_DIR))
    try:
        return tuple(
            sorted(path.name for path in root.iterdir() if _SECRET_NAME_RE.fullmatch(path.name) and path.is_file())
        )
    except FileNotFoundError:
        return ()


def get_secret(name: str, *, directory: Path | None = None) -> str | None:
    """Read a file first, falling back to the environment for an absent key."""
    path = secret_path(name, directory=directory)
    try:
        value = _fetch_file(f"{FILE_SCHEME}{path}")
    except SecretResolutionError:
        raise SecretResolutionError(f"secret {name!r} could not be read") from None
    return value if value is not None else _fetch_env(f"{ENV_SCHEME}{name}")


def require_secret(name: str, *, directory: Path | None = None) -> str:
    """Read a named credential, failing if it is missing or empty."""
    value = get_secret(name, directory=directory)
    if not value:
        raise SecretResolutionError(f"required secret {name!r} is missing or empty")
    return value


def openbao_managed_secret_names(*, directory: Path | None = None) -> frozenset[str]:
    """Return secret names fetched from OpenBao in ``directory`` (never forwarded as plaintext)."""
    root = directory if directory is not None else Path(os.environ.get(SECRETS_DIR_ENV, SECRETS_DIR))
    try:
        raw = (root / OPENBAO_MANAGED_SECRET_NAMES_FILENAME).read_text(encoding="utf-8")
    except FileNotFoundError:
        return frozenset()
    return frozenset(line.strip() for line in raw.splitlines() if line.strip())


def forwarded_secrets(*, exclude: Collection[str] = ()) -> dict[str, str]:
    """Read the current mounted bundle and available HF/W&B defaults.

    Secret names fetched from OpenBao (recorded in ``.openbao-secret-names``)
    are excluded so child jobs do not copy fetched OpenBao values back into
    Iris plaintext job state; the controller inherits ``secret_refs`` instead.
    """
    excluded = set(exclude) | openbao_managed_secret_names()
    return {
        name: value
        for name in dict.fromkeys((*list_secret_names(), *_FORWARDED_SECRET_NAMES))
        if name not in excluded and (value := get_secret(name))
    }


def has_coreweave_secret_pair(values: Mapping[str, str]) -> bool:
    """Return True when ``values`` supplies both static CoreWeave S3 credential keys."""
    return bool(values.get(COREWEAVE_KEY_ID_SECRET_NAME) and values.get(COREWEAVE_KEY_SECRET_SECRET_NAME))


def secret_file_environment(names: Collection[str], *, directory: Path = SECRETS_DIR) -> dict[str, str]:
    """Return nonsecret file locations understood by native credential clients."""
    env = {"HF_TOKEN_PATH": str(directory / "HF_TOKEN")} if "HF_TOKEN" in names else {}
    if all(name in names for name in COREWEAVE_KEY_PAIR):
        profile_file = str(directory / AWS_CREDENTIALS_FILENAME)
        env[AWS_SHARED_CREDENTIALS_FILE_ENV] = profile_file
        # The AWS C++ SDK under pyarrow reads credential_process only from the config file.
        env[AWS_CONFIG_FILE_ENV] = profile_file
    return env


def render_aws_credential_process_ini(payload_path: Path, *, profile: str = "default") -> str:
    """Render an AWS shared-credentials INI block reading a ``credential_process`` JSON file."""
    return f"[{profile}]\ncredential_process = cat {shlex.quote(str(payload_path))}\n"


def render_coreweave_profile(payload_path: Path) -> str:
    """Set virtual-hosted addressing for a CoreWeave credential file."""
    return render_aws_credential_process_ini(payload_path) + _VIRTUAL_HOSTED_S3_PROFILE_LINES


def secret_file_contents(values: Mapping[str, str], *, directory: Path = SECRETS_DIR) -> dict[str, str]:
    """Prepare named files and native credential formats for a delivered bundle.

    Derived dotfiles are excluded from named-secret discovery and inheritance.
    CoreWeave S3 credentials are exposed through an AWS ``credential_process``
    profile reading ``.aws-credential-process.json`` so native AWS SDKs,
    ``s3fs``/``aiobotocore``, TensorStore, and rigging clients all exercise the
    same refreshable credential interface regardless of how the backing key
    material is delivered or rotated. The profile also sets virtual-hosted S3
    addressing, which CoreWeave requires.
    """
    for name in values:
        validate_secret_name(name)
    files = dict(values)
    if has_coreweave_secret_pair(values):
        payload = {
            "Version": 1,
            "AccessKeyId": values[COREWEAVE_KEY_ID_SECRET_NAME],
            "SecretAccessKey": values[COREWEAVE_KEY_SECRET_SECRET_NAME],
        }
        if token := values.get(CW_SESSION_TOKEN):
            payload["SessionToken"] = token
        if expiration := values.get(CW_KEY_EXPIRATION):
            payload["Expiration"] = expiration
        files[AWS_CREDENTIAL_PROCESS_FILENAME] = json.dumps(payload) + "\n"
        files[AWS_CREDENTIALS_FILENAME] = render_coreweave_profile(directory / AWS_CREDENTIAL_PROCESS_FILENAME)
    return files


def as_secret_spec(spec: str | Sequence[str]) -> SecretSpec:
    """Normalize a bare reference or an ordered list into a `SecretSpec`.

    This is the single boundary that accepts the `str | Sequence[str]` sugar;
    everything downstream operates on the normalized tuple.
    """
    if isinstance(spec, str):
        return (spec,)
    return tuple(spec)


def is_secret_reference(value: str) -> bool:
    """True if `value` begins with a known secret-source scheme."""
    return value.startswith(tuple(_FETCHERS))


def _fetch_env(ref: str) -> str | None:
    name = ref[len(ENV_SCHEME) :]
    if not name:
        raise SecretResolutionError(f"{ref!r}: env reference has an empty variable name")
    value = os.environ.get(name)
    return value.strip() if value is not None else None


def atomic_write_secret_file(path: Path, content: str, *, mode: int = 0o600) -> None:
    """Atomically write secret content to ``path`` with exclusive creation and explicit mode."""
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


def _fetch_file(ref: str) -> str | None:
    raw_path = ref[len(FILE_SCHEME) :]
    if not raw_path:
        raise SecretResolutionError(f"{ref!r}: file reference has an empty path")
    path = Path(raw_path).expanduser()
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read().strip()
    except FileNotFoundError:
        return None  # ABSENT — try the next source
    except (OSError, UnicodeError):
        # Decode errors can contain payload bytes; do not chain them into logs.
        raise SecretResolutionError("file secret source could not be read") from None


def _fetch_gcp_secret(ref: str) -> str | None:
    resource = ref[len(GCP_SECRET_SCHEME) :]
    if "/versions/" not in resource:
        raise SecretResolutionError(
            f"{ref!r}: gcp-secret reference must pin an explicit version "
            "(…/versions/<n>); an unversioned reference is rejected"
        )
    try:
        from google.cloud import secretmanager  # noqa: PLC0415  # optional dep
    except ImportError as exc:
        raise SecretResolutionError(
            f"{ref!r}: resolving a gcp-secret reference needs the optional dependency; " "install marin-rigging[secrets]"
        ) from exc
    from google.api_core.exceptions import GoogleAPICallError, NotFound  # noqa: PLC0415  # optional dep

    client = secretmanager.SecretManagerServiceClient()
    try:
        response = client.access_secret_version(name=resource)
    except NotFound:
        return None  # ABSENT — try the next source
    except GoogleAPICallError:
        raise SecretResolutionError("cloud secret source could not be read") from None
    try:
        return response.payload.data.decode("utf-8").strip()
    except UnicodeError:
        raise SecretResolutionError("cloud secret source is not UTF-8") from None


_FETCHERS: dict[str, Callable[[str], str | None]] = {
    NAMED_SCHEME: lambda ref: get_secret(ref.removeprefix(NAMED_SCHEME)),
    ENV_SCHEME: _fetch_env,
    FILE_SCHEME: _fetch_file,
    GCP_SECRET_SCHEME: _fetch_gcp_secret,
}


def _fetch(ref: str) -> str | None:
    for scheme, fetch in _FETCHERS.items():
        if ref.startswith(scheme):
            return fetch(ref)
    if _SCHEME_SHAPED_RE.match(ref):
        raise SecretResolutionError("unknown secret-source scheme (expected secret: / env: / file: / gcp-secret://)")
    raise SecretResolutionError(
        "not a secret reference (expected secret: / env: / file: / gcp-secret://); "
        "a bare literal secret is not permitted in config"
    )


def _scheme_of(ref: str) -> str:
    """The source-scheme category of a reference.

    Returns one of the fixed scheme constants — a locator category, derived from
    ``_FETCHERS`` and never from the secret value or the reference body — so it is
    safe to log while the reference itself (which may name a sensitive path) is not.
    """
    for scheme in _FETCHERS:
        if ref.startswith(scheme):
            return scheme.rstrip(":/")
    return "unknown"


def resolve_optional_secret_spec(spec: str | Sequence[str]) -> ResolvedSecret | None:
    """Resolve an ordered secret path, first PRESENT source wins, or return None if all are absent.

    An absent source (unset env / missing file / NOT_FOUND) skips to the next.
    `None` means no source held the credential, so a caller with an optional
    credential can carry on. A configured-but-erroring source still raises, so an
    optional credential never masks denied IAM or an unreadable mount.
    """
    refs = as_secret_spec(spec)
    for ref in refs:
        value = _fetch(ref)  # None ⇒ ABSENT (next); raise ⇒ FAILED (propagate)
        if value is not None:
            logger.info("resolved a secret from a %s source", _scheme_of(ref))
            return ResolvedSecret(value=value, source=ref)
    return None


def resolve_secret_spec(spec: str | Sequence[str]) -> ResolvedSecret:
    """Resolve an ordered secret path, first PRESENT source wins.

    Raises `SecretResolutionError` if a source is configured-but-erroring, if a
    reference has an unknown/absent scheme, or if every source is absent.
    """
    refs = as_secret_spec(spec)
    if not refs:
        raise SecretResolutionError("empty secret spec: no sources to resolve")
    resolved = resolve_optional_secret_spec(refs)
    if resolved is None:
        raise SecretResolutionError(f"no secret source produced a value (tried: {', '.join(refs)})")
    return resolved
