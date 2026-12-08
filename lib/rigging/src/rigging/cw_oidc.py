# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CoreWeave AI Object Storage temporary S3 credentials via OpenBao OIDC.

Exchanges an OpenBao identity OIDC JWT for short-lived S3 credentials from
CoreWeave's anonymous OIDC token exchange endpoint. Supports both human
workflows (existing OpenBao token in ``BAO_TOKEN`` or ``~/.vault-token`` /
``~/.bao-token``) and in-cluster workloads (Kubernetes service account login).
"""

import argparse
import json
import logging
import os
import shlex
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_CW_OBJECT_ENDPOINT = "https://api.coreweave.com"
DEFAULT_CW_ORG_ID = "208261"
DEFAULT_CW_TTL_SECONDS = 3600
DEFAULT_K8S_AUTH_MOUNT = "kubernetes"
AWS_CREDENTIAL_PROCESS_FILENAME = ".aws-credential-process.json"
_REFRESH_RETRY_DELAY = 60
CW_OIDC_EXCHANGE_PATH = "/v1/cwobject/temporary-credentials/oidc"
DEFAULT_OPENBAO_ADDR = "https://openbao.oa.dev"
DEFAULT_K8S_SA_TOKEN_PATH = Path("/var/run/secrets/kubernetes.io/serviceaccount/token")
_OPENBAO_TOKEN_FILENAMES = (".vault-token", ".bao-token")
_ERROR_BODY_PREVIEW_CHARS = 500
_USER_AGENT = "marin-cw-oidc/1.0"


class OutputFormat(StrEnum):
    """CLI output formats for minted temporary credentials."""

    CREDENTIAL_PROCESS = "credential-process"
    ENV = "env"


@dataclass(frozen=True)
class TemporaryS3Credentials:
    """Short-lived CoreWeave AI Object Storage S3 credentials."""

    access_key_id: str
    secret_access_key: str = field(repr=False)
    expiration: str
    session_token: str | None = field(default=None, repr=False)

    def to_credential_process_dict(self) -> dict[str, object]:
        """Return an AWS SDK ``credential_process`` v1 JSON payload."""
        payload: dict[str, object] = {
            "Version": 1,
            "AccessKeyId": self.access_key_id,
            "SecretAccessKey": self.secret_access_key,
            "Expiration": self.expiration,
        }
        if self.session_token is not None:
            payload["SessionToken"] = self.session_token
        return payload


def _request_json(
    url: str,
    *,
    method: str,
    headers: Mapping[str, str] | None = None,
    payload: Mapping[str, object] | None = None,
    timeout: float,
) -> dict[str, object]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"unsupported URL {url!r}: expected http:// or https://")

    req_headers: dict[str, str] = {"Accept": "application/json", "User-Agent": _USER_AGENT}
    if headers:
        req_headers.update(headers)

    data: bytes | None = None
    if payload is not None:
        req_headers.setdefault("Content-Type", "application/json")
        data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", None)
            if status is None:
                status = response.getcode()
            raw_body = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace").strip()[:_ERROR_BODY_PREVIEW_CHARS]
        raise RuntimeError(f"{method} {url} failed with HTTP {exc.code}: {error_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"{method} {url} failed: {exc.reason}") from exc
    except TimeoutError as exc:
        raise RuntimeError(f"{method} {url} timed out after {timeout}s") from exc

    if status is not None and not (200 <= status < 300):
        raise RuntimeError(f"{method} {url} failed with HTTP {status}: {raw_body.strip()[:_ERROR_BODY_PREVIEW_CHARS]}")

    try:
        parsed_body = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{method} {url} returned invalid JSON: {raw_body[:200]!r}") from exc
    if not isinstance(parsed_body, dict):
        raise RuntimeError(f"{method} {url} returned unexpected JSON type {type(parsed_body).__name__}")
    return parsed_body


def _read_token_file(path: Path, *, label: str) -> str:
    try:
        content = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise RuntimeError(f"failed to read {label} from {path}: {exc}") from exc
    if not content:
        raise RuntimeError(f"{label} at {path} is empty")
    return content


def _first_nonempty_str(mapping: Mapping[str, object], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def k8s_login_openbao_lease(
    role: str,
    *,
    bao_addr: str = DEFAULT_OPENBAO_ADDR,
    mount: str = DEFAULT_K8S_AUTH_MOUNT,
    jwt_token: str | None = None,
    sa_token_path: Path | None = None,
    timeout: float = 10.0,
) -> tuple[str, int]:
    """Authenticate to OpenBao using a Kubernetes service account JWT.

    Returns ``(client_token, lease_duration_seconds)`` from ``auth``.
    """
    token_path = sa_token_path if sa_token_path is not None else DEFAULT_K8S_SA_TOKEN_PATH
    token = jwt_token.strip() if jwt_token is not None else _read_token_file(token_path, label="Kubernetes SA token")
    if not token:
        raise RuntimeError("Kubernetes service account JWT is empty")

    clean_mount = mount.strip("/")
    url = f"{bao_addr.rstrip('/')}/v1/auth/{clean_mount}/login"
    response = _request_json(
        url,
        method="POST",
        payload={"role": role, "jwt": token},
        timeout=timeout,
    )
    auth = response.get("auth")
    client_token = auth.get("client_token") if isinstance(auth, dict) else None
    if not isinstance(client_token, str) or not client_token:
        raise RuntimeError(f"OpenBao Kubernetes login at {url} did not return auth.client_token")
    raw_ttl = auth.get("lease_duration", 0) if isinstance(auth, dict) else 0
    lease_duration = int(raw_ttl) if isinstance(raw_ttl, (int, float)) and raw_ttl > 0 else 0
    return client_token, lease_duration


def k8s_login_openbao(
    role: str,
    *,
    bao_addr: str = DEFAULT_OPENBAO_ADDR,
    mount: str = DEFAULT_K8S_AUTH_MOUNT,
    jwt_token: str | None = None,
    sa_token_path: Path | None = None,
    timeout: float = 10.0,
) -> str:
    """Authenticate to OpenBao using a Kubernetes service account JWT.

    Args:
        role: OpenBao Kubernetes auth role name.
        bao_addr: Base URL of the OpenBao server.
        mount: Kubernetes auth mount path in OpenBao.
        jwt_token: Explicit JWT to submit instead of reading ``sa_token_path``.
        sa_token_path: Path to the mounted Kubernetes service account token
            (defaults to ``DEFAULT_K8S_SA_TOKEN_PATH``).
        timeout: HTTP request timeout in seconds.

    Returns:
        OpenBao client token from ``auth.client_token``.
    """
    client_token, _ = k8s_login_openbao_lease(
        role,
        bao_addr=bao_addr,
        mount=mount,
        jwt_token=jwt_token,
        sa_token_path=sa_token_path,
        timeout=timeout,
    )
    return client_token


def fetch_openbao_oidc_token(
    oidc_role: str,
    *,
    bao_addr: str = DEFAULT_OPENBAO_ADDR,
    bao_token: str,
    timeout: float = 10.0,
) -> str:
    """Fetch a signed OIDC identity JWT from OpenBao.

    Args:
        oidc_role: OpenBao identity OIDC role name.
        bao_addr: Base URL of the OpenBao server.
        bao_token: OpenBao client token sent in ``X-Vault-Token``.
        timeout: HTTP request timeout in seconds.

    Returns:
        Signed OIDC JWT from ``data.token``.
    """
    quoted_role = urllib.parse.quote(oidc_role, safe="")
    url = f"{bao_addr.rstrip('/')}/v1/identity/oidc/token/{quoted_role}"
    response = _request_json(
        url,
        method="GET",
        headers={"X-Vault-Token": bao_token},
        timeout=timeout,
    )
    data = response.get("data")
    oidc_token = data.get("token") if isinstance(data, dict) else None
    if not isinstance(oidc_token, str) or not oidc_token:
        raise RuntimeError(f"OpenBao OIDC token endpoint {url} did not return data.token")
    return oidc_token


def exchange_oidc_for_cw_s3(
    oidc_token: str,
    *,
    endpoint: str = DEFAULT_CW_OBJECT_ENDPOINT,
    org_id: str = DEFAULT_CW_ORG_ID,
    duration_seconds: int = 3600,
    timeout: float = 15.0,
) -> TemporaryS3Credentials:
    """Exchange an OIDC JWT for temporary CoreWeave AI Object Storage S3 credentials.

    Args:
        oidc_token: Signed OIDC JWT accepted by the CoreWeave trust policy.
        endpoint: CoreWeave API base URL (default ``https://api.coreweave.com``).
        org_id: CoreWeave organization ID.
        duration_seconds: Requested credential lifetime in seconds.
        timeout: HTTP request timeout in seconds.

    Returns:
        Parsed temporary S3 credentials.
    """
    url = f"{endpoint.rstrip('/')}{CW_OIDC_EXCHANGE_PATH}"
    response = _request_json(
        url,
        method="POST",
        payload={
            "oidcToken": oidc_token,
            "orgId": org_id,
            "durationSeconds": duration_seconds,
        },
        timeout=timeout,
    )
    nested = response.get("credentials")
    if not isinstance(nested, dict):
        nested = response.get("Credentials")
    cred_obj: Mapping[str, object] = nested if isinstance(nested, dict) else response

    access_key_id = _first_nonempty_str(cred_obj, ("accessKeyId", "access_key_id", "AccessKeyId"))
    secret_access_key = _first_nonempty_str(
        cred_obj, ("secretKey", "secretAccessKey", "secret_access_key", "SecretAccessKey")
    )
    if not access_key_id or not secret_access_key:
        raise RuntimeError(
            f"CoreWeave OIDC exchange at {url} returned incomplete credentials "
            f"(present keys: {sorted(cred_obj.keys())})"
        )

    expiration = (
        _first_nonempty_str(cred_obj, ("expiry", "expiration", "expiresAt", "expires_at", "Expiration", "ExpiresAt"))
        or _first_nonempty_str(response, ("expiry", "expiration", "expiresAt", "expires_at", "Expiration", "ExpiresAt"))
        or ""
    )
    session_token = _first_nonempty_str(
        cred_obj, ("sessionToken", "session_token", "SessionToken")
    ) or _first_nonempty_str(response, ("sessionToken", "session_token", "SessionToken"))
    return TemporaryS3Credentials(
        access_key_id=access_key_id,
        secret_access_key=secret_access_key,
        expiration=expiration,
        session_token=session_token,
    )


def _resolve_openbao_token(
    *,
    bao_addr: str,
    bao_token: str | None,
    k8s_role: str | None,
    k8s_mount: str,
    sa_token_path: Path | None = None,
) -> str:
    if bao_token is not None and bao_token.strip():
        return bao_token.strip()

    if k8s_role:
        return k8s_login_openbao(
            k8s_role,
            bao_addr=bao_addr,
            mount=k8s_mount,
            sa_token_path=sa_token_path,
        )

    env_token = os.environ.get("BAO_TOKEN", "").strip()
    if env_token:
        return env_token

    home = Path.home()
    for filename in _OPENBAO_TOKEN_FILENAMES:
        token_path = home / filename
        try:
            file_token = token_path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise RuntimeError(f"failed to read OpenBao token file {token_path}: {exc}") from exc
        if file_token:
            return file_token

    raise RuntimeError(
        "No OpenBao token found. Run 'bao login -method=oidc' or set BAO_TOKEN "
        "(or pass k8s_role when running inside Kubernetes)."
    )


def mint_cw_s3_via_openbao(
    oidc_role: str,
    *,
    bao_addr: str = DEFAULT_OPENBAO_ADDR,
    bao_token: str | None = None,
    k8s_role: str | None = None,
    k8s_mount: str = DEFAULT_K8S_AUTH_MOUNT,
    sa_token_path: Path | None = None,
    cw_endpoint: str = DEFAULT_CW_OBJECT_ENDPOINT,
    cw_org_id: str = DEFAULT_CW_ORG_ID,
    duration_seconds: int = DEFAULT_CW_TTL_SECONDS,
) -> TemporaryS3Credentials:
    """Mint temporary CoreWeave S3 credentials through OpenBao OIDC.

    Resolves an OpenBao client token in order: explicit ``bao_token``,
    Kubernetes auth when ``k8s_role`` is provided, ``BAO_TOKEN``, and
    ``~/.vault-token`` / ``~/.bao-token``.

    Args:
        oidc_role: OpenBao identity OIDC role name.
        bao_addr: Base URL of the OpenBao server.
        bao_token: Explicit OpenBao client token, if already available.
        k8s_role: OpenBao Kubernetes auth role for in-cluster login fallback.
        k8s_mount: Kubernetes auth mount path in OpenBao.
        sa_token_path: Path to the Kubernetes service account JWT file.
        cw_endpoint: CoreWeave API base URL.
        cw_org_id: CoreWeave organization ID.
        duration_seconds: Requested credential lifetime in seconds.

    Returns:
        Temporary S3 credentials minted for the role.
    """
    resolved_token = _resolve_openbao_token(
        bao_addr=bao_addr,
        bao_token=bao_token,
        k8s_role=k8s_role,
        k8s_mount=k8s_mount,
        sa_token_path=sa_token_path,
    )
    oidc_token = fetch_openbao_oidc_token(oidc_role, bao_addr=bao_addr, bao_token=resolved_token)
    return exchange_oidc_for_cw_s3(
        oidc_token,
        endpoint=cw_endpoint,
        org_id=cw_org_id,
        duration_seconds=duration_seconds,
    )


def _format_env_exports(creds: TemporaryS3Credentials) -> str:
    pairs = [
        ("AWS_ACCESS_KEY_ID", creds.access_key_id),
        ("AWS_SECRET_ACCESS_KEY", creds.secret_access_key),
        ("CW_KEY_ID", creds.access_key_id),
        ("CW_KEY_SECRET", creds.secret_access_key),
    ]
    if creds.session_token is not None:
        pairs.append(("AWS_SESSION_TOKEN", creds.session_token))
    return "\n".join(f"export {name}={shlex.quote(value)}" for name, value in pairs)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            os.fchmod(handle.fileno(), 0o600)
            handle.write(content)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    os.replace(tmp_path, path)


def write_aws_credentials_file(creds: TemporaryS3Credentials, path: Path, *, profile: str = "default") -> Path:
    """Write the ``credential_process`` JSON payload and shared credentials file.

    Each file is replaced atomically with ``0600`` permissions; the sibling
    ``.aws-credential-process.json`` payload is written before *path* so readers
    never see a dangling ``credential_process`` reference.
    """
    cred_json_path = path.parent / AWS_CREDENTIAL_PROCESS_FILENAME
    _atomic_write_text(cred_json_path, json.dumps(creds.to_credential_process_dict()) + "\n")
    credentials_ini = f"[{profile}]\ncredential_process = cat {shlex.quote(str(cred_json_path))}\n"
    _atomic_write_text(path, credentials_ini)
    return cred_json_path


def _write_and_refresh_credentials_file(
    mint_once: Callable[[], TemporaryS3Credentials],
    output_file: Path,
    refresh_interval: int,
) -> None:
    write_aws_credentials_file(mint_once(), output_file)
    if refresh_interval == 0:
        return
    delay = refresh_interval
    while True:
        time.sleep(delay)
        try:
            write_aws_credentials_file(mint_once(), output_file)
            delay = refresh_interval
        except (RuntimeError, OSError) as exc:
            logger.warning("CoreWeave S3 credential refresh failed: %s", exc)
            delay = _REFRESH_RETRY_DELAY


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for minting CoreWeave S3 credentials via OpenBao OIDC."""
    parser = argparse.ArgumentParser(
        prog="marin-cw-creds",
        description="Mint temporary CoreWeave AI Object Storage S3 credentials via OpenBao OIDC.",
    )
    parser.add_argument("--role", required=True, help="OpenBao identity OIDC role name (e.g. cw-human).")
    parser.add_argument(
        "--bao-addr",
        default=os.environ.get("BAO_ADDR") or DEFAULT_OPENBAO_ADDR,
        help="OpenBao server URL (default: BAO_ADDR or %(default)s).",
    )
    parser.add_argument("--k8s-role", default=None, help="OpenBao Kubernetes auth role for in-cluster login.")
    parser.add_argument("--k8s-mount", default=DEFAULT_K8S_AUTH_MOUNT, help="OpenBao Kubernetes auth mount path.")
    parser.add_argument(
        "--cw-endpoint",
        default=DEFAULT_CW_OBJECT_ENDPOINT,
        help="CoreWeave API endpoint (default: %(default)s).",
    )
    parser.add_argument(
        "--cw-org-id",
        default=DEFAULT_CW_ORG_ID,
        help="CoreWeave organization ID (default: %(default)s).",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=DEFAULT_CW_TTL_SECONDS,
        help="Requested credential lifetime in seconds (default: %(default)s).",
    )
    parser.add_argument(
        "--format",
        choices=[fmt.value for fmt in OutputFormat],
        default=OutputFormat.CREDENTIAL_PROCESS.value,
        help="Output format: AWS SDK credential-process JSON or shell env exports.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=None,
        help="Atomically write a credential_process AWS credentials file and sibling JSON payload.",
    )
    parser.add_argument(
        "--refresh-interval",
        type=int,
        default=0,
        help="Re-mint and overwrite --output-file every N seconds (0 runs once and exits).",
    )
    args = parser.parse_args(argv)
    if args.refresh_interval < 0:
        parser.error("--refresh-interval must be non-negative")
    if args.refresh_interval > 0 and args.output_file is None:
        parser.error("--refresh-interval requires --output-file")
    if args.output_file is not None and OutputFormat(args.format) is not OutputFormat.CREDENTIAL_PROCESS:
        parser.error("--output-file only supports --format=credential-process")

    def mint_once() -> TemporaryS3Credentials:
        return mint_cw_s3_via_openbao(
            args.role,
            bao_addr=args.bao_addr,
            k8s_role=args.k8s_role,
            k8s_mount=args.k8s_mount,
            cw_endpoint=args.cw_endpoint,
            cw_org_id=args.cw_org_id,
            duration_seconds=args.duration,
        )

    if args.output_file is not None:
        _write_and_refresh_credentials_file(mint_once, args.output_file, args.refresh_interval)
        return 0

    creds = mint_once()
    output_format = OutputFormat(args.format)
    if output_format is OutputFormat.CREDENTIAL_PROCESS:
        print(json.dumps(creds.to_credential_process_dict()))
    else:
        print(_format_env_exports(creds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
