#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Standalone stdlib-only AWS ``credential_process`` helper mounted into Iris tasks.

Must stay 100% Python standard library so any task container (and the
``output-uploader`` sidecar) can pull per-job short-lived CoreWeave S3
credentials from its Iris controller without installing ``iris`` or ``rigging``.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shlex
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

CREDENTIAL_PROCESS_SCRIPT_FILENAME = ".iris-credential-process.py"
TASK_TOKEN_FILENAME = ".iris-task-token"
DEFAULT_REFRESH_MARGIN = 900
_RETRYABLE_HTTP_STATUSES = frozenset({429, 502, 503, 504})
_MAX_FETCH_ATTEMPTS = 4
_INITIAL_RETRY_BACKOFF = 0.5
_RPC_PATH = "/iris.cluster.ControllerService/MintStorageCredentials"


def credential_process_script_source() -> str:
    """Return this helper module's source for mounting into task Secret volumes."""
    return Path(__file__).read_text(encoding="utf-8")


def render_aws_credentials_ini(
    *,
    python_executable: str,
    script_path: Path | str,
    controller_address: str,
    token_path: Path | str,
    attempt_uid: str = "",
) -> str:
    """Render an AWS shared-credentials INI block pointing at this helper."""
    parts = [
        python_executable,
        str(script_path),
        "--controller",
        controller_address,
        "--token-file",
        str(token_path),
    ]
    if attempt_uid:
        parts.extend(["--attempt-uid", attempt_uid])
    command = " ".join(shlex.quote(part) for part in parts)
    return f"[default]\ncredential_process = {command}\n"


def _parse_expiration_epoch(expiration: str) -> float:
    parsed = datetime.fromisoformat(expiration.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


def _default_cache_dir() -> Path:
    return Path(tempfile.gettempdir()) / f"iris-s3-creds-{os.getuid()}"


def _safe_cache_key(attempt_uid: str) -> str:
    cleaned = "".join(ch for ch in attempt_uid if ch.isalnum() or ch in ("-", "_"))
    return cleaned or "default"


def _read_token(token_file: str | None) -> str:
    if token_file:
        token = Path(token_file).read_text(encoding="utf-8").strip()
        if token:
            return token
    env_token = os.environ.get("IRIS_TASK_TOKEN", "").strip()
    if env_token:
        return env_token
    raise RuntimeError("No Iris task token available for storage credential refresh")


def _mint_from_controller(controller_address: str, token: str, *, timeout: float = 30.0) -> dict[str, object]:
    url = controller_address.rstrip("/") + _RPC_PATH
    headers = {
        "Content-Type": "application/json",
        "Connect-Protocol-Version": "1",
        "Authorization": f"Bearer {token}",
    }
    backoff = _INITIAL_RETRY_BACKOFF
    last_error: Exception | None = None
    for attempt in range(1, _MAX_FETCH_ATTEMPTS + 1):
        request = urllib.request.Request(url, data=b"{}", headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code not in _RETRYABLE_HTTP_STATUSES or attempt == _MAX_FETCH_ATTEMPTS:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace").strip()
                except OSError:
                    pass
                raise RuntimeError(f"Controller rejected MintStorageCredentials with HTTP {exc.code}: {detail}") from exc
            time.sleep(backoff)
            backoff *= 2
            continue
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt == _MAX_FETCH_ATTEMPTS:
                raise RuntimeError(f"Failed to contact Iris controller for storage credentials: {exc}") from exc
            time.sleep(backoff)
            backoff *= 2
            continue

        access_key = payload.get("accessKeyId")
        secret_key = payload.get("secretAccessKey")
        expiration = payload.get("expiration")
        if not (
            isinstance(access_key, str)
            and access_key
            and isinstance(secret_key, str)
            and secret_key
            and isinstance(expiration, str)
            and expiration
        ):
            raise RuntimeError("Controller returned incomplete storage credentials payload")
        result: dict[str, object] = {
            "Version": 1,
            "AccessKeyId": access_key,
            "SecretAccessKey": secret_key,
            "Expiration": expiration,
        }
        session_token = payload.get("sessionToken")
        if isinstance(session_token, str) and session_token:
            result["SessionToken"] = session_token
        return result

    raise RuntimeError(f"Failed to obtain storage credentials: {last_error}")


def fetch_storage_credentials(
    *,
    controller_address: str,
    token_file: str | None = None,
    attempt_uid: str = "",
    cache_dir: Path | None = None,
    refresh_margin: int | None = None,
) -> dict[str, object]:
    """Return AWS ``credential_process`` JSON, using an ``flock``-guarded per-pod cache."""
    root = cache_dir if cache_dir is not None else _default_cache_dir()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = _safe_cache_key(attempt_uid or os.environ.get("IRIS_ATTEMPT_UID", ""))
    lock_path = root / f"{key}.lock"
    cache_path = root / f"{key}.json"

    lock_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        now = time.time()
        if cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                expires_epoch = float(cached["expires_epoch"])
                minted_epoch = float(cached.get("minted_epoch", 0.0))
                creds = cached["credentials"]
                if refresh_margin is not None:
                    effective_margin = float(refresh_margin)
                elif minted_epoch > 0.0 and expires_epoch > minted_epoch:
                    # Cap the default refresh margin to 1/3 of the lease lifetime for short test TTLs
                    # (e.g. 120s -> 40s margin, refreshing cleanly after half-TTL rotation).
                    effective_margin = min(float(DEFAULT_REFRESH_MARGIN), max(1.0, (expires_epoch - minted_epoch) / 3.0))
                else:
                    effective_margin = float(DEFAULT_REFRESH_MARGIN)
                if expires_epoch > now + effective_margin and isinstance(creds, dict):
                    return creds
            except (OSError, ValueError, KeyError, TypeError):
                pass

        token = _read_token(token_file)
        creds = _mint_from_controller(controller_address, token)
        minted_epoch = time.time()
        expires_epoch = _parse_expiration_epoch(str(creds["Expiration"]))
        tmp_path = root / f"{key}.{os.getpid()}.tmp"
        tmp_fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as handle:
                json.dump(
                    {"minted_epoch": minted_epoch, "expires_epoch": expires_epoch, "credentials": creds},
                    handle,
                )
            os.replace(tmp_path, cache_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return creds
    finally:
        os.close(lock_fd)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch Iris per-job S3 credentials for AWS credential_process.")
    parser.add_argument("--controller", default=os.environ.get("IRIS_CONTROLLER_ADDRESS", ""))
    parser.add_argument("--token-file", default=None)
    parser.add_argument("--attempt-uid", default=os.environ.get("IRIS_ATTEMPT_UID", ""))
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--refresh-margin", type=int, default=None)
    args = parser.parse_args(argv)
    if not args.controller:
        print("IRIS_CONTROLLER_ADDRESS or --controller is required", file=sys.stderr)
        return 1
    creds = fetch_storage_credentials(
        controller_address=args.controller,
        token_file=args.token_file,
        attempt_uid=args.attempt_uid,
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        refresh_margin=args.refresh_margin,
    )
    json.dump(creds, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
