# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fsspec/boto setup for S3-compatible object stores: credentials, endpoints, and
request bounds.

CoreWeave AI Object Storage (and R2) speak the S3 protocol but need three things plain AWS
environment variables cannot fully express together: a custom endpoint, virtual-hosted
addressing, and region-less signing. Their connections also need finite request bounds so a
wedged object-store call can fail into the task retry path.

Two ways to apply that setup, for two different callers:

* :func:`configure_fsspec_s3` / :func:`configure_coreweave_s3` configure endpoint
  variables and the ``FSSPEC_S3`` block. Explicit credentials stay in fsspec's
  in-memory configuration. One endpoint per process suits a task pinned to one cluster.
* :func:`s3_credentials` and :func:`s3_endpoint` resolve one backend's settings without touching
  the environment, so a single process can hold connections to several backends at once. This is
  what :mod:`rigging.filesystem.buckets` builds per-bucket filesystems from.

Endpoints and credential variables are not hardcoded here: each backend declares them under
``data.stores`` in its cluster config (``config/*.yaml``), read through
:func:`rigging.filesystem.cluster_config.store_config`. For Marin that means ``CW_KEY_ID`` / ``CW_KEY_SECRET``
for CoreWeave and ``R2_KEY_ID`` / ``R2_KEY_SECRET`` for R2, each falling back to the generic
``AWS_ACCESS_KEY_ID`` / ``AWS_SECRET_ACCESS_KEY`` pair. A process talking to both backends at
once must use the namespaced pairs, since the two have distinct keys.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from urllib.parse import urlparse

import aiohttp
import fsspec
import s3fs
from aiobotocore.httpsession import AIOHTTPSession
from botocore.credentials import SharedCredentialProvider

from rigging.cw_oidc import DEFAULT_K8S_AUTH_MOUNT, DEFAULT_OPENBAO_ADDR, mint_cw_s3_via_openbao
from rigging.filesystem.cluster_config import StoreType, data_buckets, store_config
from rigging.filesystem.listing_cache import DEFAULT_LISTINGS_EXPIRY_TIME, configured_listing_cache_options
from rigging.secrets import get_secret

# Endpoint domains that reject path-style requests outright.
VIRTUAL_HOST_ONLY_S3_DOMAINS = ("cwobject.com", "cwlota.com")

_S3_CONNECT_TIMEOUT = 30
_S3_READ_TIMEOUT = 120
S3_RETRY_MAX_ATTEMPTS = 5

# botocore's default pool of 10 serializes any caller fanning listing or transfer
# threads over one filesystem. Connections are created on demand, so a high cap
# costs nothing when idle.
_S3_MAX_POOL_CONNECTIONS = 128
# Whole-request ceiling. It spans pool wait, connect, body upload, and response
# download, so it bounds every S3 request rather than only a stalled one: a
# genuine transfer slower than 600s now fails and is retried from byte zero, up
# to S3_RETRY_MAX_ATTEMPTS times. 600 leaves ample headroom for the largest
# request we issue (a 50 MiB multipart part needs ~90 KiB/s to fit), while still
# failing a wedged request inside a shard's useful lifetime. Single-object reads
# of many GB through this filesystem are the case to re-check if this bites.
_S3_TOTAL_TIMEOUT = 600


class TotalDeadlineAIOHTTPSession(AIOHTTPSession):
    """aiobotocore HTTP session that also bounds the request as a whole.

    aiobotocore builds ``ClientTimeout(sock_connect=..., sock_read=...)`` and
    never sets ``total``. botocore sends ``Expect: 100-continue`` on
    ``UploadPart``, so aiohttp waits for the interim response before it writes
    the body. None of the scalar bounds covers that wait: ``sock_read`` cannot
    arm because no read is in flight. A peer that withholds ``100 Continue``
    therefore leaves no timer scheduled at all -- the loop parks in
    ``epoll_wait(timeout=-1)`` and the fsspec caller polls forever, with the
    body still unsent (#6719). ``total`` is the only bound that ends it.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # aiobotocore annotates the ``timeout`` constructor parameter as a scalar
        # but stores the assembled ClientTimeout in the same attribute.
        # pyrefly: ignore[bad-assignment]
        self._timeout = aiohttp.ClientTimeout(
            sock_connect=self._timeout.sock_connect,
            sock_read=self._timeout.sock_read,
            total=_S3_TOTAL_TIMEOUT,
        )


def s3_request_bounds_config_kwargs() -> dict[str, Any]:
    """Return finite botocore timeouts and retries for fsspec S3 filesystems.

    s3fs/aiobotocore otherwise permit upload requests to wait indefinitely when a
    connection wedges. Finite bounds turn that stall into an error handled by the
    task retry path (#6487).

    JSON-safe by construction: this feeds the ``FSSPEC_S3`` environment block the
    Iris controller exports to every task. Callers building a filesystem in
    Python want :func:`s3_python_config_kwargs` instead.
    """
    return {
        "connect_timeout": _S3_CONNECT_TIMEOUT,
        "read_timeout": _S3_READ_TIMEOUT,
        "retries": {"max_attempts": S3_RETRY_MAX_ATTEMPTS, "mode": "standard"},
        "max_pool_connections": _S3_MAX_POOL_CONNECTIONS,
    }


def s3_python_config_kwargs() -> dict[str, Any]:
    """Return :func:`s3_request_bounds_config_kwargs` plus the whole-request deadline.

    For callers that build a filesystem in Python and can therefore pass a class.
    Not JSON-serializable, so it must not reach the ``FSSPEC_S3`` env block.
    """
    return {
        **s3_request_bounds_config_kwargs(),
        "http_session_cls": TotalDeadlineAIOHTTPSession,
    }


def needs_virtual_host_addressing(endpoint_url: str) -> bool:
    """True when *endpoint_url* is served by a domain that only accepts virtual-hosted requests."""
    hostname = urlparse(endpoint_url).hostname or ""
    return any(hostname == domain or hostname.endswith("." + domain) for domain in VIRTUAL_HOST_ONLY_S3_DOMAINS)


def fsspec_s3_conf(endpoint: str) -> dict:
    """The ``FSSPEC_S3`` config block for *endpoint*: virtual-hosted addressing where the domain
    demands it, region-less ("auto") signing, finite request bounds, and fresh listings.

    Non-AWS S3-compatible endpoints (R2, CoreWeave Object Storage) don't honor the AWS region
    scheme; signing with the wrong region surfaces as 400 Bad Request. "auto" tells boto3 to skip
    region validation and let the endpoint route the request itself.
    """
    config_kwargs = s3_request_bounds_config_kwargs()
    if needs_virtual_host_addressing(endpoint):
        config_kwargs["s3"] = {"addressing_style": "virtual"}
    return {
        "endpoint_url": endpoint,
        "client_kwargs": {"region_name": "auto"},
        "config_kwargs": config_kwargs,
        "listings_expiry_time": DEFAULT_LISTINGS_EXPIRY_TIME,
    }


def configure_fsspec_s3(
    endpoint: str,
    key: str | None = None,
    secret: str | None = None,
    token: str | None = None,
) -> None:
    """Point ``s3://`` access (fsspec and boto alike) at an S3-compatible *endpoint*.

    Sets endpoint variables and ``FSSPEC_S3`` without overwriting existing
    settings. Credentials stay in memory.
    """
    os.environ.setdefault("AWS_ENDPOINT_URL", endpoint)
    os.environ.setdefault("AWS_REGION", "auto")
    os.environ.setdefault("AWS_DEFAULT_REGION", "auto")

    if "FSSPEC_S3" not in os.environ:
        conf = fsspec_s3_conf(endpoint)
        configured_cache = configured_listing_cache_options(("s3", "s3a"))
        if configured_cache:
            conf.pop("listings_expiry_time")
            conf.update(configured_cache)
        os.environ["FSSPEC_S3"] = json.dumps(conf)

    # Flush fsspec/s3fs cached instances so they pick up the new config.
    fsspec.config.set_conf_env(fsspec.config.conf)
    if key and secret:
        config = fsspec.config.conf.setdefault("s3", {})
        config.setdefault("key", key)
        config.setdefault("secret", secret)
        if token:
            config.setdefault("token", token)
    s3fs.S3FileSystem.clear_instance_cache()


_CW_OIDC_ROLE_ENV = "CW_OIDC_ROLE"
_CW_OIDC_K8S_ROLE_ENV = "CW_OIDC_K8S_ROLE"
_CW_OIDC_K8S_MOUNT_ENV = "CW_OIDC_K8S_MOUNT"
_CW_OIDC_REFRESH_MARGIN = 300.0


@dataclass(frozen=True)
class S3Credentials:
    """Resolved S3 access key pair plus optional STS/OIDC session token."""

    key: str
    secret: str = field(repr=False)
    token: str | None = field(default=None, repr=False)

    def fsspec_options(self) -> dict[str, str]:
        options = {"key": self.key, "secret": self.secret}
        if self.token:
            options["token"] = self.token
        return options


@dataclass(frozen=True)
class _CachedOidcCredentials:
    credentials: S3Credentials
    refresh_at: float


class _OidcCredentialCache:
    """Process-scoped OIDC credential cache keyed by OpenBao role configuration."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str | None, str, str], _CachedOidcCredentials] = {}

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def get(self, cache_key: tuple[str, str | None, str, str], now_monotonic: float) -> S3Credentials | None:
        with self._lock:
            cached = self._entries.get(cache_key)
            if cached is not None and now_monotonic < cached.refresh_at:
                return cached.credentials
            return None

    def put(self, cache_key: tuple[str, str | None, str, str], entry: _CachedOidcCredentials) -> None:
        with self._lock:
            self._entries[cache_key] = entry


class _S3RotationTracker:
    """Evicts stale ``s3fs.S3FileSystem`` instances when a rotating source swaps keys."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_keys: dict[str, str] = {}

    def clear(self) -> None:
        with self._lock:
            self._last_keys.clear()

    def record(self, source: str, current_key: str) -> None:
        with self._lock:
            previous_key = self._last_keys.get(source)
            self._last_keys[source] = current_key
        if previous_key is None or previous_key == current_key:
            return
        cache = getattr(s3fs.S3FileSystem, "_cache", None)
        if not isinstance(cache, dict):
            return
        stale_tokens = [
            token for token, fs in list(cache.items()) if isinstance(fs, s3fs.S3FileSystem) and fs.key == previous_key
        ]
        for token in stale_tokens:
            cache.pop(token, None)


_OIDC_CACHE = _OidcCredentialCache()
_ROTATION_TRACKER = _S3RotationTracker()


def reset_s3_credential_caches() -> None:
    """Clear in-process OIDC and rotation caches (for tests)."""
    _OIDC_CACHE.clear()
    _ROTATION_TRACKER.clear()


def _static_store_credentials(store: StoreType) -> S3Credentials | None:
    config = store_config(store)
    key = get_secret(config.key_id_env) or get_secret("AWS_ACCESS_KEY_ID")
    secret = get_secret(config.key_secret_env) or get_secret("AWS_SECRET_ACCESS_KEY")
    if key and secret:
        return S3Credentials(key=key, secret=secret, token=get_secret("AWS_SESSION_TOKEN") or None)
    return None


def _shared_file_credentials() -> S3Credentials | None:
    filename = os.environ.get("AWS_SHARED_CREDENTIALS_FILE")
    if not filename:
        return None
    profile = os.environ.get("AWS_PROFILE", "default")
    credentials = SharedCredentialProvider(
        creds_filename=filename,
        profile_name=profile,
    ).load()
    if credentials is None:
        return None
    frozen = credentials.get_frozen_credentials()
    if not frozen.access_key or not frozen.secret_key:
        return None
    _ROTATION_TRACKER.record(f"shared_file:{filename}:{profile}", frozen.access_key)
    return S3Credentials(key=frozen.access_key, secret=frozen.secret_key, token=frozen.token or None)


def _oidc_coreweave_credentials() -> S3Credentials | None:
    oidc_role = (os.environ.get(_CW_OIDC_ROLE_ENV) or "").strip()
    if not oidc_role:
        return None
    k8s_role = (os.environ.get(_CW_OIDC_K8S_ROLE_ENV) or "").strip() or None
    k8s_mount = (os.environ.get(_CW_OIDC_K8S_MOUNT_ENV) or "").strip() or DEFAULT_K8S_AUTH_MOUNT
    bao_addr = (os.environ.get("BAO_ADDR") or DEFAULT_OPENBAO_ADDR).strip()
    cache_key = (oidc_role, k8s_role, k8s_mount, bao_addr)

    if cached := _OIDC_CACHE.get(cache_key, time.monotonic()):
        return cached

    minted = mint_cw_s3_via_openbao(
        oidc_role,
        bao_addr=bao_addr,
        k8s_role=k8s_role,
        k8s_mount=k8s_mount,
    )
    resolved = S3Credentials(
        key=minted.access_key_id,
        secret=minted.secret_access_key,
        token=minted.session_token,
    )
    expiration_timestamp = datetime.fromisoformat(minted.expiration.replace("Z", "+00:00")).timestamp()
    ttl = max(0.0, expiration_timestamp - time.time())
    refresh_at = time.monotonic() + max(0.0, ttl - _CW_OIDC_REFRESH_MARGIN)

    _OIDC_CACHE.put(cache_key, _CachedOidcCredentials(credentials=resolved, refresh_at=refresh_at))
    _ROTATION_TRACKER.record(f"cw_oidc:{oidc_role}", resolved.key)
    return resolved


def configure_coreweave_s3() -> None:
    """Configure ``s3://`` access using named CoreWeave credentials from rigging.

    For processes outside a CoreWeave cluster (a dev box, a dashboard) that read or write CW
    buckets. Static keys are installed into fsspec's in-memory config; rotating sources
    (``AWS_SHARED_CREDENTIALS_FILE`` and ``CW_OIDC_ROLE``) configure only the endpoint so
    each filesystem lookup picks up refreshed credentials instead of pinning startup keys.
    """
    static = _static_store_credentials(StoreType.COREWEAVE)
    if static is not None:
        configure_fsspec_s3(s3_endpoint(StoreType.COREWEAVE), key=static.key, secret=static.secret, token=static.token)
        return
    if _shared_file_credentials() is not None or (os.environ.get(_CW_OIDC_ROLE_ENV) or "").strip():
        configure_fsspec_s3(s3_endpoint(StoreType.COREWEAVE))


def s3_credential_options() -> dict[str, str]:
    """Read configured static S3 keys, ambient AWS secrets, rotating shared file, or CW OIDC."""
    configured = fsspec.config.conf.get("s3") or {}
    if configured.get("key") and configured.get("secret"):
        return {name: configured[name] for name in ("key", "secret", "token") if configured.get(name)}
    env_options = {
        option: value
        for option, name in (
            ("key", "AWS_ACCESS_KEY_ID"),
            ("secret", "AWS_SECRET_ACCESS_KEY"),
            ("token", "AWS_SESSION_TOKEN"),
        )
        if (value := get_secret(name))
    }
    if env_options.get("key") and env_options.get("secret"):
        return env_options
    if shared := _shared_file_credentials():
        return shared.fsspec_options()
    if oidc := _oidc_coreweave_credentials():
        return oidc.fsspec_options()
    return env_options


def resolve_s3_credentials(store: StoreType) -> S3Credentials | None:
    """Resolve a store's current credentials including any session token, or ``None``.

    Reads static store/AWS secrets first, then the rotating ``AWS_SHARED_CREDENTIALS_FILE``
    profile, and finally OpenBao OIDC (``CW_OIDC_ROLE``) for CoreWeave.
    """
    if static := _static_store_credentials(store):
        return static
    if shared := _shared_file_credentials():
        return shared
    if store is StoreType.COREWEAVE:
        return _oidc_coreweave_credentials()
    return None


def s3_credentials(store: StoreType) -> tuple[str, str] | None:
    """Resolve a store's key/secret pair, or return ``None`` when unavailable.

    Reads the secrets the backend's :class:`~rigging.filesystem.cluster_config.StoreConfig` names, then
    the generic ``AWS_ACCESS_KEY_ID`` / ``AWS_SECRET_ACCESS_KEY``, the rotating
    ``AWS_SHARED_CREDENTIALS_FILE`` profile, and ``CW_OIDC_ROLE`` for CoreWeave.

    Raises:
        ValueError: if no cluster config declares *store* as an S3-compatible backend.
    """
    resolved = resolve_s3_credentials(store)
    if resolved is None:
        return None
    return resolved.key, resolved.secret


def polars_s3_storage_options(url: str) -> dict[str, str]:
    """Return the declared store's credentials as Polars scan storage options.

    Polars' Rust object-store client authenticates only from its environment
    and the options passed to the scan, while Iris task pods deliver submitted
    storage keys as files, so scans must supply the pair explicitly here.
    Undeclared buckets, non-S3 URLs, and stores without available credentials
    yield ``{}``, leaving the ambient chain in charge.
    """
    if not url.startswith("s3://"):
        return {}
    spec = data_buckets().get(urlparse(url).netloc)
    if spec is None or spec.store not in (StoreType.R2, StoreType.COREWEAVE):
        return {}
    resolved = resolve_s3_credentials(spec.store)
    if resolved is None:
        return {}
    options = {"aws_access_key_id": resolved.key, "aws_secret_access_key": resolved.secret}
    if resolved.token:
        options["aws_session_token"] = resolved.token
    return options


def s3_endpoint(store: StoreType) -> str:
    """The endpoint URL for *store*: its config's override variable if set, else the configured
    default.

    Raises:
        ValueError: if no cluster config declares *store* as an S3-compatible backend.
    """
    config = store_config(store)
    return os.environ.get(config.endpoint_env) or config.endpoint


def credentials_hint(store: StoreType) -> str:
    """Name the secrets needed to authenticate to *store*."""
    config = store_config(store)
    return f"provide {config.key_id_env} and {config.key_secret_env} secrets (or the generic AWS_* pair)"
