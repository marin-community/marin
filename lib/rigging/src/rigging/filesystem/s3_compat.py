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
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import aiohttp
import fsspec
import s3fs
from aiobotocore.httpsession import AIOHTTPSession
from botocore.configloader import raw_config_parse
from botocore.credentials import ProcessProvider, SharedCredentialProvider
from botocore.exceptions import ConfigNotFound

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


def configure_coreweave_s3() -> None:
    """Configure ``s3://`` access using named CoreWeave credentials from rigging.

    For processes outside a CoreWeave cluster (a dev box, a dashboard) that read or write CW
    buckets. No-op when credentials are absent or an ``FSSPEC_S3`` block is already exported (a CW
    pod's runtime config wins).

    When credentials come from a ``credential_process`` entry in ``AWS_SHARED_CREDENTIALS_FILE``,
    only endpoint and addressing settings are configured so botocore's native refreshable chain
    handles rotations and session tokens instead of freezing static keys.
    """
    source = _resolve_s3_credential_source(StoreType.COREWEAVE)
    if source is None:
        return
    if isinstance(source, _ProcessS3Credentials):
        configure_fsspec_s3(s3_endpoint(StoreType.COREWEAVE))
        return
    configure_fsspec_s3(
        s3_endpoint(StoreType.COREWEAVE),
        key=source.access_key,
        secret=source.secret_key,
        token=source.session_token,
    )


def s3_credential_options() -> dict[str, str]:
    """Read a complete configured credential set or the named AWS secrets."""
    configured = fsspec.config.conf.get("s3") or {}
    if configured.get("key") and configured.get("secret"):
        return {name: configured[name] for name in ("key", "secret", "token") if configured.get(name)}
    access_key = get_secret("AWS_ACCESS_KEY_ID")
    secret_key = get_secret("AWS_SECRET_ACCESS_KEY")
    if access_key and secret_key:
        options = {"key": access_key, "secret": secret_key}
        if session_token := get_secret("AWS_SESSION_TOKEN"):
            options["token"] = session_token
        return options
    return {}


@dataclass(frozen=True)
class _StaticS3Credentials:
    """Explicit point-in-time S3 credentials."""

    access_key: str
    secret_key: str = field(repr=False)
    session_token: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class _ProcessS3Credentials:
    """A ``credential_process`` profile declared in ``AWS_SHARED_CREDENTIALS_FILE``."""

    credentials_file: str
    profile_name: str


def _aws_profile_name() -> str:
    return os.environ.get("AWS_DEFAULT_PROFILE") or os.environ.get("AWS_PROFILE") or "default"


def _resolve_s3_credential_source(store: StoreType) -> _StaticS3Credentials | _ProcessS3Credentials | None:
    config = store_config(store)
    store_key = get_secret(config.key_id_env)
    store_secret = get_secret(config.key_secret_env)
    if store_key and store_secret:
        # Attach AWS_SESSION_TOKEN only when it matches the same key pair
        # (e.g. `marin-cw-creds --format env` exports both CW_KEY_* and AWS_*).
        token = (
            get_secret("AWS_SESSION_TOKEN")
            if get_secret("AWS_ACCESS_KEY_ID") == store_key and get_secret("AWS_SECRET_ACCESS_KEY") == store_secret
            else None
        )
        return _StaticS3Credentials(access_key=store_key, secret_key=store_secret, session_token=token)

    aws_key = get_secret("AWS_ACCESS_KEY_ID")
    aws_secret = get_secret("AWS_SECRET_ACCESS_KEY")
    if aws_key and aws_secret:
        return _StaticS3Credentials(
            access_key=aws_key,
            secret_key=aws_secret,
            session_token=get_secret("AWS_SESSION_TOKEN"),
        )

    if filename := os.environ.get("AWS_SHARED_CREDENTIALS_FILE"):
        profile = _aws_profile_name()
        shared = SharedCredentialProvider(creds_filename=filename, profile_name=profile).load()
        if shared is not None:
            frozen = shared.get_frozen_credentials()
            if frozen.access_key and frozen.secret_key:
                return _StaticS3Credentials(
                    access_key=frozen.access_key,
                    secret_key=frozen.secret_key,
                    session_token=frozen.token,
                )
        try:
            profiles = raw_config_parse(filename)
        except ConfigNotFound:
            return None
        profile_config = profiles.get(profile)
        if profile_config and (profile_config.get("credential_process") or "").strip():
            return _ProcessS3Credentials(credentials_file=filename, profile_name=profile)
    return None


def _load_process_credentials(source: _ProcessS3Credentials) -> _StaticS3Credentials | None:
    try:
        profiles = raw_config_parse(source.credentials_file)
    except ConfigNotFound:
        return None
    credentials = ProcessProvider(
        profile_name=source.profile_name,
        load_config=lambda: {"profiles": profiles},
    ).load()
    if credentials is None:
        return None
    frozen = credentials.get_frozen_credentials()
    if frozen.access_key and frozen.secret_key:
        return _StaticS3Credentials(
            access_key=frozen.access_key,
            secret_key=frozen.secret_key,
            session_token=frozen.token,
        )
    return None


def _resolve_static_s3_credentials(store: StoreType) -> _StaticS3Credentials | None:
    source = _resolve_s3_credential_source(store)
    if source is None:
        return None
    if isinstance(source, _ProcessS3Credentials):
        return _load_process_credentials(source)
    return source


def s3_filesystem_credential_kwargs(store: StoreType) -> dict[str, Any] | None:
    """Return ``s3fs.S3FileSystem`` authentication kwargs for *store*, or ``None``.

    Static credential sources (store-named secrets, ``AWS_*`` env vars, or static
    keys in ``AWS_SHARED_CREDENTIALS_FILE``) return explicit ``key``/``secret``/``token``
    kwargs. A ``credential_process`` profile in ``AWS_SHARED_CREDENTIALS_FILE`` returns
    an isolated botocore profile/session config with ``key=secret=token=None`` so
    aiobotocore's ``AioProcessProvider`` refreshes credentials across rotations and
    preserves ``SessionToken``.
    """
    source = _resolve_s3_credential_source(store)
    if source is None:
        return None
    if isinstance(source, _ProcessS3Credentials):
        return {
            "key": None,
            "secret": None,
            "token": None,
            "profile": source.profile_name,
            "session_vars": {
                "credentials_file": (None, None, source.credentials_file, None),
                "config_file": (None, None, os.devnull, None),
            },
        }
    return {
        "key": source.access_key,
        "secret": source.secret_key,
        "token": source.session_token,
    }


def s3_credentials(store: StoreType) -> tuple[str, str] | None:
    """Resolve a store's key/secret pair, or return ``None`` when unavailable.

    Reads the secrets the backend's :class:`~rigging.filesystem.cluster_config.StoreConfig` names, then
    the generic ``AWS_ACCESS_KEY_ID`` / ``AWS_SECRET_ACCESS_KEY`` and the native
    ``AWS_SHARED_CREDENTIALS_FILE`` profile (both static keys and ``credential_process``).
    Callers that cannot proceed without credentials raise their own error, so a browser can list
    the buckets it *can* reach instead of failing on the first unconfigured backend.

    Raises:
        ValueError: if no cluster config declares *store* as an S3-compatible backend.
    """
    resolved = _resolve_static_s3_credentials(store)
    if resolved is None:
        return None
    return resolved.access_key, resolved.secret_key


def polars_s3_storage_options(url: str) -> dict[str, str]:
    """Return the declared store's credentials as Polars scan storage options.

    Polars' Rust object-store client authenticates only from its environment
    and the options passed to the scan, while Iris task pods deliver submitted
    storage keys as files and sidecars write ``credential_process`` profiles, so
    scans must supply the credentials explicitly here. Undeclared buckets,
    non-S3 URLs, and stores without available credentials yield ``{}``, leaving
    the ambient chain in charge.
    """
    if not url.startswith("s3://"):
        return {}
    spec = data_buckets().get(urlparse(url).netloc)
    if spec is None or spec.store not in (StoreType.R2, StoreType.COREWEAVE):
        return {}
    resolved = _resolve_static_s3_credentials(spec.store)
    if resolved is None:
        return {}
    options = {
        "aws_access_key_id": resolved.access_key,
        "aws_secret_access_key": resolved.secret_key,
    }
    if resolved.session_token:
        options["aws_session_token"] = resolved.session_token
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
