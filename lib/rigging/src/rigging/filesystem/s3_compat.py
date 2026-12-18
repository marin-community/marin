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
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any
from urllib.parse import urlparse

import aiohttp
import botocore.session
import fsspec
import s3fs
from aiobotocore.httpsession import AIOHTTPSession
from botocore.credentials import ProcessProvider, RefreshableCredentials, SharedCredentialProvider

from rigging.filesystem.cluster_config import StoreType, data_buckets, store_config
from rigging.filesystem.listing_cache import DEFAULT_LISTINGS_EXPIRY_TIME, configured_listing_cache_options
from rigging.secrets import AWS_CONFIG_FILE_ENV, AWS_SHARED_CREDENTIALS_FILE_ENV, CW_SESSION_TOKEN, get_secret

# Endpoint domains that reject path-style requests outright.
VIRTUAL_HOST_ONLY_S3_DOMAINS = ("cwobject.com", "cwlota.com")
_AWS_PROFILE_ENV = "AWS_PROFILE"
_DEFAULT_AWS_PROFILE = "default"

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
    endpoint: str, key: str | None = None, secret: str | None = None, token: str | None = None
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
        if not config.get("key") and not config.get("secret"):
            config.update(key=key, secret=secret)
            if token:
                config["token"] = token
    s3fs.S3FileSystem.clear_instance_cache()


def configure_coreweave_s3() -> None:
    """Configure ``s3://`` access using named CoreWeave credentials from rigging.

    For processes outside a CoreWeave cluster (a dev box, a dashboard) that read or write CW
    buckets. No-op when the keys are absent or an ``FSSPEC_S3`` block is already exported (a CW
    pod's runtime config wins). When credentials come from a ``credential_process`` profile,
    omits literal ``key``/``secret`` from ``fsspec.config.conf`` so ``s3fs`` reloads rotated
    keys before expiry.
    """
    auth_kwargs = s3_auth_kwargs(StoreType.COREWEAVE)
    if auth_kwargs is None:
        return
    configure_fsspec_s3(
        s3_endpoint(StoreType.COREWEAVE),
        key=auth_kwargs.get("key"),
        secret=auth_kwargs.get("secret"),
        token=auth_kwargs.get("token"),
    )


def s3_credential_options() -> dict[str, str]:
    """Return literal fsspec credentials, or an empty dict when a renewable profile owns them.

    A task with a CoreWeave ``credential_process`` profile also carries the launch key
    as file-mounted ``AWS_*`` secrets. Copying those into a client freezes the key the
    task started with, so the client dies when that key expires even though the profile
    has already rotated. The profile is the authoritative source: let the SDK reload it.
    """
    configured = fsspec.config.conf.get("s3") or {}
    if configured.get("key") and configured.get("secret"):
        return {name: configured[name] for name in ("key", "secret", "token") if configured.get(name)}
    explicit = _aws_credentials(os.environ.get) or _store_credentials(StoreType.COREWEAVE, os.environ.get)
    if explicit is not None:
        return _credentials_to_options(explicit)
    if isinstance(_profile_source(), _ProcessProfile):
        return {}
    return {
        option: value
        for option, name in (
            ("key", "AWS_ACCESS_KEY_ID"),
            ("secret", "AWS_SECRET_ACCESS_KEY"),
            ("token", "AWS_SESSION_TOKEN"),
        )
        if (value := get_secret(name))
    }


def _active_aws_profile() -> str:
    return os.environ.get(_AWS_PROFILE_ENV, _DEFAULT_AWS_PROFILE)


@dataclass(frozen=True)
class _S3Credentials:
    access_key: str
    secret_key: str = field(repr=False)
    token: str | None = field(default=None, repr=False)


def _store_credentials(store: StoreType, read: Callable[[str], str | None]) -> _S3Credentials | None:
    config = store_config(store)
    key = read(config.key_id_env)
    secret = read(config.key_secret_env)
    if key and secret:
        return _S3Credentials(key, secret, read(CW_SESSION_TOKEN) if store == StoreType.COREWEAVE else None)
    return None


def _aws_credentials(read: Callable[[str], str | None]) -> _S3Credentials | None:
    key = read("AWS_ACCESS_KEY_ID")
    secret = read("AWS_SECRET_ACCESS_KEY")
    if key and secret:
        return _S3Credentials(key, secret, read("AWS_SESSION_TOKEN"))
    return None


@dataclass
class _ProcessProfile:
    provider: ProcessProvider
    credentials: RefreshableCredentials | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def current(self) -> _S3Credentials:
        # Serialize the first helper call. Botocore locks subsequent refreshes.
        with self.lock:
            credentials = self.credentials
            if credentials is None:
                credentials = self.provider.load()
                if isinstance(credentials, RefreshableCredentials):
                    self.credentials = credentials
        frozen = credentials.get_frozen_credentials()
        if not frozen.access_key or not frozen.secret_key:
            raise ValueError("The credential process returned incomplete S3 credentials")
        return _S3Credentials(frozen.access_key, frozen.secret_key, frozen.token)


@lru_cache(maxsize=16)
def _process_profile(
    profile: str, command: str, _pid: int, _config_file: str | None, _shared_file: str | None
) -> _ProcessProfile:
    """Keep each process and AWS profile independent, including after a fork."""
    config = {"profiles": {profile: {"credential_process": command}}}
    return _ProcessProfile(ProcessProvider(profile_name=profile, load_config=lambda: config))


def _profile_source() -> _S3Credentials | _ProcessProfile | None:
    """Inspect the selected AWS profile without executing the credential process."""
    shared_file = os.environ.get(AWS_SHARED_CREDENTIALS_FILE_ENV)
    config_file = os.environ.get(AWS_CONFIG_FILE_ENV)
    if not shared_file and not config_file:
        return None
    profile = _active_aws_profile()
    if shared_file:
        credentials = SharedCredentialProvider(creds_filename=shared_file, profile_name=profile).load()
        if credentials is not None:
            frozen = credentials.get_frozen_credentials()
            if frozen.access_key and frozen.secret_key:
                return _S3Credentials(frozen.access_key, frozen.secret_key, frozen.token)
    config = botocore.session.Session().full_config
    if command := config.get("profiles", {}).get(profile, {}).get("credential_process"):
        return _process_profile(profile, command, os.getpid(), config_file, shared_file)
    return None


def _credentials_to_options(credentials: _S3Credentials) -> dict[str, str]:
    options = {"key": credentials.access_key, "secret": credentials.secret_key}
    if credentials.token:
        options["token"] = credentials.token
    return options


def _credential_source(store: StoreType) -> _S3Credentials | _ProcessProfile | None:
    """Prefer a renewable CoreWeave profile over the mounted launch key. Keep environment overrides.

    The launch key is also delivered as file-mounted ``AWS_*`` secrets for native clients.
    For CoreWeave those files are a snapshot of the same key the profile renews, so they
    must not outrank the profile; only an explicit environment override may.
    """
    if store == StoreType.COREWEAVE:
        override = _store_credentials(store, os.environ.get) or _aws_credentials(os.environ.get)
        if override:
            return override
        profile = _profile_source()
        if isinstance(profile, _ProcessProfile):
            return profile
        return _store_credentials(store, get_secret) or _aws_credentials(get_secret) or profile
    return (
        _store_credentials(store, os.environ.get)
        or _aws_credentials(os.environ.get)
        or _aws_credentials(get_secret)
        or _store_credentials(store, get_secret)
        or _profile_source()
    )


def s3_auth_kwargs(store: StoreType) -> dict[str, str] | None:
    """Return explicit s3fs credentials, an empty dict for SDK-managed auth, or None if unconfigured."""
    credentials = _credential_source(store)
    if credentials is None:
        return None
    if isinstance(credentials, _ProcessProfile):
        if store == StoreType.COREWEAVE:
            return {}
        credentials = credentials.current()
    return _credentials_to_options(credentials)


def _current_credentials(store: StoreType) -> _S3Credentials | None:
    if store == StoreType.COREWEAVE:
        source = _credential_source(store)
    else:
        source = _store_credentials(store, get_secret) or _aws_credentials(get_secret) or _profile_source()
    return source.current() if isinstance(source, _ProcessProfile) else source


def s3_credentials(store: StoreType) -> tuple[str, str] | None:
    """Resolve a current key pair for clients that require explicit credentials."""
    credentials = _current_credentials(store)
    return (credentials.access_key, credentials.secret_key) if credentials else None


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
    credentials = _current_credentials(spec.store)
    if credentials is None:
        return {}
    options = {"aws_access_key_id": credentials.access_key, "aws_secret_access_key": credentials.secret_key}
    if credentials.token:
        options["aws_session_token"] = credentials.token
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
