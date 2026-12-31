# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Query a cluster's finelog instance over a direct HTTP(S) URL or GCE internal IP.

When ``target.finelog_url`` is configured, requests connect directly to that base
URL (optionally authenticated with a static bearer token or short-lived Ed25519
JWTs). Otherwise GCE instance discovery resolves the VM's internal IP, which holds
while the monitored cluster's controller is down.
"""

import logging
import threading
import time
from collections.abc import Callable
from typing import Protocol

import httpx
import jwt
import pyarrow as pa
from config import FINELOG_PORT, ClusterTarget, FinelogAuth, StaticFinelogAuth
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import load_pem_private_key
from discovery import InstanceResolutionError, resolve_internal_ip
from errors import FinelogUnavailableError
from finelog.client.log_client import LogClient
from finelog.errors import StatsError
from finelog.types import is_retryable_error
from finelog_health import FinelogHealth, FinelogRole
from google.api_core.exceptions import GoogleAPIError
from google.api_core.retry import if_transient_error
from relay_health import RelaySenderStatus, relay_sender_statuses
from rigging.auth import BearerTokenInjector, StaticTokenProvider, TokenProvider
from segment_backlog import TableStorageStats

logger = logging.getLogger(__name__)

_LIST_RELAY_STATUS_PATH = "/finelog.stats.StatsService/ListRelayStatus"
_CONNECT_HEADERS = (("Connect-Protocol-Version", "1"), ("Content-Type", "application/json"))
_FINELOG_JWT_AUDIENCE = "finelog"
_FINELOG_JWT_TTL = 300
_FINELOG_JWT_REFRESH_MARGIN = 60


class Ed25519TokenProvider:
    """Mint and cache short-lived EdDSA JWTs accepted by Finelog Hub's jwt auth layer."""

    def __init__(self, private_key_pem: str, *, issuer: str = "grafana") -> None:
        try:
            key = load_pem_private_key(private_key_pem.encode("utf-8"), password=None)
        except (TypeError, ValueError) as err:
            raise ValueError("FINELOG_SIGNING_KEY must be a valid Ed25519 private key PEM") from err
        if not isinstance(key, Ed25519PrivateKey):
            raise ValueError("FINELOG_SIGNING_KEY must be an Ed25519 private key PEM")
        self._key = key
        self._issuer = issuer
        self._lock = threading.Lock()
        self._cached_token: str | None = None
        self._usable_until = 0.0

    def get_token(self) -> str:
        with self._lock:
            now_mono = time.monotonic()
            if self._cached_token is not None and now_mono < self._usable_until:
                return self._cached_token
            now_wall = int(time.time())
            claims = {
                "iss": self._issuer,
                "sub": self._issuer,
                "aud": _FINELOG_JWT_AUDIENCE,
                "iat": now_wall,
                "exp": now_wall + _FINELOG_JWT_TTL,
            }
            token = jwt.encode(claims, self._key, algorithm="EdDSA")
            self._cached_token = token
            self._usable_until = now_mono + _FINELOG_JWT_TTL - _FINELOG_JWT_REFRESH_MARGIN
            return token


def _token_provider_for(auth: FinelogAuth | None) -> TokenProvider | None:
    if auth is None:
        return None
    if isinstance(auth, StaticFinelogAuth):
        return StaticTokenProvider(auth.token)
    return Ed25519TokenProvider(auth.private_key_pem, issuer=auth.issuer)


class MetricSource(Protocol):
    """One cluster's queryable metric store."""

    @property
    def target(self) -> ClusterTarget: ...

    def query(self, sql: str, *, max_rows: int) -> pa.Table: ...

    def namespaces(self) -> frozenset[str]: ...

    def health(self) -> FinelogHealth: ...

    def relay_status(self) -> tuple[RelaySenderStatus, ...]: ...

    def table_segments(self) -> tuple[TableStorageStats, ...]: ...


class FinelogSource:
    """A query handle for one cluster's finelog.

    Connects directly to ``target.finelog_url`` when set; otherwise resolves the
    GCE VM's internal IP lazily and refreshes after a connection failure so a
    rebuilt VM's new IP is picked up without a restart.
    """

    def __init__(
        self,
        target: ClusterTarget,
        *,
        timeout_ms: int,
        auth: FinelogAuth | None = None,
    ) -> None:
        self._target = target
        self._static_url: str | None = target.finelog_url.rstrip("/") if target.finelog_url else None
        self._token_provider = _token_provider_for(auth)
        interceptors = (
            (BearerTokenInjector(self._token_provider, "authorization"),) if self._token_provider is not None else ()
        )
        self._client = LogClient.connect(
            self._static_url or f"finelog-{target.name}",
            resolver=self._resolve_address,
            timeout_ms=timeout_ms,
            interceptors=interceptors,
        )
        self._relay_http = httpx.Client(timeout=timeout_ms / 1000)
        self._relay_address: str | None = self._static_url
        self._relay_address_lock = threading.Lock()

    @property
    def target(self) -> ClusterTarget:
        return self._target

    def _resolve_address(self, _label: str) -> str:
        """Return the configured direct URL or http://<internal-ip>:<port> via GCE discovery."""
        if self._static_url is not None:
            return self._static_url
        ip = resolve_internal_ip(self._target.project, self._target.zone, self._target.instance_filter)
        logger.info("resolved finelog for %s to %s", self._target.name, ip)
        return f"http://{ip}:{FINELOG_PORT}"

    def query(self, sql: str, *, max_rows: int) -> pa.Table:
        """Run SQL, classifying discovery and transport failures as retryable."""
        return self._classifying_unavailability(lambda: self._client.query(sql, max_rows=max_rows))

    def _classifying_unavailability[T](self, call: Callable[[], T]) -> T:
        try:
            return call()
        except StatsError as err:
            cause = err.__cause__
            if isinstance(cause, Exception) and is_retryable_error(cause):
                raise FinelogUnavailableError(str(err)) from err
            raise
        except GoogleAPIError as err:
            if if_transient_error(err):
                raise FinelogUnavailableError(str(err)) from err
            raise
        except (InstanceResolutionError, OSError) as err:
            raise FinelogUnavailableError(str(err)) from err

    def namespaces(self) -> frozenset[str]:
        """Return the namespaces this deployment holds."""
        return frozenset(info.namespace for info in self._client.list_namespaces())

    def table_segments(self) -> tuple[TableStorageStats, ...]:
        """Return each table's storage statistics from one metadata RPC."""
        namespaces = self._classifying_unavailability(self._client.list_namespaces)
        return tuple(
            TableStorageStats(
                namespace=info.namespace,
                segment_count=info.segment_count,
                segment_count_by_level=tuple(info.segment_count_by_level),
                row_count=info.row_count,
                byte_size=info.byte_size,
            )
            for info in namespaces
        )

    def health(self) -> FinelogHealth:
        """Probe the query path and return a dashboard-safe health row."""
        started = time.monotonic()
        try:
            self.query('SELECT * FROM "log" LIMIT 1', max_rows=1)
        except StatsError as err:
            reported_error = err.__cause__ if isinstance(err, FinelogUnavailableError) else err
            assert isinstance(reported_error, Exception)
            logger.warning("finelog health query failed for %s: %s", self._target.name, reported_error)
            return FinelogHealth(
                cluster=self._target.name,
                server=f"finelog-{self._target.name}",
                role=FinelogRole.HUB,
                responsive=False,
                ready=0,
                desired=1,
                latency_ms=None,
                error_class=type(reported_error).__name__,
                error=str(reported_error),
            )
        return FinelogHealth(
            cluster=self._target.name,
            server=f"finelog-{self._target.name}",
            role=FinelogRole.HUB,
            responsive=True,
            ready=1,
            desired=1,
            latency_ms=round((time.monotonic() - started) * 1000),
            error_class="",
            error="",
        )

    def relay_status(self) -> tuple[RelaySenderStatus, ...]:
        # Grafana is deployed from an independent lockfile, so this wire call cannot
        # depend on a LogClient method released from the same repository revision.
        address = self._relay_server_address()
        headers = dict(_CONNECT_HEADERS)
        if self._token_provider is not None:
            token = self._token_provider.get_token()
            if token:
                headers["Authorization"] = f"Bearer {token}"
        try:
            response = self._relay_http.post(f"{address}{_LIST_RELAY_STATUS_PATH}", headers=headers, json={})
            response.raise_for_status()
        except httpx.TransportError:
            if self._static_url is None:
                with self._relay_address_lock:
                    self._relay_address = None
            raise
        return relay_sender_statuses(response.json())

    def _relay_server_address(self) -> str:
        if self._static_url is not None:
            return self._static_url
        with self._relay_address_lock:
            if self._relay_address is None:
                self._relay_address = self._resolve_address(self._target.name)
            return self._relay_address
