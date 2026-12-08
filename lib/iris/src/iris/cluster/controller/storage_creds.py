# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-job CoreWeave S3 credential brokering, rotation, and federation sync.

Architecture:
- Hub / broker-owning controller (:class:`BrokerStorageCredentials`):
  Mints and caches one unique short-lived CoreWeave S3 keypair per active
  non-sandbox ``root_job_id`` via OpenBao + CoreWeave WIF. Different root jobs
  never share S3 credentials; child jobs stay inside their root job's trust
  boundary. Leases rotate proactively at half-TTL (30 minutes for a 1-hour TTL)
  and retry every 30s on transient failures while the previous lease remains
  valid.
- Federation handoff & sync:
  The hub attaches the initial lease to ``FederationHandoff.storage_credentials``
  and pushes rotated leases (and drops finished jobs) for each peer's own
  active root jobs via ``FederationSyncRequest.storage_credentials``. Spokes
  never request arbitrary ``(user, role)`` mints from the hub.
- Execution spoke (:class:`FederatedStorageCredentials`):
  Stores per-root-job leases received from its trusted federation parent in
  memory only (never persisted to SQLite or pod Secrets).
- Task pull (:func:`mint_storage_credentials`):
  Task pods pull fresh credentials on demand using their spoke-signed,
  attempt-bound ``IRIS_TASK_TOKEN``. The spoke verifies live ``ControllerDB``
  state (job exists, non-terminal, non-sandbox, owner matches, attempt active)
  and returns strictly that job's root lease.
"""

import logging
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from connectrpc.code import Code
from connectrpc.errors import ConnectError
from rigging.cw_oidc import (
    DEFAULT_K8S_SA_TOKEN_PATH,
    TemporaryS3Credentials,
    k8s_login_openbao_lease,
    mint_cw_s3_via_openbao,
)
from rigging.secrets import COREWEAVE_SECRET_NAMES
from rigging.server_auth import VerifiedIdentity, require_identity
from rigging.timing import Duration, Timestamp

from iris.cluster.config import OPENBAO_SA_TOKEN_PATH, StorageCredentialsBrokerConfig
from iris.cluster.controller import reads
from iris.cluster.controller.auth import ADMIN_ROLE, DEFAULT_USER_ROLE, TASK_ROLE, ControllerAuth
from iris.cluster.controller.db import ControllerDB
from iris.cluster.types import TERMINAL_JOB_STATES, JobName
from iris.rpc import controller_pb2, job_pb2

logger = logging.getLogger(__name__)

_PERMITTED_ROLES = frozenset({ADMIN_ROLE, DEFAULT_USER_ROLE, TASK_ROLE})
# Minimum wait between failed refresh retries while the existing lease is unexpired.
_REFRESH_FAILURE_RETRY_DELAY = Duration.from_seconds(30)
_DEFAULT_OPENBAO_TOKEN_REFRESH = Duration.from_seconds(300)
_MIN_OPENBAO_TOKEN_REFRESH = Duration.from_seconds(30)
_BACKGROUND_REFRESH_WORKERS = 4
_EPOCH_ZERO = Timestamp.from_ms(0)


@dataclass
class _InflightMint:
    """Single-flight coordination state for one root job's in-progress mint."""

    done: threading.Event
    creds: TemporaryS3Credentials | None = None
    error: ConnectError | None = None


class StorageCredentialMinter(Protocol):
    """Callable matching :func:`rigging.cw_oidc.mint_cw_s3_via_openbao`."""

    def __call__(
        self,
        *,
        oidc_role: str,
        bao_addr: str,
        k8s_role: str,
        k8s_mount: str,
        cw_endpoint: str,
        cw_org_id: str,
        duration_seconds: int,
        sa_token_path: Path | None = None,
    ) -> TemporaryS3Credentials: ...


class StorageCredentialsProvider(Protocol):
    """Controller-side per-job storage credentials provider (hub broker or spoke cache)."""

    def has_local_broker(self) -> bool:
        """Return True when this controller can mint directly from OpenBao."""
        ...

    def credentials_for_job(self, root_job_id: str, *, user_id: str) -> TemporaryS3Credentials | None:
        """Return active credentials for ``root_job_id``, or None if unavailable."""
        ...

    def credentials_for_user(
        self,
        user_id: str,
        *,
        duration_seconds: int = 0,
    ) -> TemporaryS3Credentials | None:
        """Mint fresh unshared credentials for an authenticated CLI/user caller, or None."""
        ...

    def prepare_handoff_request(
        self,
        request: controller_pb2.Controller.LaunchJobRequest,
        *,
        root_job_id: str,
        user_id: str,
    ) -> None:
        """Strip caller storage keys from ``request`` and attach an initial lease for non-sandbox jobs."""
        ...

    def federation_bundle_for_jobs(
        self,
        jobs: Sequence[tuple[str, str]],
    ) -> controller_pb2.Controller.FederationStorageCredentials | None:
        """Build a per-peer bundle containing leases strictly for ``jobs`` (``(root_job_id, user_id)``)."""
        ...

    def register_handoff_lease(
        self,
        source_peer_id: str,
        root_job_id: str,
        lease: controller_pb2.Controller.StorageCredentialsLease,
    ) -> bool:
        """Record an initial per-job lease received on ``FederationHandoff``.

        Returns True when the lease is accepted into cache, or False when rejected
        (expired, malformed, or unsupported by this provider).
        """
        ...

    def receive_federated(
        self,
        source_peer_id: str,
        bundle: controller_pb2.Controller.FederationStorageCredentials,
    ) -> None:
        """Replace active per-job leases received from ``source_peer_id`` on ``FederationSync``."""
        ...

    def close(self) -> None:
        """Release any background resources owned by this provider."""
        ...


@dataclass(frozen=True, slots=True)
class _CachedLease:
    """In-memory cached lease for one root job."""

    creds: TemporaryS3Credentials
    oidc_role: str
    minted_at: Timestamp
    expires_at: Timestamp
    rotate_at: Timestamp
    retry_after: Timestamp = _EPOCH_ZERO


def parse_expiration(expiration: str) -> Timestamp | None:
    """Parse an RFC 3339 / ISO-8601 expiration timestamp to :class:`Timestamp`."""
    if not expiration:
        return None
    try:
        parsed = datetime.fromisoformat(expiration.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return Timestamp.from_seconds(parsed.timestamp())


def resolve_oidc_role(broker: StorageCredentialsBrokerConfig, user_id: str) -> str:
    """Resolve the OpenBao OIDC role for ``user_id``, checking explicit overrides first."""
    return broker.user_oidc_roles.get(user_id) or broker.default_oidc_role


def strip_storage_credentials(environment: job_pb2.EnvironmentConfig) -> None:
    """Remove caller-supplied CoreWeave S3 credential keys from ``secrets`` and ``env_vars``."""
    for name in COREWEAVE_SECRET_NAMES:
        environment.secrets.pop(name, None)
        environment.env_vars.pop(name, None)


def _lease_to_proto(creds: TemporaryS3Credentials) -> controller_pb2.Controller.StorageCredentialsLease:
    return controller_pb2.Controller.StorageCredentialsLease(
        access_key_id=creds.access_key_id,
        secret_access_key=creds.secret_access_key,
        expiration=creds.expiration,
        session_token=creds.session_token or "",
    )


def _lease_from_proto(
    proto: controller_pb2.Controller.StorageCredentialsLease,
    *,
    now: Timestamp,
    context: str,
) -> _CachedLease | None:
    if not proto.access_key_id or not proto.secret_access_key:
        return None
    expires_at = parse_expiration(proto.expiration)
    if expires_at is None:
        logger.warning("Ignoring federated storage credential lease for %s with unparseable expiration", context)
        return None
    if now >= expires_at:
        return None
    creds = TemporaryS3Credentials(
        access_key_id=proto.access_key_id,
        secret_access_key=proto.secret_access_key,
        expiration=proto.expiration,
        session_token=proto.session_token or None,
    )
    return _CachedLease(
        creds=creds,
        oidc_role="",
        minted_at=now,
        expires_at=expires_at,
        rotate_at=expires_at,
    )


class BrokerStorageCredentials:
    """Hub/local broker minting unique, auto-rotating leases per ``root_job_id``.

    Uses per-job single-flight deduplication, caches the OpenBao Kubernetes-auth
    client token across mints, and executes half-TTL / cold-cache federation
    rotations on a bounded background pool so ``FederationSync`` never blocks on
    OpenBao or CoreWeave HTTP round trips.
    """

    def __init__(
        self,
        *,
        broker: StorageCredentialsBrokerConfig,
        minter: StorageCredentialMinter = mint_cw_s3_via_openbao,
        clock: Callable[[], Timestamp] = Timestamp.now,
    ) -> None:
        if not broker.openbao_addr or not broker.k8s_auth_role:
            raise ValueError("BrokerStorageCredentials requires openbao_addr and k8s_auth_role")
        self._broker = broker
        self._minter = minter
        self._clock = clock
        self._lock = threading.Lock()
        self._leases: dict[str, _CachedLease] = {}
        self._inflight: dict[str, _InflightMint] = {}
        self._failed_initial_retry_after: dict[str, Timestamp] = {}
        self._bg_threads: dict[str, threading.Thread] = {}
        self._bg_semaphore = threading.BoundedSemaphore(_BACKGROUND_REFRESH_WORKERS)
        self._closed = False
        self._bao_token_lock = threading.Lock()
        self._bao_token: str | None = None
        self._bao_token_refresh_at: Timestamp = _EPOCH_ZERO

    def close(self) -> None:
        """Stop scheduling new background rotations and join any in-flight workers."""
        with self._lock:
            self._closed = True
            threads = list(self._bg_threads.values())
        for thread in threads:
            thread.join(timeout=2.0)

    def flush_refreshes(self, timeout: float = 10.0) -> None:
        """Wait for all currently queued background rotation tasks to finish."""
        with self._lock:
            threads = list(self._bg_threads.values())
        for thread in threads:
            thread.join(timeout=timeout)

    def has_local_broker(self) -> bool:
        return True

    def _get_openbao_token(self, *, sa_token_path: Path, force_refresh: bool = False) -> str:
        with self._bao_token_lock:
            now = self._clock()
            if not force_refresh and self._bao_token is not None and now < self._bao_token_refresh_at:
                return self._bao_token
            client_token, lease_duration = k8s_login_openbao_lease(
                self._broker.k8s_auth_role,
                bao_addr=self._broker.openbao_addr,
                mount=self._broker.k8s_auth_mount,
                sa_token_path=sa_token_path,
            )
            refresh_delay = (
                Duration.from_seconds(max(_MIN_OPENBAO_TOKEN_REFRESH.to_seconds(), lease_duration // 2))
                if lease_duration > 0
                else _DEFAULT_OPENBAO_TOKEN_REFRESH
            )
            self._bao_token = client_token
            self._bao_token_refresh_at = self._clock().add(refresh_delay)
            return client_token

    def _mint_direct(self, *, oidc_role: str, duration_seconds: int) -> TemporaryS3Credentials:
        sa_token_path = OPENBAO_SA_TOKEN_PATH if self._broker.k8s_auth_audience else DEFAULT_K8S_SA_TOKEN_PATH
        try:
            if self._minter is mint_cw_s3_via_openbao:
                bao_token = self._get_openbao_token(sa_token_path=sa_token_path)
                try:
                    return mint_cw_s3_via_openbao(
                        oidc_role=oidc_role,
                        bao_addr=self._broker.openbao_addr,
                        bao_token=bao_token,
                        k8s_role=self._broker.k8s_auth_role,
                        k8s_mount=self._broker.k8s_auth_mount,
                        sa_token_path=sa_token_path,
                        cw_endpoint=self._broker.cw_object_endpoint,
                        cw_org_id=self._broker.cw_org_id,
                        duration_seconds=duration_seconds,
                    )
                except RuntimeError as exc:
                    if "HTTP 401" not in str(exc) and "HTTP 403" not in str(exc):
                        raise
                    refreshed_token = self._get_openbao_token(sa_token_path=sa_token_path, force_refresh=True)
                    return mint_cw_s3_via_openbao(
                        oidc_role=oidc_role,
                        bao_addr=self._broker.openbao_addr,
                        bao_token=refreshed_token,
                        k8s_role=self._broker.k8s_auth_role,
                        k8s_mount=self._broker.k8s_auth_mount,
                        sa_token_path=sa_token_path,
                        cw_endpoint=self._broker.cw_object_endpoint,
                        cw_org_id=self._broker.cw_org_id,
                        duration_seconds=duration_seconds,
                    )
            return self._minter(
                oidc_role=oidc_role,
                bao_addr=self._broker.openbao_addr,
                k8s_role=self._broker.k8s_auth_role,
                k8s_mount=self._broker.k8s_auth_mount,
                sa_token_path=sa_token_path,
                cw_endpoint=self._broker.cw_object_endpoint,
                cw_org_id=self._broker.cw_org_id,
                duration_seconds=duration_seconds,
            )
        except Exception as exc:
            logger.exception("Failed to mint CoreWeave S3 credentials for oidc_role=%s", oidc_role)
            raise ConnectError(Code.UNAVAILABLE, f"Failed to mint storage credentials: {exc}") from exc

    def _get_or_rotate_job_lease(self, root_job_id: str, *, oidc_role: str, user_id: str) -> TemporaryS3Credentials:
        now = self._clock()
        inflight: _InflightMint | None = None
        is_leader = False
        with self._lock:
            cached = self._leases.get(root_job_id)
            if cached is not None and cached.oidc_role == oidc_role:
                if now < cached.rotate_at and now < cached.expires_at:
                    return cached.creds
                if now < cached.expires_at and now < cached.retry_after:
                    return cached.creds
            existing_flight = self._inflight.get(root_job_id)
            if existing_flight is not None:
                inflight = existing_flight
            else:
                inflight = _InflightMint(done=threading.Event())
                self._inflight[root_job_id] = inflight
                is_leader = True

        if not is_leader:
            assert inflight is not None
            inflight.done.wait()
            if inflight.creds is not None:
                return inflight.creds
            assert inflight.error is not None
            raise inflight.error

        assert inflight is not None
        try:
            creds = self._mint_direct(oidc_role=oidc_role, duration_seconds=self._broker.ttl_seconds)
        except ConnectError as exc:
            with self._lock:
                existing = self._leases.get(root_job_id)
                if existing is not None and now < existing.expires_at:
                    self._leases[root_job_id] = _CachedLease(
                        creds=existing.creds,
                        oidc_role=existing.oidc_role,
                        minted_at=existing.minted_at,
                        expires_at=existing.expires_at,
                        rotate_at=existing.rotate_at,
                        retry_after=now.add(_REFRESH_FAILURE_RETRY_DELAY),
                    )
                    inflight.creds = existing.creds
                    self._inflight.pop(root_job_id, None)
                    inflight.done.set()
                    logger.warning(
                        "Storage credential refresh failed for root_job=%s oidc_role=%s; "
                        "continuing with unexpired lease (expires %s)",
                        root_job_id,
                        oidc_role,
                        existing.creds.expiration,
                    )
                    return existing.creds
                self._failed_initial_retry_after[root_job_id] = now.add(_REFRESH_FAILURE_RETRY_DELAY)
                inflight.error = exc
                self._inflight.pop(root_job_id, None)
                inflight.done.set()
            raise

        minted_at = self._clock()
        expires_at = parse_expiration(creds.expiration)
        if expires_at is None or minted_at >= expires_at:
            err = ConnectError(
                Code.UNAVAILABLE,
                f"Storage credential broker returned invalid or expired timestamp for root_job={root_job_id}",
            )
            with self._lock:
                self._failed_initial_retry_after[root_job_id] = minted_at.add(_REFRESH_FAILURE_RETRY_DELAY)
                inflight.error = err
                self._inflight.pop(root_job_id, None)
                inflight.done.set()
            raise err
        ttl_ms = max(1000, expires_at.epoch_ms() - minted_at.epoch_ms())
        rotate_at = minted_at.add(Duration.from_ms(ttl_ms // 2))
        new_lease = _CachedLease(
            creds=creds,
            oidc_role=oidc_role,
            minted_at=minted_at,
            expires_at=expires_at,
            rotate_at=rotate_at,
        )
        with self._lock:
            self._leases[root_job_id] = new_lease
            self._failed_initial_retry_after.pop(root_job_id, None)
            self._evict_expired_locked(minted_at)
            inflight.creds = creds
            self._inflight.pop(root_job_id, None)
            inflight.done.set()
        logger.info(
            "Minted storage credentials root_job=%s user=%s oidc_role=%s access_key_id=%s expiration=%s",
            root_job_id,
            user_id,
            oidc_role,
            creds.access_key_id,
            creds.expiration,
        )
        return creds

    def _evict_expired_locked(self, now: Timestamp) -> None:
        expired = [job_id for job_id, lease in self._leases.items() if now >= lease.expires_at]
        for job_id in expired:
            del self._leases[job_id]
        expired_retries = [job_id for job_id, retry_at in self._failed_initial_retry_after.items() if now >= retry_at]
        for job_id in expired_retries:
            del self._failed_initial_retry_after[job_id]

    def _run_background_refresh(self, root_job_id: str, oidc_role: str, user_id: str) -> None:
        try:
            with self._bg_semaphore:
                self._get_or_rotate_job_lease(root_job_id, oidc_role=oidc_role, user_id=user_id)
        except ConnectError:
            logger.warning(
                "Background storage credential refresh failed for root_job=%s",
                root_job_id,
            )
        finally:
            with self._lock:
                self._bg_threads.pop(root_job_id, None)

    def _schedule_background_refresh_locked(self, root_job_id: str, oidc_role: str, user_id: str) -> None:
        if self._closed or root_job_id in self._bg_threads:
            return
        thread = threading.Thread(
            target=self._run_background_refresh,
            args=(root_job_id, oidc_role, user_id),
            name=f"iris-s3-refresh-{root_job_id}",
            daemon=True,
        )
        self._bg_threads[root_job_id] = thread
        thread.start()

    def credentials_for_job(self, root_job_id: str, *, user_id: str) -> TemporaryS3Credentials | None:
        oidc_role = resolve_oidc_role(self._broker, user_id)
        return self._get_or_rotate_job_lease(root_job_id, oidc_role=oidc_role, user_id=user_id)

    def credentials_for_user(
        self,
        user_id: str,
        *,
        duration_seconds: int = 0,
    ) -> TemporaryS3Credentials | None:
        oidc_role = resolve_oidc_role(self._broker, user_id)
        if duration_seconds > 0:
            duration = min(duration_seconds, self._broker.ttl_seconds)
        else:
            duration = self._broker.ttl_seconds
        creds = self._mint_direct(oidc_role=oidc_role, duration_seconds=duration)
        logger.info(
            "Minted user storage credentials user=%s oidc_role=%s access_key_id=%s expiration=%s",
            user_id,
            oidc_role,
            creds.access_key_id,
            creds.expiration,
        )
        return creds

    def prepare_handoff_request(
        self,
        request: controller_pb2.Controller.LaunchJobRequest,
        *,
        root_job_id: str,
        user_id: str,
    ) -> None:
        strip_storage_credentials(request.environment)
        if request.container_profile == job_pb2.CONTAINER_PROFILE_SANDBOX:
            return
        creds = self.credentials_for_job(root_job_id, user_id=user_id)
        if creds is not None:
            request.federation.storage_credentials.CopyFrom(_lease_to_proto(creds))

    def federation_bundle_for_jobs(
        self,
        jobs: Sequence[tuple[str, str]],
    ) -> controller_pb2.Controller.FederationStorageCredentials | None:
        """Return currently cached leases without blocking on OpenBao/CoreWeave I/O.

        Due rotations and cold-cache misses are queued onto the bounded background
        pool. While any active job is still awaiting its first mint after a hub
        restart, returns ``None`` so ``FederationSync`` does not push an incomplete
        bundle that would evict valid leases already held by spokes.
        """
        now = self._clock()
        job_leases: dict[str, controller_pb2.Controller.StorageCredentialsLease] = {}
        has_pending_initial = False
        with self._lock:
            for root_job_id, user_id in jobs:
                oidc_role = resolve_oidc_role(self._broker, user_id)
                cached = self._leases.get(root_job_id)
                if cached is not None and now < cached.expires_at:
                    job_leases[root_job_id] = _lease_to_proto(cached.creds)
                    if cached.oidc_role != oidc_role or (now >= cached.rotate_at and now >= cached.retry_after):
                        self._schedule_background_refresh_locked(root_job_id, oidc_role, user_id)
                    continue
                retry_after = self._failed_initial_retry_after.get(root_job_id, _EPOCH_ZERO)
                if now >= retry_after:
                    self._schedule_background_refresh_locked(root_job_id, oidc_role, user_id)
                    has_pending_initial = True
                elif root_job_id in self._inflight or root_job_id in self._bg_threads:
                    has_pending_initial = True
        if has_pending_initial:
            return None
        return controller_pb2.Controller.FederationStorageCredentials(job_leases=job_leases)

    def register_handoff_lease(
        self,
        source_peer_id: str,
        root_job_id: str,
        lease: controller_pb2.Controller.StorageCredentialsLease,
    ) -> bool:
        del source_peer_id, root_job_id, lease
        return False

    def receive_federated(
        self,
        source_peer_id: str,
        bundle: controller_pb2.Controller.FederationStorageCredentials,
    ) -> None:
        del source_peer_id, bundle


class FederatedStorageCredentials:
    """Execution-spoke in-memory cache of per-root-job leases pushed from parent clusters."""

    def __init__(self, *, clock: Callable[[], Timestamp] = Timestamp.now) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._leases_by_peer: dict[str, dict[str, _CachedLease]] = {}

    def has_local_broker(self) -> bool:
        return False

    def close(self) -> None:
        pass

    def credentials_for_job(self, root_job_id: str, *, user_id: str) -> TemporaryS3Credentials | None:
        del user_id
        now = self._clock()
        with self._lock:
            for peer_leases in self._leases_by_peer.values():
                cached = peer_leases.get(root_job_id)
                if cached is not None and now < cached.expires_at:
                    return cached.creds
        return None

    def credentials_for_user(
        self,
        user_id: str,
        *,
        duration_seconds: int = 0,
    ) -> TemporaryS3Credentials | None:
        del user_id, duration_seconds
        return None

    def prepare_handoff_request(
        self,
        request: controller_pb2.Controller.LaunchJobRequest,
        *,
        root_job_id: str,
        user_id: str,
    ) -> None:
        del request, root_job_id, user_id

    def federation_bundle_for_jobs(
        self,
        jobs: Sequence[tuple[str, str]],
    ) -> controller_pb2.Controller.FederationStorageCredentials | None:
        del jobs
        return None

    def register_handoff_lease(
        self,
        source_peer_id: str,
        root_job_id: str,
        lease: controller_pb2.Controller.StorageCredentialsLease,
    ) -> bool:
        now = self._clock()
        parsed = _lease_from_proto(lease, now=now, context=f"handoff:{root_job_id}")
        if parsed is None:
            return False
        with self._lock:
            peer_leases = self._leases_by_peer.setdefault(source_peer_id, {})
            peer_leases[root_job_id] = parsed
        return True

    def receive_federated(
        self,
        source_peer_id: str,
        bundle: controller_pb2.Controller.FederationStorageCredentials,
    ) -> None:
        now = self._clock()
        incoming: dict[str, _CachedLease] = {}
        for root_job_id, proto in bundle.job_leases.items():
            parsed = _lease_from_proto(proto, now=now, context=f"sync:{root_job_id}")
            if parsed is not None:
                incoming[root_job_id] = parsed
        with self._lock:
            previous = self._leases_by_peer.get(source_peer_id, {})
            unchanged = {job_id: item.creds for job_id, item in previous.items()} == {
                job_id: item.creds for job_id, item in incoming.items()
            }
            if unchanged:
                return
            self._leases_by_peer[source_peer_id] = incoming
        logger.info(
            "Updated federated per-job storage credentials from peer=%s active_jobs=%d",
            source_peer_id,
            len(incoming),
        )


def create_storage_credentials_provider(
    auth: ControllerAuth | None,
    *,
    minter: StorageCredentialMinter = mint_cw_s3_via_openbao,
    clock: Callable[[], Timestamp] = Timestamp.now,
) -> StorageCredentialsProvider | None:
    """Create the appropriate storage credentials provider for ``auth``, or None."""
    if auth is None:
        return None
    broker = auth.storage_credentials_broker
    if broker is not None and broker.openbao_addr and broker.k8s_auth_role:
        return BrokerStorageCredentials(broker=broker, minter=minter, clock=clock)
    if auth.federation_keys:
        return FederatedStorageCredentials(clock=clock)
    return None


def _creds_to_response(
    creds: TemporaryS3Credentials,
) -> controller_pb2.Controller.MintStorageCredentialsResponse:
    return controller_pb2.Controller.MintStorageCredentialsResponse(
        access_key_id=creds.access_key_id,
        secret_access_key=creds.secret_access_key,
        expiration=creds.expiration,
        session_token=creds.session_token or "",
    )


def _authorize_task_storage_credentials(
    identity: VerifiedIdentity,
    db: ControllerDB | None,
) -> reads.TaskStorageCredentialContext:
    """Verify a task token's ``job_id`` and ``attempt_uid`` claims against live DB state."""
    if not identity.job_id:
        raise ConnectError(Code.PERMISSION_DENIED, "Task token is missing job_id claim")
    if db is None:
        raise ConnectError(Code.FAILED_PRECONDITION, "Controller database is required to authorize task credentials")
    try:
        job_id = JobName.from_wire(identity.job_id)
    except ValueError:
        raise ConnectError(Code.PERMISSION_DENIED, "Task token contains an invalid job_id claim") from None
    with db.read_snapshot() as q:
        ctx = reads.task_storage_credential_context(q, job_id, attempt_uid=identity.attempt_uid)
    if ctx is None:
        raise ConnectError(Code.PERMISSION_DENIED, f"Job {identity.job_id} is not active on this controller")
    if ctx.state in TERMINAL_JOB_STATES:
        raise ConnectError(Code.PERMISSION_DENIED, f"Job {identity.job_id} has already finished")
    if ctx.container_profile == job_pb2.CONTAINER_PROFILE_SANDBOX:
        raise ConnectError(Code.PERMISSION_DENIED, "Sandbox jobs are not permitted to mint storage credentials")
    if identity.user_id not in (ctx.user_id, ctx.submitting_user):
        raise ConnectError(Code.PERMISSION_DENIED, "Task token subject does not match job owner")
    if not identity.attempt_uid:
        raise ConnectError(Code.PERMISSION_DENIED, "Task token is missing attempt_uid claim")
    if not ctx.attempt_active:
        raise ConnectError(Code.PERMISSION_DENIED, "Task attempt is no longer active")
    return ctx


def mint_storage_credentials(
    provider: StorageCredentialsProvider | None,
    request: controller_pb2.Controller.MintStorageCredentialsRequest,
    *,
    db: ControllerDB | None = None,
) -> controller_pb2.Controller.MintStorageCredentialsResponse:
    """Return short-lived CoreWeave S3 credentials for the authenticated caller."""
    identity = require_identity()
    if identity.audience is not None or identity.role not in _PERMITTED_ROLES:
        raise ConnectError(
            Code.PERMISSION_DENIED,
            "Storage credentials require an authenticated user, admin, or task identity",
        )
    if request.duration_seconds < 0:
        raise ConnectError(Code.INVALID_ARGUMENT, "duration_seconds must be non-negative")
    if provider is None:
        raise ConnectError(
            Code.FAILED_PRECONDITION,
            "Storage credentials broker is not configured on this controller",
        )

    if identity.role == TASK_ROLE:
        ctx = _authorize_task_storage_credentials(identity, db)
        creds = provider.credentials_for_job(ctx.root_job_id, user_id=ctx.submitting_user or ctx.user_id)
        if creds is None:
            raise ConnectError(
                Code.UNAVAILABLE,
                f"Storage credentials for root job {ctx.root_job_id} are not yet available",
            )
        return _creds_to_response(creds)

    if not provider.has_local_broker():
        raise ConnectError(
            Code.FAILED_PRECONDITION,
            "Storage credentials broker is not configured on this controller",
        )
    creds = provider.credentials_for_user(identity.user_id, duration_seconds=request.duration_seconds)
    if creds is None:
        raise ConnectError(Code.UNAVAILABLE, "Storage credentials are currently unavailable")
    return _creds_to_response(creds)
