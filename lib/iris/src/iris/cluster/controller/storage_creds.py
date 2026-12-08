# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Controller storage credential brokering, caching, and federation distribution.

Hub (or standalone) controllers configured with ``auth.storage_credentials_broker``
mint short-lived CoreWeave S3 credentials per OpenBao OIDC role, cache each role's
active lease, and proactively rotate it before expiry. Federated execution spokes
receive those leases on ``FederationSync`` without needing direct OpenBao network
access, serve ``MintStorageCredentials`` locally for running tasks, stamp fresh
credentials on every attempt dispatch, and refresh active pod Secrets in place.
"""

import logging
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from connectrpc.code import Code
from connectrpc.errors import ConnectError
from rigging.cw_oidc import TemporaryS3Credentials, mint_cw_s3_via_openbao
from rigging.secrets import (
    COREWEAVE_EXPIRATION_SECRET_NAME,
    COREWEAVE_MANAGED_SECRET_NAMES,
    COREWEAVE_SECRET_NAMES,
    COREWEAVE_SESSION_TOKEN_SECRET_NAME,
)
from rigging.timing import Duration, Timestamp

from iris.cluster.config import StorageCredentialsBrokerConfig
from iris.rpc import controller_pb2, job_pb2
from iris.rpc.auth import AuthzAction, authorize

logger = logging.getLogger(__name__)

# Back off failed proactive refreshes while an existing lease is still valid so
# a transient OpenBao/CoreWeave outage does not hammer the upstream on every sync.
_REFRESH_RETRY_COOLDOWN_SECONDS = 30


class StorageCredentialMinter(Protocol):
    """Callable boundary for minting temporary CoreWeave S3 credentials."""

    def __call__(
        self,
        oidc_role: str,
        *,
        bao_addr: str = ...,
        bao_token: str | None = None,
        k8s_role: str | None = None,
        k8s_mount: str = "kubernetes",
        cw_endpoint: str = "https://api.coreweave.com",
        cw_org_id: str = "208261",
        duration_seconds: int = 3600,
    ) -> TemporaryS3Credentials: ...


@dataclass(frozen=True, slots=True)
class StorageCredentialsSnapshot:
    """Immutable view of the controller's current per-role S3 credential leases."""

    generation: int
    default_oidc_role: str
    user_oidc_roles: Mapping[str, str]
    leases: Mapping[str, TemporaryS3Credentials]

    def role_for_user(self, user_id: str) -> str:
        return self.user_oidc_roles.get(user_id, self.default_oidc_role)

    def credentials_for_user(self, user_id: str) -> TemporaryS3Credentials | None:
        return self.leases.get(self.role_for_user(user_id))


@dataclass(frozen=True, slots=True)
class _CachedLease:
    creds: TemporaryS3Credentials
    expires_at: Timestamp
    next_retry_at: Timestamp | None = None


def _parse_iso_timestamp(value: str) -> Timestamp | None:
    text = value.strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return Timestamp.from_seconds(dt.timestamp())


def _format_rfc3339_utc(ts: Timestamp) -> str:
    return ts.as_formatted_date().replace("+00:00", "Z")


def _normalize_minted_lease(
    creds: TemporaryS3Credentials,
    *,
    now: Timestamp,
    ttl_seconds: int,
) -> _CachedLease:
    """Compute a conservative expiration timestamp and ensure AWS Expiration is populated."""
    local_deadline = now.add(Duration.from_seconds(ttl_seconds))
    parsed = _parse_iso_timestamp(creds.expiration)
    if parsed is not None and parsed > now:
        expires_at = parsed if parsed < local_deadline else local_deadline
        normalized_creds = creds
    else:
        expires_at = local_deadline
        expiration_str = creds.expiration or _format_rfc3339_utc(local_deadline)
        normalized_creds = TemporaryS3Credentials(
            access_key_id=creds.access_key_id,
            secret_access_key=creds.secret_access_key,
            expiration=expiration_str,
            session_token=creds.session_token,
        )
    return _CachedLease(creds=normalized_creds, expires_at=expires_at)


def _refresh_margin(ttl_seconds: int) -> Duration:
    """Rotate leases at half-TTL so tasks always have ample overlap before SDK refresh."""
    return Duration.from_seconds(max(1, ttl_seconds // 2))


def strip_storage_credentials(environment: job_pb2.EnvironmentConfig) -> None:
    """Remove all managed CoreWeave storage keys from ``environment`` in place."""
    for name in COREWEAVE_MANAGED_SECRET_NAMES:
        environment.secrets.pop(name, None)
        environment.env_vars.pop(name, None)


def apply_storage_credentials(environment: job_pb2.EnvironmentConfig, creds: TemporaryS3Credentials) -> None:
    """Replace managed CoreWeave storage keys in ``environment`` with ``creds``."""
    strip_storage_credentials(environment)
    key_id_name, key_secret_name = COREWEAVE_SECRET_NAMES
    environment.secrets[key_id_name] = creds.access_key_id
    environment.secrets[key_secret_name] = creds.secret_access_key
    if creds.expiration:
        environment.secrets[COREWEAVE_EXPIRATION_SECRET_NAME] = creds.expiration
    if creds.session_token:
        environment.secrets[COREWEAVE_SESSION_TOKEN_SECRET_NAME] = creds.session_token


def with_storage_credentials(
    request: job_pb2.RunTaskRequest,
    user_id: str,
    snapshot: StorageCredentialsSnapshot | None,
) -> job_pb2.RunTaskRequest:
    """Return ``request`` stamped with the latest managed S3 lease when active.

    Sandbox tasks are stripped of any CoreWeave storage keys and never stamped.
    """
    if snapshot is None:
        return request
    updated = job_pb2.RunTaskRequest()
    updated.CopyFrom(request)
    if updated.container_profile == job_pb2.CONTAINER_PROFILE_SANDBOX:
        strip_storage_credentials(updated.environment)
        return updated
    creds = snapshot.credentials_for_user(user_id)
    if creds is None:
        return request
    apply_storage_credentials(updated.environment, creds)
    return updated


class StorageCredentialsManager:
    """Per-role CoreWeave S3 credential cache for both hub brokers and federated spokes."""

    def __init__(
        self,
        broker: StorageCredentialsBrokerConfig | None = None,
        *,
        minter: StorageCredentialMinter = mint_cw_s3_via_openbao,
        clock: Callable[[], Timestamp] = Timestamp.now,
    ) -> None:
        self._broker = broker
        self._minter = minter
        self._clock = clock
        self._lock = threading.Lock()
        self._role_locks: dict[str, threading.Lock] = {}
        self._broker_leases: dict[str, _CachedLease] = {}
        self._federated_default_role: str = ""
        self._federated_user_roles: dict[str, str] = {}
        self._federated_leases: dict[str, _CachedLease] = {}
        self._generation: int = 0

    @property
    def has_local_broker(self) -> bool:
        """Return True when this controller can mint directly from OpenBao."""
        return bool(self._broker is not None and self._broker.openbao_addr and self._broker.k8s_auth_role)

    @property
    def is_active(self) -> bool:
        """Return True when either a local OpenBao broker or federated leases are active."""
        if self.has_local_broker:
            return True
        with self._lock:
            return bool(self._federated_leases)

    def _role_lock(self, oidc_role: str) -> threading.Lock:
        with self._lock:
            lock = self._role_locks.get(oidc_role)
            if lock is None:
                lock = threading.Lock()
                self._role_locks[oidc_role] = lock
            return lock

    def _mint_direct(self, oidc_role: str, *, duration_seconds: int, user_id: str = "") -> TemporaryS3Credentials:
        broker = self._broker
        assert broker is not None
        try:
            return self._minter(
                oidc_role,
                bao_addr=broker.openbao_addr,
                k8s_role=broker.k8s_auth_role,
                k8s_mount=broker.k8s_auth_mount,
                cw_endpoint=broker.cw_object_endpoint,
                cw_org_id=broker.cw_org_id,
                duration_seconds=duration_seconds,
            )
        except Exception as exc:
            logger.warning(
                "Failed to mint storage credentials for user=%s oidc_role=%s: %s",
                user_id or "<broker>",
                oidc_role,
                exc,
            )
            raise ConnectError(Code.INTERNAL, f"Failed to mint storage credentials: {exc}") from exc

    def _get_or_refresh_broker_lease(self, oidc_role: str, *, user_id: str = "") -> TemporaryS3Credentials:
        broker = self._broker
        assert broker is not None
        margin = _refresh_margin(broker.ttl_seconds)
        now = self._clock()

        with self._lock:
            cached = self._broker_leases.get(oidc_role)
            if cached is not None and self._lease_usable_without_refresh(cached, now=now, margin=margin):
                return cached.creds

        with self._role_lock(oidc_role):
            now = self._clock()
            with self._lock:
                cached = self._broker_leases.get(oidc_role)
                if cached is not None and self._lease_usable_without_refresh(cached, now=now, margin=margin):
                    return cached.creds

            try:
                raw_creds = self._mint_direct(oidc_role, duration_seconds=broker.ttl_seconds, user_id=user_id)
            except ConnectError:
                if cached is not None and cached.expires_at > now:
                    retry_at = now.add(Duration.from_seconds(_REFRESH_RETRY_COOLDOWN_SECONDS))
                    with self._lock:
                        self._broker_leases[oidc_role] = _CachedLease(
                            creds=cached.creds,
                            expires_at=cached.expires_at,
                            next_retry_at=retry_at,
                        )
                    logger.warning(
                        "Storage credential refresh failed for oidc_role=%s; continuing with valid lease expiring at %s",
                        oidc_role,
                        cached.creds.expiration,
                    )
                    return cached.creds
                raise

            lease = _normalize_minted_lease(raw_creds, now=now, ttl_seconds=broker.ttl_seconds)
            with self._lock:
                self._broker_leases[oidc_role] = lease
                self._generation += 1
            return lease.creds

    @staticmethod
    def _lease_usable_without_refresh(lease: _CachedLease, *, now: Timestamp, margin: Duration) -> bool:
        if now.add(margin) < lease.expires_at:
            return True
        # Within the refresh window, honor a brief backoff after a failed refresh
        # while the existing lease is still unexpired.
        return lease.next_retry_at is not None and now < lease.next_retry_at and lease.expires_at > now

    def mint_for_user(self, user_id: str, *, duration_seconds: int = 0) -> TemporaryS3Credentials:
        """Return valid short-lived CoreWeave S3 credentials for ``user_id``."""
        if duration_seconds < 0:
            raise ConnectError(Code.INVALID_ARGUMENT, "duration_seconds must be non-negative")

        if self.has_local_broker:
            broker = self._broker
            assert broker is not None
            oidc_role = broker.user_oidc_roles.get(user_id, broker.default_oidc_role)
            if 0 < duration_seconds < broker.ttl_seconds:
                return self._mint_direct(oidc_role, duration_seconds=duration_seconds, user_id=user_id)
            return self._get_or_refresh_broker_lease(oidc_role, user_id=user_id)

        now = self._clock()
        with self._lock:
            if not self._federated_leases:
                raise ConnectError(
                    Code.FAILED_PRECONDITION,
                    "Storage credentials broker is not configured on this controller",
                )
            role = self._federated_user_roles.get(user_id, self._federated_default_role)
            lease = self._federated_leases.get(role)
        if lease is None or lease.expires_at <= now:
            raise ConnectError(
                Code.UNAVAILABLE,
                f"No unexpired federated storage credentials available for role {role!r}",
            )
        return lease.creds

    def _configured_roles(self) -> list[str]:
        broker = self._broker
        if broker is None:
            return []
        roles = [broker.default_oidc_role, *broker.user_oidc_roles.values()]
        return list(dict.fromkeys(role for role in roles if role))

    def federation_bundle(self) -> controller_pb2.Controller.FederationStorageCredentials | None:
        """Build the current per-role lease bundle to push to federated spokes."""
        if not self.has_local_broker:
            return None
        broker = self._broker
        assert broker is not None
        leases: dict[str, controller_pb2.Controller.StorageCredentialsLease] = {}
        for role in self._configured_roles():
            try:
                creds = self._get_or_refresh_broker_lease(role)
            except ConnectError:
                continue
            leases[role] = controller_pb2.Controller.StorageCredentialsLease(
                access_key_id=creds.access_key_id,
                secret_access_key=creds.secret_access_key,
                expiration=creds.expiration,
                session_token=creds.session_token or "",
            )
        if not leases:
            return None
        return controller_pb2.Controller.FederationStorageCredentials(
            default_oidc_role=broker.default_oidc_role,
            user_oidc_roles=dict(broker.user_oidc_roles),
            leases=leases,
        )

    def refresh_handoff_request(
        self,
        request: controller_pb2.Controller.LaunchJobRequest,
        *,
        user_id: str,
    ) -> None:
        """Refresh managed storage credentials in ``request`` in place before handoff."""
        if not self.has_local_broker:
            return
        if request.container_profile == job_pb2.CONTAINER_PROFILE_SANDBOX:
            strip_storage_credentials(request.environment)
            return
        creds = self.mint_for_user(user_id)
        apply_storage_credentials(request.environment, creds)

    def receive_federated(
        self,
        requester_id: str,
        bundle: controller_pb2.Controller.FederationStorageCredentials,
    ) -> bool:
        """Store per-role storage credential leases pushed by a trusted federation parent.

        Returns True when the stored credentials or role mapping changed.
        """
        if self.has_local_broker:
            return False
        if not bundle.leases:
            return False

        now = self._clock()
        incoming: dict[str, _CachedLease] = {}
        for role, proto in bundle.leases.items():
            if not proto.access_key_id or not proto.secret_access_key:
                continue
            creds = TemporaryS3Credentials(
                access_key_id=proto.access_key_id,
                secret_access_key=proto.secret_access_key,
                expiration=proto.expiration,
                session_token=proto.session_token or None,
            )
            parsed = _parse_iso_timestamp(proto.expiration)
            expires_at = parsed if parsed is not None else now.add(Duration.from_seconds(3600))
            incoming[role] = _CachedLease(creds=creds, expires_at=expires_at)

        if not incoming:
            return False

        default_role = bundle.default_oidc_role
        user_roles = dict(bundle.user_oidc_roles)
        with self._lock:
            unchanged = (
                self._federated_default_role == default_role
                and self._federated_user_roles == user_roles
                and {r: item.creds for r, item in self._federated_leases.items()}
                == {r: item.creds for r, item in incoming.items()}
            )
            if unchanged:
                return False
            self._federated_default_role = default_role
            self._federated_user_roles = user_roles
            self._federated_leases = incoming
            self._generation += 1
            logger.info(
                "Updated federated storage credentials from %s (roles=%s, generation=%d)",
                requester_id,
                sorted(incoming),
                self._generation,
            )
            return True

    def snapshot(self) -> StorageCredentialsSnapshot | None:
        """Return an immutable snapshot of current unexpired leases, refreshing local roles if due."""
        if self.has_local_broker:
            broker = self._broker
            assert broker is not None
            for role in self._configured_roles():
                try:
                    self._get_or_refresh_broker_lease(role)
                except ConnectError:
                    continue
            now = self._clock()
            with self._lock:
                active = {role: lease.creds for role, lease in self._broker_leases.items() if lease.expires_at > now}
                if not active:
                    return None
                return StorageCredentialsSnapshot(
                    generation=self._generation,
                    default_oidc_role=broker.default_oidc_role,
                    user_oidc_roles=dict(broker.user_oidc_roles),
                    leases=active,
                )

        now = self._clock()
        with self._lock:
            active = {role: lease.creds for role, lease in self._federated_leases.items() if lease.expires_at > now}
            if not active:
                return None
            return StorageCredentialsSnapshot(
                generation=self._generation,
                default_oidc_role=self._federated_default_role,
                user_oidc_roles=dict(self._federated_user_roles),
                leases=active,
            )


def mint_storage_credentials(
    manager: StorageCredentialsManager,
    request: controller_pb2.Controller.MintStorageCredentialsRequest,
) -> controller_pb2.Controller.MintStorageCredentialsResponse:
    """Mint or return short-lived CoreWeave S3 credentials for the verified caller."""
    identity = authorize(AuthzAction.MINT_STORAGE_CREDENTIALS)
    if identity.audience is not None:
        raise ConnectError(Code.PERMISSION_DENIED, "endpoint-scoped token cannot mint storage credentials")

    creds = manager.mint_for_user(
        user_id=identity.user_id,
        duration_seconds=request.duration_seconds,
    )
    return controller_pb2.Controller.MintStorageCredentialsResponse(
        access_key_id=creds.access_key_id,
        secret_access_key=creds.secret_access_key,
        expiration=creds.expiration,
        session_token=creds.session_token or "",
    )
