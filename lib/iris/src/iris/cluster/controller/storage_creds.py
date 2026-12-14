# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Controller storage credential brokering via OpenBao OIDC -> CoreWeave WIF."""

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol

from connectrpc.code import Code
from connectrpc.errors import ConnectError
from rigging.cw_oidc import TemporaryS3Credentials, mint_cw_s3_via_openbao
from rigging.server_auth import VerifiedIdentity
from rigging.timing import Duration, Timestamp

from iris.cluster.config import StorageCredentialsBrokerConfig
from iris.cluster.controller import reads
from iris.cluster.controller.auth import TASK_ROLE
from iris.cluster.controller.db import ControllerDB
from iris.cluster.s3_credential_refresh import REFRESH_MARGIN
from iris.cluster.types import JobName, is_task_finished
from iris.rpc import controller_pb2
from iris.rpc.auth import AuthzAction, authorize

logger = logging.getLogger(__name__)

# A cached key goes to a task only with more time left than the task's own refresh margin.
TASK_KEY_REUSE_MARGIN = Duration.from_seconds(REFRESH_MARGIN.total_seconds()) + Duration.from_minutes(10)
# After a failed mint, the job's requests get the same error for this long, and do not mint again.
MINT_FAILURE_HOLD = Duration.from_seconds(30)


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
        sa_token_path: Path = ...,
    ) -> TemporaryS3Credentials: ...


@dataclass(frozen=True)
class _CachedKey:
    credentials: TemporaryS3Credentials
    expires_at: Timestamp


@dataclass(frozen=True)
class _MintFailure:
    code: Code
    message: str
    until: Timestamp


@dataclass
class _JobKey:
    lock: threading.Lock = field(default_factory=threading.Lock)
    key: _CachedKey | None = None
    failure: _MintFailure | None = None

    def unused(self, now: Timestamp) -> bool:
        """Return True when no request is in progress and the entry holds no live key or failure."""
        if self.lock.locked():
            return False
        key_expired = self.key is None or self.key.expires_at <= now
        failure_expired = self.failure is None or self.failure.until <= now
        return key_expired and failure_expired


class TaskKeyCache:
    """Share one minted CoreWeave S3 key among the tasks of a job.

    The tasks of a job start with the same key, so they all ask for a new key at
    about the same time. The first request mints the key, and the other requests
    wait for it. They use that key until it is within ``TASK_KEY_REUSE_MARGIN``
    of expiry. When the mint fails, the waiting requests and the requests of the
    next ``MINT_FAILURE_HOLD`` get the same error, without a new mint.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[JobName, _JobKey] = {}

    def get_or_mint(self, job_id: JobName, mint: Callable[[], TemporaryS3Credentials]) -> TemporaryS3Credentials:
        with self._lock:
            entry = self._jobs.setdefault(job_id, _JobKey())
        with entry.lock:
            now = Timestamp.now()
            if entry.key is not None and now.add(TASK_KEY_REUSE_MARGIN) < entry.key.expires_at:
                return entry.key.credentials
            if entry.failure is not None and now < entry.failure.until:
                raise ConnectError(entry.failure.code, entry.failure.message)
            try:
                minted = mint()
            except ConnectError as error:
                # The hold starts when the mint fails, so a mint that fails slowly still holds its error.
                entry.failure = _MintFailure(error.code, error.message, Timestamp.now().add(MINT_FAILURE_HOLD))
                raise
            entry.failure = None
            # A key without an expiration cannot be checked for reuse, so it is not kept.
            entry.key = _CachedKey(minted, _expires_at(minted.expiration)) if minted.expiration else None
        with self._lock:
            for unused_job in [job for job, other in self._jobs.items() if other.unused(now)]:
                del self._jobs[unused_job]
        return minted


def _expires_at(expiration: str) -> Timestamp:
    """Parse the RFC 3339 expiration that CoreWeave returns."""
    return Timestamp.from_seconds(datetime.fromisoformat(expiration).timestamp())


@dataclass(frozen=True, slots=True)
class StorageCredsDependencies:
    db: ControllerDB
    broker: StorageCredentialsBrokerConfig | None
    minter: StorageCredentialMinter = mint_cw_s3_via_openbao
    task_keys: TaskKeyCache = field(default_factory=TaskKeyCache)


def broker_configured(dependencies: StorageCredsDependencies | None) -> bool:
    """Return True when the storage credential broker has OpenBao auth configured."""
    if dependencies is None or dependencies.broker is None:
        return False
    return bool(dependencies.broker.openbao_addr and dependencies.broker.k8s_auth_role)


def mint_storage_credentials_for_user(
    dependencies: StorageCredsDependencies,
    *,
    user_id: str,
    duration_seconds: int = 0,
) -> TemporaryS3Credentials:
    """Mint short-lived CoreWeave S3 credentials for ``user_id`` via OpenBao OIDC."""
    broker = dependencies.broker
    if broker is None or not broker.openbao_addr or not broker.k8s_auth_role:
        raise ConnectError(
            Code.FAILED_PRECONDITION,
            "Storage credentials broker is not configured on this controller",
        )

    if duration_seconds < 0:
        raise ConnectError(Code.INVALID_ARGUMENT, "duration_seconds must be non-negative")
    effective_ttl = min(duration_seconds, broker.ttl_seconds) if duration_seconds > 0 else broker.ttl_seconds

    oidc_role = broker.user_oidc_roles.get(user_id, broker.default_oidc_role)
    try:
        return dependencies.minter(
            oidc_role,
            bao_addr=broker.openbao_addr,
            k8s_role=broker.k8s_auth_role,
            k8s_mount=broker.k8s_auth_mount,
            cw_endpoint=broker.cw_object_endpoint,
            cw_org_id=broker.cw_org_id,
            duration_seconds=effective_ttl,
            sa_token_path=broker.sa_token_path,
        )
    except Exception as exc:
        logger.warning(
            "Failed to mint storage credentials for user=%s oidc_role=%s: %s",
            user_id,
            oidc_role,
            exc,
        )
        raise ConnectError(Code.INTERNAL, f"Failed to mint storage credentials: {exc}") from exc


def require_active_task_attempt(db: ControllerDB, identity: VerifiedIdentity) -> JobName:
    """Refuse a task token unless the attempt it names is active and belongs to its job.

    Task tokens stay valid for 30 days and cannot be revoked, and a finished job's
    name can be reused. The attempt uid is unique, so checking its state and job
    ownership bounds how long a task token can mint credentials.
    """
    if identity.audience is not None or identity.role != TASK_ROLE or not identity.job_id or not identity.attempt_uid:
        raise ConnectError(
            Code.PERMISSION_DENIED,
            "task token must be bound to an active job_id and attempt_uid",
        )
    try:
        job_id = JobName.from_wire(identity.job_id)
    except ValueError as error:
        raise ConnectError(Code.INVALID_ARGUMENT, f"Invalid task token job_id: {error}") from None
    with db.read_snapshot() as snapshot:
        attempt = reads.attempt_task_and_state_for_uid(snapshot, identity.attempt_uid)
    if attempt is None or is_task_finished(attempt[1]) or attempt[0].parent != job_id:
        raise ConnectError(
            Code.PERMISSION_DENIED,
            f"attempt {identity.attempt_uid} is not active for job {job_id}",
        )
    return job_id


def mint_storage_credentials(
    dependencies: StorageCredsDependencies,
    request: controller_pb2.Controller.MintStorageCredentialsRequest,
) -> controller_pb2.Controller.MintStorageCredentialsResponse:
    """Mint short-lived CoreWeave S3 credentials for the verified caller.

    A task that asks for the default lifetime gets its job's shared key from
    ``TaskKeyCache``.
    """
    identity = authorize(AuthzAction.MINT_STORAGE_CREDENTIALS)
    if identity.audience is not None:
        raise ConnectError(Code.PERMISSION_DENIED, "endpoint-scoped token cannot mint storage credentials")

    def mint() -> TemporaryS3Credentials:
        return mint_storage_credentials_for_user(
            dependencies,
            user_id=identity.user_id,
            duration_seconds=request.duration_seconds,
        )

    if identity.role == TASK_ROLE:
        job_id = require_active_task_attempt(dependencies.db, identity)
        creds = dependencies.task_keys.get_or_mint(job_id, mint) if request.duration_seconds == 0 else mint()
    else:
        creds = mint()
    return controller_pb2.Controller.MintStorageCredentialsResponse(
        access_key_id=creds.access_key_id,
        secret_access_key=creds.secret_access_key,
        expiration=creds.expiration,
        session_token=creds.session_token or "",
    )
