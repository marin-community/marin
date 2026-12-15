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
from iris.cluster.controller.db import ControllerDB, Tx
from iris.cluster.controller.lru_cache import LRUCache
from iris.cluster.types import JobName, is_task_finished
from iris.rpc import controller_pb2
from iris.rpc.auth import AuthzAction, authorize

logger = logging.getLogger(__name__)

# Renew before the SDK's advisory refresh window.
TASK_KEY_REUSE_MARGIN = Duration.from_minutes(30)
MINT_FAILURE_HOLD = Duration.from_seconds(30)
_MAX_CACHED_JOBS = 16384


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


@dataclass(frozen=True, slots=True)
class _CachedKey:
    credentials: TemporaryS3Credentials
    expires_at: Timestamp


def _cacheable_key(credentials: TemporaryS3Credentials) -> _CachedKey | None:
    try:
        expires_at = Timestamp.from_seconds(datetime.fromisoformat(credentials.expiration).timestamp())
    except ValueError:
        # A key without a usable expiration cannot serve a renewable profile.
        return None
    return _CachedKey(credentials, expires_at) if expires_at > Timestamp.now() else None


@dataclass
class _JobKey:
    key: _CachedKey | None = None
    retry_at: Timestamp | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def renew(self, mint: Callable[[], TemporaryS3Credentials]) -> None:
        try:
            key = _cacheable_key(mint())
        except ConnectError as error:
            if error.code != Code.INTERNAL:
                raise
        else:
            if key is not None:
                self.key = key
                self.retry_at = None
                return
            logger.warning("CoreWeave returned a key without a valid expiration")
        # Start the hold after the broker call. A slow call can take longer than the hold.
        self.retry_at = Timestamp.now().add(MINT_FAILURE_HOLD)


class TaskKeyCache:
    """Share one key per submission. A cache miss after eviction or restart mints a new key."""

    def __init__(self) -> None:
        self._jobs: LRUCache[reads.JobSubmission, _JobKey] = LRUCache(_MAX_CACHED_JOBS)

    def seed(self, job: reads.JobSubmission, credentials: TemporaryS3Credentials) -> None:
        self._jobs.put(job, _JobKey(_cacheable_key(credentials)))

    def get_or_mint(
        self, job: reads.JobSubmission, mint: Callable[[], TemporaryS3Credentials]
    ) -> TemporaryS3Credentials:
        entry = self._jobs.put(job, _JobKey())
        with entry.lock:
            now = Timestamp.now()
            if entry.key and now.add(TASK_KEY_REUSE_MARGIN) < entry.key.expires_at:
                return entry.key.credentials
            if entry.retry_at is None or now >= entry.retry_at:
                entry.renew(mint)
            # A slow mint can outlast the previous key.
            if entry.key and Timestamp.now() < entry.key.expires_at:
                return entry.key.credentials
            raise ConnectError(Code.INTERNAL, "Storage credential renewal temporarily unavailable")


@dataclass(frozen=True, slots=True)
class StorageCredsDependencies:
    db: ControllerDB
    broker: StorageCredentialsBrokerConfig | None
    minter: StorageCredentialMinter = mint_cw_s3_via_openbao
    task_keys: TaskKeyCache = field(default_factory=TaskKeyCache)


def broker_configured(dependencies: StorageCredsDependencies | None) -> bool:
    """Return whether the controller can issue CoreWeave credentials."""
    return dependencies is not None and dependencies.broker is not None and dependencies.broker.configured


def mint_storage_credentials_for_user(
    dependencies: StorageCredsDependencies,
    *,
    user_id: str,
    duration_seconds: int = 0,
) -> TemporaryS3Credentials:
    """Mint short-lived CoreWeave S3 credentials for ``user_id`` via OpenBao OIDC."""
    broker = dependencies.broker
    if broker is None or not broker.configured:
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


def parse_task_job_id(identity: VerifiedIdentity) -> JobName:
    """Parse and return the ``job_id`` claim from a task-role identity."""
    if not identity.job_id:
        raise ConnectError(Code.PERMISSION_DENIED, "task token does not name a job")
    try:
        return JobName.from_wire(identity.job_id)
    except ValueError as exc:
        raise ConnectError(Code.PERMISSION_DENIED, f"task token has invalid job_id {identity.job_id!r}") from exc


def require_active_task_attempt(
    tx: Tx,
    identity: VerifiedIdentity,
    *,
    require_attempt_uid: bool = True,
    caller_job_id: JobName | None = None,
) -> JobName:
    """Refuse a task token unless its attempt is active and belongs to its job and user.

    Task tokens stay valid for 30 days and cannot be revoked, and a finished job's
    name can be reused. The attempt uid is unique, so checking its state and job
    ownership bounds how long a task token can mint credentials or launch descendant jobs.
    """
    if identity.audience is not None or identity.role != TASK_ROLE:
        raise ConnectError(
            Code.PERMISSION_DENIED,
            "task token must be bound to an active job_id and attempt_uid",
        )
    expected_job_id = caller_job_id if caller_job_id is not None else parse_task_job_id(identity)
    attempt_uid = identity.attempt_uid
    if not attempt_uid:
        if require_attempt_uid:
            raise ConnectError(Code.PERMISSION_DENIED, "task token does not name an attempt")
        return expected_job_id
    attempt = reads.attempt_task_and_state_for_uid(tx, attempt_uid)
    if attempt is None:
        raise ConnectError(Code.PERMISSION_DENIED, f"attempt {attempt_uid} is not active")
    attempt_task_id, state = attempt
    if is_task_finished(state):
        raise ConnectError(Code.PERMISSION_DENIED, f"attempt {attempt_uid} is not active")
    if attempt_task_id.parent != expected_job_id:
        raise ConnectError(
            Code.PERMISSION_DENIED,
            f"attempt {attempt_uid} does not belong to job {expected_job_id}",
        )
    if attempt_task_id.user != identity.user_id:
        raise ConnectError(
            Code.PERMISSION_DENIED,
            f"attempt {attempt_uid} does not belong to user {identity.user_id}",
        )
    return expected_job_id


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

    job = None
    if identity.role == TASK_ROLE:
        with dependencies.db.read_snapshot() as snapshot:
            job_id = require_active_task_attempt(snapshot, identity)
            job = reads.get_job_submission(snapshot, job_id)
        if job is None:
            raise ConnectError(Code.PERMISSION_DENIED, f"Job {job_id} is no longer active")

    def mint() -> TemporaryS3Credentials:
        return mint_storage_credentials_for_user(
            dependencies,
            user_id=job.submitting_user if job else identity.user_id,
            duration_seconds=request.duration_seconds,
        )

    creds = dependencies.task_keys.get_or_mint(job, mint) if job and request.duration_seconds == 0 else mint()
    return controller_pb2.Controller.MintStorageCredentialsResponse(
        access_key_id=creds.access_key_id,
        secret_access_key=creds.secret_access_key,
        expiration=creds.expiration,
        session_token=creds.session_token or "",
    )
