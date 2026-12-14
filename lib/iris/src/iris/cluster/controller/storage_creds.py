# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Controller storage credential brokering via OpenBao OIDC -> CoreWeave WIF."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from connectrpc.code import Code
from connectrpc.errors import ConnectError
from rigging.cw_oidc import DEFAULT_K8S_SA_TOKEN_PATH, TemporaryS3Credentials, mint_cw_s3_via_openbao
from rigging.server_auth import VerifiedIdentity

from iris.cluster.config import OPENBAO_SA_TOKEN_PATH, StorageCredentialsBrokerConfig
from iris.cluster.controller import reads
from iris.cluster.controller.auth import TASK_ROLE
from iris.cluster.controller.db import ControllerDB
from iris.cluster.types import is_task_finished
from iris.rpc import controller_pb2
from iris.rpc.auth import AuthzAction, authorize

logger = logging.getLogger(__name__)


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
class StorageCredsDependencies:
    db: ControllerDB
    broker: StorageCredentialsBrokerConfig | None
    minter: StorageCredentialMinter = mint_cw_s3_via_openbao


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
            sa_token_path=OPENBAO_SA_TOKEN_PATH if broker.k8s_auth_audience else DEFAULT_K8S_SA_TOKEN_PATH,
        )
    except Exception as exc:
        logger.warning(
            "Failed to mint storage credentials for user=%s oidc_role=%s: %s",
            user_id,
            oidc_role,
            exc,
        )
        raise ConnectError(Code.INTERNAL, f"Failed to mint storage credentials: {exc}") from exc


def _require_active_task_attempt(db: ControllerDB, identity: VerifiedIdentity) -> None:
    """Refuse a task token unless the attempt it names is still active.

    Task tokens stay valid for 30 days and cannot be revoked, and a finished job's
    name can be reused. The attempt uid is unique, so its state bounds how long a
    task token can mint storage credentials.
    """
    if identity.role != TASK_ROLE:
        return
    if identity.attempt_uid is None:
        raise ConnectError(Code.PERMISSION_DENIED, "task token does not name an attempt")
    with db.read_snapshot() as snapshot:
        state = reads.attempt_state_for_uid(snapshot, identity.attempt_uid)
    if state is None or is_task_finished(state):
        raise ConnectError(Code.PERMISSION_DENIED, f"attempt {identity.attempt_uid} is not active")


def mint_storage_credentials(
    dependencies: StorageCredsDependencies,
    request: controller_pb2.Controller.MintStorageCredentialsRequest,
) -> controller_pb2.Controller.MintStorageCredentialsResponse:
    """Mint short-lived CoreWeave S3 credentials for the verified caller."""
    identity = authorize(AuthzAction.MINT_STORAGE_CREDENTIALS)
    if identity.audience is not None:
        raise ConnectError(Code.PERMISSION_DENIED, "endpoint-scoped token cannot mint storage credentials")
    _require_active_task_attempt(dependencies.db, identity)

    creds = mint_storage_credentials_for_user(
        dependencies,
        user_id=identity.user_id,
        duration_seconds=request.duration_seconds,
    )
    return controller_pb2.Controller.MintStorageCredentialsResponse(
        access_key_id=creds.access_key_id,
        secret_access_key=creds.secret_access_key,
        expiration=creds.expiration,
        session_token=creds.session_token or "",
    )
