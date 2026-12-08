# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for per-job CoreWeave S3 credential brokering, rotation, federation, and credential_process."""

import asyncio
import http.server
import json
import threading
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import httpx
import jwt as pyjwt
import pytest
import uvicorn
import yaml
from click.testing import CliRunner
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from google.protobuf import json_format
from iris.cli import auth as auth_cli
from iris.cli.main import iris as iris_cli
from iris.cluster.bundle import BundleStore
from iris.cluster.config import (
    OPENBAO_SA_TOKEN_DIR,
    OPENBAO_SA_TOKEN_PATH,
    AuthConfig,
    PeerConfig,
    StorageCredentialsBrokerConfig,
    load_config,
)
from iris.cluster.controller import reads, writes
from iris.cluster.controller import storage_creds as storage_creds_mod
from iris.cluster.controller.auth import (
    ADMIN_ROLE,
    DEFAULT_USER_ROLE,
    ENDPOINT_TOKEN_ROLE,
    FINELOG_AUDIENCE,
    TASK_ROLE,
    VERIFIED_IDENTITY_HEADER,
    WORKER_ROLE,
    NativeProxyAuthConfig,
    NativeProxyAuthMode,
    NativeProxyIdentityAuthenticator,
    create_controller_auth,
    finelog_token_provider,
    mint_worker_token,
    native_proxy_auth_policy,
    request_auth_policy,
)
from iris.cluster.controller.codec import reconstruct_launch_job_request
from iris.cluster.controller.controller import with_task_token
from iris.cluster.controller.dashboard import ControllerDashboard
from iris.cluster.controller.endpoint_service import EndpointServiceImpl
from iris.cluster.controller.native_proxy import NativeProxy
from iris.cluster.controller.projections.run_templates import RunTemplatesProjection
from iris.cluster.controller.reconcile import dispatch as reconcile_dispatch
from iris.cluster.controller.schema import jobs_table, task_attempts_table
from iris.cluster.controller.service import ControllerServiceImpl
from iris.cluster.controller.storage_creds import (
    BrokerStorageCredentials,
    FederatedStorageCredentials,
    create_storage_credentials_provider,
)
from iris.cluster.credential_process import fetch_storage_credentials
from iris.cluster.federation.manager import FederationManager
from iris.cluster.federation.peer import FederationPeer
from iris.cluster.federation.store import HandoffSpec
from iris.cluster.platforms.k8s.controller import _build_controller_deployment
from iris.cluster.types import JobName
from iris.managed_thread import get_thread_container
from iris.rpc import controller_pb2, job_pb2
from iris.rpc.auth import DASHBOARD_ROLE, FEDERATION_PEER_ROLE
from rigging.credentials import ClientCredentials
from rigging.cw_oidc import DEFAULT_K8S_SA_TOKEN_PATH, TemporaryS3Credentials
from rigging.server_auth import AuthDecision, AuthRequest, VerifiedIdentity, identity_scope
from rigging.timing import Duration, ExponentialBackoff, Timestamp
from rigging.token_authority import generate_ed25519_keypair
from sqlalchemy import update


@dataclass
class _MintCall:
    oidc_role: str
    bao_addr: str
    k8s_role: str | None
    k8s_mount: str
    cw_endpoint: str
    cw_org_id: str
    duration_seconds: int
    sa_token_path: Path = DEFAULT_K8S_SA_TOKEN_PATH


class _RecordingMinter:
    """Fake storage-credential minter returning distinct keys per call."""

    def __init__(self, *, session_token: str | None = "cw-sess-tok") -> None:
        self.calls: list[_MintCall] = []
        self._session_token = session_token
        self._seq = 0

    def __call__(
        self,
        oidc_role: str,
        *,
        bao_addr: str = "",
        bao_token: str | None = None,
        k8s_role: str | None = None,
        k8s_mount: str = "kubernetes",
        sa_token_path: Path | None = None,
        cw_endpoint: str = "https://api.coreweave.com",
        cw_org_id: str = "208261",
        duration_seconds: int = 3600,
    ) -> TemporaryS3Credentials:
        del bao_token
        self._seq += 1
        self.calls.append(
            _MintCall(
                oidc_role=oidc_role,
                bao_addr=bao_addr,
                k8s_role=k8s_role,
                k8s_mount=k8s_mount,
                cw_endpoint=cw_endpoint,
                cw_org_id=cw_org_id,
                duration_seconds=duration_seconds,
                sa_token_path=sa_token_path if sa_token_path is not None else DEFAULT_K8S_SA_TOKEN_PATH,
            )
        )
        return TemporaryS3Credentials(
            access_key_id=f"AKIA-{oidc_role}-{self._seq}",
            secret_access_key=f"secret-{oidc_role}-{duration_seconds}-{self._seq}",
            expiration="2099-12-07T22:00:00Z",
            session_token=self._session_token,
        )


def _broker_config(**overrides: object) -> StorageCredentialsBrokerConfig:
    defaults: dict[str, object] = {
        "openbao_addr": "http://openbao-active.openbao.svc.cluster.local:8200",
        "k8s_auth_mount": "kubernetes",
        "k8s_auth_role": "iris-hub",
        "cw_object_endpoint": "https://api.coreweave.com",
        "cw_org_id": "208261",
        "default_oidc_role": "cw-task-user",
        "user_oidc_roles": {"belay": "cw-task-belay", "loom": "cw-task-belay"},
        "ttl_seconds": 3600,
    }
    defaults.update(overrides)
    return StorageCredentialsBrokerConfig.model_validate(defaults)


def _make_service(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
    *,
    broker: StorageCredentialsBrokerConfig | None,
    minter: _RecordingMinter | None = None,
):
    auth = create_controller_auth(
        AuthConfig(
            trusted_cidrs=["10.0.0.0/8"],
            storage_credentials_broker=broker,
        ),
        cluster_name="cw-hub",
        signing_key_pem=generate_ed25519_keypair().private_pem,
    )
    storage_provider = (
        create_storage_credentials_provider(auth, minter=minter)
        if minter is not None
        else create_storage_credentials_provider(auth)
    )
    service = ControllerServiceImpl(
        controller=mock_controller,
        bundle_store=BundleStore(storage_dir=str(tmp_path / "bundles")),
        log_client=log_client,
        db=state._db,
        auth=auth,
        endpoint_service=EndpointServiceImpl(db=state._db),
        storage_creds_provider=storage_provider,
    )
    return service, auth


def _launch_simple_job(
    service: ControllerServiceImpl,
    name: str,
    *,
    user_id: str,
    role: str = DEFAULT_USER_ROLE,
    job_id_claim: str | None = None,
    container_profile: int = job_pb2.CONTAINER_PROFILE_UNSPECIFIED,
    secrets: dict[str, str] | None = None,
    env_vars: dict[str, str] | None = None,
) -> JobName:
    req = controller_pb2.Controller.LaunchJobRequest(
        name=name,
        container_profile=container_profile,
        entrypoint=job_pb2.RuntimeEntrypoint(
            run_command=job_pb2.CommandEntrypoint(argv=["python", "-c", "print('ok')"]),
        ),
        resources=job_pb2.ResourceSpecProto(cpu_millicores=1000, memory_bytes=1024**3),
        environment=job_pb2.EnvironmentConfig(secrets=secrets or {}, env_vars=env_vars or {}),
        replicas=1,
    )
    with identity_scope(VerifiedIdentity(user_id=user_id, role=role, job_id=job_id_claim)):
        resp = service.launch_job(req, None)
    return JobName.from_wire(resp.job_id)


def _create_running_attempt(state, job_id: JobName, *, attempt_id: int = 0) -> str:
    task_id = job_id.task(0)
    with state._db.transaction() as cur:
        uid = writes.insert_attempt(
            cur,
            task_id=task_id,
            attempt_id=attempt_id,
            worker_id=None,
            state=int(job_pb2.TASK_STATE_RUNNING),
            created_at_ms=Timestamp.now().epoch_ms(),
        )
    return str(uid)


def _post_connect_json(
    dashboard: ControllerDashboard,
    path: str,
    payload: dict[str, object],
    *,
    headers: dict[str, str] | None = None,
    client_ip: str = "203.0.113.10",
) -> httpx.Response:
    async def _send() -> httpx.Response:
        transport = httpx.ASGITransport(app=dashboard.app, client=(client_ip, 50000))
        async with httpx.AsyncClient(transport=transport, base_url="http://controller.test") as client:
            return await client.post(
                path,
                json=payload,
                headers={"content-type": "application/json", **(headers or {})},
            )

    return asyncio.run(_send())


def test_storage_credentials_broker_config_loads_from_yaml(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cluster.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "name": "cw-hub",
                "platform": {"local": {}},
                "auth": {
                    "trusted_cidrs": ["10.0.0.0/8"],
                    "storage_credentials_broker": {
                        "openbao_addr": "http://openbao-active.openbao.svc.cluster.local:8200",
                        "k8s_auth_mount": "k8s-cw-rno2a",
                        "k8s_auth_role": "iris-spoke-cw-rno2a",
                        "cw_object_endpoint": "https://cwobject.com",
                        "default_oidc_role": "cw-task-user",
                        "user_oidc_roles": {"belay": "cw-task-belay", "loom": "cw-task-belay"},
                        "ttl_seconds": 1800,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    loaded = load_config(cfg_path)
    assert loaded.auth is not None
    broker = loaded.auth.storage_credentials_broker
    assert broker is not None
    assert broker.openbao_addr == "http://openbao-active.openbao.svc.cluster.local:8200"
    assert broker.k8s_auth_mount == "k8s-cw-rno2a"
    assert broker.k8s_auth_role == "iris-spoke-cw-rno2a"
    assert broker.default_oidc_role == "cw-task-user"
    assert broker.user_oidc_roles == {"belay": "cw-task-belay", "loom": "cw-task-belay"}
    assert broker.ttl_seconds == 1800

    controller_auth = create_controller_auth(loaded.auth, cluster_name=loaded.name)
    assert controller_auth.storage_credentials_broker == broker


@pytest.mark.parametrize("role", [ADMIN_ROLE, DEFAULT_USER_ROLE])
def test_mint_storage_credentials_uses_default_role_for_user_and_admin_callers(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
    role: str,
) -> None:
    minter = _RecordingMinter()
    service, _ = _make_service(state, mock_controller, log_client, tmp_path, broker=_broker_config(), minter=minter)

    with identity_scope(VerifiedIdentity(user_id="alice@openathena.ai", role=role)):
        resp = service.mint_storage_credentials(controller_pb2.Controller.MintStorageCredentialsRequest(), None)

    assert resp.access_key_id == "AKIA-cw-task-user-1"
    assert resp.secret_access_key == "secret-cw-task-user-3600-1"
    assert resp.expiration == "2099-12-07T22:00:00Z"
    assert resp.session_token == "cw-sess-tok"
    assert minter.calls == [
        _MintCall(
            oidc_role="cw-task-user",
            bao_addr="http://openbao-active.openbao.svc.cluster.local:8200",
            k8s_role="iris-hub",
            k8s_mount="kubernetes",
            cw_endpoint="https://api.coreweave.com",
            cw_org_id="208261",
            duration_seconds=3600,
        )
    ]


@pytest.mark.parametrize("user_id", ["belay", "loom"])
def test_mint_storage_credentials_selects_user_oidc_role_override_for_active_task(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
    user_id: str,
) -> None:
    minter = _RecordingMinter()
    service, _ = _make_service(state, mock_controller, log_client, tmp_path, broker=_broker_config(), minter=minter)
    job_id = _launch_simple_job(service, f"/{user_id}/run", user_id=user_id)
    attempt_uid = _create_running_attempt(state, job_id)

    with identity_scope(
        VerifiedIdentity(user_id=user_id, role=TASK_ROLE, job_id=job_id.to_wire(), attempt_uid=attempt_uid)
    ):
        resp = service.mint_storage_credentials(controller_pb2.Controller.MintStorageCredentialsRequest(), None)

    assert resp.access_key_id == "AKIA-cw-task-belay-1"
    assert len(minter.calls) == 1
    assert minter.calls[0].oidc_role == "cw-task-belay"


def test_mint_storage_credentials_clamps_duration_to_broker_ttl(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
) -> None:
    minter = _RecordingMinter()
    service, _ = _make_service(
        state,
        mock_controller,
        log_client,
        tmp_path,
        broker=_broker_config(ttl_seconds=1800),
        minter=minter,
    )

    with identity_scope(VerifiedIdentity(user_id="alice", role=DEFAULT_USER_ROLE)):
        clamped = service.mint_storage_credentials(
            controller_pb2.Controller.MintStorageCredentialsRequest(duration_seconds=7200),
            None,
        )
        shorter = service.mint_storage_credentials(
            controller_pb2.Controller.MintStorageCredentialsRequest(duration_seconds=900),
            None,
        )

    assert clamped.secret_access_key == "secret-cw-task-user-1800-1"
    assert shorter.secret_access_key == "secret-cw-task-user-900-2"
    assert [call.duration_seconds for call in minter.calls] == [1800, 900]


@pytest.mark.parametrize(
    ("identity", "expected_code"),
    [
        (None, Code.UNAUTHENTICATED),
        (
            VerifiedIdentity(user_id="endpoint:/serve/foo", role=ENDPOINT_TOKEN_ROLE, audience="/serve/foo"),
            Code.PERMISSION_DENIED,
        ),
        (VerifiedIdentity(user_id="system:worker", role=WORKER_ROLE), Code.PERMISSION_DENIED),
        (VerifiedIdentity(user_id="viewer@example.com", role=DASHBOARD_ROLE), Code.PERMISSION_DENIED),
        (VerifiedIdentity(user_id="peer-cluster", role=FEDERATION_PEER_ROLE), Code.PERMISSION_DENIED),
        (VerifiedIdentity(user_id="alice", role=ADMIN_ROLE, audience="/serve/foo"), Code.PERMISSION_DENIED),
        (VerifiedIdentity(user_id="alice", role=TASK_ROLE, job_id=None), Code.PERMISSION_DENIED),
        (VerifiedIdentity(user_id="alice", role=TASK_ROLE, job_id="/alice/does-not-exist"), Code.PERMISSION_DENIED),
    ],
)
def test_mint_storage_credentials_denies_unauthorized_callers(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
    identity: VerifiedIdentity | None,
    expected_code: Code,
) -> None:
    minter = _RecordingMinter()
    service, _ = _make_service(state, mock_controller, log_client, tmp_path, broker=_broker_config(), minter=minter)

    if identity is None:
        with pytest.raises(ConnectError) as exc:
            service.mint_storage_credentials(controller_pb2.Controller.MintStorageCredentialsRequest(), None)
    else:
        with identity_scope(identity), pytest.raises(ConnectError) as exc:
            service.mint_storage_credentials(controller_pb2.Controller.MintStorageCredentialsRequest(), None)

    assert exc.value.code == expected_code
    assert minter.calls == []


def test_mint_storage_credentials_enforces_per_job_isolation_and_live_attempt_revocation(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
) -> None:
    """Distinct root jobs never share S3 keypairs, child jobs share their root's lease,
    and terminal jobs, dead/superseded attempts, sandboxes, and wrong owners are denied."""
    minter = _RecordingMinter()
    service, _ = _make_service(state, mock_controller, log_client, tmp_path, broker=_broker_config(), minter=minter)

    job1 = _launch_simple_job(service, "/alice/job-1", user_id="alice")
    job2 = _launch_simple_job(service, "/alice/job-2", user_id="alice")
    child1 = _launch_simple_job(
        service,
        "/alice/job-1/child",
        user_id="alice",
        role=TASK_ROLE,
        job_id_claim=job1.to_wire(),
    )
    sandbox = _launch_simple_job(
        service,
        "/alice/sandbox",
        user_id="alice",
        container_profile=job_pb2.CONTAINER_PROFILE_SANDBOX,
    )

    uid1 = _create_running_attempt(state, job1, attempt_id=0)
    uid2 = _create_running_attempt(state, job2, attempt_id=0)
    uid_child = _create_running_attempt(state, child1, attempt_id=0)
    uid_sandbox = _create_running_attempt(state, sandbox, attempt_id=0)

    with identity_scope(VerifiedIdentity(user_id="alice", role=TASK_ROLE, job_id=job1.to_wire(), attempt_uid=uid1)):
        creds1 = service.mint_storage_credentials(controller_pb2.Controller.MintStorageCredentialsRequest(), None)
    with identity_scope(VerifiedIdentity(user_id="alice", role=TASK_ROLE, job_id=job2.to_wire(), attempt_uid=uid2)):
        creds2 = service.mint_storage_credentials(controller_pb2.Controller.MintStorageCredentialsRequest(), None)
    with identity_scope(
        VerifiedIdentity(user_id="alice", role=TASK_ROLE, job_id=child1.to_wire(), attempt_uid=uid_child)
    ):
        creds_child = service.mint_storage_credentials(controller_pb2.Controller.MintStorageCredentialsRequest(), None)

    # Distinct root jobs get distinct S3 keypairs; child stays within its root's trust boundary.
    assert creds1.access_key_id != creds2.access_key_id
    assert creds_child.access_key_id == creds1.access_key_id

    # Sandbox job is denied even if a task token were somehow presented.
    with (
        identity_scope(
            VerifiedIdentity(user_id="alice", role=TASK_ROLE, job_id=sandbox.to_wire(), attempt_uid=uid_sandbox)
        ),
        pytest.raises(ConnectError) as exc,
    ):
        service.mint_storage_credentials(controller_pb2.Controller.MintStorageCredentialsRequest(), None)
    assert exc.value.code == Code.PERMISSION_DENIED

    # Wrong owner claiming job1 is denied.
    with (
        identity_scope(VerifiedIdentity(user_id="mallory", role=TASK_ROLE, job_id=job1.to_wire(), attempt_uid=uid1)),
        pytest.raises(ConnectError) as exc,
    ):
        service.mint_storage_credentials(controller_pb2.Controller.MintStorageCredentialsRequest(), None)
    assert exc.value.code == Code.PERMISSION_DENIED

    # Unknown / wrong attempt_uid for job1 is denied.
    with (
        identity_scope(VerifiedIdentity(user_id="alice", role=TASK_ROLE, job_id=job1.to_wire(), attempt_uid=uid2)),
        pytest.raises(ConnectError) as exc,
    ):
        service.mint_storage_credentials(controller_pb2.Controller.MintStorageCredentialsRequest(), None)
    assert exc.value.code == Code.PERMISSION_DENIED

    # Once attempt 0 finishes (e.g. failed/superseded by attempt 1), attempt 0's token is revoked.
    with state._db.transaction() as cur:
        cur.execute(
            update(task_attempts_table)
            .where(task_attempts_table.c.attempt_uid == uid1)
            .values(state=int(job_pb2.TASK_STATE_FAILED))
        )
    with (
        identity_scope(VerifiedIdentity(user_id="alice", role=TASK_ROLE, job_id=job1.to_wire(), attempt_uid=uid1)),
        pytest.raises(ConnectError) as exc,
    ):
        service.mint_storage_credentials(controller_pb2.Controller.MintStorageCredentialsRequest(), None)
    assert exc.value.code == Code.PERMISSION_DENIED

    # A new running attempt for job1 succeeds, until job1 itself becomes terminal.
    uid1_retry = _create_running_attempt(state, job1, attempt_id=1)
    with identity_scope(
        VerifiedIdentity(user_id="alice", role=TASK_ROLE, job_id=job1.to_wire(), attempt_uid=uid1_retry)
    ):
        retry_creds = service.mint_storage_credentials(controller_pb2.Controller.MintStorageCredentialsRequest(), None)
    assert retry_creds.access_key_id == creds1.access_key_id

    with state._db.transaction() as cur:
        cur.execute(update(jobs_table).where(jobs_table.c.job_id == job1).values(state=int(job_pb2.JOB_STATE_KILLED)))
    with (
        identity_scope(VerifiedIdentity(user_id="alice", role=TASK_ROLE, job_id=job1.to_wire(), attempt_uid=uid1_retry)),
        pytest.raises(ConnectError) as exc,
    ):
        service.mint_storage_credentials(controller_pb2.Controller.MintStorageCredentialsRequest(), None)
    assert exc.value.code == Code.PERMISSION_DENIED


def test_mint_storage_credentials_unconfigured_broker_returns_failed_precondition(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
) -> None:
    service, _ = _make_service(state, mock_controller, log_client, tmp_path, broker=None)

    with identity_scope(VerifiedIdentity(user_id="alice", role=DEFAULT_USER_ROLE)), pytest.raises(ConnectError) as exc:
        service.mint_storage_credentials(controller_pb2.Controller.MintStorageCredentialsRequest(), None)

    assert exc.value.code == Code.FAILED_PRECONDITION


def test_mint_storage_credentials_connect_endpoint_enforces_token_roles_and_attempt_binding(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
) -> None:
    """Exercise the real Connect ASGI endpoint + PolicyAuthInterceptor + attempt-bound task JWT."""
    minter = _RecordingMinter()
    service, auth = _make_service(
        state,
        mock_controller,
        log_client,
        tmp_path,
        broker=_broker_config(ttl_seconds=1800),
        minter=minter,
    )
    assert auth.jwt_manager is not None
    job_id = _launch_simple_job(service, "/belay/train-run", user_id="belay")
    attempt_uid = _create_running_attempt(state, job_id)
    dashboard = ControllerDashboard(service, auth_provider="cidr", auth_policy=request_auth_policy(auth))
    rpc_path = "/iris.cluster.ControllerService/MintStorageCredentials"

    assert _post_connect_json(dashboard, rpc_path, {}).status_code == 401

    endpoint_token = auth.jwt_manager.create_endpoint_token("/serve/foo", key_id="ep1")
    assert (
        _post_connect_json(dashboard, rpc_path, {}, headers={"authorization": f"Bearer {endpoint_token}"}).status_code
        == 403
    )

    worker_token = mint_worker_token(auth.jwt_manager)
    assert (
        _post_connect_json(dashboard, rpc_path, {}, headers={"authorization": f"Bearer {worker_token}"}).status_code
        == 403
    )

    # Attempt-bound task token for active /belay/train-run succeeds.
    task_token = auth.jwt_manager.create_task_token(job_id, attempt_uid=attempt_uid)
    ok_resp = _post_connect_json(
        dashboard,
        rpc_path,
        {"durationSeconds": 3600},
        headers={"authorization": f"Bearer {task_token}"},
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json() == {
        "accessKeyId": "AKIA-cw-task-belay-1",
        "secretAccessKey": "secret-cw-task-belay-1800-1",
        "expiration": "2099-12-07T22:00:00Z",
        "sessionToken": "cw-sess-tok",
    }

    # Stale attempt token for a non-existent attempt_uid is rejected with 403.
    stale_token = auth.jwt_manager.create_task_token(job_id, attempt_uid="deadbeef")
    assert (
        _post_connect_json(dashboard, rpc_path, {}, headers={"authorization": f"Bearer {stale_token}"}).status_code
        == 403
    )


def test_cli_auth_cw_s3_creds_prints_credential_process_json_using_task_token(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    minter = _RecordingMinter()
    service, auth = _make_service(
        state,
        mock_controller,
        log_client,
        tmp_path,
        broker=_broker_config(ttl_seconds=1800),
        minter=minter,
    )
    assert auth.jwt_manager is not None
    job_id = _launch_simple_job(service, "/belay/train-run", user_id="belay")
    attempt_uid = _create_running_attempt(state, job_id)
    dashboard = ControllerDashboard(service, auth_provider="cidr", auth_policy=request_auth_policy(auth))
    task_token = auth.jwt_manager.create_task_token(job_id, attempt_uid=attempt_uid)
    captured_urls: list[str] = []

    class _AsgiRpcClient:
        def __init__(self, url: str, credentials: ClientCredentials | None) -> None:
            captured_urls.append(url)
            self._headers = credentials.headers() if credentials is not None else {}

        def __enter__(self):
            return self

        def __exit__(self, *exc_info) -> None:
            pass

        def mint_storage_credentials(
            self, request: controller_pb2.Controller.MintStorageCredentialsRequest
        ) -> controller_pb2.Controller.MintStorageCredentialsResponse:
            response = _post_connect_json(
                dashboard,
                "/iris.cluster.ControllerService/MintStorageCredentials",
                json_format.MessageToDict(request),
                headers=self._headers,
            )
            assert response.status_code == 200, response.text
            return json_format.ParseDict(response.json(), controller_pb2.Controller.MintStorageCredentialsResponse())

    monkeypatch.setattr(auth_cli, "rpc_client", _AsgiRpcClient)
    monkeypatch.setenv("IRIS_CONTROLLER_ADDRESS", "http://iris-controller.iris.svc.cluster.local:10000")
    monkeypatch.setenv("IRIS_TASK_TOKEN", task_token)

    result = CliRunner().invoke(iris_cli, ["auth", "cw-s3-creds", "--duration", "3600"])
    assert result.exit_code == 0, result.output
    assert captured_urls == ["http://iris-controller.iris.svc.cluster.local:10000"]
    assert json.loads(result.output) == {
        "Version": 1,
        "AccessKeyId": "AKIA-cw-task-belay-1",
        "SecretAccessKey": "secret-cw-task-belay-1800-1",
        "Expiration": "2099-12-07T22:00:00Z",
        "SessionToken": "cw-sess-tok",
    }


def test_launch_job_strips_caller_cw_keys_without_persisting_static_keys(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
) -> None:
    minter = _RecordingMinter()
    service, _ = _make_service(
        state,
        mock_controller,
        log_client,
        tmp_path,
        broker=_broker_config(ttl_seconds=3600),
        minter=minter,
    )
    job_id = _launch_simple_job(
        service,
        "/alice/auto-mint-job",
        user_id="alice",
        secrets={"CW_KEY_ID": "static-caller-key", "CW_KEY_SECRET": "static-caller-secret", "HF_TOKEN": "hf-1"},
        env_vars={"CW_KEY_ID": "env-caller-key", "CW_KEY_SECRET": "env-caller-secret", "KEEP": "yes"},
    )

    assert len(minter.calls) == 1
    assert minter.calls[0].oidc_role == "cw-task-user"
    assert minter.calls[0].duration_seconds == 3600

    with state._db.read_snapshot() as q:
        job_row = reads.get_job_detail(q, job_id)
    assert job_row is not None
    stored = reconstruct_launch_job_request(job_row, workdir_files={})
    # Broker-managed jobs never persist static CoreWeave keys in SQLite job_config.
    assert "CW_KEY_ID" not in stored.environment.secrets
    assert "CW_KEY_SECRET" not in stored.environment.secrets
    assert stored.environment.secrets["HF_TOKEN"] == "hf-1"
    assert "CW_KEY_ID" not in stored.environment.env_vars
    assert "CW_KEY_SECRET" not in stored.environment.env_vars
    assert stored.environment.env_vars["KEEP"] == "yes"


def test_launch_job_sandbox_strips_cw_keys_without_minting(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
) -> None:
    minter = _RecordingMinter()
    service, _ = _make_service(state, mock_controller, log_client, tmp_path, broker=_broker_config(), minter=minter)
    job_id = _launch_simple_job(
        service,
        "/alice/sandbox-job",
        user_id="alice",
        container_profile=job_pb2.CONTAINER_PROFILE_SANDBOX,
        secrets={"CW_KEY_ID": "static-key", "CW_KEY_SECRET": "static-secret"},
    )

    assert minter.calls == []
    with state._db.read_snapshot() as q:
        job_row = reads.get_job_detail(q, job_id)
    assert job_row is not None
    stored = reconstruct_launch_job_request(job_row, workdir_files={})
    assert "CW_KEY_ID" not in stored.environment.secrets
    assert "CW_KEY_SECRET" not in stored.environment.secrets


def test_finelog_token_provider_mints_finelog_audience_jwt() -> None:
    keypair = generate_ed25519_keypair()
    auth = create_controller_auth(
        AuthConfig(trusted_cidrs=["127.0.0.1/32"]),
        cluster_name="marin",
        signing_key_pem=keypair.private_pem,
    )
    assert auth.jwt_manager is not None
    provider = finelog_token_provider(auth.jwt_manager, cluster_name="marin")
    token = provider.get_token()
    claims = pyjwt.decode(token, keypair.public_pem, algorithms=["EdDSA"], audience=FINELOG_AUDIENCE, issuer="marin")
    assert claims["sub"] == "marin"
    assert claims["aud"] == FINELOG_AUDIENCE


class _RotatingMinter:
    """Deterministic fake minter keyed to an injectable clock, with failure injection."""

    def __init__(self, clock) -> None:
        self._clock = clock
        self.calls: list[tuple[str, int]] = []
        self.version = 0
        self.fail_next = False

    def __call__(
        self,
        oidc_role: str,
        *,
        bao_addr: str = "",
        bao_token: str | None = None,
        k8s_role: str | None = None,
        k8s_mount: str = "kubernetes",
        sa_token_path: Path | None = None,
        cw_endpoint: str = "https://api.coreweave.com",
        cw_org_id: str = "208261",
        duration_seconds: int = 3600,
    ) -> TemporaryS3Credentials:
        del bao_addr, bao_token, k8s_role, k8s_mount, sa_token_path, cw_endpoint, cw_org_id
        self.calls.append((oidc_role, duration_seconds))
        if self.fail_next:
            raise RuntimeError("openbao temporarily unavailable")
        self.version += 1
        expires_at = self._clock().add(Duration.from_seconds(duration_seconds))
        return TemporaryS3Credentials(
            access_key_id=f"AKIA-{oidc_role}-v{self.version}",
            secret_access_key=f"SECRET-{oidc_role}-v{self.version}",
            expiration=datetime.fromtimestamp(expires_at.epoch_seconds(), tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            session_token=None,
        )


def test_broker_caches_per_job_rotates_at_half_ttl_and_survives_outage() -> None:
    """BrokerStorageCredentials isolates keys per root job, rotates at half-TTL,
    and falls back to unexpired leases with 30s backoff during OpenBao outages."""
    now = [Timestamp.from_seconds(1_800_000_000)]
    minter = _RotatingMinter(lambda: now[0])
    broker = BrokerStorageCredentials(
        broker=_broker_config(ttl_seconds=3600),
        minter=minter,
        clock=lambda: now[0],
    )

    job1_v1 = broker.credentials_for_job("/alice/job-1", user_id="alice")
    job2_v1 = broker.credentials_for_job("/alice/job-2", user_id="alice")
    assert job1_v1 is not None and job2_v1 is not None
    assert job1_v1.access_key_id != job2_v1.access_key_id
    assert len(minter.calls) == 2

    # Within half-TTL (1800s), repeated reads reuse each job's own cached lease.
    now[0] = now[0].add(Duration.from_seconds(1700))
    assert broker.credentials_for_job("/alice/job-1", user_id="alice") == job1_v1
    assert len(minter.calls) == 2

    # Past half-TTL with OpenBao down: returns unexpired lease and backs off 30s.
    now[0] = now[0].add(Duration.from_seconds(200))
    minter.fail_next = True
    assert broker.credentials_for_job("/alice/job-1", user_id="alice") == job1_v1
    assert len(minter.calls) == 3
    now[0] = now[0].add(Duration.from_seconds(10))
    assert broker.credentials_for_job("/alice/job-1", user_id="alice") == job1_v1
    assert len(minter.calls) == 3

    # After 30s backoff and OpenBao recovery, job-1 rotates to a new keypair.
    now[0] = now[0].add(Duration.from_seconds(30))
    minter.fail_next = False
    job1_v2 = broker.credentials_for_job("/alice/job-1", user_id="alice")
    assert job1_v2 is not None
    assert job1_v2.access_key_id != job1_v1.access_key_id
    assert len(minter.calls) == 4


def test_federation_handoff_and_sync_distribute_isolated_per_job_leases_to_spoke(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
) -> None:
    """Hub delivers initial per-root-job leases on handoff and rotates/evicts them
    per peer via FederationSync; spokes never share keys across root jobs or leak
    leases for jobs assigned to other peers."""
    now = [Timestamp.from_seconds(1_800_000_000)]
    minter = _RotatingMinter(lambda: now[0])
    hub_provider = BrokerStorageCredentials(
        broker=_broker_config(ttl_seconds=3600),
        minter=minter,
        clock=lambda: now[0],
    )

    hub_keys = generate_ed25519_keypair()
    spoke_auth = create_controller_auth(
        AuthConfig(
            trusted_cidrs=["127.0.0.1/32"],
            federation_peers={"marin": hub_keys.public_pem},
            allowed_submitters=["alice", "belay"],
        ),
        cluster_name="cw-rno2a",
        signing_key_pem=generate_ed25519_keypair().private_pem,
    )
    spoke_provider = FederatedStorageCredentials(clock=lambda: now[0])
    spoke_service = ControllerServiceImpl(
        controller=mock_controller,
        bundle_store=BundleStore(storage_dir=str(tmp_path / "spoke-bundles")),
        log_client=log_client,
        db=state._db,
        auth=spoke_auth,
        endpoint_service=EndpointServiceImpl(db=state._db),
        storage_creds_provider=spoke_provider,
    )

    # Hub hands off two distinct root jobs to spoke cw-rno2a with initial leases.
    handoff_reqs: list[controller_pb2.Controller.LaunchJobRequest] = []
    for job_wire, owner in (("/alice/job-a", "alice"), ("/belay/job-b", "belay")):
        handoff_req = controller_pb2.Controller.LaunchJobRequest(
            name=job_wire,
            entrypoint=job_pb2.RuntimeEntrypoint(
                run_command=job_pb2.CommandEntrypoint(argv=["python", "-c", "print('ok')"]),
            ),
            resources=job_pb2.ResourceSpecProto(cpu_millicores=1000, memory_bytes=1024**3),
            environment=job_pb2.EnvironmentConfig(secrets={"HF_TOKEN": "hf-keep"}),
            replicas=1,
            federation=controller_pb2.Controller.FederationHandoff(
                requester_id="marin",
                owner_principal=owner,
                submitting_user=owner,
                handoff_nonce=f"nonce-{owner}",
            ),
        )
        hub_provider.prepare_handoff_request(handoff_req, root_job_id=job_wire, user_id=owner)
        handoff_reqs.append(handoff_req)
        with identity_scope(VerifiedIdentity(user_id="marin", role=FEDERATION_PEER_ROLE)):
            spoke_service.launch_job(handoff_req, None)

    lease1_v1 = handoff_reqs[0].federation.storage_credentials
    lease2_v1 = handoff_reqs[1].federation.storage_credentials
    assert lease1_v1.access_key_id and lease2_v1.access_key_id
    assert lease1_v1.access_key_id != lease2_v1.access_key_id

    uid_a = _create_running_attempt(state, JobName.from_wire("/alice/job-a"))
    uid_b = _create_running_attempt(state, JobName.from_wire("/belay/job-b"))

    # Immediately after handoff (before any FederationSync), each job pulls its own distinct lease.
    with identity_scope(VerifiedIdentity(user_id="alice", role=TASK_ROLE, job_id="/alice/job-a", attempt_uid=uid_a)):
        got_a_v1 = spoke_service.mint_storage_credentials(
            controller_pb2.Controller.MintStorageCredentialsRequest(), None
        )
    with identity_scope(VerifiedIdentity(user_id="belay", role=TASK_ROLE, job_id="/belay/job-b", attempt_uid=uid_b)):
        got_b_v1 = spoke_service.mint_storage_credentials(
            controller_pb2.Controller.MintStorageCredentialsRequest(), None
        )
    assert got_a_v1.access_key_id == lease1_v1.access_key_id
    assert got_b_v1.access_key_id == lease2_v1.access_key_id
    assert got_a_v1.access_key_id != got_b_v1.access_key_id

    # Spoke has no local broker, so CLI user callers cannot mint directly on a spoke.
    with identity_scope(VerifiedIdentity(user_id="alice", role=DEFAULT_USER_ROLE)), pytest.raises(ConnectError) as exc:
        spoke_service.mint_storage_credentials(controller_pb2.Controller.MintStorageCredentialsRequest(), None)
    assert exc.value.code == Code.FAILED_PRECONDITION

    # Advance past half-TTL; first sync triggers background rotation without blocking,
    # next sync delivers rotated job-a and drops job-b (simulating job-b finished on hub).
    now[0] = now[0].add(Duration.from_seconds(1801))
    first_bundle = hub_provider.federation_bundle_for_jobs([("/alice/job-a", "alice")])
    assert first_bundle is not None
    assert first_bundle.job_leases["/alice/job-a"].access_key_id == lease1_v1.access_key_id
    hub_provider.flush_refreshes()
    bundle_v2 = hub_provider.federation_bundle_for_jobs([("/alice/job-a", "alice")])
    assert bundle_v2 is not None
    sync_req = controller_pb2.Controller.FederationSyncRequest(requester_id="marin", storage_credentials=bundle_v2)
    with identity_scope(VerifiedIdentity(user_id="marin", role=FEDERATION_PEER_ROLE)):
        spoke_service.federation_sync(sync_req, None)

    with identity_scope(VerifiedIdentity(user_id="alice", role=TASK_ROLE, job_id="/alice/job-a", attempt_uid=uid_a)):
        got_a_v2 = spoke_service.mint_storage_credentials(
            controller_pb2.Controller.MintStorageCredentialsRequest(), None
        )
    assert got_a_v2.access_key_id != got_a_v1.access_key_id

    # Evicted job-b now gets UNAVAILABLE rather than falling back to job-a's key.
    with (
        identity_scope(VerifiedIdentity(user_id="belay", role=TASK_ROLE, job_id="/belay/job-b", attempt_uid=uid_b)),
        pytest.raises(ConnectError) as exc,
    ):
        spoke_service.mint_storage_credentials(controller_pb2.Controller.MintStorageCredentialsRequest(), None)
    assert exc.value.code == Code.UNAVAILABLE


def test_federation_manager_attaches_handoff_lease_and_syncs_peer_scoped_jobs() -> None:
    """FederationManager strips CW_KEY_* from handoffs, attaches the initial lease
    on FederationHandoff, and pushes only each peer's active jobs on FederationSync."""
    now = [Timestamp.from_seconds(1_800_000_000)]
    minter = _RotatingMinter(lambda: now[0])
    hub_provider = BrokerStorageCredentials(
        broker=_broker_config(ttl_seconds=3600),
        minter=minter,
        clock=lambda: now[0],
    )

    queued_req = controller_pb2.Controller.LaunchJobRequest(
        name="/alice/queued-job",
        environment=job_pb2.EnvironmentConfig(
            secrets={"CW_KEY_ID": "caller-key", "CW_KEY_SECRET": "caller-secret", "HF_TOKEN": "hf-1"},
            env_vars={"CW_KEY_ID": "env-key", "CW_KEY_SECRET": "env-secret"},
        ),
    )

    captured_handoffs: list[controller_pb2.Controller.LaunchJobRequest] = []
    captured_syncs: list[controller_pb2.Controller.FederationSyncRequest] = []

    class _FakePeerConn:
        def launch_job(self, req):
            captured_handoffs.append(req)
            return controller_pb2.Controller.LaunchJobResponse(job_id=req.name)

        def list_backends(self):
            return []

        def terminate_job(self, job_id):
            del job_id

        def federation_sync(self, req):
            captured_syncs.append(req)
            return controller_pb2.Controller.FederationSyncResponse()

        def shutdown(self):
            pass

    class _FakeStore:
        def __init__(self, spec: HandoffSpec) -> None:
            self._spec = spec
            self.handed_off: list[JobName] = []

        def pending_handoffs(self):
            return [self._spec]

        def pending_cancels(self):
            return []

        def mark_handed_off(self, job_id):
            self.handed_off.append(job_id)

        def read_cursor(self, peer_id):
            del peer_id
            return ""

        def apply_sync_batch(self, *args, **kwargs):
            del args, kwargs

        def active_storage_credential_jobs(self, peer_id):
            return [("/alice/queued-job", "alice")] if peer_id == "cw-rno2a" else []

    peer = FederationPeer("cw-rno2a", PeerConfig(controller_address="http://peer"), _FakePeerConn())
    spec = HandoffSpec(
        local_job_id=JobName.from_wire("/alice/queued-job"),
        peer_id="cw-rno2a",
        owner_principal="alice",
        submitting_user="alice",
        request=queued_req,
        handoff_nonce="nonce-1",
    )
    manager = FederationManager(
        [peer],
        threads=get_thread_container(),
        store=_FakeStore(spec),
        cluster_id="marin",
        storage_creds=hub_provider,
    )
    manager.sync_once()

    assert len(captured_handoffs) == 1
    delivered = captured_handoffs[0]
    assert "CW_KEY_ID" not in delivered.environment.secrets
    assert "CW_KEY_ID" not in delivered.environment.env_vars
    assert delivered.environment.secrets["HF_TOKEN"] == "hf-1"
    assert delivered.federation.HasField("storage_credentials")
    handoff_key = delivered.federation.storage_credentials.access_key_id
    assert handoff_key.startswith("AKIA-cw-task-user-")

    assert len(captured_syncs) == 1
    assert list(captured_syncs[0].storage_credentials.job_leases.keys()) == ["/alice/queued-job"]
    assert captured_syncs[0].storage_credentials.job_leases["/alice/queued-job"].access_key_id == handoff_key


def test_federated_provider_ignores_unparseable_expiration() -> None:
    """Federated leases with malformed expirations are skipped instead of cached."""
    now = Timestamp.from_seconds(1_800_000_000)
    spoke = FederatedStorageCredentials(clock=lambda: now)
    bad_bundle = controller_pb2.Controller.FederationStorageCredentials(
        job_leases={
            "/alice/job-1": controller_pb2.Controller.StorageCredentialsLease(
                access_key_id="AKIA-BAD",
                secret_access_key="SEC-BAD",
                expiration="not-an-iso-timestamp",
            )
        }
    )
    spoke.receive_federated("marin", bad_bundle)
    assert spoke.credentials_for_job("/alice/job-1", user_id="alice") is None


def _start_mint_http_server(
    responses: list[tuple[int, dict[str, object]]],
) -> tuple[http.server.HTTPServer, str, list[str]]:
    seen_auth: list[str] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            assert self.path == "/iris.cluster.ControllerService/MintStorageCredentials"
            seen_auth.append(self.headers.get("Authorization", ""))
            status, body = responses.pop(0)
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{port}", seen_auth


def test_credential_process_helper_caches_and_rotates_omitting_empty_session_token(tmp_path: Path) -> None:
    """The stdlib helper caches via flock, omits empty SessionToken, and rotates near expiry."""
    exp_v1 = (datetime.now(UTC) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    exp_v2 = (datetime.now(UTC) + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    server, url, seen_auth = _start_mint_http_server(
        [
            (200, {"accessKeyId": "AKIA-V1", "secretAccessKey": "SECRET-V1", "expiration": exp_v1, "sessionToken": ""}),
            (200, {"accessKeyId": "AKIA-V2", "secretAccessKey": "SECRET-V2", "expiration": exp_v2}),
        ]
    )
    try:
        token_file = tmp_path / ".iris-task-token"
        token_file.write_text("signed-task-jwt-1", encoding="utf-8")
        cache_dir = tmp_path / "cache"

        first = fetch_storage_credentials(
            controller_address=url,
            token_file=str(token_file),
            attempt_uid="att-1",
            cache_dir=cache_dir,
            refresh_margin=900,
        )
        assert first == {
            "Version": 1,
            "AccessKeyId": "AKIA-V1",
            "SecretAccessKey": "SECRET-V1",
            "Expiration": exp_v1,
        }
        assert "SessionToken" not in first

        # Cached within refresh margin: no second HTTP request.
        assert (
            fetch_storage_credentials(
                controller_address=url,
                token_file=str(token_file),
                attempt_uid="att-1",
                cache_dir=cache_dir,
                refresh_margin=900,
            )
            == first
        )
        assert seen_auth == ["Bearer signed-task-jwt-1"]

        # Within refresh margin of expiry: pulls rotated V2.
        rotated = fetch_storage_credentials(
            controller_address=url,
            token_file=str(token_file),
            attempt_uid="att-1",
            cache_dir=cache_dir,
            refresh_margin=7200,
        )
        assert rotated["AccessKeyId"] == "AKIA-V2"
        assert len(seen_auth) == 2
    finally:
        server.shutdown()


def test_credential_process_helper_retries_transient_503(tmp_path: Path) -> None:
    """Transient HTTP 503 responses are retried before failing."""
    exp = (datetime.now(UTC) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    server, url, seen_auth = _start_mint_http_server(
        [
            (503, {"code": "unavailable", "message": "warming up"}),
            (200, {"accessKeyId": "AKIA-RETRY", "secretAccessKey": "SECRET-RETRY", "expiration": exp}),
        ]
    )
    try:
        token_file = tmp_path / ".iris-task-token"
        token_file.write_text("signed-task-jwt-retry", encoding="utf-8")
        creds = fetch_storage_credentials(
            controller_address=url,
            token_file=str(token_file),
            attempt_uid="att-retry",
            cache_dir=tmp_path / "cache",
        )
        assert creds["AccessKeyId"] == "AKIA-RETRY"
        assert len(seen_auth) == 2
    finally:
        server.shutdown()


def test_credential_process_helper_fails_fast_on_403(tmp_path: Path) -> None:
    """HTTP 403 for a revoked/terminal attempt fails in one request without retrying."""
    server, url, seen_auth = _start_mint_http_server(
        [(403, {"code": "permission_denied", "message": "Task attempt is no longer active"})]
    )
    try:
        token_file = tmp_path / ".iris-task-token"
        token_file.write_text("signed-task-jwt-revoked", encoding="utf-8")
        with pytest.raises(RuntimeError, match="HTTP 403"):
            fetch_storage_credentials(
                controller_address=url,
                token_file=str(token_file),
                attempt_uid="att-revoked",
                cache_dir=tmp_path / "cache",
            )
        assert len(seen_auth) == 1
    finally:
        server.shutdown()


def test_credential_process_helper_adapts_default_margin_for_short_ttls(tmp_path: Path) -> None:
    """With default refresh_margin=None, short leases (e.g. 120s) still cache instead of
    thrashing on every call against the 900s production margin."""
    exp_v1 = (datetime.now(UTC) + timedelta(seconds=120)).strftime("%Y-%m-%dT%H:%M:%SZ")
    server, url, seen_auth = _start_mint_http_server(
        [(200, {"accessKeyId": "AKIA-SHORT", "secretAccessKey": "SECRET-SHORT", "expiration": exp_v1})]
    )
    try:
        token_file = tmp_path / ".iris-task-token"
        token_file.write_text("signed-task-jwt-short", encoding="utf-8")
        cache_dir = tmp_path / "cache"
        first = fetch_storage_credentials(
            controller_address=url,
            token_file=str(token_file),
            attempt_uid="att-short",
            cache_dir=cache_dir,
        )
        second = fetch_storage_credentials(
            controller_address=url,
            token_file=str(token_file),
            attempt_uid="att-short",
            cache_dir=cache_dir,
        )
        assert first == second
        assert len(seen_auth) == 1
    finally:
        server.shutdown()


def test_k8s_auth_audience_selects_projected_sa_token_path_and_deployment_mount() -> None:
    """Configuring k8s_auth_audience passes the projected OpenBao SA token path and
    mounts the projected serviceAccountToken volume in the controller Deployment."""
    minter = _RecordingMinter()
    broker = BrokerStorageCredentials(
        broker=_broker_config(k8s_auth_audience="vault"),
        minter=minter,
    )
    creds = broker.credentials_for_job("/alice/job-1", user_id="alice")
    assert creds is not None
    assert len(minter.calls) == 1
    assert minter.calls[0].sa_token_path == OPENBAO_SA_TOKEN_PATH

    dep = _build_controller_deployment(
        namespace="iris-ci",
        image="ghcr.io/marin-community/iris-controller:test",
        port=10000,
        node_selector={"marin.oa.dev/control-plane": "true"},
        openbao_sa_audience="vault",
    )
    pod_spec = dep["spec"]["template"]["spec"]
    mounts = {m["name"]: m for m in pod_spec["containers"][0]["volumeMounts"]}
    assert mounts["openbao-sa-token"] == {
        "name": "openbao-sa-token",
        "mountPath": OPENBAO_SA_TOKEN_DIR,
        "readOnly": True,
    }
    volumes = {v["name"]: v for v in pod_spec["volumes"]}
    token_source = volumes["openbao-sa-token"]["projected"]["sources"][0]["serviceAccountToken"]
    assert token_source["audience"] == "vault"
    assert token_source["path"] == "token"


def test_spoke_persists_managed_flag_across_restart_and_preserves_direct_submissions(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
) -> None:
    """Managed storage credentials are persisted per job in job_config:
    1. An empty FederationSync on a spoke must not strip static CW keys from direct
       local submissions.
    2. After a spoke restart (empty in-memory FederatedStorageCredentials before the
       first hub sync), a federated job still dispatches with managed_storage_credentials=True
       and child jobs inherit the managed flag."""
    now = Timestamp.from_seconds(1_800_000_000)
    hub_keys = generate_ed25519_keypair()
    spoke_auth = create_controller_auth(
        AuthConfig(
            trusted_cidrs=["127.0.0.1/32"],
            federation_peers={"marin": hub_keys.public_pem},
            allowed_submitters=["alice", "bob"],
        ),
        cluster_name="cw-rno2a",
        signing_key_pem=generate_ed25519_keypair().private_pem,
    )
    spoke_provider = FederatedStorageCredentials(clock=lambda: now)
    spoke_service = ControllerServiceImpl(
        controller=mock_controller,
        bundle_store=BundleStore(storage_dir=str(tmp_path / "spoke-bundles")),
        log_client=log_client,
        db=state._db,
        auth=spoke_auth,
        endpoint_service=EndpointServiceImpl(db=state._db),
        storage_creds_provider=spoke_provider,
    )

    # Empty FederationSync arrives from hub before any local submission.
    empty_sync = controller_pb2.Controller.FederationSyncRequest(
        requester_id="marin",
        storage_credentials=controller_pb2.Controller.FederationStorageCredentials(),
    )
    with identity_scope(VerifiedIdentity(user_id="marin", role=FEDERATION_PEER_ROLE)):
        spoke_service.federation_sync(empty_sync, None)

    # Direct local submission to the spoke keeps its static CW keys and managed=False.
    local_job_id = _launch_simple_job(
        spoke_service,
        "/bob/local-job",
        user_id="bob",
        secrets={"CW_KEY_ID": "bob-static-key", "CW_KEY_SECRET": "bob-static-secret"},
    )
    with state._db.read_snapshot() as q:
        local_detail = reads.get_job_detail(q, local_job_id)
        assert local_detail is not None
        assert bool(local_detail.managed_storage_credentials) is False
        local_stored = reconstruct_launch_job_request(local_detail, workdir_files={})
        assert local_stored.environment.secrets["CW_KEY_ID"] == "bob-static-key"
        assert local_stored.environment.secrets["CW_KEY_SECRET"] == "bob-static-secret"
        local_template = q.caches[RunTemplatesProjection].get(q, local_job_id)
        assert local_template is not None
        assert with_task_token(local_template, local_job_id, spoke_auth).managed_storage_credentials is False

    # Federated handoff carrying an initial lease persists managed_storage_credentials=True.
    handoff_req = controller_pb2.Controller.LaunchJobRequest(
        name="/alice/federated-job",
        entrypoint=job_pb2.RuntimeEntrypoint(
            run_command=job_pb2.CommandEntrypoint(argv=["python", "-c", "print('ok')"]),
        ),
        resources=job_pb2.ResourceSpecProto(cpu_millicores=1000, memory_bytes=1024**3),
        environment=job_pb2.EnvironmentConfig(secrets={"HF_TOKEN": "hf-1"}),
        replicas=1,
        federation=controller_pb2.Controller.FederationHandoff(
            requester_id="marin",
            owner_principal="alice",
            submitting_user="alice",
            handoff_nonce="nonce-fed-1",
            storage_credentials=controller_pb2.Controller.StorageCredentialsLease(
                access_key_id="AKIA-FED-V1",
                secret_access_key="SEC-FED-V1",
                expiration="2099-12-07T22:00:00Z",
            ),
        ),
    )
    with identity_scope(VerifiedIdentity(user_id="marin", role=FEDERATION_PEER_ROLE)):
        spoke_service.launch_job(handoff_req, None)

    fed_job_id = JobName.from_wire("/alice/federated-job")

    # Simulate spoke controller restart: brand-new empty FederatedStorageCredentials before first sync.
    restarted_provider = FederatedStorageCredentials(clock=lambda: now)
    restarted_service = ControllerServiceImpl(
        controller=mock_controller,
        bundle_store=BundleStore(storage_dir=str(tmp_path / "spoke-bundles")),
        log_client=log_client,
        db=state._db,
        auth=spoke_auth,
        endpoint_service=EndpointServiceImpl(db=state._db),
        storage_creds_provider=restarted_provider,
    )

    # Both worker-daemon templates and direct K8s dispatch keep managed_storage_credentials=True.
    with state._db.read_snapshot() as q:
        fed_template = q.caches[RunTemplatesProjection].get(q, fed_job_id)
        assert fed_template is not None
        assert with_task_token(fed_template, fed_job_id, spoke_auth).managed_storage_credentials is True

    with state._db.transaction() as cur:
        rows = reconcile_dispatch._dispatch_query(cur, reads.local_tasks.c.job_id == fed_job_id)
        assert len(rows) == 1
        direct_req = reconcile_dispatch.build_run_request(cur, rows[0], attempt_id=0)
        assert with_task_token(direct_req, fed_job_id, spoke_auth).managed_storage_credentials is True

    # Child jobs submitted under the federated root after restart inherit managed=True
    # (and strip any caller CW keys); sandbox children keep managed=False.
    child_id = _launch_simple_job(
        restarted_service,
        "/alice/federated-job/child",
        user_id="alice",
        role=TASK_ROLE,
        job_id_claim="/alice/federated-job",
        secrets={"CW_KEY_ID": "stale-key", "CW_KEY_SECRET": "stale-secret"},
    )
    sandbox_child_id = _launch_simple_job(
        restarted_service,
        "/alice/federated-job/sandbox-child",
        user_id="alice",
        role=TASK_ROLE,
        job_id_claim="/alice/federated-job",
        container_profile=job_pb2.CONTAINER_PROFILE_SANDBOX,
        secrets={"CW_KEY_ID": "stale-key", "CW_KEY_SECRET": "stale-secret"},
    )
    with state._db.read_snapshot() as q:
        child_detail = reads.get_job_detail(q, child_id)
        assert child_detail is not None
        assert bool(child_detail.managed_storage_credentials) is True
        child_stored = reconstruct_launch_job_request(child_detail, workdir_files={})
        assert "CW_KEY_ID" not in child_stored.environment.secrets

        sb_detail = reads.get_job_detail(q, sandbox_child_id)
        assert sb_detail is not None
        assert bool(sb_detail.managed_storage_credentials) is False
        sb_stored = reconstruct_launch_job_request(sb_detail, workdir_files={})
        assert "CW_KEY_ID" not in sb_stored.environment.secrets


def test_broker_cold_cache_delays_bundle_until_background_mint_and_deduplicates_single_flight() -> None:
    """Cold-cache federation_bundle_for_jobs returns None while background mints run
    (preventing spoke lease eviction after hub restart), and concurrent mints for the
    same root_job_id share one single-flight minter call."""
    now = Timestamp.from_seconds(1_800_000_000)
    entered = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    def _slow_minter(oidc_role: str, **kwargs: object) -> TemporaryS3Credentials:
        del kwargs
        calls.append(oidc_role)
        entered.set()
        assert release.wait(timeout=5.0)
        return TemporaryS3Credentials(
            access_key_id=f"AKIA-SF-{len(calls)}",
            secret_access_key="SEC-SF",
            expiration="2099-12-07T22:00:00Z",
            session_token=None,
        )

    broker = BrokerStorageCredentials(broker=_broker_config(ttl_seconds=3600), minter=_slow_minter, clock=lambda: now)
    try:
        # Cold cache: first federation sync returns None while background mint is in flight.
        assert broker.federation_bundle_for_jobs([("/alice/job-1", "alice")]) is None
        assert entered.wait(timeout=5.0)

        # Concurrent callers for the same root_job_id join the single-flight mint instead of double-minting.
        results: list[TemporaryS3Credentials | None] = []
        threads = [
            threading.Thread(target=lambda: results.append(broker.credentials_for_job("/alice/job-1", user_id="alice")))
            for _ in range(3)
        ]
        for t in threads:
            t.start()
        release.set()
        for t in threads:
            t.join(timeout=5.0)
        broker.flush_refreshes()

        assert len(calls) == 1
        assert len(results) == 3
        assert all(c is not None and c.access_key_id == "AKIA-SF-1" for c in results)

        # Now warm: federation_bundle_for_jobs returns the minted lease immediately.
        bundle = broker.federation_bundle_for_jobs([("/alice/job-1", "alice")])
        assert bundle is not None
        assert bundle.job_leases["/alice/job-1"].access_key_id == "AKIA-SF-1"
    finally:
        broker.close()


def test_broker_caches_openbao_client_token_and_refreshes_on_403(monkeypatch: pytest.MonkeyPatch) -> None:
    """BrokerStorageCredentials reuses its OpenBao client token across job mints and
    re-authenticates once if OpenBao rejects a cached token with HTTP 403."""
    now = [Timestamp.from_seconds(1_800_000_000)]
    login_calls: list[str] = []
    mint_tokens: list[str | None] = []
    reject_next_token = [False]

    def _fake_k8s_login(role: str, **kwargs: object) -> tuple[str, int]:
        del kwargs
        login_calls.append(role)
        return f"s.bao-tok-{len(login_calls)}", 3600

    def _fake_mint(oidc_role: str, *, bao_token: str | None = None, **kwargs: object) -> TemporaryS3Credentials:
        del oidc_role, kwargs
        mint_tokens.append(bao_token)
        if reject_next_token[0]:
            reject_next_token[0] = False
            raise RuntimeError("HTTP 403 permission denied")
        return TemporaryS3Credentials(
            access_key_id=f"AKIA-BAO-{len(mint_tokens)}",
            secret_access_key="SEC-BAO",
            expiration="2099-12-07T22:00:00Z",
            session_token=None,
        )

    monkeypatch.setattr(storage_creds_mod, "k8s_login_openbao_lease", _fake_k8s_login)
    monkeypatch.setattr(storage_creds_mod, "mint_cw_s3_via_openbao", _fake_mint)

    broker = BrokerStorageCredentials(
        broker=_broker_config(ttl_seconds=3600),
        minter=storage_creds_mod.mint_cw_s3_via_openbao,
        clock=lambda: now[0],
    )
    try:
        c1 = broker.credentials_for_job("/alice/job-1", user_id="alice")
        c2 = broker.credentials_for_job("/alice/job-2", user_id="alice")
        assert c1 is not None and c2 is not None
        assert len(login_calls) == 1
        assert mint_tokens == ["s.bao-tok-1", "s.bao-tok-1"]

        # Simulate OpenBao rejecting the cached token with 403 -> forces a single re-login.
        reject_next_token[0] = True
        c3 = broker.credentials_for_job("/alice/job-3", user_id="alice")
        assert c3 is not None
        assert len(login_calls) == 2
        assert mint_tokens == ["s.bao-tok-1", "s.bao-tok-1", "s.bao-tok-1", "s.bao-tok-2"]
    finally:
        broker.close()


def test_task_token_without_attempt_uid_is_denied_and_duplicate_launch_skips_mint(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
) -> None:
    """Task tokens missing attempt_uid fail closed, and rejected duplicate submissions
    do not mint unused storage credentials."""
    minter = _RecordingMinter()
    service, _ = _make_service(state, mock_controller, log_client, tmp_path, broker=_broker_config(), minter=minter)
    job_id = _launch_simple_job(service, "/alice/dedup-job", user_id="alice")
    assert len(minter.calls) == 1

    # Duplicate launch fails with ALREADY_EXISTS without minting a second key.
    with pytest.raises(ConnectError) as dup_exc:
        _launch_simple_job(service, "/alice/dedup-job", user_id="alice")
    assert dup_exc.value.code == Code.ALREADY_EXISTS
    assert len(minter.calls) == 1

    # A TASK_ROLE token lacking attempt_uid is rejected even while the job is active.
    with (
        identity_scope(VerifiedIdentity(user_id="alice", role=TASK_ROLE, job_id=job_id.to_wire(), attempt_uid=None)),
        pytest.raises(ConnectError) as exc,
    ):
        service.mint_storage_credentials(controller_pb2.Controller.MintStorageCredentialsRequest(), None)
    assert exc.value.code == Code.PERMISSION_DENIED


def test_native_proxy_forwards_attempt_uid_for_storage_credential_revocation(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
) -> None:
    """Real Rust NativeProxy + NativeProxyIdentityAuthenticator preserve attempt_uid
    on control-plane task tokens so killing one attempt revokes its token immediately
    even while the job itself stays running."""
    auth_checker = NativeProxyIdentityAuthenticator()
    good_hdr = quote(json.dumps({"user_id": "alice", "role": TASK_ROLE, "job_id": "/alice/j", "attempt_uid": "att-1"}))
    ok = auth_checker.authenticate(
        AuthRequest(token=None, headers={VERIFIED_IDENTITY_HEADER: good_hdr}, client_address="127.0.0.1")
    )
    assert ok.decision is AuthDecision.AUTHENTICATED
    assert ok.identity is not None and ok.identity.attempt_uid == "att-1"

    bad_hdr = quote(json.dumps({"user_id": "alice", "role": TASK_ROLE, "attempt_uid": 123}))
    bad = auth_checker.authenticate(
        AuthRequest(token=None, headers={VERIFIED_IDENTITY_HEADER: bad_hdr}, client_address="127.0.0.1")
    )
    assert bad.decision is AuthDecision.REJECTED

    minter = _RecordingMinter()
    service, auth = _make_service(state, mock_controller, log_client, tmp_path, broker=_broker_config(), minter=minter)
    assert auth.jwt_manager is not None
    job_id = _launch_simple_job(service, "/alice/native-proxy-job", user_id="alice")
    uid1 = _create_running_attempt(state, job_id, attempt_id=0)
    token1 = auth.jwt_manager.create_task_token(job_id, attempt_uid=uid1)

    dashboard = ControllerDashboard(
        service,
        auth_provider="cidr",
        auth_policy=native_proxy_auth_policy(request_auth_policy(auth)),
    )
    server = uvicorn.Server(uvicorn.Config(dashboard.app, host="127.0.0.1", port=0, log_level="error", log_config=None))
    threads = get_thread_container()
    threads.spawn_server(server, name="native-proxy-storage-upstream")
    ExponentialBackoff(initial=0.01, maximum=0.1).wait_until(lambda: server.started, timeout=Duration.from_seconds(5))
    assert server.servers
    upstream_port = server.servers[0].sockets[0].getsockname()[1]

    issuers, jwks = auth.jwt_manager.native_proxy_verification_material()
    proxy = NativeProxy(
        "127.0.0.1",
        0,
        f"http://127.0.0.1:{upstream_port}",
        "native-proxy-storage-test",
        json.dumps(
            asdict(
                NativeProxyAuthConfig(
                    mode=NativeProxyAuthMode.ENFORCING,
                    issuers=issuers,
                    jwks=jwks,
                    leeway_seconds=0,
                    cache_capacity=16,
                    cache_ttl_seconds=60,
                    trusted_cidrs=(),
                )
            )
        ),
    )
    try:
        url = f"http://127.0.0.1:{proxy.port}/iris.cluster.ControllerService/MintStorageCredentials"
        headers = {
            "content-type": "application/json",
            "connect-protocol-version": "1",
            "authorization": f"Bearer {token1}",
        }
        resp = httpx.post(url, json={}, headers=headers, timeout=10.0)
        assert resp.status_code == 200, resp.text
        assert resp.json()["accessKeyId"].startswith("AKIA-cw-task-user-")

        # Mark attempt 0 failed while job stays active (e.g. retrying attempt 1).
        with state._db.transaction() as cur:
            cur.execute(
                update(task_attempts_table)
                .where(task_attempts_table.c.attempt_uid == uid1)
                .values(state=int(job_pb2.TASK_STATE_FAILED))
            )
        revoked = httpx.post(url, json={}, headers=headers, timeout=10.0)
        assert revoked.status_code == 403, revoked.text
    finally:
        proxy.stop()
        server.should_exit = True
