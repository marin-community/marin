# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for MintStorageCredentials RPC, broker config, and `iris auth cw-s3-creds`."""

import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import botocore.session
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
from iris.cluster.config import OPENBAO_SA_TOKEN_PATH, AuthConfig, StorageCredentialsBrokerConfig, load_config
from iris.cluster.controller import dashboard as dashboard_module
from iris.cluster.controller import reads
from iris.cluster.controller.auth import (
    ADMIN_ROLE,
    DEFAULT_USER_ROLE,
    ENDPOINT_TOKEN_ROLE,
    FINELOG_AUDIENCE,
    TASK_ROLE,
    WORKER_ROLE,
    create_controller_auth,
    mint_worker_token,
    request_auth_policy,
)
from iris.cluster.controller.codec import reconstruct_launch_job_request
from iris.cluster.controller.dashboard import ControllerDashboard
from iris.cluster.controller.endpoint_service import EndpointServiceImpl
from iris.cluster.controller.service import ControllerServiceImpl
from iris.cluster.secrets import AWS_STORAGE_CREDENTIALS_FILENAME, AWS_TASK_HELPER, task_secret_files
from iris.cluster.types import JobName, WorkerId
from iris.managed_thread import ThreadContainer
from iris.rpc import controller_pb2, job_pb2
from iris.rpc.auth import DASHBOARD_ROLE, FEDERATION_PEER_ROLE
from iris.test_util import wait_for_condition
from iris.testing.controller import (
    ControllerTestState,
    dispatch_task,
    make_job_request,
    make_worker_metadata,
    query_attempt,
    query_tasks_for_job,
    register_worker,
    transition_task,
)
from rigging.credentials import ClientCredentials
from rigging.cw_oidc import DEFAULT_K8S_SA_TOKEN_PATH, TemporaryS3Credentials
from rigging.secrets import AWS_CREDENTIAL_PROCESS_FILENAME
from rigging.server_auth import VerifiedIdentity, identity_scope
from rigging.timing import Duration, Timestamp
from rigging.token_authority import generate_ed25519_keypair
from starlette.testclient import TestClient


@dataclass
class _MintCall:
    oidc_role: str
    bao_addr: str
    k8s_role: str | None
    k8s_mount: str
    cw_endpoint: str
    cw_org_id: str
    duration_seconds: int
    sa_token_path: Path


class _RecordingMinter:
    """Fake storage-credential minter at the external OpenBao/CoreWeave boundary."""

    def __init__(self, *, session_token: str | None = "cw-sess-tok") -> None:
        self.calls: list[_MintCall] = []
        self._session_token = session_token

    def __call__(
        self,
        oidc_role: str,
        *,
        bao_addr: str = "",
        bao_token: str | None = None,
        k8s_role: str | None = None,
        k8s_mount: str = "kubernetes",
        cw_endpoint: str = "https://api.coreweave.com",
        cw_org_id: str = "208261",
        duration_seconds: int = 3600,
        sa_token_path: Path = DEFAULT_K8S_SA_TOKEN_PATH,
    ) -> TemporaryS3Credentials:
        del bao_token
        self.calls.append(
            _MintCall(
                oidc_role=oidc_role,
                bao_addr=bao_addr,
                k8s_role=k8s_role,
                k8s_mount=k8s_mount,
                cw_endpoint=cw_endpoint,
                cw_org_id=cw_org_id,
                duration_seconds=duration_seconds,
                sa_token_path=sa_token_path,
            )
        )
        return TemporaryS3Credentials(
            access_key_id=f"AKIA-{oidc_role}",
            secret_access_key=f"secret-{oidc_role}-{duration_seconds}",
            expiration="2026-12-07T22:00:00Z",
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
    service = ControllerServiceImpl(
        controller=mock_controller,
        bundle_store=BundleStore(storage_dir=str(tmp_path / "bundles")),
        log_client=log_client,
        db=state._db,
        auth=auth,
        endpoint_service=EndpointServiceImpl(db=state._db),
        storage_credential_minter=minter,
    )
    return service, auth


def _start_attempt(state: ControllerTestState, service: ControllerServiceImpl, job_name: str) -> tuple[JobName, str]:
    job_id = JobName.from_wire(job_name)
    with identity_scope(VerifiedIdentity(user_id=job_id.user, role=DEFAULT_USER_ROLE)):
        service.launch_job(make_job_request(job_name), None)
    worker_id = register_worker(state, "storage-creds-worker", "127.0.0.1:1", make_worker_metadata())
    task = query_tasks_for_job(state, job_id)[0]
    dispatch_task(state, task, WorkerId(worker_id))
    return job_id, query_attempt(state, task.task_id, 0).attempt_uid


_MINT_RPC = "/iris.cluster.ControllerService/MintStorageCredentials"


def _storage_client(dashboard: ControllerDashboard) -> TestClient:
    return TestClient(dashboard.app, client=("203.0.113.10", 50000))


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
def test_mint_storage_credentials_uses_default_role_for_permitted_callers(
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

    assert resp.access_key_id == "AKIA-cw-task-user"
    assert resp.secret_access_key == "secret-cw-task-user-3600"
    assert resp.expiration == "2026-12-07T22:00:00Z"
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
            sa_token_path=DEFAULT_K8S_SA_TOKEN_PATH,
        )
    ]


@pytest.mark.parametrize("user_id", ["belay", "loom"])
def test_mint_storage_credentials_selects_user_oidc_role_override(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
    user_id: str,
) -> None:
    minter = _RecordingMinter()
    service, _ = _make_service(state, mock_controller, log_client, tmp_path, broker=_broker_config(), minter=minter)

    with identity_scope(VerifiedIdentity(user_id=user_id, role=DEFAULT_USER_ROLE)):
        resp = service.mint_storage_credentials(controller_pb2.Controller.MintStorageCredentialsRequest(), None)

    assert resp.access_key_id == "AKIA-cw-task-belay"
    assert len(minter.calls) == 1
    assert minter.calls[0].oidc_role == "cw-task-belay"


def test_mint_storage_credentials_serves_task_tokens_only_while_their_attempt_is_active(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
) -> None:
    """A finished run's token stays refused after another run reuses the job name."""
    service, _ = _make_service(
        state, mock_controller, log_client, tmp_path, broker=_broker_config(), minter=_RecordingMinter()
    )
    request = controller_pb2.Controller.MintStorageCredentialsRequest()
    job_id, first_attempt = _start_attempt(state, service, "/alice/train-run")
    first_run = VerifiedIdentity(user_id="alice", role=TASK_ROLE, job_id=job_id.to_wire(), attempt_uid=first_attempt)
    with identity_scope(first_run):
        assert service.mint_storage_credentials(request, None).access_key_id == "AKIA-cw-task-user"

    transition_task(state, job_id.task(0), job_pb2.TASK_STATE_SUCCEEDED)
    _, second_attempt = _start_attempt(state, service, "/alice/train-run")
    second_run = VerifiedIdentity(user_id="alice", role=TASK_ROLE, job_id=job_id.to_wire(), attempt_uid=second_attempt)

    with identity_scope(second_run):
        assert service.mint_storage_credentials(request, None).access_key_id == "AKIA-cw-task-user"
    unbound = VerifiedIdentity(user_id="alice", role=TASK_ROLE, job_id=job_id.to_wire())
    for identity in (first_run, unbound):
        with identity_scope(identity), pytest.raises(ConnectError) as exc:
            service.mint_storage_credentials(request, None)
        assert exc.value.code == Code.PERMISSION_DENIED


def test_launch_job_with_task_token_guards_active_attempt_and_broker_mints(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
) -> None:
    """A task token may launch only descendants while its attempt is active, with zero broker mints on denial."""
    minter = _RecordingMinter()
    service, _ = _make_service(
        state, mock_controller, log_client, tmp_path, broker=_broker_config(ttl_seconds=43200), minter=minter
    )
    job_id, first_attempt = _start_attempt(state, service, "/alice/train-run")
    minter.calls.clear()

    first_run = VerifiedIdentity(user_id="alice", role=TASK_ROLE, job_id=job_id.to_wire(), attempt_uid=first_attempt)
    child = make_job_request("/alice/train-run/child")
    child.environment.secrets.update({"CW_SESSION_TOKEN": "parent-token", "CW_KEY_EXPIRATION": "2000-01-01T00:00:00Z"})
    with identity_scope(first_run):
        child_resp = service.launch_job(child, None)
    assert child_resp.job_id == "/alice/train-run/child"
    assert len(minter.calls) == 1
    with state._db.read_snapshot() as q:
        child_row = reads.get_job_detail(q, JobName.from_wire("/alice/train-run/child"))
    assert child_row is not None
    stored_child = reconstruct_launch_job_request(child_row, workdir_files={})
    assert stored_child.environment.secrets["CW_KEY_ID"] == "AKIA-cw-task-user"
    assert stored_child.environment.secrets["CW_KEY_SECRET"] == "secret-cw-task-user-43200"
    assert stored_child.environment.secrets["CW_SESSION_TOKEN"] == "cw-sess-tok"
    assert stored_child.environment.secrets["CW_KEY_EXPIRATION"] == "2026-12-07T22:00:00Z"

    minter.calls.clear()
    for disallowed_target in ("/alice/other-root", "/alice/train-run", "/alice/sibling/child"):
        with identity_scope(first_run), pytest.raises(ConnectError) as exc:
            service.launch_job(make_job_request(disallowed_target), None)
        assert exc.value.code == Code.PERMISSION_DENIED
    assert minter.calls == []

    # Finish the first run and reuse the exact same job name; the old token must remain denied.
    transition_task(state, job_id.task(0), job_pb2.TASK_STATE_SUCCEEDED)
    transition_task(state, JobName.from_wire("/alice/train-run/child").task(0), job_pb2.TASK_STATE_SUCCEEDED)
    _start_attempt(state, service, "/alice/train-run")
    minter.calls.clear()

    for target in ("/alice/evil-root", "/alice/train-run/evil-child"):
        with identity_scope(first_run), pytest.raises(ConnectError) as exc:
            service.launch_job(make_job_request(target), None)
        assert exc.value.code == Code.PERMISSION_DENIED
    assert minter.calls == []

    # On a broker-configured controller, an attempt-unbound task token cannot launch even a child job.
    unbound = VerifiedIdentity(user_id="alice", role=TASK_ROLE, job_id=job_id.to_wire())
    with identity_scope(unbound), pytest.raises(ConnectError) as exc:
        service.launch_job(make_job_request("/alice/train-run/unbound-child"), None)
    assert exc.value.code == Code.PERMISSION_DENIED
    assert minter.calls == []


def test_task_token_with_attempt_from_different_job_is_denied(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
) -> None:
    """An active attempt_uid belonging to another job is rejected on both LaunchJob and MintStorageCredentials."""
    minter = _RecordingMinter()
    service, _ = _make_service(state, mock_controller, log_client, tmp_path, broker=_broker_config(), minter=minter)
    job_a, _ = _start_attempt(state, service, "/alice/job-a")
    _, attempt_b = _start_attempt(state, service, "/alice/job-b")
    minter.calls.clear()

    mismatched = VerifiedIdentity(user_id="alice", role=TASK_ROLE, job_id=job_a.to_wire(), attempt_uid=attempt_b)
    with identity_scope(mismatched), pytest.raises(ConnectError) as mint_exc:
        service.mint_storage_credentials(controller_pb2.Controller.MintStorageCredentialsRequest(), None)
    assert mint_exc.value.code == Code.PERMISSION_DENIED

    with identity_scope(mismatched), pytest.raises(ConnectError) as launch_exc:
        service.launch_job(make_job_request("/alice/job-a/child"), None)
    assert launch_exc.value.code == Code.PERMISSION_DENIED
    assert minter.calls == []


@pytest.mark.parametrize(
    ("audience", "expected_token_path"),
    [("", DEFAULT_K8S_SA_TOKEN_PATH), ("vault", OPENBAO_SA_TOKEN_PATH)],
)
def test_mint_storage_credentials_logs_in_with_the_token_for_the_broker_audience(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
    audience: str,
    expected_token_path: Path,
) -> None:
    minter = _RecordingMinter()
    service, _ = _make_service(
        state,
        mock_controller,
        log_client,
        tmp_path,
        broker=_broker_config(k8s_auth_audience=audience),
        minter=minter,
    )

    with identity_scope(VerifiedIdentity(user_id="alice", role=DEFAULT_USER_ROLE)):
        service.mint_storage_credentials(controller_pb2.Controller.MintStorageCredentialsRequest(), None)

    assert [call.sa_token_path for call in minter.calls] == [expected_token_path]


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

    assert clamped.secret_access_key == "secret-cw-task-user-1800"
    assert shorter.secret_access_key == "secret-cw-task-user-900"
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


def test_mint_storage_credentials_connect_endpoint_enforces_token_roles(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
) -> None:
    """Exercise the real Connect ASGI endpoint + PolicyAuthInterceptor + authorize_method."""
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
    dashboard = ControllerDashboard(service, auth_provider="cidr", auth_policy=request_auth_policy(auth))
    with _storage_client(dashboard) as client:
        unauthed = client.post(_MINT_RPC, json={})
        assert unauthed.status_code == 401

        endpoint_token = auth.jwt_manager.create_endpoint_token("/serve/foo", key_id="ep1")
        ep_resp = client.post(_MINT_RPC, json={}, headers={"authorization": f"Bearer {endpoint_token}"})
        assert ep_resp.status_code == 403

        worker_token = mint_worker_token(auth.jwt_manager)
        worker_resp = client.post(_MINT_RPC, json={}, headers={"authorization": f"Bearer {worker_token}"})
        assert worker_resp.status_code == 403

        # Task token for `belay` succeeds and mints the mapped `cw-task-belay` OIDC role.
        task_token = auth.jwt_manager.create_task_token(*_start_attempt(state, service, "/belay/train-run"))
        ok_resp = client.post(
            _MINT_RPC,
            json={"durationSeconds": 3600},
            headers={"authorization": f"Bearer {task_token}"},
        )
        assert ok_resp.status_code == 200
        assert ok_resp.json() == {
            "accessKeyId": "AKIA-cw-task-belay",
            "secretAccessKey": "secret-cw-task-belay-1800",
            "expiration": "2026-12-07T22:00:00Z",
            "sessionToken": "cw-sess-tok",
        }


def test_busy_storage_broker_rejects_excess_renewals_and_recovers(
    state, mock_controller, log_client, tmp_path, monkeypatch
):
    started = threading.Event()
    release = threading.Event()

    class SlowMinter(_RecordingMinter):
        def __call__(self, oidc_role: str, **kwargs) -> TemporaryS3Credentials:
            if self.calls:  # Let job submission get its launch key.
                started.set()
                assert release.wait(timeout=5)
            return super().__call__(oidc_role, **kwargs)

    monkeypatch.setattr(dashboard_module, "_STORAGE_CREDS_RPC_THREADS", 1)
    service, auth = _make_service(
        state, mock_controller, log_client, tmp_path, broker=_broker_config(), minter=SlowMinter()
    )
    assert auth.jwt_manager is not None
    token = auth.jwt_manager.create_task_token(*_start_attempt(state, service, "/alice/train"))
    dashboard = ControllerDashboard(service, auth_provider="cidr", auth_policy=request_auth_policy(auth))

    with _storage_client(dashboard) as client, ThreadPoolExecutor(max_workers=1) as pool:
        client.headers["Authorization"] = f"Bearer {token}"
        first = pool.submit(client.post, _MINT_RPC, json={})
        try:
            assert started.wait(timeout=5)
            assert client.post(_MINT_RPC, json={}).status_code == 429
        finally:
            release.set()
        assert first.result(timeout=5).status_code == 200
        assert client.post(_MINT_RPC, json={}).status_code == 200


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
    dashboard = ControllerDashboard(service, auth_provider="cidr", auth_policy=request_auth_policy(auth))
    task_token = auth.jwt_manager.create_task_token(*_start_attempt(state, service, "/belay/train-run"))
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
            response = client.post(_MINT_RPC, json=json_format.MessageToDict(request), headers=self._headers)
            assert response.status_code == 200, response.text
            return json_format.ParseDict(response.json(), controller_pb2.Controller.MintStorageCredentialsResponse())

    monkeypatch.setattr(auth_cli, "rpc_client", _AsgiRpcClient)
    monkeypatch.setenv("IRIS_CONTROLLER_ADDRESS", "http://iris-controller.iris.svc.cluster.local:10000")
    monkeypatch.setenv("IRIS_TASK_TOKEN", task_token)

    with _storage_client(dashboard) as client:
        result = CliRunner().invoke(iris_cli, ["auth", "cw-s3-creds", "--duration", "3600"])
    assert result.exit_code == 0, result.output
    assert captured_urls == ["http://iris-controller.iris.svc.cluster.local:10000"]
    assert json.loads(result.stdout) == {
        "Version": 1,
        "AccessKeyId": "AKIA-cw-task-belay",
        "SecretAccessKey": "secret-cw-task-belay-1800",
        "Expiration": "2026-12-07T22:00:00Z",
        "SessionToken": "cw-sess-tok",
    }


def test_launch_job_auto_mints_storage_creds_and_strips_caller_cw_keys(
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
        broker=_broker_config(ttl_seconds=43200),
        minter=minter,
    )
    req = controller_pb2.Controller.LaunchJobRequest(
        name="/alice/auto-mint-job",
        entrypoint=job_pb2.RuntimeEntrypoint(
            run_command=job_pb2.CommandEntrypoint(argv=["python", "-c", "print('ok')"]),
        ),
        resources=job_pb2.ResourceSpecProto(cpu_millicores=1000, memory_bytes=1024**3),
        environment=job_pb2.EnvironmentConfig(
            secrets={"CW_KEY_ID": "static-caller-key", "CW_KEY_SECRET": "static-caller-secret", "HF_TOKEN": "hf-1"},
            env_vars={"KEEP": "yes"},
        ),
        replicas=1,
    )

    with identity_scope(VerifiedIdentity(user_id="alice", role=DEFAULT_USER_ROLE)):
        resp = service.launch_job(req, None)

    assert resp.job_id == "/alice/auto-mint-job"
    assert len(minter.calls) == 1
    assert minter.calls[0].oidc_role == "cw-task-user"
    assert minter.calls[0].duration_seconds == 43200

    with state._db.read_snapshot() as q:
        job_row = reads.get_job_detail(q, JobName.from_wire("/alice/auto-mint-job"))
    assert job_row is not None
    stored = reconstruct_launch_job_request(job_row, workdir_files={})
    assert stored.environment.secrets["CW_KEY_ID"] == "AKIA-cw-task-user"
    assert stored.environment.secrets["CW_KEY_SECRET"] == "secret-cw-task-user-43200"
    assert stored.environment.secrets["CW_KEY_EXPIRATION"] == "2026-12-07T22:00:00Z"
    assert stored.environment.secrets["CW_SESSION_TOKEN"] == "cw-sess-tok"
    assert stored.environment.secrets["HF_TOKEN"] == "hf-1"
    assert dict(stored.environment.env_vars) == {"KEEP": "yes"}


def test_launch_job_sandbox_strips_cw_keys_without_minting(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
) -> None:
    minter = _RecordingMinter()
    service, _ = _make_service(state, mock_controller, log_client, tmp_path, broker=_broker_config(), minter=minter)
    req = controller_pb2.Controller.LaunchJobRequest(
        name="/alice/sandbox-job",
        container_profile=job_pb2.CONTAINER_PROFILE_SANDBOX,
        entrypoint=job_pb2.RuntimeEntrypoint(
            run_command=job_pb2.CommandEntrypoint(argv=["python", "-c", "print('ok')"]),
        ),
        resources=job_pb2.ResourceSpecProto(cpu_millicores=1000, memory_bytes=1024**3),
        environment=job_pb2.EnvironmentConfig(
            secrets={"CW_KEY_ID": "static-key", "CW_KEY_SECRET": "static-secret"},
        ),
        replicas=1,
    )

    with identity_scope(VerifiedIdentity(user_id="alice", role=DEFAULT_USER_ROLE)):
        service.launch_job(req, None)

    assert minter.calls == []
    with state._db.read_snapshot() as q:
        job_row = reads.get_job_detail(q, JobName.from_wire("/alice/sandbox-job"))
    assert job_row is not None
    stored = reconstruct_launch_job_request(job_row, workdir_files={})
    assert "CW_KEY_ID" not in stored.environment.secrets
    assert "CW_KEY_SECRET" not in stored.environment.secrets


def test_aws_profile_reads_renewed_key_without_task_token_after_helper_stops(
    state, mock_controller, log_client, tmp_path: Path, unused_tcp_port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    class ExpiringMinter(_RecordingMinter):
        def __call__(self, oidc_role: str, **kwargs) -> TemporaryS3Credentials:
            initial = super().__call__(oidc_role, **kwargs)
            if len(self.calls) == 1:
                return TemporaryS3Credentials(
                    initial.access_key_id,
                    initial.secret_access_key,
                    Timestamp.now().add(Duration.from_minutes(5)).as_formatted_date(),
                )
            return TemporaryS3Credentials(f"renewed-{oidc_role}", "new-secret", "2099-01-01T00:00:00Z", "new-session")

    service, auth = _make_service(
        state, mock_controller, log_client, tmp_path, broker=_broker_config(), minter=ExpiringMinter()
    )
    assert auth.jwt_manager is not None
    job_id = JobName.from_wire("/alice/train")
    with identity_scope(VerifiedIdentity(user_id="belay", role=ADMIN_ROLE)):
        service.launch_job(make_job_request(job_id.to_wire()), None)
    worker = register_worker(state, "storage-worker", "127.0.0.1:1", make_worker_metadata())
    task = query_tasks_for_job(state, job_id)[0]
    dispatch_task(state, task, WorkerId(worker))
    attempt = query_attempt(state, task.task_id, 0)
    with state._db.read_snapshot() as snapshot:
        row = reads.get_job_detail(snapshot, job_id)
    assert row is not None
    secrets = reconstruct_launch_job_request(row, workdir_files={}).environment.secrets
    current = tmp_path / "current.json"
    files = task_secret_files(secrets, storage_directory=tmp_path, current_key=current)
    for name, contents in files.items():
        (tmp_path / name).write_text(contents)
    for name in list(os.environ):
        if name.startswith("AWS_") or name == "IRIS_TASK_TOKEN":
            monkeypatch.delenv(name)
    for name in ("AWS_CONFIG_FILE", "AWS_SHARED_CREDENTIALS_FILE"):
        monkeypatch.setenv(name, str(tmp_path / AWS_STORAGE_CREDENTIALS_FILENAME))
    dashboard = ControllerDashboard(service, auth_provider="cidr", auth_policy=request_auth_policy(auth))
    server = uvicorn.Server(
        uvicorn.Config(dashboard.app, host="127.0.0.1", port=unused_tcp_port, log_level="error", log_config=None)
    )
    threads = ThreadContainer(name="storage-creds-controller")
    threads.spawn_server(server, name="storage-creds-rpc")
    try:
        wait_for_condition(lambda: server.started)
        task_env = dict(
            os.environ,
            IRIS_CONTROLLER_ADDRESS=f"http://127.0.0.1:{unused_tcp_port}",
            IRIS_TASK_TOKEN=auth.jwt_manager.create_task_token(job_id, attempt.attempt_uid),
        )
        command = [sys.executable, "-I", tmp_path / AWS_TASK_HELPER, tmp_path / AWS_CREDENTIAL_PROCESS_FILENAME, current]
        with subprocess.Popen(command, env=task_env) as helper:
            try:
                wait_for_condition(
                    lambda: current.exists()
                    and json.loads(current.read_text())["AccessKeyId"] == "renewed-cw-task-belay"
                )
            finally:
                helper.terminate()
    finally:
        threads.stop()

    credentials = botocore.session.Session().get_credentials().get_frozen_credentials()
    assert (credentials.access_key, credentials.token) == ("renewed-cw-task-belay", "new-session")


def test_finelog_token_provider_mints_finelog_audience_jwt() -> None:
    keypair = generate_ed25519_keypair()
    auth = create_controller_auth(
        AuthConfig(trusted_cidrs=["127.0.0.1/32"]),
        cluster_name="marin",
        signing_key_pem=keypair.private_pem,
    )
    assert auth.finelog_token_provider is not None
    token = auth.finelog_token_provider.get_token()
    claims = pyjwt.decode(token, keypair.public_pem, algorithms=["EdDSA"], audience=FINELOG_AUDIENCE, issuer="marin")
    assert claims["sub"] == "marin"
    assert claims["aud"] == FINELOG_AUDIENCE
