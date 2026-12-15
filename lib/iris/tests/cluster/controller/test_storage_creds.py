# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for MintStorageCredentials RPC, broker config, and `iris auth cw-s3-creds`."""

import json
import os
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import botocore.session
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
from iris.cluster.config import OPENBAO_SA_TOKEN_PATH, AuthConfig, StorageCredentialsBrokerConfig, load_config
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
from iris.cluster.controller.storage_creds import MINT_FAILURE_HOLD, TaskKeyCache
from iris.cluster.secrets import AWS_TASK_PROFILE, task_storage_profile
from iris.cluster.types import JobName, WorkerId
from iris.managed_thread import ThreadContainer
from iris.rpc import controller_pb2, job_pb2
from iris.rpc.auth import DASHBOARD_ROLE, FEDERATION_PEER_ROLE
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
from iris.testing.journeys.world import ManualClock
from rigging.credentials import ClientCredentials
from rigging.cw_oidc import DEFAULT_K8S_SA_TOKEN_PATH, TemporaryS3Credentials
from rigging.server_auth import VerifiedIdentity, identity_scope
from rigging.timing import Duration, ExponentialBackoff, Timestamp
from rigging.token_authority import generate_ed25519_keypair
from starlette.testclient import TestClient

_KEY_EXPIRATION = "2099-01-01T00:00:00Z"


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

    def __init__(self, *outcomes: Duration | Exception, session_token: str | None = "cw-sess-tok") -> None:
        self._outcomes = outcomes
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
        if self._outcomes:
            index = len(self.calls) - 1
            outcome = self._outcomes[index]
            if isinstance(outcome, Exception):
                raise outcome
            return TemporaryS3Credentials(
                access_key_id=f"AKIA-{index}",
                secret_access_key=f"secret-{index}",
                expiration=Timestamp.now().add(outcome).as_formatted_date(),
            )
        return TemporaryS3Credentials(
            access_key_id=f"AKIA-{oidc_role}",
            secret_access_key=f"secret-{oidc_role}-{duration_seconds}",
            expiration=_KEY_EXPIRATION,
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


def _start_attempts(
    state: ControllerTestState, service: ControllerServiceImpl, job_name: str, replicas: int
) -> list[tuple[JobName, str]]:
    job_id = JobName.from_wire(job_name)
    with identity_scope(VerifiedIdentity(user_id=job_id.user, role=DEFAULT_USER_ROLE)):
        service.launch_job(make_job_request(job_name, replicas=replicas), None)
    worker_id = register_worker(state, "storage-creds-worker", "127.0.0.1:1", make_worker_metadata())
    attempts = []
    for task in query_tasks_for_job(state, job_id):
        dispatch_task(state, task, WorkerId(worker_id))
        attempts.append((job_id, query_attempt(state, task.task_id, 0).attempt_uid))
    return attempts


def _start_attempt(state: ControllerTestState, service: ControllerServiceImpl, job_name: str) -> tuple[JobName, str]:
    return _start_attempts(state, service, job_name, replicas=1)[0]


@contextmanager
def _connect_client(dashboard: ControllerDashboard) -> Iterator[TestClient]:
    # The context runs the app lifespan, whose shutdown stops the dashboard's RPC thread pools.
    with TestClient(dashboard.app, base_url="http://controller.test", client=("203.0.113.10", 50000)) as client:
        yield client


def _post_connect_json(
    client: TestClient,
    path: str,
    payload: dict[str, object],
    *,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    return client.post(path, json=payload, headers={"content-type": "application/json", **(headers or {})})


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
    assert resp.expiration == _KEY_EXPIRATION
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
    with identity_scope(first_run):
        child_resp = service.launch_job(make_job_request("/alice/train-run/child"), None)
    assert child_resp.job_id == "/alice/train-run/child"
    assert len(minter.calls) == 1
    with state._db.read_snapshot() as q:
        child_row = reads.get_job_detail(q, JobName.from_wire("/alice/train-run/child"))
    assert child_row is not None
    stored_child = reconstruct_launch_job_request(child_row, workdir_files={})
    assert stored_child.environment.secrets["CW_KEY_ID"] == "AKIA-cw-task-user"
    assert stored_child.environment.secrets["CW_KEY_SECRET"] == "secret-cw-task-user-43200"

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
    rpc_path = "/iris.cluster.ControllerService/MintStorageCredentials"
    endpoint_token = auth.jwt_manager.create_endpoint_token("/serve/foo", key_id="ep1")
    worker_token = mint_worker_token(auth.jwt_manager)
    # Task token for `belay` succeeds and mints the mapped `cw-task-belay` OIDC role.
    task_token = auth.jwt_manager.create_task_token(*_start_attempt(state, service, "/belay/train-run"))

    with _connect_client(dashboard) as client:
        unauthed = _post_connect_json(client, rpc_path, {})
        ep_resp = _post_connect_json(client, rpc_path, {}, headers={"authorization": f"Bearer {endpoint_token}"})
        worker_resp = _post_connect_json(client, rpc_path, {}, headers={"authorization": f"Bearer {worker_token}"})
        ok_resp = _post_connect_json(
            client, rpc_path, {"durationSeconds": 3600}, headers={"authorization": f"Bearer {task_token}"}
        )

    assert unauthed.status_code == 401
    assert ep_resp.status_code == 403
    assert worker_resp.status_code == 403
    assert ok_resp.status_code == 200
    assert ok_resp.json() == {
        "accessKeyId": "AKIA-cw-task-belay",
        "secretAccessKey": "secret-cw-task-belay-1800",
        "expiration": _KEY_EXPIRATION,
        "sessionToken": "cw-sess-tok",
    }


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
            response = _post_connect_json(
                client,
                "/iris.cluster.ControllerService/MintStorageCredentials",
                json_format.MessageToDict(request),
                headers=self._headers,
            )
            assert response.status_code == 200, response.text
            return json_format.ParseDict(response.json(), controller_pb2.Controller.MintStorageCredentialsResponse())

    monkeypatch.setattr(auth_cli, "rpc_client", _AsgiRpcClient)
    monkeypatch.setenv("IRIS_CONTROLLER_ADDRESS", "http://iris-controller.iris.svc.cluster.local:10000")
    monkeypatch.setenv("IRIS_TASK_TOKEN", task_token)

    with _connect_client(dashboard) as client:
        result = CliRunner().invoke(iris_cli, ["auth", "cw-s3-creds", "--duration", "3600"])
    assert result.exit_code == 0, result.output
    assert captured_urls == ["http://iris-controller.iris.svc.cluster.local:10000"]
    # The credential_process contract is JSON on stdout. Log lines go to stderr.
    assert json.loads(result.stdout) == {
        "Version": 1,
        "AccessKeyId": "AKIA-cw-task-belay",
        "SecretAccessKey": "secret-cw-task-belay-1800",
        "Expiration": _KEY_EXPIRATION,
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


def _refresh_task_key(service: ControllerServiceImpl, job_id: JobName, attempt_uid: str) -> str:
    identity = VerifiedIdentity(user_id=job_id.user, role=TASK_ROLE, job_id=job_id.to_wire(), attempt_uid=attempt_uid)
    with identity_scope(identity):
        request = controller_pb2.Controller.MintStorageCredentialsRequest()
        return service.mint_storage_credentials(request, None).access_key_id


def test_tasks_share_the_launch_key_and_renew_once_for_each_submission(
    state, mock_controller, log_client, tmp_path, monkeypatch
) -> None:
    clock = ManualClock()
    monkeypatch.setattr(Timestamp, "now", classmethod(lambda cls: clock.now()))
    ttl = Duration.from_hours(12)
    minter = _RecordingMinter(ttl, TimeoutError("OpenBao timed out"), ttl, ttl)
    service, _ = _make_service(state, mock_controller, log_client, tmp_path, broker=_broker_config(), minter=minter)
    first, second = _start_attempts(state, service, "/alice/train", replicas=2)
    assert _refresh_task_key(service, *first) == "AKIA-0"

    clock.advance(Duration.from_minutes(710).to_seconds())
    # The launch key remains valid during a temporary outage.
    assert _refresh_task_key(service, *second) == "AKIA-0"
    clock.advance(MINT_FAILURE_HOLD.to_seconds())
    assert _refresh_task_key(service, *first) == "AKIA-2"
    assert _refresh_task_key(service, *second) == "AKIA-2"

    job_id, _ = first
    for index in range(2):
        transition_task(state, job_id.task(index), job_pb2.TASK_STATE_SUCCEEDED)
    replacement = _start_attempt(state, service, "/alice/train")
    assert _refresh_task_key(service, *replacement) == "AKIA-3"


def test_task_aws_profile_gets_a_new_key_from_the_controller_before_the_delivered_key_expires(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
    unused_tcp_port: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    minter = _RecordingMinter(Duration.from_minutes(5), Duration.from_hours(12))
    service, auth = _make_service(state, mock_controller, log_client, tmp_path, broker=_broker_config(), minter=minter)
    assert auth.jwt_manager is not None
    job_id, attempt_uid = _start_attempt(state, service, "/alice/long-run")
    for name, content in task_storage_profile(tmp_path).items():
        (tmp_path / name).write_text(content)
    for name in [name for name in os.environ if name.startswith("AWS_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / AWS_TASK_PROFILE))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / AWS_TASK_PROFILE))
    monkeypatch.setenv("IRIS_CONTROLLER_ADDRESS", f"http://127.0.0.1:{unused_tcp_port}")
    monkeypatch.setenv("IRIS_TASK_TOKEN", auth.jwt_manager.create_task_token(job_id, attempt_uid))

    dashboard = ControllerDashboard(service, auth_provider="cidr", auth_policy=request_auth_policy(auth))
    server = uvicorn.Server(
        uvicorn.Config(dashboard.app, host="127.0.0.1", port=unused_tcp_port, log_level="error", log_config=None)
    )
    threads = ThreadContainer(name="storage-creds-controller")
    threads.spawn_server(server, name="storage-creds-rpc")
    try:
        ExponentialBackoff(initial=0.01, maximum=0.1).wait_until(
            lambda: server.started, timeout=Duration.from_seconds(5)
        )
        credentials = botocore.session.Session().get_credentials().get_frozen_credentials()
    finally:
        threads.stop()

    assert (credentials.access_key, credentials.secret_key) == ("AKIA-1", "secret-1")


def test_tasks_waiting_on_a_slow_failed_mint_get_its_error_without_minting_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = ManualClock()
    monkeypatch.setattr(Timestamp, "now", classmethod(lambda cls: clock.now()))
    cache = TaskKeyCache()
    submission = reads.JobSubmission(JobName.from_wire("/alice/broker-outage"), clock.now(), "alice")
    minting = threading.Event()
    release = threading.Event()
    mints: list[int] = []

    def slow_failing_mint() -> TemporaryS3Credentials:
        mints.append(1)
        minting.set()
        release.wait(timeout=10)
        # OpenBao and CoreWeave timeouts make the mint fail after more than the failure hold.
        clock.advance(MINT_FAILURE_HOLD.to_seconds() + 5)
        raise ConnectError(Code.INTERNAL, "OpenBao timed out")

    with ThreadPoolExecutor(max_workers=8) as pool:
        first = pool.submit(cache.get_or_mint, submission, slow_failing_mint)
        assert minting.wait(timeout=10)
        waiters = [pool.submit(cache.get_or_mint, submission, slow_failing_mint) for _ in range(7)]
        release.set()
        for request in [first, *waiters]:
            with pytest.raises(ConnectError) as error:
                request.result(timeout=10)
            assert error.value.code == Code.INTERNAL

    assert len(mints) == 1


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
