# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for MintStorageCredentials RPC, broker config, and `iris auth cw-s3-creds`."""

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path

import httpx
import jwt as pyjwt
import pytest
import yaml
from click.testing import CliRunner
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from google.protobuf import json_format
from iris.cli import auth as auth_cli
from iris.cli.main import iris as iris_cli
from iris.cluster.bundle import BundleStore
from iris.cluster.config import AuthConfig, PeerConfig, StorageCredentialsBrokerConfig, load_config
from iris.cluster.controller import reads
from iris.cluster.controller.auth import (
    ADMIN_ROLE,
    DEFAULT_USER_ROLE,
    ENDPOINT_TOKEN_ROLE,
    FINELOG_AUDIENCE,
    TASK_ROLE,
    WORKER_ROLE,
    create_controller_auth,
    finelog_token_provider,
    mint_worker_token,
    request_auth_policy,
)
from iris.cluster.controller.codec import reconstruct_launch_job_request
from iris.cluster.controller.dashboard import ControllerDashboard
from iris.cluster.controller.endpoint_service import EndpointServiceImpl
from iris.cluster.controller.service import ControllerServiceImpl
from iris.cluster.controller.storage_creds import (
    BrokerStorageCredentials,
    FederatedStorageCredentials,
    create_storage_credentials_provider,
)
from iris.cluster.federation.manager import FederationManager
from iris.cluster.federation.peer import FederationPeer
from iris.cluster.federation.store import HandoffSpec
from iris.cluster.types import JobName
from iris.managed_thread import get_thread_container
from iris.rpc import controller_pb2, job_pb2
from iris.rpc.auth import DASHBOARD_ROLE, FEDERATION_PEER_ROLE
from rigging.credentials import ClientCredentials
from rigging.cw_oidc import TemporaryS3Credentials
from rigging.secrets import COREWEAVE_EXPIRATION_SECRET_NAME
from rigging.server_auth import VerifiedIdentity, identity_scope
from rigging.timing import Duration, Timestamp
from rigging.token_authority import generate_ed25519_keypair


@dataclass
class _MintCall:
    oidc_role: str
    bao_addr: str
    k8s_role: str | None
    k8s_mount: str
    cw_endpoint: str
    cw_org_id: str
    duration_seconds: int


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
    storage_provider = (
        create_storage_credentials_provider(broker, minter=minter)
        if minter is not None
        else create_storage_credentials_provider(broker)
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


@pytest.mark.parametrize("role", [ADMIN_ROLE, DEFAULT_USER_ROLE, TASK_ROLE])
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

    with identity_scope(VerifiedIdentity(user_id=user_id, role=TASK_ROLE)):
        resp = service.mint_storage_credentials(controller_pb2.Controller.MintStorageCredentialsRequest(), None)

    assert resp.access_key_id == "AKIA-cw-task-belay"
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

    unauthed = _post_connect_json(dashboard, rpc_path, {})
    assert unauthed.status_code == 401

    endpoint_token = auth.jwt_manager.create_endpoint_token("/serve/foo", key_id="ep1")
    ep_resp = _post_connect_json(dashboard, rpc_path, {}, headers={"authorization": f"Bearer {endpoint_token}"})
    assert ep_resp.status_code == 403

    worker_token = mint_worker_token(auth.jwt_manager)
    worker_resp = _post_connect_json(dashboard, rpc_path, {}, headers={"authorization": f"Bearer {worker_token}"})
    assert worker_resp.status_code == 403

    # Task token for `belay` succeeds and mints the mapped `cw-task-belay` OIDC role.
    task_token = auth.jwt_manager.create_task_token(JobName.from_wire("/belay/train-run"))
    ok_resp = _post_connect_json(
        dashboard,
        rpc_path,
        {"durationSeconds": 3600},
        headers={"authorization": f"Bearer {task_token}"},
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json() == {
        "accessKeyId": "AKIA-cw-task-belay",
        "secretAccessKey": "secret-cw-task-belay-1800",
        "expiration": "2026-12-07T22:00:00Z",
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
    task_token = auth.jwt_manager.create_task_token(JobName.from_wire("/belay/train-run"))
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
            env_vars={"CW_KEY_ID": "env-caller-key", "CW_KEY_SECRET": "env-caller-secret", "KEEP": "yes"},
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
        cw_endpoint: str = "https://api.coreweave.com",
        cw_org_id: str = "208261",
        duration_seconds: int = 3600,
    ) -> TemporaryS3Credentials:
        del bao_addr, bao_token, k8s_role, k8s_mount, cw_endpoint, cw_org_id
        self.calls.append((oidc_role, duration_seconds))
        if self.fail_next:
            raise RuntimeError("openbao temporarily unavailable")
        self.version += 1
        expires_at = self._clock().add(Duration.from_seconds(duration_seconds))
        return TemporaryS3Credentials(
            access_key_id=f"AKIA-{oidc_role}-v{self.version}",
            secret_access_key=f"secret-{oidc_role}-v{self.version}",
            expiration=expires_at.as_formatted_date().replace("+00:00", "Z"),
            session_token=None,
        )


def test_storage_credentials_manager_caches_rotates_and_survives_transient_outage() -> None:
    now = [Timestamp.from_seconds(1_800_000_000)]
    minter = _RotatingMinter(lambda: now[0])
    provider = BrokerStorageCredentials(
        broker=_broker_config(ttl_seconds=3600),
        minter=minter,
        clock=lambda: now[0],
    )

    first = provider.credentials_for_user("alice")
    # Repeated calls before half-TTL (30m) reuse the cached lease without hitting OpenBao.
    now[0] = now[0].add(Duration.from_seconds(1200))
    assert provider.credentials_for_user("alice") == first
    assert len(minter.calls) == 1

    # Passing half-TTL (30m) triggers proactive rotation to a new lease.
    now[0] = now[0].add(Duration.from_seconds(601))
    second = provider.credentials_for_user("alice")
    assert second.access_key_id != first.access_key_id
    assert len(minter.calls) == 2

    # When upstream fails during a later refresh window, the provider keeps serving the
    # still-unexpired lease and backs off before retrying.
    now[0] = now[0].add(Duration.from_seconds(1801))
    minter.fail_next = True
    assert provider.credentials_for_user("alice") == second
    assert len(minter.calls) == 3
    # Inside the 30s retry cooldown, upstream is not called again.
    now[0] = now[0].add(Duration.from_seconds(10))
    assert provider.credentials_for_user("alice") == second
    assert len(minter.calls) == 3

    # Once upstream recovers after cooldown, refresh succeeds.
    minter.fail_next = False
    now[0] = now[0].add(Duration.from_seconds(30))
    third = provider.credentials_for_user("alice")
    assert third.access_key_id != second.access_key_id
    assert len(minter.calls) == 4


def test_federation_sync_distributes_rotating_leases_to_spoke(
    state,
    mock_controller,
    log_client,
    tmp_path: Path,
) -> None:
    """Hub pushes rotating leases on FederationSync; spoke serves MintStorageCredentials
    for task tokens and stamps fresh credentials onto child jobs."""
    now = [Timestamp.from_seconds(1_800_000_000)]
    minter = _RotatingMinter(lambda: now[0])
    hub_provider = BrokerStorageCredentials(
        broker=_broker_config(ttl_seconds=3600),
        minter=minter,
        clock=lambda: now[0],
    )
    spoke_provider = FederatedStorageCredentials(clock=lambda: now[0])
    spoke_auth = create_controller_auth(
        AuthConfig(trusted_cidrs=["127.0.0.1/32"]),
        cluster_name="cw-rno2a",
        signing_key_pem=generate_ed25519_keypair().private_pem,
    )
    spoke_service = ControllerServiceImpl(
        controller=mock_controller,
        bundle_store=BundleStore(storage_dir=str(tmp_path / "spoke-bundles")),
        log_client=log_client,
        db=state._db,
        auth=spoke_auth,
        endpoint_service=EndpointServiceImpl(db=state._db),
        storage_creds_provider=spoke_provider,
    )

    # First sync delivers V1 leases for both cw-task-user and cw-task-belay.
    bundle_v1 = hub_provider.federation_bundle()
    assert bundle_v1 is not None
    sync_req = controller_pb2.Controller.FederationSyncRequest(
        requester_id="marin",
        storage_credentials=bundle_v1,
    )
    with identity_scope(VerifiedIdentity(user_id="marin", role=FEDERATION_PEER_ROLE)):
        spoke_service.federation_sync(sync_req, None)

    with identity_scope(VerifiedIdentity(user_id="alice", role=TASK_ROLE)):
        alice_v1 = spoke_service.mint_storage_credentials(
            controller_pb2.Controller.MintStorageCredentialsRequest(), None
        )
    with identity_scope(VerifiedIdentity(user_id="belay", role=TASK_ROLE)):
        belay_v1 = spoke_service.mint_storage_credentials(
            controller_pb2.Controller.MintStorageCredentialsRequest(), None
        )
    assert alice_v1.access_key_id.startswith("AKIA-cw-task-user-")
    assert belay_v1.access_key_id.startswith("AKIA-cw-task-belay-")

    # Child job submitted to the spoke gets fresh credentials with expiration metadata.
    child_req = controller_pb2.Controller.LaunchJobRequest(
        name="/alice/child-job",
        entrypoint=job_pb2.RuntimeEntrypoint(
            run_command=job_pb2.CommandEntrypoint(argv=["python", "-c", "print('ok')"]),
        ),
        resources=job_pb2.ResourceSpecProto(cpu_millicores=1000, memory_bytes=1024**3),
        environment=job_pb2.EnvironmentConfig(
            secrets={"CW_KEY_ID": "stale-key", "CW_KEY_SECRET": "stale-secret", "HF_TOKEN": "hf-keep"},
        ),
        replicas=1,
    )
    with identity_scope(VerifiedIdentity(user_id="alice", role=TASK_ROLE)):
        spoke_service.launch_job(child_req, None)
    with state._db.read_snapshot() as q:
        child_row = reads.get_job_detail(q, JobName.from_wire("/alice/child-job"))
    assert child_row is not None
    stored_child = reconstruct_launch_job_request(child_row, workdir_files={})
    assert stored_child.environment.secrets["CW_KEY_ID"] == alice_v1.access_key_id
    assert stored_child.environment.secrets[COREWEAVE_EXPIRATION_SECRET_NAME] == alice_v1.expiration
    assert stored_child.environment.secrets["HF_TOKEN"] == "hf-keep"

    # Advance past half-TTL; hub rotates and next FederationSync updates the spoke to V2.
    now[0] = now[0].add(Duration.from_seconds(1801))
    bundle_v2 = hub_provider.federation_bundle()
    assert bundle_v2 is not None
    sync_req_v2 = controller_pb2.Controller.FederationSyncRequest(
        requester_id="marin",
        storage_credentials=bundle_v2,
    )
    with identity_scope(VerifiedIdentity(user_id="marin", role=FEDERATION_PEER_ROLE)):
        spoke_service.federation_sync(sync_req_v2, None)

    with identity_scope(VerifiedIdentity(user_id="alice", role=TASK_ROLE)):
        alice_v2 = spoke_service.mint_storage_credentials(
            controller_pb2.Controller.MintStorageCredentialsRequest(), None
        )
    assert alice_v2.access_key_id != alice_v1.access_key_id


def test_federation_handoff_refreshes_queued_job_storage_credentials() -> None:
    """A job queued on the hub while V1 was active is handed off with V2 after rotation."""
    now = [Timestamp.from_seconds(1_800_000_000)]
    minter = _RotatingMinter(lambda: now[0])
    hub_provider = BrokerStorageCredentials(
        broker=_broker_config(ttl_seconds=3600),
        minter=minter,
        clock=lambda: now[0],
    )
    v1 = hub_provider.credentials_for_user("alice")

    queued_req = controller_pb2.Controller.LaunchJobRequest(
        name="/alice/queued-job",
        environment=job_pb2.EnvironmentConfig(
            secrets={
                "CW_KEY_ID": v1.access_key_id,
                "CW_KEY_SECRET": v1.secret_access_key,
                COREWEAVE_EXPIRATION_SECRET_NAME: v1.expiration,
                "HF_TOKEN": "hf-1",
            }
        ),
    )

    now[0] = now[0].add(Duration.from_seconds(1801))
    captured: list[controller_pb2.Controller.LaunchJobRequest] = []

    class _FakePeerConn:
        def launch_job(self, req):
            captured.append(req)
            return controller_pb2.Controller.LaunchJobResponse(job_id=req.name)

        def list_backends(self):
            return []

        def terminate_job(self, job_id):
            del job_id

        def federation_sync(self, req):
            del req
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

    peer = FederationPeer("cw-rno2a", PeerConfig(controller_address="http://peer"), _FakePeerConn())
    spec = HandoffSpec(
        local_job_id=JobName.from_wire("/alice/queued-job"),
        peer_id="cw-rno2a",
        owner_principal="alice",
        submitting_user="alice",
        request=queued_req,
        handoff_nonce="nonce-1",
    )
    store = _FakeStore(spec)
    manager = FederationManager(
        [peer],
        threads=get_thread_container(),
        store=store,
        cluster_id="marin",
        storage_creds=hub_provider,
    )
    manager.sync_once()

    assert len(captured) == 1
    delivered = captured[0]
    assert delivered.environment.secrets["CW_KEY_ID"] != v1.access_key_id
    assert delivered.environment.secrets["HF_TOKEN"] == "hf-1"


def test_federated_provider_ignores_unparseable_expiration() -> None:
    """Federated leases with malformed expirations are skipped instead of cached with a synthetic TTL."""
    now = Timestamp.from_seconds(1_800_000_000)
    spoke = FederatedStorageCredentials(clock=lambda: now)
    bad_bundle = controller_pb2.Controller.FederationStorageCredentials(
        default_oidc_role="cw-task-user",
        leases={
            "cw-task-user": controller_pb2.Controller.StorageCredentialsLease(
                access_key_id="AKIA-BAD",
                secret_access_key="SEC-BAD",
                expiration="not-an-iso-timestamp",
            )
        },
    )
    assert not spoke.receive_federated("marin", bad_bundle)
    assert spoke.snapshot() is None
