# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for OpenBao task secrets using Iris workload-identity JWTs."""

import json
import os
import stat
import threading
import urllib.parse
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import botocore.session
import pytest
from botocore.exceptions import CredentialRetrievalError
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from finelog.client import LogClient
from iris.client.client import IrisClient, IrisContext, iris_ctx_scope
from iris.cluster.bundle import BundleStore
from iris.cluster.client.job_info import JobInfo, set_job_info
from iris.cluster.config import (
    AuthConfig,
    IapAuthConfig,
    IrisClusterConfig,
    StorageCredentialsBrokerConfig,
    load_config,
    resolve_principal_references,
)
from iris.cluster.controller import ops, reads
from iris.cluster.controller.auth import (
    OPENBAO_AUDIENCE,
    OPENBAO_TASK_JWT_TTL_SECONDS,
    TASK_ROLE,
    TASK_SECRETS_ROLE,
    create_controller_auth,
)
from iris.cluster.controller.backend import BackendCapability, BackendKind
from iris.cluster.controller.codec import proto_from_json
from iris.cluster.controller.db import ControllerDB
from iris.cluster.controller.endpoint_service import EndpointServiceImpl
from iris.cluster.controller.federation_budget import FederationBudgets
from iris.cluster.controller.service import ControllerServiceImpl
from iris.cluster.federation.manager import _TERMINAL_HANDOFF_CODES
from iris.cluster.federation.router import SubmitDisposition, SubmitPlan
from iris.cluster.fetch_secrets import fetch_and_materialize_task_secrets
from iris.cluster.types import (
    LOCAL_ADMIN_SUBMITTER,
    Entrypoint,
    EnvironmentSpec,
    JobName,
    ResourceSpec,
    TaskAttempt,
    UserBudgetDefaults,
    WorkerId,
)
from iris.rpc import controller_pb2, job_pb2
from iris.rpc.auth import FEDERATION_PEER_ROLE, MINT_OPENBAO_TOKEN_RPC, authorize_method
from iris.testing.controller import (
    dispatch_task,
    make_job_request,
    make_mock_controller,
    make_worker_metadata,
    query_task,
    query_tasks_for_job,
    register_worker,
    transition_task,
)
from iris.testing.controller_state import ControllerTestState
from rigging.cw_oidc import TemporaryS3Credentials
from rigging.openbao_secrets import IRIS_TASK_OPENBAO_ROLE, materialize_secrets_to_dir
from rigging.secrets import COREWEAVE_SECRET_NAMES
from rigging.server_auth import VerifiedIdentity, _verified_identity
from rigging.token_authority import JwksVerifier, generate_ed25519_keypair


def _make_service(
    tmp_path: Path,
    log_client: LogClient,
    *,
    auth_config: AuthConfig | None = None,
    cluster_name: str = "cw-rno2a",
    backend_kind: BackendKind = BackendKind.KUBERNETES,
    storage_credential_minter: Any = None,
    plan: SubmitPlan | None = None,
    signing_key_pem: str | None = None,
) -> tuple[ControllerServiceImpl, Any, ControllerDB, str]:
    db = ControllerDB(db_dir=tmp_path / "db")
    ControllerTestState(db=db)
    controller = make_mock_controller()
    capabilities = (
        frozenset({BackendCapability.DIRECT_DISPATCH})
        if backend_kind is BackendKind.KUBERNETES
        else frozenset({BackendCapability.WORKER_FLEET})
    )
    controller.backend.descriptor = replace(
        controller.backend.descriptor,
        kind=backend_kind,
        capabilities=capabilities,
    )
    if plan is not None:
        controller.federation.classify_submit = lambda _req: plan
    keypair = generate_ed25519_keypair()
    effective_private_pem = signing_key_pem or keypair.private_pem
    auth = create_controller_auth(
        auth_config,
        cluster_name=cluster_name,
        signing_key_pem=effective_private_pem,
    )
    bundles = BundleStore(storage_dir=str(tmp_path / "bundles"))
    endpoints = EndpointServiceImpl(db=db, system_endpoints={})
    budgets = FederationBudgets(db, UserBudgetDefaults())
    svc = ControllerServiceImpl(
        controller=controller,
        bundle_store=bundles,
        log_client=log_client,
        db=db,
        endpoint_service=endpoints,
        auth=auth,
        budgets=budgets,
        storage_credential_minter=storage_credential_minter,
    )
    return svc, controller, db, keypair.public_pem


def test_openbao_task_jwt_has_strict_claims_validates_sub_and_has_zero_iris_rpc_authority() -> None:
    keypair = generate_ed25519_keypair()
    auth = create_controller_auth(
        AuthConfig(openbao_api_addr="https://openbao.oa.dev"),
        cluster_name="cw-rno2a",
        signing_key_pem=keypair.private_pem,
    )
    assert auth.jwt_manager is not None
    assert auth.cluster_name == "cw-rno2a"

    job_id = JobName.root("alice@openathena.ai", "train")
    token = auth.jwt_manager.create_openbao_task_token(
        "alice@openathena.ai",
        job_id,
        secret_groups=("research",),
    )

    openbao_verifier = JwksVerifier(
        issuers={"cw-rno2a": [keypair.public_pem]},
        expected_audiences=frozenset({OPENBAO_AUDIENCE}),
    )
    claims = openbao_verifier.verify(token)
    assert claims.iss == "cw-rno2a"
    assert claims.sub == "alice@openathena.ai"
    assert claims.aud == OPENBAO_AUDIENCE
    assert claims.claims["role"] == TASK_SECRETS_ROLE
    assert claims.claims["job_id"] == job_id.to_wire()
    assert claims.claims["secret_groups"] == ["research"]
    assert claims.claims["exp"] - claims.claims["iat"] == OPENBAO_TASK_JWT_TTL_SECONDS

    # Cross-plane replay guard: Iris control-plane verifier MUST reject the OpenBao JWT.
    with pytest.raises(ValueError):
        auth.jwt_manager.verify(token)

    # H3: sub enters an unescaped OpenBao ACL template; reject path/wildcard injection.
    for bad_sub in ("", "alice/bob", "*", "+", "..", "alice*bob"):
        with pytest.raises(ValueError):
            auth.jwt_manager.create_openbao_task_token(bad_sub, job_id)


@pytest.mark.parametrize(
    (
        "identity",
        "secret_refs",
        "profile",
        "egress",
        "backend_kind",
        "openbao_api_addr",
        "secret_group_members",
        "expected_code",
    ),
    [
        # Valid user + admitted team group succeeds.
        (
            VerifiedIdentity(user_id="alice@openathena.ai", role="user"),
            ["secret/tasks/users/alice@openathena.ai/hf", "secret/tasks/teams/research/wandb"],
            job_pb2.CONTAINER_PROFILE_DEFAULT,
            job_pb2.EGRESS_POLICY_CLUSTER,
            BackendKind.KUBERNETES,
            "https://openbao.oa.dev",
            {"research": ["*@openathena.ai"]},
            None,
        ),
        # B1: Non-member external collaborator denied teams/research.
        (
            VerifiedIdentity(user_id="collab@stanford.edu", role="user"),
            ["secret/tasks/teams/research/wandb"],
            job_pb2.CONTAINER_PROFILE_DEFAULT,
            job_pb2.EGRESS_POLICY_CLUSTER,
            BackendKind.KUBERNETES,
            "https://openbao.oa.dev",
            {"research": ["*@openathena.ai"]},
            Code.PERMISSION_DENIED,
        ),
        # B1: Empty secret_group_members fails closed even for openathena.ai users.
        (
            VerifiedIdentity(user_id="alice@openathena.ai", role="user"),
            ["secret/tasks/teams/research/wandb"],
            job_pb2.CONTAINER_PROFILE_DEFAULT,
            job_pb2.EGRESS_POLICY_CLUSTER,
            BackendKind.KUBERNETES,
            "https://openbao.oa.dev",
            {},
            Code.PERMISSION_DENIED,
        ),
        # Ownership check: alice cannot read bob's personal path.
        (
            VerifiedIdentity(user_id="alice@openathena.ai", role="user"),
            ["secret/tasks/users/bob@openathena.ai/hf"],
            job_pb2.CONTAINER_PROFILE_DEFAULT,
            job_pb2.EGRESS_POLICY_CLUSTER,
            BackendKind.KUBERNETES,
            "https://openbao.oa.dev",
            {"research": ["*@openathena.ai"]},
            Code.PERMISSION_DENIED,
        ),
        # M4: local_admin (anonymous/loopback) cannot use OpenBao secret_refs.
        (
            VerifiedIdentity(user_id=LOCAL_ADMIN_SUBMITTER, role="admin"),
            ["secret/tasks/users/me/hf"],
            job_pb2.CONTAINER_PROFILE_DEFAULT,
            job_pb2.EGRESS_POLICY_CLUSTER,
            BackendKind.KUBERNETES,
            "https://openbao.oa.dev",
            {"research": ["*@openathena.ai"]},
            Code.PERMISSION_DENIED,
        ),
        # A4: SANDBOX profile rejects secret_refs.
        (
            VerifiedIdentity(user_id="alice@openathena.ai", role="user"),
            ["secret/tasks/users/me/hf"],
            job_pb2.CONTAINER_PROFILE_SANDBOX,
            job_pb2.EGRESS_POLICY_UNSPECIFIED,
            BackendKind.KUBERNETES,
            "https://openbao.oa.dev",
            {},
            Code.INVALID_ARGUMENT,
        ),
        # A4: EGRESS_POLICY_NONE rejects secret_refs.
        (
            VerifiedIdentity(user_id="alice@openathena.ai", role="user"),
            ["secret/tasks/users/me/hf"],
            job_pb2.CONTAINER_PROFILE_DEFAULT,
            job_pb2.EGRESS_POLICY_NONE,
            BackendKind.KUBERNETES,
            "https://openbao.oa.dev",
            {},
            Code.INVALID_ARGUMENT,
        ),
        # A4: EGRESS_POLICY_INTERNET blocks controller access and rejects secret_refs.
        (
            VerifiedIdentity(user_id="alice@openathena.ai", role="user"),
            ["secret/tasks/users/me/hf"],
            job_pb2.CONTAINER_PROFILE_DEFAULT,
            job_pb2.EGRESS_POLICY_INTERNET,
            BackendKind.KUBERNETES,
            "https://openbao.oa.dev",
            {},
            Code.INVALID_ARGUMENT,
        ),
        # Unknown team group fails fast.
        # Unconfigured team group fails closed at secret_group_members check.
        (
            VerifiedIdentity(user_id="alice@openathena.ai", role="user"),
            ["secret/tasks/teams/admin-only/key"],
            job_pb2.CONTAINER_PROFILE_DEFAULT,
            job_pb2.EGRESS_POLICY_CLUSTER,
            BackendKind.KUBERNETES,
            "https://openbao.oa.dev",
            {"research": ["*@openathena.ai"]},
            Code.PERMISSION_DENIED,
        ),
        # M3: Worker/VM backend rejects local secret_refs with a terminal handoff code.
        (
            VerifiedIdentity(user_id="alice@openathena.ai", role="user"),
            ["secret/tasks/users/me/hf"],
            job_pb2.CONTAINER_PROFILE_DEFAULT,
            job_pb2.EGRESS_POLICY_CLUSTER,
            BackendKind.WORKER,
            "https://openbao.oa.dev",
            {},
            Code.INVALID_ARGUMENT,
        ),
        # Cluster without openbao_api_addr rejects local secret_refs with a terminal handoff code.
        (
            VerifiedIdentity(user_id="alice@openathena.ai", role="user"),
            ["secret/tasks/users/me/hf"],
            job_pb2.CONTAINER_PROFILE_DEFAULT,
            job_pb2.EGRESS_POLICY_CLUSTER,
            BackendKind.KUBERNETES,
            "",
            {},
            Code.INVALID_ARGUMENT,
        ),
    ],
)
def test_launch_job_enforces_openbao_security_invariants(
    tmp_path: Path,
    log_client: LogClient,
    identity: VerifiedIdentity,
    secret_refs: list[str],
    profile: int,
    egress: int,
    backend_kind: BackendKind,
    openbao_api_addr: str,
    secret_group_members: dict[str, list[str]],
    expected_code: Code | None,
) -> None:
    svc, _, db, _ = _make_service(
        tmp_path,
        log_client,
        auth_config=AuthConfig(
            iap=IapAuthConfig(signed_header_audience="aud-test"),
            openbao_api_addr=openbao_api_addr,
            secret_group_members=secret_group_members,
        ),
        backend_kind=backend_kind,
    )
    try:
        req = make_job_request(f"/{identity.user_id}/openbao-case")
        req.container_profile = profile
        req.egress_policy = egress
        req.environment.secret_refs.extend(secret_refs)
        tok = _verified_identity.set(identity)
        try:
            if expected_code is None:
                resp = svc.launch_job(req, None)  # type: ignore[arg-type]
                assert resp.job_id == f"/{identity.user_id}/openbao-case"
            else:
                with pytest.raises(ConnectError) as exc:
                    svc.launch_job(req, None)  # type: ignore[arg-type]
                assert exc.value.code == expected_code
                if backend_kind != BackendKind.KUBERNETES or not openbao_api_addr:
                    assert exc.value.code in _TERMINAL_HANDOFF_CODES
        finally:
            _verified_identity.reset(tok)
    finally:
        db.close()


def test_server_expands_me_for_admin_named_jobs_and_inherits_or_isolates_child_refs(
    tmp_path: Path,
    log_client: LogClient,
) -> None:
    """H1 + A7 + A8: users/me expands from root submitting_user, and children inherit unless ISOLATE."""
    svc, _, db, _ = _make_service(
        tmp_path,
        log_client,
        auth_config=AuthConfig(
            iap=IapAuthConfig(signed_header_audience="aud-test"),
            admin_users=["alice@openathena.ai"],
            openbao_api_addr="https://openbao.oa.dev",
            secret_group_members={"research": ["*@openathena.ai"]},
        ),
    )
    try:
        # Admin alice@openathena.ai submits an admin-named job under /power/root with users/me.
        root_req = make_job_request("/power/root")
        root_req.environment.secret_refs.extend(
            [
                "secret/tasks/users/me/hf",
                "secret/tasks/teams/research/wandb",
            ]
        )
        tok = _verified_identity.set(VerifiedIdentity(user_id="alice@openathena.ai", role="admin"))
        try:
            assert svc.launch_job(root_req, None).job_id == "/power/root"  # type: ignore[arg-type]
        finally:
            _verified_identity.reset(tok)

        with db.read_snapshot() as snap:
            root_row = reads.get_job_detail(snap, JobName.from_wire("/power/root"))
        assert root_row is not None
        root_env = proto_from_json(root_row.environment_json, job_pb2.EnvironmentConfig)
        assert list(root_env.secret_refs) == [
            "secret/tasks/users/alice@openathena.ai/hf",
            "secret/tasks/teams/research/wandb",
        ]

        # Task token inside /power/root carries sub="power", role="task", job_id="/power/root".
        # Child with INHERIT inherits parent refs and expands users/me from root submitting_user.
        task_identity = VerifiedIdentity(user_id="power", role=TASK_ROLE, job_id="/power/root")
        tok = _verified_identity.set(task_identity)
        try:
            child_inherit = make_job_request("/power/root/child-inherit")
            child_inherit.environment.secret_refs.append("secret/tasks/users/me/extra")
            assert svc.launch_job(child_inherit, None).job_id == "/power/root/child-inherit"  # type: ignore[arg-type]

            child_isolate = make_job_request("/power/root/child-isolate")
            child_isolate.environment.secret_behavior = job_pb2.SECRET_BEHAVIOR_ISOLATE
            assert svc.launch_job(child_isolate, None).job_id == "/power/root/child-isolate"  # type: ignore[arg-type]
        finally:
            _verified_identity.reset(tok)

        with db.read_snapshot() as snap:
            inherit_row = reads.get_job_detail(snap, JobName.from_wire("/power/root/child-inherit"))
            isolate_row = reads.get_job_detail(snap, JobName.from_wire("/power/root/child-isolate"))
        assert inherit_row is not None and isolate_row is not None
        inherit_env = proto_from_json(inherit_row.environment_json, job_pb2.EnvironmentConfig)
        isolate_env = proto_from_json(isolate_row.environment_json, job_pb2.EnvironmentConfig)
        assert list(inherit_env.secret_refs) == [
            "secret/tasks/users/alice@openathena.ai/hf",
            "secret/tasks/teams/research/wandb",
            "secret/tasks/users/alice@openathena.ai/extra",
        ]
        assert list(isolate_env.secret_refs) == []
    finally:
        db.close()


def test_default_inherit_submissions_and_broker_creds_work_without_bao_token(
    tmp_path: Path,
    log_client: LogClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B3: enabling openbao_api_addr never breaks default INHERIT submissions, children, or broker S3 creds."""
    monkeypatch.delenv("BAO_TOKEN", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "empty-home"))
    monkeypatch.setenv("HF_TOKEN", "hf_forwarded_default")
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    secrets_dir = tmp_path / "mounted-secrets"
    secrets_dir.mkdir()
    (secrets_dir / "CW_KEY_ID").write_text("broker-cw-key", encoding="utf-8")
    (secrets_dir / "CW_KEY_SECRET").write_text("broker-cw-secret", encoding="utf-8")
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(secrets_dir))

    submitted_envs: list[job_pb2.EnvironmentConfig] = []

    class _StubCluster:
        def submit_job(self, *, job_id: JobName, environment: job_pb2.EnvironmentConfig, **_kwargs: Any) -> JobName:
            submitted_envs.append(environment)
            return job_id

        def shutdown(self, wait: bool = True) -> None:
            del wait

    client = IrisClient(_StubCluster())  # type: ignore[arg-type]

    # Root submission with default INHERIT forwards mounted bundle + HF_TOKEN without needing BAO_TOKEN.
    client.submit(
        entrypoint=Entrypoint.from_command("echo", "root"),
        name="default-inherit",
        resources=ResourceSpec(cpu=1, memory="1g"),
        environment=EnvironmentSpec(secret_refs=("secret/tasks/users/me/extra",)),
    )
    assert submitted_envs[0].secrets["HF_TOKEN"] == "hf_forwarded_default"
    assert submitted_envs[0].secrets["CW_KEY_ID"] == "broker-cw-key"
    assert list(submitted_envs[0].secret_refs) == ["secret/tasks/users/me/extra"]
    assert submitted_envs[0].secret_behavior == job_pb2.SECRET_BEHAVIOR_INHERIT

    # Child submission inside a task also preserves mounted CW broker creds without BAO_TOKEN.
    parent_job = JobName.root("collab@stanford.edu", "parent")
    set_job_info(JobInfo(task_id=parent_job.task(0)))
    try:
        with iris_ctx_scope(
            IrisContext(job_id=parent_job, task_attempt=TaskAttempt(task_id=parent_job.task(0)), client=client)
        ):
            client.submit(
                entrypoint=Entrypoint.from_command("echo", "child"),
                name="child",
                resources=ResourceSpec(cpu=1, memory="1g"),
            )
    finally:
        set_job_info(None)
    assert submitted_envs[1].secrets["CW_KEY_ID"] == "broker-cw-key"
    assert submitted_envs[1].secrets["CW_KEY_SECRET"] == "broker-cw-secret"

    # Hub broker still mints CW creds for queued federated jobs even when secret_refs are set.
    queued_requests: list[controller_pb2.Controller.LaunchJobRequest] = []
    svc, controller, db, _ = _make_service(
        tmp_path,
        log_client,
        auth_config=AuthConfig(
            secret_group_members={"research": ["*@openathena.ai"]},
            storage_credentials_broker=StorageCredentialsBrokerConfig(
                openbao_addr="https://openbao.oa.dev",
                k8s_auth_role="iris-hub",
                default_oidc_role="cw-task-user",
            ),
        ),
        backend_kind=BackendKind.WORKER,
        storage_credential_minter=lambda *_a, **_kw: TemporaryS3Credentials(
            access_key_id="cw-temp-key",
            secret_access_key="cw-temp-secret",
            expiration="2099-01-01T00:00:00Z",
        ),
        plan=SubmitPlan(SubmitDisposition.QUEUE, pinned_peer_id="cw-rno2a"),
    )
    controller.federation.queue_federated = lambda **kwargs: queued_requests.append(kwargs["request"])
    try:
        tok = _verified_identity.set(VerifiedIdentity(user_id="alice@openathena.ai", role="user"))
        try:
            req = make_job_request("/alice@openathena.ai/queued-job")
            req.environment.secret_refs.append("secret/tasks/users/me/hf")
            svc.launch_job(req, None)  # type: ignore[arg-type]
        finally:
            _verified_identity.reset(tok)

        assert len(queued_requests) == 1
        key_id_name, key_secret_name = COREWEAVE_SECRET_NAMES
        assert queued_requests[0].environment.secrets[key_id_name] == "cw-temp-key"
        assert queued_requests[0].environment.secrets[key_secret_name] == "cw-temp-secret"
        assert list(queued_requests[0].environment.secret_refs) == ["secret/tasks/users/alice@openathena.ai/hf"]
    finally:
        db.close()


def test_child_job_from_openbao_task_inherits_refs_without_copying_plaintext_values(
    tmp_path: Path,
    log_client: LogClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default INHERIT child submitted from an OpenBao task never writes fetched values back into Iris state."""
    svc, _, db, _ = _make_service(
        tmp_path,
        log_client,
        auth_config=AuthConfig(
            iap=IapAuthConfig(signed_header_audience="aud-test"),
            openbao_api_addr="https://openbao.oa.dev",
            secret_group_members={"research": ["*@openathena.ai"]},
        ),
    )
    try:
        tok = _verified_identity.set(VerifiedIdentity(user_id="alice@openathena.ai", role="user"))
        try:
            parent_req = make_job_request("/alice@openathena.ai/openbao-parent")
            parent_req.environment.secret_refs.extend(["secret/tasks/users/me/hf", "secret/tasks/teams/research/wandb"])
            svc.launch_job(parent_req, None)  # type: ignore[arg-type]
        finally:
            _verified_identity.reset(tok)

        # Simulate the task pod's /run/rigging/secrets after fetch-secrets ran.
        secrets_dir = tmp_path / "task-secrets"
        materialize_secrets_to_dir(
            {"HF_TOKEN": "hf_from_openbao_never_persist", "WANDB_API_KEY": "wandb_from_openbao_never_persist"},
            output_dir=secrets_dir,
            base_secrets={"CW_KEY_ID": "broker-cw-key", "CW_KEY_SECRET": "broker-cw-secret"},
            file_mode=0o440,
        )
        monkeypatch.setenv("RIGGING_SECRETS_DIR", str(secrets_dir))
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.delenv("WANDB_API_KEY", raising=False)

        class _ControllerCluster:
            def submit_job(
                self,
                *,
                job_id: JobName,
                environment: job_pb2.EnvironmentConfig,
                entrypoint: Any,
                resources: job_pb2.ResourceSpecProto,
                **_kwargs: Any,
            ) -> JobName:
                req = controller_pb2.Controller.LaunchJobRequest(
                    name=job_id.to_wire(),
                    entrypoint=entrypoint.to_proto(),
                    resources=resources,
                    environment=environment,
                    replicas=1,
                )
                child_tok = _verified_identity.set(
                    VerifiedIdentity(
                        user_id="alice@openathena.ai",
                        role=TASK_ROLE,
                        job_id="/alice@openathena.ai/openbao-parent",
                    )
                )
                try:
                    resp = svc.launch_job(req, None)  # type: ignore[arg-type]
                    return JobName.from_wire(resp.job_id)
                finally:
                    _verified_identity.reset(child_tok)

            def shutdown(self, wait: bool = True) -> None:
                del wait

        client = IrisClient(_ControllerCluster())  # type: ignore[arg-type]
        parent_job = JobName.from_wire("/alice@openathena.ai/openbao-parent")
        set_job_info(JobInfo(task_id=parent_job.task(0)))
        try:
            with iris_ctx_scope(
                IrisContext(job_id=parent_job, task_attempt=TaskAttempt(task_id=parent_job.task(0)), client=client)
            ):
                client.submit(
                    entrypoint=Entrypoint.from_command("echo", "child"),
                    name="child-from-openbao",
                    resources=ResourceSpec(cpu=1, memory="1g"),
                )
        finally:
            set_job_info(None)

        with db.read_snapshot() as snap:
            child_row = reads.get_job_detail(
                snap, JobName.from_wire("/alice@openathena.ai/openbao-parent/child-from-openbao")
            )
        assert child_row is not None
        assert "hf_from_openbao_never_persist" not in child_row.environment_json
        assert "wandb_from_openbao_never_persist" not in child_row.environment_json
        child_env = proto_from_json(child_row.environment_json, job_pb2.EnvironmentConfig)
        assert "HF_TOKEN" not in child_env.secrets
        assert "WANDB_API_KEY" not in child_env.secrets
        assert child_env.secrets["CW_KEY_ID"] == "broker-cw-key"
        assert list(child_env.secret_refs) == [
            "secret/tasks/users/alice@openathena.ai/hf",
            "secret/tasks/teams/research/wandb",
        ]
    finally:
        db.close()


def _start_attempt(db: ControllerDB, job_id: JobName, *, worker_name: str = "openbao-test-worker") -> str:
    """Dispatch task 0 of ``job_id`` onto a test worker and return its active ``attempt_uid``."""
    state = ControllerTestState(db=db)
    worker_id = register_worker(state, worker_name, "127.0.0.1:1", make_worker_metadata())
    task = query_tasks_for_job(state, job_id)[0]
    dispatch_task(state, task, WorkerId(worker_id))
    with db.read_snapshot() as snapshot:
        attempt_uid = reads.attempt_uid_for(snapshot, task.task_id, query_task(state, task.task_id).current_attempt_id)
    assert attempt_uid is not None
    return str(attempt_uid)


def test_mint_openbao_token_enforces_task_role_liveness_and_group_recheck(
    tmp_path: Path,
    log_client: LogClient,
) -> None:
    """A2 + B1 + B2 + B4: MintOpenBaoToken mints fresh 5m JWTs only for active attempts via task tokens."""
    svc, _, db, public_pem = _make_service(
        tmp_path,
        log_client,
        auth_config=AuthConfig(
            iap=IapAuthConfig(signed_header_audience="aud-test"),
            openbao_api_addr="https://openbao.oa.dev",
            secret_group_members={"research": ["*@openathena.ai"]},
        ),
        cluster_name="cw-rno2a",
    )
    try:
        # Submit an active job with user + team refs and one without refs.
        tok = _verified_identity.set(VerifiedIdentity(user_id="alice@openathena.ai", role="user"))
        try:
            job_req = make_job_request("/alice@openathena.ai/active-job")
            job_req.environment.secret_refs.extend(["secret/tasks/users/me/hf", "secret/tasks/teams/research/wandb"])
            svc.launch_job(job_req, None)  # type: ignore[arg-type]

            no_refs_req = make_job_request("/alice@openathena.ai/no-refs")
            svc.launch_job(no_refs_req, None)  # type: ignore[arg-type]
        finally:
            _verified_identity.reset(tok)

        active_job_id = JobName.from_wire("/alice@openathena.ai/active-job")
        no_refs_job_id = JobName.from_wire("/alice@openathena.ai/no-refs")
        active_attempt_uid = _start_attempt(db, active_job_id, worker_name="worker-active")
        no_refs_attempt_uid = _start_attempt(db, no_refs_job_id, worker_name="worker-norefs")

        # Method-level RBAC denies every non-task identity and task tokens without job_id or attempt_uid.
        for forbidden_identity in (
            VerifiedIdentity(user_id="alice@openathena.ai", role="admin"),
            VerifiedIdentity(user_id="alice@openathena.ai", role="user"),
            VerifiedIdentity(user_id="system:worker", role="worker"),
            VerifiedIdentity(user_id="viewer@openathena.ai", role="dashboard"),
            VerifiedIdentity(user_id="hub", role=FEDERATION_PEER_ROLE),
            VerifiedIdentity(
                user_id="endpoint:/ep",
                role="task",
                audience="/ep",
                job_id="/alice@openathena.ai/active-job",
                attempt_uid=active_attempt_uid,
            ),
            VerifiedIdentity(user_id="alice@openathena.ai", role=TASK_ROLE, job_id=None, attempt_uid=active_attempt_uid),
            VerifiedIdentity(
                user_id="alice@openathena.ai", role=TASK_ROLE, job_id="/alice@openathena.ai/active-job", attempt_uid=None
            ),
        ):
            with pytest.raises(ConnectError) as exc:
                authorize_method(forbidden_identity, MINT_OPENBAO_TOKEN_RPC)
            assert exc.value.code == Code.PERMISSION_DENIED

            tok = _verified_identity.set(forbidden_identity)
            try:
                with pytest.raises(ConnectError) as exc:
                    svc.mint_open_bao_token(controller_pb2.Controller.MintOpenBaoTokenRequest(), None)  # type: ignore[arg-type]
                assert exc.value.code == Code.PERMISSION_DENIED
            finally:
                _verified_identity.reset(tok)

        # Unknown attempt_uid or an active attempt_uid belonging to a different job is denied.
        for mismatched_identity in (
            VerifiedIdentity(
                user_id="alice@openathena.ai",
                role=TASK_ROLE,
                job_id="/alice@openathena.ai/active-job",
                attempt_uid="nonexistent-attempt-uid",
            ),
            VerifiedIdentity(
                user_id="alice@openathena.ai",
                role=TASK_ROLE,
                job_id="/alice@openathena.ai/active-job",
                attempt_uid=no_refs_attempt_uid,
            ),
        ):
            tok = _verified_identity.set(mismatched_identity)
            try:
                with pytest.raises(ConnectError) as exc:
                    svc.mint_open_bao_token(controller_pb2.Controller.MintOpenBaoTokenRequest(), None)  # type: ignore[arg-type]
                assert exc.value.code == Code.PERMISSION_DENIED
            finally:
                _verified_identity.reset(tok)

        # Valid attempt-bound task token mints a fresh 5m aud="openbao" JWT with cluster auth_path and expanded refs.
        task_id = VerifiedIdentity(
            user_id="alice@openathena.ai",
            role=TASK_ROLE,
            job_id="/alice@openathena.ai/active-job",
            attempt_uid=active_attempt_uid,
        )
        authorize_method(task_id, MINT_OPENBAO_TOKEN_RPC)
        tok = _verified_identity.set(task_id)
        try:
            resp = svc.mint_open_bao_token(controller_pb2.Controller.MintOpenBaoTokenRequest(), None)  # type: ignore[arg-type]
        finally:
            _verified_identity.reset(tok)

        assert resp.openbao_addr == "https://openbao.oa.dev"
        assert resp.auth_path == "iris-jwt-cw-rno2a"
        assert list(resp.secret_refs) == [
            "secret/tasks/users/alice@openathena.ai/hf",
            "secret/tasks/teams/research/wandb",
        ]
        verifier = JwksVerifier(
            issuers={"cw-rno2a": [public_pem]},
            expected_audiences=frozenset({OPENBAO_AUDIENCE}),
        )
        claims = verifier.verify(resp.openbao_jwt)
        assert claims.sub == "alice@openathena.ai"
        assert claims.claims["secret_groups"] == ["research"]

        # Job without secret_refs is rejected.
        tok = _verified_identity.set(
            VerifiedIdentity(
                user_id="alice@openathena.ai",
                role=TASK_ROLE,
                job_id="/alice@openathena.ai/no-refs",
                attempt_uid=no_refs_attempt_uid,
            )
        )
        try:
            with pytest.raises(ConnectError) as exc:
                svc.mint_open_bao_token(controller_pb2.Controller.MintOpenBaoTokenRequest(), None)  # type: ignore[arg-type]
            assert exc.value.code == Code.FAILED_PRECONDITION
        finally:
            _verified_identity.reset(tok)

        # B1 re-check at mint time: revoking group membership denies MintOpenBaoToken for existing jobs.
        svc._jobs.auth.secret_group_members = {}
        tok = _verified_identity.set(task_id)
        try:
            with pytest.raises(ConnectError) as exc:
                svc.mint_open_bao_token(controller_pb2.Controller.MintOpenBaoTokenRequest(), None)  # type: ignore[arg-type]
            assert exc.value.code == Code.PERMISSION_DENIED
        finally:
            _verified_identity.reset(tok)

        # Config rollback removing openbao_api_addr fails cleanly with FAILED_PRECONDITION.
        svc._jobs.auth.secret_group_members = {"research": ("*@openathena.ai",)}
        svc._jobs.auth.openbao_api_addr = ""
        tok = _verified_identity.set(task_id)
        try:
            with pytest.raises(ConnectError) as exc:
                svc.mint_open_bao_token(controller_pb2.Controller.MintOpenBaoTokenRequest(), None)  # type: ignore[arg-type]
            assert exc.value.code == Code.FAILED_PRECONDITION
        finally:
            _verified_identity.reset(tok)

        # Finishing the attempt rejects its token even after a new submission reuses the same job name.
        svc._jobs.auth.openbao_api_addr = "https://openbao.oa.dev"
        state = ControllerTestState(db=db)
        transition_task(state, active_job_id.task(0), job_pb2.TASK_STATE_SUCCEEDED)
        tok = _verified_identity.set(VerifiedIdentity(user_id="alice@openathena.ai", role="user"))
        try:
            reused_req = make_job_request("/alice@openathena.ai/active-job")
            reused_req.environment.secret_refs.append("secret/tasks/users/me/hf")
            svc.launch_job(reused_req, None)  # type: ignore[arg-type]
        finally:
            _verified_identity.reset(tok)
        second_attempt_uid = _start_attempt(db, active_job_id, worker_name="worker-reused")

        # Old attempt token stays denied while the new attempt succeeds.
        tok = _verified_identity.set(task_id)
        try:
            with pytest.raises(ConnectError) as exc:
                svc.mint_open_bao_token(controller_pb2.Controller.MintOpenBaoTokenRequest(), None)  # type: ignore[arg-type]
            assert exc.value.code == Code.PERMISSION_DENIED
        finally:
            _verified_identity.reset(tok)

        second_task_id = VerifiedIdentity(
            user_id="alice@openathena.ai",
            role=TASK_ROLE,
            job_id="/alice@openathena.ai/active-job",
            attempt_uid=second_attempt_uid,
        )
        tok = _verified_identity.set(second_task_id)
        try:
            reused_resp = svc.mint_open_bao_token(controller_pb2.Controller.MintOpenBaoTokenRequest(), None)  # type: ignore[arg-type]
            assert list(reused_resp.secret_refs) == ["secret/tasks/users/alice@openathena.ai/hf"]
        finally:
            _verified_identity.reset(tok)

        # Canceling the job rejects the new attempt's token as well.
        with db.transaction() as tx:
            ops.job.cancel(tx, job_id=active_job_id, reason="done")
        tok = _verified_identity.set(second_task_id)
        try:
            with pytest.raises(ConnectError) as exc:
                svc.mint_open_bao_token(controller_pb2.Controller.MintOpenBaoTokenRequest(), None)  # type: ignore[arg-type]
            assert exc.value.code == Code.PERMISSION_DENIED
        finally:
            _verified_identity.reset(tok)
    finally:
        db.close()


class _FakeOpenBaoServer:
    """In-memory OpenBao server verifying EdDSA JWTs against the controller's public key."""

    def __init__(self, *, cluster: str, public_pem: str, kv_data: dict[str, dict[str, str]]) -> None:
        self.kv_data = kv_data
        self.revoked: list[str] = []
        self._verifier = JwksVerifier(
            issuers={cluster: [public_pem]},
            expected_audiences=frozenset({OPENBAO_AUDIENCE}),
        )
        self._tokens: dict[str, tuple[str, set[str]]] = {}
        server_ref = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                del fmt, args

            def _send(self, status: int, body: dict[str, Any] | None) -> None:
                raw = b"" if body is None else json.dumps(body).encode("utf-8")
                self.send_response(status)
                if raw:
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                if raw:
                    self.wfile.write(raw)

            def do_POST(self) -> None:
                path = urllib.parse.unquote(self.path)
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                if path == f"/v1/auth/iris-jwt-{cluster}/login":
                    if body.get("role") != IRIS_TASK_OPENBAO_ROLE:
                        self._send(400, {"errors": ["unknown role"]})
                        return
                    claims = server_ref._verifier.verify(body["jwt"])
                    token = "hvs.ephemeral-task-token"
                    server_ref._tokens[token] = (claims.sub, set(claims.claims.get("secret_groups", [])))
                    self._send(200, {"auth": {"client_token": token}})
                    return
                if path == "/v1/auth/token/revoke-self":
                    tok = self.headers.get("X-Vault-Token", "")
                    server_ref._tokens.pop(tok, None)
                    server_ref.revoked.append(tok)
                    self._send(204, None)
                    return
                self._send(404, {"errors": ["not found"]})

            def do_GET(self) -> None:
                path = urllib.parse.unquote(self.path)
                tok = self.headers.get("X-Vault-Token", "")
                meta = server_ref._tokens.get(tok)
                if meta is None or not path.startswith("/v1/secret/data/"):
                    self._send(403, {"errors": ["permission denied"]})
                    return
                subpath = path[len("/v1/secret/data/") :]
                user, groups = meta
                if subpath.startswith("tasks/users/") and subpath.split("/", 3)[2] != user:
                    self._send(403, {"errors": ["permission denied"]})
                    return
                if subpath.startswith("tasks/teams/") and subpath.split("/", 3)[2] not in groups:
                    self._send(403, {"errors": ["permission denied"]})
                    return
                data = server_ref.kv_data.get(subpath)
                if data is None:
                    self._send(404, {"errors": []})
                    return
                self._send(200, {"data": {"data": data}})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


def test_fetch_secrets_entrypoint_mints_jwt_fetches_merges_and_revokes(
    tmp_path: Path,
    log_client: LogClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keypair = generate_ed25519_keypair()
    fake_bao = _FakeOpenBaoServer(
        cluster="cw-rno2a",
        public_pem=keypair.public_pem,
        kv_data={
            "tasks/users/alice@openathena.ai/hf": {"HF_TOKEN": "hf_from_openbao"},
            "tasks/teams/research/wandb": {"WANDB_API_KEY": "wandb_from_team"},
        },
    )
    svc, _, db, _ = _make_service(
        tmp_path,
        log_client,
        auth_config=AuthConfig(
            iap=IapAuthConfig(signed_header_audience="aud-test"),
            openbao_api_addr=fake_bao.url,
            secret_group_members={"research": ["*@openathena.ai"]},
        ),
        cluster_name="cw-rno2a",
        signing_key_pem=keypair.private_pem,
    )
    try:
        tok = _verified_identity.set(VerifiedIdentity(user_id="alice@openathena.ai", role="user"))
        try:
            req = make_job_request("/alice@openathena.ai/e2e-fetch")
            req.environment.secret_refs.extend(["secret/tasks/users/me/hf", "secret/tasks/teams/research/wandb"])
            svc.launch_job(req, None)  # type: ignore[arg-type]
        finally:
            _verified_identity.reset(tok)

        e2e_job_id = JobName.from_wire("/alice@openathena.ai/e2e-fetch")
        e2e_attempt_uid = _start_attempt(db, e2e_job_id, worker_name="worker-e2e")

        def _fake_client(**kwargs: Any) -> Any:
            assert kwargs["address"] == "http://controller.local:8080"

            def _mint(mint_req: controller_pb2.Controller.MintOpenBaoTokenRequest) -> Any:
                task_tok = _verified_identity.set(
                    VerifiedIdentity(
                        user_id="alice@openathena.ai",
                        role=TASK_ROLE,
                        job_id="/alice@openathena.ai/e2e-fetch",
                        attempt_uid=e2e_attempt_uid,
                    )
                )
                try:
                    return svc.mint_open_bao_token(mint_req, None)  # type: ignore[arg-type]
                finally:
                    _verified_identity.reset(task_tok)

            return SimpleNamespace(mint_open_bao_token=_mint, close=lambda: None)

        monkeypatch.setattr("iris.cluster.fetch_secrets.ControllerServiceClientSync", _fake_client)

        merge_dir = tmp_path / "legacy"
        merge_dir.mkdir()
        (merge_dir / "CW_KEY_ID").write_text("broker-cw-key", encoding="utf-8")
        (merge_dir / "CW_KEY_SECRET").write_text("broker-cw-secret", encoding="utf-8")
        expiration = (datetime.now(UTC) + timedelta(minutes=5)).isoformat()
        (merge_dir / "CW_KEY_EXPIRATION").write_text(expiration, encoding="utf-8")
        out_dir = tmp_path / "secrets"

        env = fetch_and_materialize_task_secrets(
            controller_address="http://controller.local:8080",
            task_token="fake-task-jwt",
            output_dir=out_dir,
            merge_dir=merge_dir,
            file_mode=0o440,
        )
        assert (out_dir / "HF_TOKEN").read_text(encoding="utf-8") == "hf_from_openbao"
        assert (out_dir / "WANDB_API_KEY").read_text(encoding="utf-8") == "wandb_from_team"
        assert (out_dir / "CW_KEY_ID").read_text(encoding="utf-8") == "broker-cw-key"
        assert stat.S_IMODE((out_dir / "HF_TOKEN").stat().st_mode) == 0o440
        assert env["HF_TOKEN_PATH"] == str(out_dir / "HF_TOKEN")
        assert env["AWS_SHARED_CREDENTIALS_FILE"] == str(out_dir / ".aws-credentials")
        assert env["AWS_CONFIG_FILE"] == str(out_dir / ".aws-credentials")
        assert fake_bao.revoked == ["hvs.ephemeral-task-token"]

        # The broker key expires in 5 minutes, so the profile asks the controller for a new key
        # instead of serving the delivered one. Without a task token, that request cannot start.
        for name in [name for name in os.environ if name.startswith(("AWS_", "IRIS_"))]:
            monkeypatch.delenv(name)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        with pytest.raises(CredentialRetrievalError, match="IRIS_TASK_TOKEN must be set"):
            botocore.session.Session().get_credentials()
    finally:
        fake_bao.close()
        db.close()


def test_mint_openbao_token_includes_all_admitted_groups_even_for_user_only_jobs(
    tmp_path: Path,
    log_client: LogClient,
) -> None:
    """Every login for a user carries their full admitted group set so concurrent jobs cannot strip team policies."""
    svc, _, db, public_pem = _make_service(
        tmp_path,
        log_client,
        auth_config=AuthConfig(
            iap=IapAuthConfig(signed_header_audience="aud-test"),
            openbao_api_addr="https://openbao.oa.dev",
            secret_group_members={
                "research": ["*@openathena.ai"],
                "ml-ops": ["bob@openathena.ai"],
            },
        ),
        cluster_name="cw-rno2a",
    )
    try:
        tok = _verified_identity.set(VerifiedIdentity(user_id="alice@openathena.ai", role="user"))
        try:
            req = make_job_request("/alice@openathena.ai/user-only")
            req.environment.secret_refs.append("secret/tasks/users/me/hf")
            svc.launch_job(req, None)  # type: ignore[arg-type]
        finally:
            _verified_identity.reset(tok)

        job_id = JobName.from_wire("/alice@openathena.ai/user-only")
        attempt_uid = _start_attempt(db, job_id, worker_name="worker-user-only")
        tok = _verified_identity.set(
            VerifiedIdentity(
                user_id="alice@openathena.ai",
                role=TASK_ROLE,
                job_id=job_id.to_wire(),
                attempt_uid=attempt_uid,
            )
        )
        try:
            resp = svc.mint_open_bao_token(controller_pb2.Controller.MintOpenBaoTokenRequest(), None)  # type: ignore[arg-type]
        finally:
            _verified_identity.reset(tok)

        claims = JwksVerifier(
            issuers={"cw-rno2a": [public_pem]},
            expected_audiences=frozenset({OPENBAO_AUDIENCE}),
        ).verify(resp.openbao_jwt)
        assert claims.claims["secret_groups"] == ["research"]
    finally:
        db.close()


def test_resolve_principal_references_resolves_secret_group_members() -> None:
    cfg = IrisClusterConfig.model_validate(
        {
            "name": "cw-rno2a",
            "platform": {"local": {}},
            "auth": {
                "trusted_cidrs": ["127.0.0.1/32"],
                "principal_directory": json.dumps({"person-a": "alice@openathena.ai"}),
                "secret_group_members": {"research": ["principal:person-a", "*@openathena.ai"]},
            },
        }
    )
    resolved = resolve_principal_references(cfg)
    assert resolved.auth is not None
    assert resolved.auth.secret_group_members == {"research": ["alice@openathena.ai", "*@openathena.ai"]}
    controller_auth = create_controller_auth(
        resolved.auth,
        cluster_name="cw-rno2a",
        signing_key_pem=generate_ed25519_keypair().private_pem,
    )
    assert controller_auth.secret_group_members == {"research": ("alice@openathena.ai", "*@openathena.ai")}


def test_cw_us_west_04a_smoke_config_admits_smoke_group_and_rejects_research(
    tmp_path: Path,
    log_client: LogClient,
) -> None:
    """Checked-in cw-us-west-04a config admits smoke-scoped refs and rejects production research refs."""
    iris_root = Path(__file__).parents[3]
    cfg = load_config(iris_root / "config" / "cw-us-west-04a.yaml")
    assert cfg.auth is not None
    assert cfg.auth.storage_credentials_broker is None

    svc, _, db, public_pem = _make_service(
        tmp_path,
        log_client,
        auth_config=cfg.auth,
        cluster_name=cfg.name,
    )
    try:
        tok = _verified_identity.set(VerifiedIdentity(user_id="alice@openathena.ai", role="user"))
        try:
            blocked_req = make_job_request("/alice@openathena.ai/blocked-research")
            blocked_req.environment.secret_refs.append("secret/tasks/teams/research/wandb")
            with pytest.raises(ConnectError) as exc_info:
                svc.launch_job(blocked_req, None)  # type: ignore[arg-type]
            assert exc_info.value.code == Code.PERMISSION_DENIED

            smoke_req = make_job_request("/alice@openathena.ai/smoke-probe")
            smoke_req.environment.secret_refs.extend(
                ["secret/tasks/users/me/smoke/probe", "secret/tasks/teams/smoke/probe"]
            )
            svc.launch_job(smoke_req, None)  # type: ignore[arg-type]
        finally:
            _verified_identity.reset(tok)

        job_id = JobName.from_wire("/alice@openathena.ai/smoke-probe")
        attempt_uid = _start_attempt(db, job_id, worker_name="worker-smoke")
        tok = _verified_identity.set(
            VerifiedIdentity(
                user_id="alice@openathena.ai",
                role=TASK_ROLE,
                job_id=job_id.to_wire(),
                attempt_uid=attempt_uid,
            )
        )
        try:
            resp = svc.mint_open_bao_token(controller_pb2.Controller.MintOpenBaoTokenRequest(), None)  # type: ignore[arg-type]
        finally:
            _verified_identity.reset(tok)

        assert list(resp.secret_refs) == [
            "secret/tasks/users/alice@openathena.ai/smoke/probe",
            "secret/tasks/teams/smoke/probe",
        ]
        claims = JwksVerifier(
            issuers={"cw-us-west-04a": [public_pem]},
            expected_audiences=frozenset({OPENBAO_AUDIENCE}),
        ).verify(resp.openbao_jwt)
        assert claims.claims["secret_groups"] == ["smoke"]
    finally:
        db.close()
