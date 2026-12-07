# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from hashlib import sha256
from uuid import uuid4

import pytest
from finestore.atlas.dispatch import SecretReference, dispatch_plan_sha256
from finestore.atlas.dispatch_store import register_dispatch_contract
from finestore.atlas.execution_store import ExecutionConflict
from finestore.atlas.submission import submit_once
from finestore.testing.atlas import take_over, verify_artifact
from finestore.testing.atlas_dispatch import seed_dispatch_intent, seed_dispatch_plan
from finestore.testing.atlas_scheduler import FileScheduler
from iris.client import IrisClient
from iris.cluster.client.bundle import create_workspace_zip
from iris.cluster.client.remote_client import RemoteClusterClient
from iris.cluster.constraints import region_constraint
from iris.cluster.types import Entrypoint, EnvironmentSpec, ResourceSpec
from iris.rpc import controller_pb2, job_pb2
from iris.rpc.controller_connect import ControllerServiceClientSync
from rigging.filesystem.conditional_object import conditional_object
from rigging.secrets import SecretBehavior, SecretResolutionError
from rigging.timing import Duration
from sqlalchemy import text

from experiments.post_training.task_curation.atlas_dispatch import IrisCpuSubmitter
from experiments.post_training.task_curation.atlas_workspace import workspace_from_ledger

pytestmark = pytest.mark.docker


class SubmitTransport:
    """Capture native ControllerService LaunchJob requests without network I/O."""

    def __init__(self):
        self.submissions = []

    def intercept_unary_sync(self, call_next, request, ctx):
        assert isinstance(request, controller_pb2.Controller.LaunchJobRequest)
        self.submissions.append(request.SerializeToString(deterministic=True))
        return controller_pb2.Controller.LaunchJobResponse(job_id=request.name)

    @contextmanager
    def client(self, cluster):
        with ControllerServiceClientSync(address="http://example.invalid", interceptors=(self,)) as client:
            yield client


@pytest.fixture(params=["disabled", "cluster"])
def pinned_dispatch(adapter_case, tmp_path, request):
    engine, case = adapter_case
    code = tmp_path / "code"
    code.mkdir()
    (code / "entry.py").write_text("raise SystemExit(0)\n")
    bundle = create_workspace_zip(code)
    digest = sha256(bundle).hexdigest()
    uri = str(tmp_path / "bundles" / digest)
    version = conditional_object(uri).write(bundle, expected_version=None)
    workspace, environment, intent = uuid4(), uuid4(), uuid4()
    take_over(engine, case)
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.artifact "
                "(id,kind,uri,object_version,region,sha256,bytes,produced_by_run_id,output_contract_id) "
                "VALUES (:id,'workspace',:uri,:version,'fixture',:sha,:bytes,:run,:contract)"
            ),
            {
                "id": str(workspace),
                "uri": uri,
                "version": version,
                "sha": digest,
                "bytes": len(bundle),
                "run": case.run,
                "contract": case.contract,
            },
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.definition (id,kind,name,version,digest) "
                "VALUES (:id,'environment_image','scratch-image','1',repeat('d',64))"
            ),
            {"id": str(environment)},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.environment_image_definition "
                "(definition_id,image_digest,lockfile_text,lockfile_sha256) "
                "VALUES (:id,:image,'',:lock)"
            ),
            {
                "id": str(environment),
                "image": "example.invalid/image@sha256:" + "a" * 64,
                "lock": sha256(b"").hexdigest(),
            },
        )
    verify_artifact(engine, replace(case, artifact=str(workspace)))
    with engine.begin() as connection:
        plan = seed_dispatch_plan(connection, case, str(intent), maximum_cost_microunits=20)
        plan = plan.model_copy(
            update={
                "scheduler_job_name": f"/fixture/atlas-{intent.hex}",
                "workspace_artifact_id": workspace,
                "environment_definition_id": environment,
                "resources": plan.resources.model_copy(
                    update={"container_profile": "default", "network_mode": request.param}
                ),
                "argv": ("python", "entry.py"),
                "secrets": (
                    SecretReference(environment_name="TOKEN", provider="environment", reference="ATLAS_TEST_SECRET"),
                ),
            }
        )
        seed_dispatch_intent(connection, case, intent_id=str(intent), request_sha256=dispatch_plan_sha256(plan))
        register_dispatch_contract(connection, plan)
    return engine, plan, uri


def test_native_iris_submission_uses_verified_workspace_pinned_image_and_isolated_secret_delivery(
    pinned_dispatch, monkeypatch
):
    engine, plan, _ = pinned_dispatch
    secret = uuid4().hex
    monkeypatch.setenv("ATLAS_TEST_SECRET", secret)
    monkeypatch.setenv("UNRELATED_TOKEN", "must-not-be-forwarded")
    transport = SubmitTransport()
    submitter = IrisCpuSubmitter(
        engine, transport.client, partial(workspace_from_ledger, engine, region="fixture"), 30000
    )
    with submitter.prepare(plan) as prepared:
        assert transport.submissions == []
        prepared.submit()
    (encoded,) = transport.submissions
    request = controller_pb2.Controller.LaunchJobRequest.FromString(encoded)
    assert request.name == plan.scheduler_job_name
    assert request.environment.secrets == {"TOKEN": secret}
    assert request.environment.setup_scripts == []
    assert request.task_image == "example.invalid/image@sha256:" + "a" * 64
    if plan.resources.network_mode == "cluster":
        assert request.egress_policy == job_pb2.EGRESS_POLICY_CLUSTER
        assert request.egress_policy != job_pb2.EGRESS_POLICY_INTERNET
    else:
        assert request.egress_policy == job_pb2.EGRESS_POLICY_NONE
    with engine.connect() as connection:
        references = (
            connection.exec_driver_sql("SELECT reference FROM atlas_ledger.dispatch_secret_reference").scalars().all()
        )
        assert references == ["ATLAS_TEST_SECRET"]
    assert secret not in plan.model_dump_json()


def test_damaged_workspace_never_reaches_iris_submit(pinned_dispatch, monkeypatch):
    engine, plan, uri = pinned_dispatch
    monkeypatch.setenv("ATLAS_TEST_SECRET", uuid4().hex)
    obj = conditional_object(uri)
    obj.write(b"damaged bundle", expected_version=obj.version())
    transport = SubmitTransport()
    submitter = IrisCpuSubmitter(
        engine, transport.client, partial(workspace_from_ledger, engine, region="fixture"), 30000
    )
    with pytest.raises(ExecutionConflict, match="workspace object version"):
        with submitter.prepare(plan):
            pytest.fail("damaged workspace reached prepared RPC")
    assert transport.submissions == []


def test_unpersisted_argv_cannot_replace_the_committed_dispatch(pinned_dispatch):
    engine, plan, _ = pinned_dispatch
    transport = SubmitTransport()
    submitter = IrisCpuSubmitter(
        engine, transport.client, partial(workspace_from_ledger, engine, region="fixture"), 30000
    )
    forged = plan.model_copy(update={"argv": ("python", "another-program.py")})
    with pytest.raises(ExecutionConflict, match="committed plan"):
        with submitter.prepare(forged):
            pytest.fail("unpersisted argv reached prepared RPC")
    assert transport.submissions == []


def test_prepared_request_is_byte_identical_to_native_iris_client(pinned_dispatch, monkeypatch):
    engine, plan, _ = pinned_dispatch
    secret = uuid4().hex
    monkeypatch.setenv("ATLAS_TEST_SECRET", secret)
    transport = SubmitTransport()
    native = SubmitTransport()
    paths = []

    @contextmanager
    def workspace(identity):
        with workspace_from_ledger(engine, identity, region="fixture") as path:
            paths.append(path)
            yield path

    submitter = IrisCpuSubmitter(engine, transport.client, workspace, 30000)
    with submitter.prepare(plan) as prepared:
        remote = RemoteClusterClient("http://example.invalid", workspace=paths[-1], interceptors=(native,))
        try:
            client = IrisClient(remote)
            client.submit(
                entrypoint=Entrypoint.from_command(*plan.argv),
                name=plan.scheduler_job_name.rsplit("/", 1)[-1],
                resources=ResourceSpec(
                    cpu=plan.resources.cpu_millicores / 1000,
                    memory=plan.resources.memory_bytes,
                    disk=plan.resources.disk_bytes,
                ),
                environment=EnvironmentSpec(
                    setup_scripts=[], secrets={"TOKEN": secret}, secret_behavior=SecretBehavior.ISOLATE
                ),
                user="fixture",
                constraints=[region_constraint([plan.resources.region])],
                scheduling_timeout=Duration.from_seconds(plan.retries.scheduling_timeout_seconds),
                timeout=Duration.from_seconds(plan.retries.timeout_seconds),
                max_retries_failure=plan.retries.failure_retries,
                max_retries_preemption=plan.retries.preemption_retries,
                max_task_failures=plan.retries.max_task_failures,
                existing_job_policy=job_pb2.EXISTING_JOB_POLICY_ERROR,
                task_image="example.invalid/image@sha256:" + "a" * 64,
                container_profile=job_pb2.CONTAINER_PROFILE_DEFAULT,
                egress_policy=(
                    job_pb2.EGRESS_POLICY_CLUSTER
                    if plan.resources.network_mode == "cluster"
                    else job_pb2.EGRESS_POLICY_NONE
                ),
            )
            assert len(native.submissions) == 1
            assert sha256(prepared.request_bytes).digest() == sha256(native.submissions[0]).digest()
            assert transport.submissions == []
        finally:
            remote.shutdown()


@pytest.mark.parametrize("failure", ["secret", "workspace"])
def test_local_materialization_failure_does_not_burn_submission_marker(pinned_dispatch, monkeypatch, tmp_path, failure):
    engine, plan, uri = pinned_dispatch
    transport = SubmitTransport()
    submitter = IrisCpuSubmitter(
        engine, transport.client, partial(workspace_from_ledger, engine, region="fixture"), 30000
    )
    scheduler = FileScheduler(tmp_path / "scheduler")
    if failure == "secret":
        monkeypatch.delenv("ATLAS_TEST_SECRET", raising=False)
        expected_error = SecretResolutionError
    else:
        monkeypatch.setenv("ATLAS_TEST_SECRET", uuid4().hex)
        obj = conditional_object(uri)
        obj.write(b"damaged workspace", expected_version=obj.version())
        expected_error = ExecutionConflict
    with pytest.raises(expected_error):
        submit_once(engine, scheduler, submitter, plan.intent_id, actor="service:new")
    with engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_attempt").scalar_one() == 0
    assert transport.submissions == []
    if failure == "secret":
        monkeypatch.setenv("ATLAS_TEST_SECRET", uuid4().hex)
        assert submit_once(engine, scheduler, submitter, plan.intent_id, actor="service:new")
        assert len(transport.submissions) == 1
