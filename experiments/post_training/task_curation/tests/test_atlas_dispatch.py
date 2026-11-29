# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from hashlib import sha256
from typing import cast
from uuid import uuid4

import pytest
from finestore.atlas.dispatch import SecretReference, dispatch_plan_sha256
from finestore.atlas.dispatch_store import register_dispatch_contract
from finestore.atlas.execution_store import ExecutionConflict
from finestore.testing.atlas import take_over, verify_artifact
from finestore.testing.atlas_dispatch import seed_dispatch_intent, seed_dispatch_plan
from iris.client import IrisClient
from iris.cluster.client import ClusterClient
from iris.cluster.client.bundle import create_workspace_zip
from iris.rpc import job_pb2
from rigging.filesystem.conditional_object import conditional_object
from sqlalchemy import text

from experiments.post_training.task_curation.atlas_dispatch import IrisCpuSubmitter
from experiments.post_training.task_curation.atlas_workspace import workspace_from_ledger

pytestmark = pytest.mark.docker


class SubmitTransport:
    """Capture the native IrisClient request at the external controller boundary."""

    def __init__(self):
        self.submissions = []
        self.code = []

    def submit_job(self, **request):
        self.submissions.append(request)
        return request["job_id"]

    @contextmanager
    def client(self, cluster, workspace):
        self.code.append((workspace / "entry.py").read_text())
        yield IrisClient(cast(ClusterClient, self))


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
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.dispatch_attempt (intent_id,work_item_id,fencing_token,owner) "
                "SELECT id,work_item_id,fencing_token,owner FROM atlas_ledger.dispatch_intent WHERE id=:id"
            ),
            {"id": str(intent)},
        )
    return engine, plan, uri


def test_native_iris_submission_uses_verified_workspace_pinned_image_and_isolated_secret_delivery(
    pinned_dispatch, monkeypatch
):
    engine, plan, _ = pinned_dispatch
    secret = uuid4().hex
    monkeypatch.setenv("ATLAS_TEST_SECRET", secret)
    monkeypatch.setenv("UNRELATED_TOKEN", "must-not-be-forwarded")
    transport = SubmitTransport()
    submitter = IrisCpuSubmitter(engine, transport.client, partial(workspace_from_ledger, engine, region="fixture"))
    submitter.submit(plan)
    assert transport.code == ["raise SystemExit(0)\n"]
    (request,) = transport.submissions
    assert str(request["job_id"]) == plan.scheduler_job_name
    assert request["environment"].secrets == {"TOKEN": secret}
    assert request["environment"].setup_scripts == []
    assert request["task_image"] == "example.invalid/image@sha256:" + "a" * 64
    if plan.resources.network_mode == "cluster":
        assert request["egress_policy"] == job_pb2.EGRESS_POLICY_CLUSTER
        assert request["egress_policy"] != job_pb2.EGRESS_POLICY_INTERNET
    else:
        assert request["egress_policy"] == job_pb2.EGRESS_POLICY_NONE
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
    submitter = IrisCpuSubmitter(engine, transport.client, partial(workspace_from_ledger, engine, region="fixture"))
    with pytest.raises(ExecutionConflict, match="workspace object version"):
        submitter.submit(plan)
    assert transport.submissions == []


def test_unpersisted_argv_cannot_replace_the_committed_dispatch(pinned_dispatch):
    engine, plan, _ = pinned_dispatch
    transport = SubmitTransport()
    submitter = IrisCpuSubmitter(engine, transport.client, partial(workspace_from_ledger, engine, region="fixture"))
    forged = plan.model_copy(update={"argv": ("python", "another-program.py")})
    with pytest.raises(ExecutionConflict, match="committed plan"):
        submitter.submit(forged)
    assert transport.submissions == []
