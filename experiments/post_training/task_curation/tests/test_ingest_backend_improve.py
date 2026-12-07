# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The improve BACKEND_ORACLE branch: full oracle+NoP scope on the claimed rows."""

import hashlib
import json
from contextlib import asynccontextmanager
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from shellbox.machine import MachineTerminated
from taskcompendium.convert.tasks import workspace_task
from taskcompendium.identity import canonical_sha256, task_identity
from taskcompendium.models import (
    CommandSemantics,
    EnvironmentRequirements,
    Source,
    TaskSpec,
)
from taskcompendium.pipeline.models import CheckResult, CheckStatus, RawRow
from verifyit.spec import ScriptSpec

import experiments.post_training.task_curation.ingest_stages.backend as backend
from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.ingest_stages.graph import IngestExecution, StageJob
from experiments.post_training.task_curation.ingest_stages.improve_carry import contract_rows, control_carry
from experiments.post_training.task_curation.ingest_stages.improve_diff import (
    ROW_LOCATOR_COLUMN,
    TASK_COLUMN,
)
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig, IngestStage
from experiments.post_training.task_curation.ingest_stages.receipts import StageInputs
from experiments.post_training.task_curation.ingest_stages.upstream import StagedUpstream
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef

REVISION = "0" * 40
SHA = "0" * 64
SOURCE_ID = "RST:laion/rts-1k-rootless-apptainer"
ENVIRONMENT = EnvironmentRequirements(
    command_semantics=CommandSemantics.LINUX_PROCESS,
    docker_image="fixture/task-image@sha256:" + "0" * 64,
)


def task_spec(doc_id: str, instruction: str = "Restore the module the tests import.") -> TaskSpec:
    raw = RawRow(doc_id, Source(dataset="fixture", revision="0" * 40, row="row-0", importer_revision="v"), {})
    return workspace_task(
        raw,
        instruction=instruction,
        spec=ScriptSpec(path="/tests/run.sh"),
        environment=ENVIRONMENT,
        grader_environment=ENVIRONMENT,
        output_paths=("/workspace/module.py",),
        tags=("harbor",),
    )


def release_parquet(root: Path, name: str, tasks: list[TaskSpec]) -> ArtifactRef:
    documents = [(task.id, task.model_dump_json()) for task in tasks]
    table = pa.table(
        {
            "id": [identity for identity, _ in documents],
            "task_spec": [serialized for _, serialized in documents],
            "task_sha256": [hashlib.sha256(serialized.encode()).hexdigest() for _, serialized in documents],
        }
    )
    path = root / name
    pq.write_table(table, str(path))
    return ArtifactRef(uri=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def improve_policy() -> IngestConfig:
    return IngestConfig.model_validate(
        {
            "source_id": SOURCE_ID,
            "upstream": {
                "repository": "open-athena/atlas-oracle-1e0af0ebe59e0eb380bf-repaired-20261127-v4",
                "revision": REVISION,
                "path": "tasks.parquet",
            },
            "intended_use": ["train"],
            "converter_module": "experiments.post_training.task_curation.datasets.rst_improve",
            "cluster": "cw-us-east-08a",
            "mode": "improve",
            "improvement": {
                "changes": ["environment-rebuild", "ruled-row-exclusion"],
                "evidence": f"hf://datasets/a/b@{REVISION}/record.json",
                "build_context_root": "s3://bucket/contexts/",
            },
        }
    )


def improve_job(root: Path, tasks: list[TaskSpec]) -> StageJob:
    policy = improve_policy()
    release = release_parquet(root, "tasks.parquet", tasks)
    staged = StagedUpstream(
        inventory=ArtifactRef(uri=str(root / "inventory.json"), sha256=SHA),
        worker_region="us-east-1",
        files={policy.upstream.path: release},
    )
    staged_ref = seal_manifest(staged.model_dump(mode="json"), str(root / "staged.json"))
    execution = IngestExecution(
        policy=policy,
        source_revision=REVISION,
        artifact_version="2026.11.30.1",
        artifact_root=str(root / "artifacts"),
        worker_argv=("uv", "run", "python"),
        initial_artifacts={},
    )
    inputs = StageInputs(
        stage=IngestStage.BACKEND_ORACLE,
        source_id=policy.source_id,
        config_sha256=policy.digest(),
        source_revision=REVISION,
        worker_argv_sha256=canonical_sha256({"argv": list(execution.worker_argv)}),
        dependencies={IngestStage.FINGERPRINT_OVERLAP: ArtifactRef(uri=str(root / "survey.json"), sha256=SHA)},
        artifacts={"stage-upstream/staged": staged_ref},
    )
    return StageJob(execution=execution, inputs=inputs, output_root=str(root / "out"))


def claimed_rows(monkeypatch, identities: list[str]) -> None:
    module = __import__("experiments.post_training.task_curation.datasets.rst_improve", fromlist=["IMPROVE_ROW_CLAIMS"])
    claims = dict(module.IMPROVE_ROW_CLAIMS)
    claims["environment-rebuild"] = list(identities)
    monkeypatch.setattr(module, "IMPROVE_ROW_CLAIMS", claims, raising=False)


def stub_control_run(monkeypatch, *, checks: CheckResult | list[CheckResult]) -> list[str]:
    """Stub the in-region control machinery; return the ran task ids in order."""
    monkeypatch.setattr(backend, "regional_worker", lambda *args, **kwargs: "fixture")
    monkeypatch.setattr(backend, "parent_receipt", lambda *args, **kwargs: None)
    monkeypatch.setattr(backend, "require_secret", lambda name: '{"stub": true}')
    monkeypatch.setattr(
        backend, "RegistryCredential", type("StubCredential", (), {"from_json": classmethod(lambda cls, raw: "cred")})
    )
    monkeypatch.setattr(backend, "campaign_machines", lambda: "machines")
    monkeypatch.setattr(backend, "baked_sample", lambda sampled, **kwargs: (sampled, []))
    monkeypatch.setattr(backend, "served_judge", lambda sampled: None)
    monkeypatch.setattr(backend, "get_job_info", lambda: type("Job", (), {"controller_address": "http://c"})())
    ran: list[str] = []
    results = [checks] if isinstance(checks, CheckResult) else checks

    def fake_controls(task, controls, machines, judge=None):
        index = len(ran)
        ran.append(task.id)
        return True, [results[index % len(results)]]

    monkeypatch.setattr(backend, "sampled_task_controls", fake_controls)
    return ran


def test_improve_claimed_rows_select_the_staged_specs(tmp_path, monkeypatch) -> None:
    tasks = [task_spec(f"rst-validated-{index}") for index in range(3)]
    job = improve_job(tmp_path, tasks)
    claimed_rows(monkeypatch, [tasks[0].id, tasks[2].id])
    claimed = backend.improve_claimed_rows(job)
    assert [(task.id, change.value) for task, change in claimed] == [
        (tasks[0].id, "environment-rebuild"),
        (tasks[2].id, "environment-rebuild"),
    ]
    assert all(task.environment_requirements.docker_image == ENVIRONMENT.docker_image for task, _ in claimed)


def test_improve_claimed_rows_refuse_an_absent_identity(tmp_path, monkeypatch) -> None:
    job = improve_job(tmp_path, [task_spec("rst-validated-0")])
    claimed_rows(monkeypatch, ["rst-validated-missing"])
    with pytest.raises(ValueError, match="absent from the staged candidate release"):
        backend.improve_claimed_rows(job)


def test_improve_claimed_rows_require_the_staged_release(tmp_path, monkeypatch) -> None:
    job = improve_job(tmp_path, [task_spec("rst-validated-0")])
    claimed_rows(monkeypatch, ["rst-validated-0"])
    stripped = StageJob(
        execution=job.execution,
        inputs=job.inputs.model_copy(
            update={
                "artifacts": {name: ref for name, ref in job.inputs.artifacts.items() if name != "stage-upstream/staged"}
            }
        ),
        output_root=job.output_root + "-2",
    )
    with pytest.raises(ValueError, match="stage-upstream/staged"):
        backend.improve_claimed_rows(stripped)


def test_improve_backend_runs_the_full_claimed_scope(tmp_path, monkeypatch) -> None:
    """No seeded sample: every claimed row runs its full control pair, exactly once."""
    tasks = [task_spec(f"rst-validated-{index}") for index in range(4)]
    job = improve_job(tmp_path, tasks)
    claimed_rows(monkeypatch, [task.id for task in tasks])
    passing = CheckResult(check="golden", status=CheckStatus.PASS, detail="1.0")
    ran = stub_control_run(monkeypatch, checks=passing)
    outputs = backend.backend_oracle_stage(job)
    assert ran == [task.id for task in tasks]
    oracle = json.loads(Path(outputs["oracle"].uri).read_text())
    assert oracle["scope"] == "claimed-rows"
    assert oracle["claimed_count"] == len(tasks)
    assert [outcome["task_id"] for outcome in oracle["outcomes"]] == [task.id for task in tasks]


def test_improve_backend_refuses_a_failing_claimed_control(tmp_path, monkeypatch) -> None:
    """A claimed row's failing control is Lane A: the execution stops without landing."""
    tasks = [task_spec("rst-validated-0")]
    job = improve_job(tmp_path, tasks)
    claimed_rows(monkeypatch, [tasks[0].id])
    failing = CheckResult(check="golden", status=CheckStatus.FAIL, detail="reward 0.0")
    stub_control_run(monkeypatch, checks=failing)
    with pytest.raises(ValueError, match=r"CONTROL_FAILED_ON_CLAIMED_ROW.*Lane A"):
        backend.backend_oracle_stage(job)
    refused = list((Path(job.output_root) / "attempts").glob("**/refused-controls.json"))
    assert refused, "the refused outcomes seal beside the raise"
    assert json.loads(refused[0].read_text())["outcomes"][0]["task_id"] == tasks[0].id


def test_improve_backend_bakes_a_declared_environment(tmp_path, monkeypatch) -> None:
    """A claimed row still declaring setup commands bakes through the maintained route."""
    baked: list[str] = []

    def fake_bake(sampled, **kwargs):
        baked.extend(task.id for task in sampled)
        rewritten = [
            task.model_copy(
                update={
                    "environment_requirements": EnvironmentRequirements(
                        command_semantics=task.environment_requirements.command_semantics,
                        docker_image="fixture/baked@sha256:" + "1" * 64,
                    )
                }
            )
            for task in sampled
        ]
        return rewritten, [{"task_id": task.id, "image": "fixture/baked"} for task in sampled]

    tasks = [task_spec(f"rst-validated-{index}") for index in range(2)]
    job = improve_job(tmp_path, tasks)
    claimed_rows(monkeypatch, [task.id for task in tasks])
    monkeypatch.setattr(backend, "regional_worker", lambda *args, **kwargs: "fixture")
    monkeypatch.setattr(backend, "parent_receipt", lambda *args, **kwargs: None)
    monkeypatch.setattr(backend, "require_secret", lambda name: '{"stub": true}')
    monkeypatch.setattr(
        backend, "RegistryCredential", type("StubCredential", (), {"from_json": classmethod(lambda cls, raw: "cred")})
    )
    monkeypatch.setattr(backend, "campaign_machines", lambda: "machines")
    monkeypatch.setattr(backend, "baked_sample", fake_bake)
    monkeypatch.setattr(backend, "served_judge", lambda sampled: None)
    monkeypatch.setattr(backend, "get_job_info", lambda: type("Job", (), {"controller_address": "http://c"})())
    monkeypatch.setattr(
        backend,
        "sampled_task_controls",
        lambda task, controls, machines, judge=None: (
            False,
            [CheckResult(check="empty", status=CheckStatus.PASS, detail="0.0")],
        ),
    )
    outputs = backend.backend_oracle_stage(job)
    assert baked == [task.id for task in tasks]
    builds = json.loads(Path(outputs["environment-builds"].uri).read_text())
    assert builds["builds"][0]["image"] == "fixture/baked"


def served_document(root: Path, name: str, tasks: list[TaskSpec]) -> ArtifactRef:
    document = {
        "rows": [
            {ROW_LOCATOR_COLUMN: f"tasks.parquet:{index}", TASK_COLUMN: task.model_dump(mode="json")}
            for index, task in enumerate(tasks)
        ]
    }
    return seal_manifest(document, str(root / name))


def carry_job(
    root: Path,
    tasks: list[TaskSpec],
    served_tasks: list[TaskSpec],
    outcomes: list[dict],
) -> StageJob:
    """The improve backend job with the parent's control receipts and the served release."""
    job = improve_job(root, tasks)
    served_ref = served_document(root, "served-release.json", served_tasks)
    controls_ref = seal_manifest({"outcomes": outcomes}, str(root / "served-controls.json"))
    execution = job.execution.model_copy(
        update={
            "initial_artifacts": {
                "served-release": served_ref,
                "served-controls": controls_ref,
            }
        }
    )
    return StageJob(execution=execution, inputs=job.inputs, output_root=job.output_root + "-carry")


def parent_outcome(task_id: str) -> dict:
    check = CheckResult(check="golden", status=CheckStatus.PASS, detail="1.0")
    return {"task_id": task_id, "oracle_solution": True, "checks": [check.model_dump(mode="json")]}


def rebuilt(task: TaskSpec) -> TaskSpec:
    return task.model_copy(
        update={
            "environment_requirements": EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                docker_image="fixture/rebuilt@sha256:" + "2" * 64,
            )
        }
    )


def test_control_carry_binds_both_pins_digests(tmp_path) -> None:

    parent = task_spec("rst-validated-0")
    served_rows = {parent.id: parent.model_dump(mode="json")}
    current_rows = contract_rows({parent.id: parent.model_dump(mode="json")})
    carry = control_carry([parent_outcome(parent.id)], served_rows, current_rows)
    assert len(carry.carried) == 1
    bound = carry.carried[0]
    assert bound.task_identity == task_identity(parent)
    assert bound.parent_row_digest == canonical_sha256(served_rows[parent.id])
    assert bound.current_row_digest == canonical_sha256(current_rows[task_identity(parent)])
    assert bound.checks[0]["check"] == "golden"
    assert carry.not_carried == ()


def test_control_carry_carries_nothing_for_a_moved_contract(tmp_path) -> None:
    """The improved rows' contracts move: nothing carries; they re-measure (DESIGN 4.3)."""

    parent = task_spec("rst-validated-0")
    served_rows = {parent.id: parent.model_dump(mode="json")}
    candidate = rebuilt(task_spec("rst-validated-0"))
    current_rows = contract_rows({candidate.id: candidate.model_dump(mode="json")})
    carry = control_carry([parent_outcome(parent.id)], served_rows, current_rows)
    assert carry.carried == ()
    assert carry.not_carried == (parent.id,)


def test_control_carry_refuses_an_unresolved_parent_row(tmp_path) -> None:

    parent = task_spec("rst-validated-0")
    with pytest.raises(ValueError, match=r"CONTROL_CARRY_UNRESOLVED.*absent"):
        control_carry(
            [parent_outcome(parent.id)],
            {},
            contract_rows({parent.id: parent.model_dump(mode="json")}),
        )


def test_control_carry_refuses_an_ambiguous_contract(tmp_path) -> None:

    parent = task_spec("rst-validated-0")
    twin = task_spec("rst-validated-0-twin")
    shared = parent.model_dump(mode="json")
    with pytest.raises(ValueError, match="CONTROL_CARRY_AMBIGUOUS"):
        control_carry(
            [parent_outcome(parent.id), parent_outcome(twin.id)],
            {parent.id: shared, twin.id: shared},
            contract_rows({parent.id: shared}),
        )


def test_improve_backend_seals_the_control_carry(tmp_path, monkeypatch) -> None:
    tasks = [
        task_spec("rst-validated-0", "Restore the module the tests import."),
        task_spec("rst-validated-1", "Restore the module the tests depend on."),
    ]
    # Row 0 is unchanged (carried); row 1's environment moved at the candidate (not carried).
    served_tasks = [task_spec("rst-validated-0", "Restore the module the tests import."), rebuilt(tasks[1])]
    job = carry_job(
        tmp_path,
        tasks,
        served_tasks,
        outcomes=[parent_outcome(served_tasks[0].id), parent_outcome(served_tasks[1].id)],
    )
    claimed_rows(monkeypatch, [task.id for task in tasks])
    passing = CheckResult(check="golden", status=CheckStatus.PASS, detail="1.0")
    stub_control_run(monkeypatch, checks=passing)
    outputs = backend.backend_oracle_stage(job)
    carry = json.loads(Path(outputs["control-carry"].uri).read_text())
    assert len(carry["carried"]) == 1
    assert carry["carried"][0]["parent_row_id"] == served_tasks[0].id
    assert carry["not_carried"] == [served_tasks[1].id]


def test_improve_backend_carries_none_without_parent_receipts(tmp_path, monkeypatch) -> None:
    tasks = [task_spec("rst-validated-0")]
    job = improve_job(tmp_path, tasks)
    claimed_rows(monkeypatch, [tasks[0].id])
    passing = CheckResult(check="golden", status=CheckStatus.PASS, detail="1.0")
    stub_control_run(monkeypatch, checks=passing)
    outputs = backend.backend_oracle_stage(job)
    assert "control-carry" not in outputs


def test_improve_backend_types_a_machine_termination_as_retryable(tmp_path, monkeypatch) -> None:
    """A claimed row whose task machine ends before its controls run (the provider build
    failed, the sandbox stopped) reports the control's infrastructure outcome and the pass
    raises the typed retryable diagnostic — never the admission-defect refusal."""
    tasks = [task_spec("rst-validated-0")]
    job = improve_job(tmp_path, tasks)
    claimed_rows(monkeypatch, [tasks[0].id])
    monkeypatch.setattr(backend, "regional_worker", lambda *args, **kwargs: "fixture")
    monkeypatch.setattr(backend, "parent_receipt", lambda *args, **kwargs: None)
    monkeypatch.setattr(backend, "require_secret", lambda name: '{"stub": true}')
    monkeypatch.setattr(
        backend, "RegistryCredential", type("StubCredential", (), {"from_json": classmethod(lambda cls, raw: "cred")})
    )
    monkeypatch.setattr(backend, "campaign_machines", lambda: "machines")
    monkeypatch.setattr(backend, "baked_sample", lambda sampled, **kwargs: (sampled, []))
    monkeypatch.setattr(backend, "served_judge", lambda sampled: None)
    monkeypatch.setattr(backend, "get_job_info", lambda: type("Job", (), {"controller_address": "http://c"})())

    @asynccontextmanager
    async def terminated_machine(task, **kwargs):
        raise MachineTerminated("Daytona sandbox 9e97c857 cannot execute controls in state build_failed")
        yield

    monkeypatch.setattr(backend, "daytona_task_machine", terminated_machine)
    monkeypatch.setattr(backend, "grader_collects_from_task", lambda task: True)
    with pytest.raises(ValueError, match=r"CONTROL_INFRASTRUCTURE_FAILED.*retryable"):
        backend.backend_oracle_stage(job)
    refused = list((Path(job.output_root) / "attempts").glob("**/refused-controls.json"))
    assert refused, "the refused outcomes seal beside the raise"
    outcome = json.loads(refused[0].read_text())["outcomes"][0]
    assert outcome["checks"][0]["status"] == "infra_error"


def test_improve_backend_keeps_the_admission_refusal_for_real_failures(tmp_path, monkeypatch) -> None:
    """A claimed row's genuinely failing control (the oracle returned 0.0) is an admission
    defect: the typed retryable diagnostic never masks it."""
    tasks = [task_spec("rst-validated-0")]
    job = improve_job(tmp_path, tasks)
    claimed_rows(monkeypatch, [tasks[0].id])
    stub_control_run(monkeypatch, checks=CheckResult(check="golden", status=CheckStatus.FAIL, detail="reward 0.0"))
    with pytest.raises(ValueError, match=r"CONTROL_FAILED_ON_CLAIMED_ROW.*Lane A"):
        backend.backend_oracle_stage(job)
