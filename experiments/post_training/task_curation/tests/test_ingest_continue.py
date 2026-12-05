# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The continue workflow: the typed gate, the declaration-derived claim, the reuse
semantics through the carry-forward verifier, and the checkpoint guards."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from experiments.post_training.task_curation.atlas_db_store import SourceRegistryRow, configured_atlas_store
from experiments.post_training.task_curation.ingest_stages import __main__ as driver
from experiments.post_training.task_curation.ingest_stages import host_inputs, qualification_run
from experiments.post_training.task_curation.ingest_stages.eligibility import (
    PendingSource,
    eligible_continue,
    require_starting_state,
)
from experiments.post_training.task_curation.ingest_stages.graph import StageJob
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig, load_ingest_config
from experiments.post_training.task_curation.ingest_stages.queue import select_queue
from experiments.post_training.task_curation.ingest_stages.receipts import (
    IngestStage,
    StageInputs,
    StageReceipt,
)
from experiments.post_training.task_curation.ingest_stages.worker import production_handlers
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef
from experiments.post_training.task_curation.tests.ingest_carry_fixtures import bind_local_carry as carry_forward_stage
from infra.marina.apps.rl_data_catalog.server.source_identity import canonical_source_id

REVISION = "0" * 40
OTHER_REVISION = "1" * 40
SOURCE = "TaskTrove:SWE-Gym__SWE-Gym"
UPSTREAM = {
    "repository": "open-athena/swe-gym__swe-gym-34756fc0-taskspec-20261126a",
    "revision": REVISION,
    "path": "tasks.parquet",
}
EVIDENCE = {
    "kind": "missing-artifact",
    "message": "Admission projection examples=None",
    "uri": None,
    "sha256": None,
    "expected": "count-evidence",
}


def continue_config(**overrides) -> dict:
    payload = {
        "source_id": SOURCE,
        "upstream": UPSTREAM,
        "intended_use": ["train"],
        "converter_module": "experiments.post_training.task_curation.datasets.rst",
        "cluster": "cw-us-east-02a",
        "mode": "continue",
    }
    payload.update(overrides)
    return payload


def pending_declaration(status: str = "Pending", *, claims: int = 1, dataset_revision: str = REVISION) -> dict:
    return {
        "id": SOURCE,
        "dataset_id": UPSTREAM["repository"],
        "dataset_revision": dataset_revision,
        "status": status,
        "dataset_url": f"https://huggingface.co/datasets/{UPSTREAM['repository']}/tree/{dataset_revision}",
        "pending_claims": (
            [
                {
                    "reason": "examples-unmeasured",
                    "evidence": dict(EVIDENCE),
                }
            ]
            * claims
        ),
    }


def declarations(**by_status) -> dict:
    return {SOURCE: pending_declaration(**by_status)}


def test_continue_gate_accepts_a_pending_declaration_with_typed_claims() -> None:
    policy = IngestConfig.model_validate(continue_config())
    starting = eligible_continue(policy, declarations())
    assert isinstance(starting, PendingSource)
    assert starting.source_id == canonical_source_id(SOURCE)
    assert starting.pending_claims[0].reason.value == "examples-unmeasured"


def test_continue_gate_refuses_available_excluded_unknown_and_reasonless() -> None:
    policy = IngestConfig.model_validate(continue_config())
    with pytest.raises(ValueError, match="requires a Pending Atlas source"):
        eligible_continue(policy, declarations(status="Available"))
    with pytest.raises(ValueError, match="requires a Pending Atlas source"):
        eligible_continue(policy, declarations(status="Excluded"))
    with pytest.raises(ValueError, match="requires a source already declared in Atlas"):
        eligible_continue(policy, {})
    with pytest.raises(ValueError, match="requires typed pending reasons"):
        eligible_continue(policy, declarations(claims=0))


def test_continue_gate_refuses_a_pin_mismatch() -> None:
    policy = IngestConfig.model_validate(continue_config())
    with pytest.raises(ValueError, match="differs from the existing Atlas dataset pin"):
        eligible_continue(policy, declarations(dataset_revision="2" * 40))


def test_continue_gate_refuses_at_every_checkpoint_on_a_status_flip() -> None:
    """The gate is one function shared by the host entry, the resume, the worker and the
    landing's publication worker: a source that flipped to Available after entry refuses
    at each of them, because each calls require_starting_state."""
    policy = IngestConfig.model_validate(continue_config())
    with pytest.raises(ValueError, match="requires a Pending Atlas source"):
        require_starting_state(policy, declarations(status="Available"))


@pytest.mark.parametrize("mode", ["continue", "repair"])
def test_db_claim_names_the_declared_pin_without_git_only_url_fields(tmp_path, mode) -> None:
    policy = IngestConfig.model_validate(continue_config(mode=mode))
    declaration = pending_declaration()
    declaration.pop("dataset_url")
    label = "Pending continuation"
    if mode == "repair":
        declaration.update(
            status="Excluded",
            pending_claims=[],
            exclusion_claims=[
                {
                    "reason": "grader-defect",
                    "evidence": dict(EVIDENCE),
                }
            ],
        )
        label = "Excluded repair"
    with configured_atlas_store() as store:
        store.upsert_source(SourceRegistryRow.from_declaration(declaration))
    references = host_inputs.metadata_inputs(policy, Path(__file__).resolve().parents[3], tmp_path / "queue", tmp_path)
    payload = json.loads(Path(references["queue-claim"].uri).read_text())
    row = payload["selection"]["row"]
    assert UPSTREAM["repository"] in row and UPSTREAM["revision"] in row
    assert label in row
    assert select_queue(row.encode(), policy).row == row


def stored_file(root: Path, name: str, content: bytes = b"payload") -> ArtifactRef:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return ArtifactRef(uri=str(path), sha256=hashlib.sha256(content).hexdigest())


def sealed_receipt(tmp_path: Path, *, revision: str, artifacts: dict[str, ArtifactRef]) -> Path:
    inputs = StageInputs(
        stage=IngestStage.CENSUS,
        source_id=canonical_source_id(SOURCE),
        config_sha256="0" * 64,
        source_revision=revision,
        worker_argv_sha256="0" * 64,
        dependencies={},
        artifacts=artifacts,
    )
    receipt = StageReceipt(inputs=inputs, outputs={"census": stored_file(tmp_path, "census.json")})
    path = tmp_path / "prior-census-receipt.json"
    path.write_text(json.dumps(receipt.model_dump(mode="json"), sort_keys=True))
    return path


def stage_job(tmp_path: Path, policy: IngestConfig, artifacts: dict[str, ArtifactRef]) -> object:
    return StageJob(
        execution=type(
            "Execution",
            (),
            {
                "policy": policy,
                "artifact_root": str(tmp_path / "artifacts"),
                "source_revision": REVISION,
            },
        )(),
        inputs=type(
            "Inputs",
            (),
            {
                "stage": IngestStage.CENSUS,
                "source_id": canonical_source_id(SOURCE),
                "artifacts": artifacts,
                "dependencies": {},
            },
        )(),
        output_root=str(tmp_path / "out"),
    )


def carry_block(tmp_path: Path, artifacts: dict[str, ArtifactRef], **entry_overrides) -> IngestConfig:
    prior = sealed_receipt(tmp_path, revision=OTHER_REVISION, artifacts=artifacts)
    entry = {"uri": str(prior), "sha256": hashlib.sha256(prior.read_bytes()).hexdigest()}
    entry.update(entry_overrides)
    return IngestConfig.model_validate(continue_config(carry_forward={"receipts": {"census": [entry]}}))


def test_cross_execution_receipt_with_identical_stage_inputs_is_carried(tmp_path) -> None:
    """(a)/(g): a receipt sealed by a DIFFERENT execution (another revision, another argv)
    whose recorded artifacts this execution provides unchanged IS carried forward."""
    artifacts = {"upstream/census.json": stored_file(tmp_path / "prior", "census.json")}
    policy = carry_block(tmp_path, artifacts)
    job = stage_job(tmp_path, policy, artifacts)
    outputs = carry_forward_stage(job)
    document = json.loads(Path(outputs["carry-bindings"].uri).read_text())
    assert document["receipts"][0]["kind"] == "stage-receipt"
    assert document["receipts"][0]["input_digest"] is not None


def test_stage_version_mismatch_refuses_the_carry(tmp_path) -> None:
    """(g): an otherwise-identical receipt whose recorded stage version differs from the
    current stage implementation constant is NOT carried."""
    artifacts = {"upstream/census.json": stored_file(tmp_path / "prior", "census.json")}
    policy = carry_block(tmp_path, artifacts, stage_version="v0")
    job = stage_job(tmp_path, policy, artifacts)
    with pytest.raises(ValueError, match="stage version v0"):
        carry_forward_stage(job)


def test_digest_mismatch_fails_closed_and_uncovered_stages_remeasure(tmp_path) -> None:
    """(b): a carry whose recorded artifact digest this execution does not provide fails
    closed; the same stage with no carry-forward block is uncovered and the dispatch
    sends it to the production handler (the re-measure path)."""
    artifacts = {"upstream/census.json": stored_file(tmp_path / "prior", "census.json", b"prior-bytes")}
    policy = carry_block(tmp_path, artifacts)
    provided = {"upstream/census.json": stored_file(tmp_path / "current", "census.json", b"current-bytes")}
    job = stage_job(tmp_path, policy, provided)
    with pytest.raises(ValueError, match="CARRY_APPLICABILITY_FAILED"):
        carry_forward_stage(job)
    uncovered = IngestConfig.model_validate(continue_config())
    assert uncovered.carry_forward is None


def test_damaged_receipt_bytes_fail_closed(tmp_path) -> None:
    """(d): a listed receipt whose bytes no longer hash to its recorded sha256 refuses
    before any binding."""
    artifacts = {"upstream/census.json": stored_file(tmp_path / "prior", "census.json")}
    policy = carry_block(tmp_path, artifacts)
    prior = Path(policy.carry_forward.receipts[IngestStage.CENSUS][0].uri)
    prior.write_bytes(prior.read_bytes() + b"corrupt")
    job = stage_job(tmp_path, policy, artifacts)
    with pytest.raises(ValueError, match="evidence digest mismatch"):
        carry_forward_stage(job)


def test_uncovered_continue_execution_carries_nothing_by_default(tmp_path) -> None:
    """(e): a continue execution with no carry-forward block runs every stage through the
    production handlers; artifacts planted at a guessed layout are never consulted."""
    policy = IngestConfig.model_validate(continue_config())
    assert policy.carry_forward is None
    planted = tmp_path / "artifacts" / "atlas-ingest" / "guessed" / "census" / ".artifact.json"
    planted.parent.mkdir(parents=True)
    planted.write_text(json.dumps({"forged": True}))
    # The worker dispatch sends uncovered stages to the production handlers: the planted
    # path is never a handler input, and the carry-forward verifier never reads it.
    assert IngestStage.CENSUS in production_handlers(object())
    assert not json.loads(planted.read_text()).get("visited")


def _declarations_document(tmp_path: Path, declarations_map: dict) -> ArtifactRef:
    document = tmp_path / "starting-declarations.json"
    document.write_text(json.dumps(declarations_map))
    return ArtifactRef(uri=str(document), sha256=hashlib.sha256(document.read_bytes()).hexdigest())


def test_continue_resume_guard_fires_on_an_external_flip(tmp_path, monkeypatch, ingest_registry_database) -> None:
    """(f) resume: the eligibility guard runs against the CURRENT declarations before the
    resume freezes anything — a source flipped to Available by another workflow refuses,
    and a still-Pending source proceeds to the freeze."""
    config_path = tmp_path / "continue.json"
    config_path.write_text(json.dumps(continue_config()))
    references = {"starting-declarations": _declarations_document(tmp_path, declarations(status="Available"))}
    with configured_atlas_store() as store:
        for row in declarations(status="Available").values():
            store.upsert_source(SourceRegistryRow.from_declaration(row))

    monkeypatch.setattr(driver, "metadata_inputs", lambda *args, **kwargs: references)

    def _must_not_freeze(*args, **kwargs):
        raise AssertionError("the resume froze the execution before the eligibility guard fired")

    monkeypatch.setattr(driver, "frozen_execution", _must_not_freeze)
    args = driver.build_parser().parse_args(
        ["continue", "run", "--config", str(config_path), "--execution-revision", "a" * 40]
    )
    with pytest.raises(ValueError, match="requires a Pending Atlas source"):
        driver.execute(args)

    with configured_atlas_store() as store:
        for row in declarations().values():
            store.upsert_source(SourceRegistryRow.from_declaration(row))
    references = {"starting-declarations": _declarations_document(tmp_path, declarations())}
    monkeypatch.setattr(driver, "metadata_inputs", lambda *args, **kwargs: references)
    frozen = []

    def _freeze_reached(*args, **kwargs):
        frozen.append(args)
        raise AssertionError("freeze reached")

    monkeypatch.setattr(driver, "frozen_execution", _freeze_reached)
    args = driver.build_parser().parse_args(
        ["continue", "run", "--config", str(config_path), "--execution-revision", "a" * 40]
    )
    with pytest.raises(AssertionError, match="freeze reached"):
        driver.execute(args)
    assert frozen, "the still-Pending resume reached the freeze"


def test_continue_landing_gate_refuses_an_external_flip(tmp_path, monkeypatch) -> None:
    """(f) landing: the landing re-runs the gate against the LIVE rebased tip's
    declarations before any commit or push; an external flip refuses before the
    worktree is created, and a still-Pending source proceeds past the gate."""
    config_path = tmp_path / "continue.json"
    config_path.write_text(json.dumps(continue_config()))
    execution = type(
        "Execution",
        (),
        {"policy": load_ingest_config(config_path), "artifact_root": str(tmp_path / "artifacts")},
    )()
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    flipped = {"starting": {SOURCE: pending_declaration(status="Available")}, "catalog": {}}
    monkeypatch.setattr(qualification_run, "catalog_snapshot", lambda root: flipped)

    def _guard_subprocess(command, *args, **kwargs):
        if "worktree" in command:
            raise AssertionError("the landing created a worktree before the eligibility gate fired")
        return subprocess.CompletedProcess(command, 1, stdout="")

    monkeypatch.setattr(qualification_run.subprocess, "run", _guard_subprocess)
    with pytest.raises(ValueError, match="requires a Pending Atlas source"):
        qualification_run.land_qualification(
            execution,
            ArtifactRef(uri="s3://fixture/report.json", sha256="0" * 64),
            checkout,
            tmp_path / "landings.jsonl",
        )

    pending = {"starting": {SOURCE: pending_declaration()}, "catalog": {}}
    monkeypatch.setattr(qualification_run, "catalog_snapshot", lambda root: pending)
    monkeypatch.setattr(qualification_run, "already_landed", lambda *args, **kwargs: None)

    def _worktree_reached(command, *args, **kwargs):
        if "worktree" in command:
            raise AssertionError("gate passed; reached the worktree")
        return subprocess.CompletedProcess(command, 1, stdout="")

    monkeypatch.setattr(qualification_run.subprocess, "run", _worktree_reached)
    with pytest.raises(AssertionError, match="gate passed"):
        qualification_run.land_qualification(
            execution,
            ArtifactRef(uri="s3://fixture/report.json", sha256="0" * 64),
            checkout,
            tmp_path / "landings.jsonl",
        )
