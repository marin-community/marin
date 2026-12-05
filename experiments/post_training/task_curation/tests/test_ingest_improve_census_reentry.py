# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A census-reentry improve plan end to end on a tiny fixture (#12714).

The ruled-row-exclusion class re-enters at census, so stage-upstream, convert and dedup all
run as carry-forward verifiers. The carried stages emit their declared served-release outputs,
and the graph wires the re-measured stages from those sealed outputs exactly as a live run
would: census reads the dedup population, fingerprint reads the census, and the conservation
partition drops the ruled rows.
"""

import hashlib
import json
from pathlib import Path

import pytest

from experiments.post_training.task_curation.atlas_db_store import configured_atlas_store
from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.ingest_stages.carry_forward import carry_forward_stage
from experiments.post_training.task_curation.ingest_stages.graph import (
    IngestExecution,
    execution_pin,
    ingest_graph,
    run_ingest_graph,
)
from experiments.post_training.task_curation.ingest_stages.improve_plan import improve_plan
from experiments.post_training.task_curation.ingest_stages.ingest_config import (
    IngestStage,
    load_ingest_config,
)
from experiments.post_training.task_curation.ingest_stages.receipts import (
    StageInputs,
    StageReceipt,
    record_stage_receipt,
)
from experiments.post_training.task_curation.ingest_stages.worker import execution_handlers
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref

REVISION = "a" * 40
SHA256 = "b" * 64


def config(tmp_path: Path, changes: tuple[str, ...], carry: dict | None = None) -> dict:
    payload = {
        "source_id": "RST:laion/rts-1k-rootless-apptainer",
        "upstream": {"repository": "a/b", "revision": REVISION, "path": "."},
        "intended_use": ["train"],
        "converter_module": "experiments.post_training.task_curation.datasets.rst",
        "cluster": "cw-us-east-08a",
        "mode": "improve",
        "improvement": {"changes": list(changes), "evidence": f"hf://datasets/a/b@{REVISION}/record.json"},
    }
    if carry is not None:
        payload["carry_forward"] = {"receipts": carry}
    return payload


def seal_artifact(root: Path, name: str, payload: dict) -> tuple[str, str]:
    """A local sealed document; returns (uri, sha256)."""
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return f"file://{path}", digest


def stage_outputs(root: Path, stage: str, names: tuple[str, ...]) -> tuple[dict, dict[str, str]]:
    """Tiny fake stage receipts plus their declared carried outputs."""
    outputs = {}
    for name in names:
        uri, sha = seal_artifact(root, f"{stage}-{name}.json", {"stage": stage, "output": name})
        outputs[name] = {"uri": uri, "sha256": sha}
    receipt = StageReceipt(
        inputs=StageInputs(
            stage=IngestStage(stage),
            source_id="RST:laion/rts-1k-rootless-apptainer",
            config_sha256=SHA256,
            source_revision=REVISION,
            worker_argv_sha256=SHA256,
            dependencies={},
            artifacts={},
        ),
        outputs={name: ArtifactRef.model_validate(row) for name, row in outputs.items()},
    )
    reference = seal_manifest(receipt.model_dump(mode="json"), str(root / f"{stage}-receipt.json"))
    receipt_uri, receipt_sha = reference.uri, reference.sha256
    return (
        {"uri": receipt_uri, "sha256": receipt_sha, "outputs": outputs},
        {name: spec["sha256"] for name, spec in outputs.items()},
    )


@pytest.fixture
def execution(tmp_path):
    served = tmp_path / "served"
    stage_upstream, _ = stage_outputs(served, "stage-upstream", ("inventory",))
    convert, _ = stage_outputs(served, "convert", ("converted",))
    dedup, _ = stage_outputs(served, "dedup", ("population",))
    carry = {"stage-upstream": [stage_upstream], "convert": [convert], "dedup": [dedup]}
    path = tmp_path / "improve.json"
    path.write_text(json.dumps(config(tmp_path, ("ruled-row-exclusion",), carry=carry)))
    return IngestExecution(
        policy=load_ingest_config(path),
        source_revision=REVISION,
        artifact_version="2026.12.02",
        artifact_root=str(tmp_path / "artifacts"),
        worker_argv=("python", "-m", "worker"),
        initial_artifacts={},
    )


def test_census_reentry_wires_carried_outputs_through_the_graph(execution):
    """The full graph runs: the three carried stages bind their receipts and emit the served
    outputs, and every re-measured stage consumes the carried artifacts under the same
    stage/name keys a live run produces."""
    consumed: dict[str, dict[str, str]] = {}

    def re_measured(job):
        stage = job.inputs.stage
        consumed[stage.value] = {name: ref.sha256 for name, ref in job.inputs.artifacts.items()}
        return {"out": seal_manifest({"stage": stage.value}, f"{job.output_root}/{stage.value}.json")}

    handlers = execution_handlers(
        execution.policy, improve_plan(execution.policy), dict.fromkeys(IngestStage, re_measured)
    )
    assert handlers[IngestStage.STAGE_UPSTREAM] is carry_forward_stage
    assert handlers[IngestStage.CONVERT] is carry_forward_stage
    assert handlers[IngestStage.DEDUP] is carry_forward_stage

    with configured_atlas_store() as store:
        for entries in execution.policy.carry_forward.receipts.values():
            for entry in entries:
                reference = ArtifactRef(uri=entry.uri, sha256=entry.sha256)
                record_stage_receipt(
                    store, execution_pin(execution), StageReceipt.model_validate(read_ref(reference)), reference
                )
    receipt = run_ingest_graph(ingest_graph(execution, handlers))
    assert receipt.inputs.stage is IngestStage.DECLARE

    # The three carried stages never ran their live bodies: no census-reentry stage consumed
    # them, and convert's diff branch never executes a conversion.
    assert {stage for stage in consumed} & {"stage-upstream", "convert", "dedup"} == set()
    # The re-measured stages consume the carried outputs under the live run's keys: the
    # dedup population reaches census exactly as a live dedup would have emitted it.
    census_inputs = consumed[IngestStage.CENSUS.value]
    assert census_inputs["dedup/population"]
    assert census_inputs["dedup/carry-bindings"]
