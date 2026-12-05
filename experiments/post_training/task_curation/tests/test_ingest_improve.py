# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The improve workflow's typed gates: config binding and starting-state eligibility."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import experiments.post_training.task_curation.ingest_stages.host_inputs as host_inputs
from experiments.post_training.task_curation.ingest_stages.eligibility import (
    ImprovedSource,
    eligible_improve,
    require_starting_state,
)
from experiments.post_training.task_curation.ingest_stages.host_inputs import metadata_inputs
from experiments.post_training.task_curation.ingest_stages.ingest_config import (
    Improvement,
    ImprovementChange,
    IngestConfig,
    IngestMode,
    load_ingest_config,
)
from experiments.post_training.task_curation.ingest_stages.queue import select_queue

REVISION = "0" * 40
IMPROVEMENT = {
    "changes": ["environment-rebuild", "ruled-row-exclusion"],
    "evidence": f"hf://datasets/a/b@{REVISION}/defect-record.json",
    "build_context_root": "s3://bucket/prefix/contexts/",
}


def config(mode: str, **overrides) -> dict:
    payload = {
        "source_id": "RST:laion/rts-1k-rootless-apptainer",
        "upstream": {"repository": "a/b", "revision": REVISION, "path": "."},
        "intended_use": ["train"],
        "converter_module": "experiments.post_training.task_curation.datasets.rst",
        "cluster": "cw-us-east-08a",
        "mode": mode,
    }
    payload.update(overrides)
    return payload


def declaration(status: str, dataset_id: str = "a/b", dataset_revision: str = REVISION) -> dict:
    return {
        "id": "RST:laion/rts-1k-rootless-apptainer",
        "dataset_id": dataset_id,
        "dataset_revision": dataset_revision,
        "status": status,
        "dataset_url": "https://example.test/dataset",
    }


def test_improve_requires_the_typed_block() -> None:
    with pytest.raises(ValueError, match="improve workflow requires a typed improvement"):
        IngestConfig.model_validate(config("improve"))


def test_other_modes_refuse_the_block() -> None:
    for mode in ("ingest", "repair"):
        with pytest.raises(ValueError, match="only the improve workflow carries an improvement"):
            IngestConfig.model_validate(config(mode, improvement=IMPROVEMENT))


def test_improve_config_round_trip(tmp_path) -> None:
    path = tmp_path / "improve-config.json"
    path.write_text(json.dumps(config("improve", improvement=IMPROVEMENT)))
    loaded = load_ingest_config(path)
    assert loaded.mode is IngestMode.IMPROVE
    assert loaded.improvement is not None
    assert loaded.improvement.changes == (
        ImprovementChange.ENVIRONMENT_REBUILD,
        ImprovementChange.RULED_ROW_EXCLUSION,
    )
    assert loaded.improvement.build_context_root == "s3://bucket/prefix/contexts/"
    # An absent block stays out of the digest payload, exactly like the requalification block.
    assert "improvement" not in IngestConfig.model_validate(config("repair")).model_dump(mode="json")


def test_improvement_block_is_typed() -> None:
    with pytest.raises(ValueError):
        Improvement.model_validate({**IMPROVEMENT, "changes": ["vibes"]})
    with pytest.raises(ValueError):
        Improvement.model_validate({**IMPROVEMENT, "evidence": ""})
    with pytest.raises(ValueError):
        Improvement.model_validate({**IMPROVEMENT, "changes": ["environment-rebuild", "environment-rebuild"]})
    # A build-context root is required exactly when environment-rebuild is present.
    with pytest.raises(ValueError, match="required exactly when"):
        Improvement.model_validate(
            {"changes": ["ruled-row-exclusion"], "evidence": "x", "build_context_root": "s3://b/"}
        )
    with pytest.raises(ValueError, match="required exactly when"):
        Improvement.model_validate({"changes": ["environment-rebuild"], "evidence": "x"})
    # A binding reconciliation runs alone.
    with pytest.raises(ValueError, match="runs alone"):
        Improvement.model_validate({"changes": ["binding-reconciliation", "row-content-repair"], "evidence": "x"})


def test_improve_accepts_available() -> None:
    policy = IngestConfig.model_validate(config("improve", improvement=IMPROVEMENT))
    starting = eligible_improve(policy, {"RST:laion/rts-1k-rootless-apptainer": declaration("Available")})
    assert starting.status == "Available"
    assert starting.changes == (ImprovementChange.ENVIRONMENT_REBUILD, ImprovementChange.RULED_ROW_EXCLUSION)
    assert starting.evidence == IMPROVEMENT["evidence"]
    assert starting.build_context_root == IMPROVEMENT["build_context_root"]


def test_improve_refuses_pending_excluded_and_unknown() -> None:
    policy = IngestConfig.model_validate(config("improve", improvement=IMPROVEMENT))
    with pytest.raises(ValueError, match="a Pending source belongs to atlas-ingest"):
        eligible_improve(policy, {"RST:laion/rts-1k-rootless-apptainer": declaration("Pending")})
    with pytest.raises(ValueError, match="an Excluded source to atlas-repair"):
        eligible_improve(policy, {"RST:laion/rts-1k-rootless-apptainer": declaration("Excluded")})
    with pytest.raises(ValueError, match="requires a source already declared in Atlas"):
        eligible_improve(policy, {})


def test_improve_keeps_the_served_pin_until_landing() -> None:
    """The improve upstream is the candidate pin; the declaration's served pin stays
    untouched — it moves only when the improved evidence lands."""
    policy = IngestConfig.model_validate(config("improve", improvement=IMPROVEMENT))
    declared = declaration("Available", dataset_id="original/d", dataset_revision="e" * 40)
    starting = eligible_improve(policy, {"RST:laion/rts-1k-rootless-apptainer": declared})
    assert starting.dataset_id == "original/d"
    assert starting.dataset_revision == "e" * 40


def test_improve_requires_the_evidence_to_name_the_upstream() -> None:
    drifted = {**IMPROVEMENT, "evidence": "https://huggingface.co/datasets/other/repo@aaaaaaaaaa/record.json"}
    policy = IngestConfig.model_validate(config("improve", improvement=drifted))
    with pytest.raises(ValueError, match="does not name the config's upstream release"):
        eligible_improve(policy, {"RST:laion/rts-1k-rootless-apptainer": declaration("Available")})


def test_improve_requires_the_block_even_with_a_valid_declaration() -> None:
    # A config without the block cannot reach the gate: the schema refuses it first.
    with pytest.raises(ValueError, match="improve workflow requires a typed improvement"):
        IngestConfig.model_validate(config("improve"))
    policy = IngestConfig.model_validate(config("repair"))
    with pytest.raises(ValueError, match="requires a typed improvement block"):
        eligible_improve(policy, {"RST:laion/rts-1k-rootless-apptainer": declaration("Available")})


def test_require_starting_state_dispatches_improve() -> None:
    policy = IngestConfig.model_validate(config("improve", improvement=IMPROVEMENT))
    starting = require_starting_state(policy, {"RST:laion/rts-1k-rootless-apptainer": declaration("Available")})
    assert isinstance(starting, ImprovedSource)


def test_improve_work_claim_names_the_candidate_pin(tmp_path, monkeypatch) -> None:
    """The improve claim derives from the declaration plus the improvement policy: its row
    names the release's HF tree link and passes select_queue."""
    monkeypatch.setattr(host_inputs, "candidate_platform_gate", lambda policy: {})
    policy = IngestConfig.model_validate(config("improve", improvement=IMPROVEMENT))
    entries = {policy.source_id: declaration("Available")}
    monkeypatch.setattr(host_inputs, "catalog_snapshot", lambda _root: {"starting": entries, "catalog": entries})
    served = tmp_path / "served.parquet"
    pq.write_table(pa.table({"task_spec": [json.dumps({"id": "served-row"})]}), served)
    monkeypatch.setattr(host_inputs, "hf_hub_download", lambda *args, **kwargs: str(served))
    references = metadata_inputs(policy, Path(__file__).resolve().parents[4], tmp_path / "queue", tmp_path)
    # The reference is an ArtifactRef over a local file in preflight; read the selection back.
    payload = json.loads(Path(references["queue-claim"].uri).read_text())
    selection = payload["selection"] if "selection" in payload else payload
    row = selection["row"]
    assert policy.upstream.repository in row
    assert policy.upstream.revision in row
    assert "Improve environment-rebuild+ruled-row-exclusion" in row
    revalidated = select_queue(row.encode(), policy)
    assert revalidated.row == row
