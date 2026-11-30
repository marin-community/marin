# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The requalify workflow's typed gates: config binding and starting-state eligibility."""

import json
from pathlib import Path

import pytest
from huggingface_hub import hf_hub_download

from experiments.post_training.task_curation.datasets.rst_requalify import HEREDOC_REPAIRED_IDS as RST_IDS
from experiments.post_training.task_curation.datasets.rst_requalify import REPOSITORY as RST_REPO
from experiments.post_training.task_curation.datasets.rst_requalify import REVISION as RST_REV
from experiments.post_training.task_curation.datasets.terminal_lego.requalify import HEREDOC_REPAIRED_IDS as LEGO_IDS
from experiments.post_training.task_curation.datasets.terminal_lego.requalify import REPOSITORY as LEGO_REPO
from experiments.post_training.task_curation.datasets.terminal_lego.requalify import REVISION as LEGO_REV
from experiments.post_training.task_curation.ingest_stages.eligibility import eligible_requalify
from experiments.post_training.task_curation.ingest_stages.host_inputs import metadata_inputs
from experiments.post_training.task_curation.ingest_stages.ingest_config import (
    IngestConfig,
    IngestMode,
    Requalification,
    RequalifyDefect,
    load_ingest_config,
)
from experiments.post_training.task_curation.ingest_stages.queue import select_queue

REVISION = "0" * 40
REQUALIFICATION = {
    "defect": "changed-bytes-controls",
    "evidence": f"hf://datasets/a/b@{REVISION}/identity-inventory.jsonl",
    "build_context_root": "s3://bucket/prefix/contexts/",
}


def config(mode: str, **overrides) -> dict:
    payload = {
        "source_id": "RST:laion/rts-1k-rootless-apptainer",
        "upstream": {"repository": "a/b", "revision": REVISION, "path": "."},
        "intended_use": ["train"],
        "converter_module": "experiments.post_training.task_curation.datasets.rst_rts_1k.requalify",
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


def test_requalify_requires_the_typed_block() -> None:
    with pytest.raises(ValueError, match="requalify workflow requires a typed requalification"):
        IngestConfig.model_validate(config("requalify"))


def test_other_modes_refuse_the_block() -> None:
    for mode in ("ingest", "repair"):
        with pytest.raises(ValueError, match="only the requalify workflow carries a requalification"):
            IngestConfig.model_validate(config(mode, requalification=REQUALIFICATION))


def test_requalify_config_round_trip() -> None:
    path = Path("/tmp") / "requalify-config.json"
    path.write_text(json.dumps(config("requalify", requalification=REQUALIFICATION)))
    loaded = load_ingest_config(path)
    assert loaded.mode is IngestMode.REQUALIFY
    assert loaded.requalification is not None
    assert loaded.requalification.defect is RequalifyDefect.CHANGED_BYTES_CONTROLS
    assert loaded.requalification.build_context_root == "s3://bucket/prefix/contexts/"


def test_requalify_accepts_pending_and_available() -> None:
    policy = IngestConfig.model_validate(config("requalify", requalification=REQUALIFICATION))
    for status in ("Pending", "Available"):
        starting = eligible_requalify(policy, {"RST:laion/rts-1k-rootless-apptainer": declaration(status)})
        assert starting.status == status
        assert starting.defect == "changed-bytes-controls"
        assert starting.evidence == REQUALIFICATION["evidence"]
        assert starting.build_context_root == REQUALIFICATION["build_context_root"]


def test_requalify_refuses_excluded_finished_and_unknown() -> None:
    policy = IngestConfig.model_validate(config("requalify", requalification=REQUALIFICATION))
    declarations = {
        "RST:laion/rts-1k-rootless-apptainer": declaration("Excluded"),
        "other:x": declaration("Available"),
    }
    with pytest.raises(ValueError, match="an Excluded source belongs to atlas-repair"):
        eligible_requalify(policy, declarations)
    with pytest.raises(ValueError, match="requires a source already declared in Atlas"):
        eligible_requalify(policy, {})


def test_requalify_keeps_the_declaration_pin_untouched() -> None:
    """The requalify upstream is the candidate pin (the defect's release); the declaration's
    current pin stays untouched — the evidence must name the candidate release instead."""
    policy = IngestConfig.model_validate(config("requalify", requalification=REQUALIFICATION))
    declared = declaration("Available", dataset_id="original/d", dataset_revision="e" * 40)
    starting = eligible_requalify(policy, {"RST:laion/rts-1k-rootless-apptainer": declared})
    assert starting.dataset_id == "original/d"
    assert starting.dataset_revision == "e" * 40
    assert starting.defect == "changed-bytes-controls"


def test_requalify_requires_the_evidence_to_name_the_upstream() -> None:
    drifted = {**REQUALIFICATION, "evidence": "https://huggingface.co/datasets/other/repo@aaaaaaaaaa/record.json"}
    policy = IngestConfig.model_validate(config("requalify", requalification=drifted))
    with pytest.raises(ValueError, match="does not name the config's upstream release"):
        eligible_requalify(policy, {"RST:laion/rts-1k-rootless-apptainer": declaration("Pending")})


def test_requalify_requires_the_block_even_with_a_valid_declaration() -> None:
    # A config without the block cannot reach the gate: the schema refuses it first.
    with pytest.raises(ValueError, match="requalify workflow requires a typed requalification"):
        IngestConfig.model_validate(config("requalify"))
    policy = IngestConfig.model_validate(config("repair"))
    with pytest.raises(ValueError, match="requires a typed requalification block"):
        eligible_requalify(policy, {"RST:laion/rts-1k-rootless-apptainer": declaration("Pending")})


def test_requalification_block_is_typed() -> None:
    with pytest.raises(ValueError):
        Requalification.model_validate({**REQUALIFICATION, "defect": "vibes"})
    with pytest.raises(ValueError):
        Requalification.model_validate({**REQUALIFICATION, "evidence": ""})
    with pytest.raises(ValueError):
        Requalification.model_validate({**REQUALIFICATION, "build_context_root": ""})


def test_pinned_heredoc_ids_match_the_pinned_inventories() -> None:
    """The converters' pinned id constants are exactly the pinned inventories' changed rows."""
    for repository, revision, ids in (
        (RST_REPO, RST_REV, RST_IDS),
        (LEGO_REPO, LEGO_REV, LEGO_IDS),
    ):
        local = hf_hub_download(repository, "identity-inventory.jsonl", repo_type="dataset", revision=revision)
        pinned = {
            json.loads(line)["id"]
            for line in Path(local).read_text(encoding="utf-8").splitlines()
            if json.loads(line).get("heredoc_repaired")
        }
        assert ids == pinned


def test_requalify_work_claim_names_the_candidate_pin(tmp_path) -> None:
    """The requalify claim derives from the declaration plus the requalification policy:
    its row names the candidate release's HF tree link and passes select_queue."""
    policy = IngestConfig.model_validate(config("requalify", requalification=REQUALIFICATION))
    references = metadata_inputs(policy, Path(__file__).resolve().parents[3], tmp_path / "queue", tmp_path)
    # The reference is an ArtifactRef over a local file in preflight; read the selection back.
    payload = json.loads(Path(references["queue-claim"].uri).read_text())
    selection = payload["selection"] if "selection" in payload else payload
    row = selection["row"]
    assert policy.upstream.repository in row
    assert policy.upstream.revision in row
    assert "Requalify changed-bytes-controls" in row
    revalidated = select_queue(row.encode(), policy)
    assert revalidated.row == row
