# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The shared carry-forward verifier: sealed receipts bound by exact-input digest."""

import hashlib
import json
from pathlib import Path

import pytest
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.ingest_stages.graph import IngestExecution, StageJob
from experiments.post_training.task_curation.ingest_stages.ingest_config import (
    CarriedOutput,
    CarriedReceipt,
    IngestConfig,
    IngestStage,
)
from experiments.post_training.task_curation.ingest_stages.receipts import StageInputs, StageReceipt
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.tests.ingest_carry_fixtures import bind_local_carry as carry_forward_stage

REVISION = "0" * 40
SHA = "0" * 64
SOURCE = "RST:laion/rts-1k-rootless-apptainer"


def config(mode: str = "ingest", receipts: dict | None = None, **overrides) -> dict:
    payload = {
        "source_id": SOURCE,
        "upstream": {"repository": "a/b", "revision": REVISION, "path": "."},
        "intended_use": ["train"],
        "converter_module": "experiments.post_training.task_curation.datasets.rst",
        "cluster": "cw-us-east-08a",
        "mode": mode,
    }
    if receipts is not None:
        payload["carry_forward"] = {"receipts": receipts}
    payload.update(overrides)
    return payload


def stored_file(root: Path, name: str, content: bytes = b"payload") -> ArtifactRef:
    path = root / name
    path.write_bytes(content)
    return ArtifactRef(uri=str(path), sha256=hashlib.sha256(content).hexdigest())


def sealed_stage_receipt(
    root: Path,
    stage: IngestStage,
    source_id: str = SOURCE,
    artifacts: dict[str, ArtifactRef] | None = None,
    dependencies: dict[IngestStage, ArtifactRef] | None = None,
    name: str | None = None,
) -> CarriedReceipt:
    inputs = StageInputs(
        stage=stage,
        source_id=source_id,
        config_sha256=SHA,
        source_revision=REVISION,
        worker_argv_sha256=SHA,
        dependencies=dependencies or {},
        artifacts=artifacts or {},
    )
    receipt = StageReceipt(inputs=inputs, outputs={"out": stored_file(root, f"{stage.value}-out.json")})
    reference = seal_manifest(receipt.model_dump(mode="json"), str(root / f"{name or stage.value}-receipt.json"))
    return CarriedReceipt(uri=reference.uri, sha256=reference.sha256)


def stage_job(root: Path, policy: IngestConfig, artifacts: dict[str, ArtifactRef], out: str = "out") -> StageJob:
    execution = IngestExecution(
        policy=policy,
        source_revision=REVISION,
        artifact_version="2026.11.30.1",
        artifact_root=str(root / "artifacts"),
        worker_argv=("uv", "run", "python"),
        initial_artifacts=artifacts,
    )
    inputs = StageInputs(
        stage=IngestStage.CENSUS,
        source_id=policy.source_id,
        config_sha256=policy.digest(),
        source_revision=REVISION,
        worker_argv_sha256=canonical_sha256({"argv": list(execution.worker_argv)}),
        dependencies={},
        artifacts=artifacts,
    )
    return StageJob(execution=execution, inputs=inputs, output_root=str(root / out))


def test_config_accepts_the_block_in_every_mode(tmp_path) -> None:
    receipt = sealed_stage_receipt(tmp_path, IngestStage.CENSUS)
    listing = {"census": [receipt.model_dump(mode="json")]}
    for mode in ("ingest", "repair", "improve"):
        payload = config(mode, receipts=listing)
        if mode == "improve":
            payload["improvement"] = {
                "changes": ["ruled-row-exclusion"],
                "evidence": f"hf://datasets/a/b@{REVISION}/record.json",
            }
        policy = IngestConfig.model_validate(payload)
        assert policy.carry_forward is not None
        assert list(policy.carry_forward.receipts) == [IngestStage.CENSUS]
    # An absent block stays out of the digest payload.
    assert "carry_forward" not in IngestConfig.model_validate(config()).model_dump(mode="json")


def test_config_accepts_a_license_lineage_and_keeps_the_absent_block_out_of_digests(tmp_path) -> None:
    receipt = sealed_stage_receipt(tmp_path, IngestStage.CENSUS)
    lineage = {"parent_source_id": "RST:laion/rts-1k-parent"}
    payload = config(mode="repair", receipts={"census": [receipt.model_dump(mode="json")]}, license_lineage=lineage)
    policy = IngestConfig.model_validate(payload)
    assert policy.license_lineage is not None
    assert policy.license_lineage.parent_source_id == "RST:laion/rts-1k-parent"
    # the lineage is part of this config's digest payload
    assert "license_lineage" in policy.model_dump(mode="json")
    # an absent lineage stays out of the digest payload (the optional-block rule)
    plain = IngestConfig.model_validate(config(mode="repair", receipts={"census": [receipt.model_dump(mode="json")]}))
    assert "license_lineage" not in plain.model_dump(mode="json")


def test_config_refuses_a_self_license_lineage(tmp_path) -> None:
    receipt = sealed_stage_receipt(tmp_path, IngestStage.CENSUS)
    payload = config(
        mode="repair",
        receipts={"census": [receipt.model_dump(mode="json")]},
        license_lineage={"parent_source_id": SOURCE},
    )
    with pytest.raises(ValueError, match="parent must name another source"):
        IngestConfig.model_validate(payload)


def test_config_refuses_unknown_stage_keys_and_empty_cover(tmp_path) -> None:
    receipt = sealed_stage_receipt(tmp_path, IngestStage.CENSUS)
    with pytest.raises(ValueError, match=r"carry_forward.receipts.nope"):
        IngestConfig.model_validate(config(receipts={"nope": [receipt.model_dump(mode="json")]}))
    with pytest.raises(ValueError, match="lists no receipt"):
        IngestConfig.model_validate(config(receipts={"census": []}))


def test_carry_stage_binds_a_sealed_stage_receipt_by_exact_input(tmp_path) -> None:
    served = stored_file(tmp_path, "served-census.json")
    receipt = sealed_stage_receipt(tmp_path, IngestStage.CENSUS, artifacts={"served/census": served})
    policy = IngestConfig.model_validate(config(receipts={"census": [receipt.model_dump(mode="json")]}))
    job = stage_job(tmp_path, policy, {"served/census": served})
    outputs = carry_forward_stage(job)
    bound = read_ref(outputs["carry-bindings"])
    assert bound["stage"] == "census"
    entry = bound["receipts"][0]
    assert entry["kind"] == "stage-receipt"
    assert entry["uri"] == receipt.uri and entry["sha256"] == receipt.sha256
    assert entry["provided_artifacts"] == {"served/census": served.sha256}
    assert bound["measurement_identity"]


def test_carry_stage_fails_closed_on_a_digest_mismatch(tmp_path) -> None:
    served = stored_file(tmp_path, "served-census.json")
    receipt = sealed_stage_receipt(tmp_path, IngestStage.CENSUS, artifacts={"served/census": served})
    policy = IngestConfig.model_validate(config(receipts={"census": [receipt.model_dump(mode="json")]}))
    drifted = stored_file(tmp_path, "drifted-census.json", b"other bytes")
    job = stage_job(tmp_path, policy, {"served/census": drifted})
    with pytest.raises(ValueError, match=r"CARRY_APPLICABILITY_FAILED.*served/census"):
        carry_forward_stage(job)


def test_carry_stage_fails_closed_on_a_missing_recorded_artifact(tmp_path) -> None:
    served = stored_file(tmp_path, "served-census.json")
    receipt = sealed_stage_receipt(tmp_path, IngestStage.CENSUS, artifacts={"served/census": served})
    policy = IngestConfig.model_validate(config(receipts={"census": [receipt.model_dump(mode="json")]}))
    job = stage_job(tmp_path, policy, {})
    with pytest.raises(ValueError, match=r"CARRY_APPLICABILITY_FAILED.*provides nothing"):
        carry_forward_stage(job)


def test_carry_stage_fails_closed_on_stage_or_source_mismatch(tmp_path) -> None:
    receipt = sealed_stage_receipt(tmp_path, IngestStage.DEDUP)
    policy = IngestConfig.model_validate(config(receipts={"census": [receipt.model_dump(mode="json")]}))
    with pytest.raises(ValueError, match=r"CARRY_APPLICABILITY_FAILED.*records stage dedup"):
        carry_forward_stage(stage_job(tmp_path, policy, {}))
    foreign = sealed_stage_receipt(tmp_path, IngestStage.CENSUS, source_id="other:x")
    policy = IngestConfig.model_validate(config(receipts={"census": [foreign.model_dump(mode="json")]}))
    with pytest.raises(ValueError, match=r"CARRY_APPLICABILITY_FAILED.*records source"):
        carry_forward_stage(stage_job(tmp_path, policy, {}))


def test_carry_stage_checks_recorded_dependencies_by_digest(tmp_path) -> None:
    dependency = stored_file(tmp_path, "convert-output.json")
    receipt = sealed_stage_receipt(tmp_path, IngestStage.CENSUS, dependencies={IngestStage.CONVERT: dependency})
    policy = IngestConfig.model_validate(config(receipts={"census": [receipt.model_dump(mode="json")]}))
    provided = {"some/other-name": dependency}
    outputs = carry_forward_stage(stage_job(tmp_path, policy, provided))
    assert read_ref(outputs["carry-bindings"])["receipts"][0]["kind"] == "stage-receipt"
    missing = sealed_stage_receipt(
        tmp_path,
        IngestStage.CENSUS,
        dependencies={IngestStage.CONVERT: stored_file(tmp_path, "absent.json", b"different bytes")},
        name="census-missing-dependency",
    )
    policy = IngestConfig.model_validate(config(receipts={"census": [missing.model_dump(mode="json")]}))
    with pytest.raises(ValueError, match=r"CARRY_APPLICABILITY_FAILED.*convert dependency"):
        carry_forward_stage(stage_job(tmp_path, policy, provided, out="out-2"))


def test_carry_stage_binds_a_sealed_document(tmp_path) -> None:
    document = tmp_path / "foreign-receipt.json"
    document.write_text(json.dumps({"kind": "release-census", "measured_tasks": 3754}))
    digest = hashlib.sha256(document.read_bytes()).hexdigest()
    listing = {"census": [{"uri": str(document), "sha256": digest}]}
    policy = IngestConfig.model_validate(config(receipts=listing))
    outputs = carry_forward_stage(stage_job(tmp_path, policy, {}))
    entry = read_ref(outputs["carry-bindings"])["receipts"][0]
    assert entry["kind"] == "sealed-document"
    assert entry["sha256"] == digest


def test_carry_stage_fails_closed_on_a_tampered_listing(tmp_path) -> None:
    document = tmp_path / "tampered.json"
    document.write_text("{}")
    listing = {"census": [{"uri": str(document), "sha256": "1" * 64}]}
    policy = IngestConfig.model_validate(config(receipts=listing))
    with pytest.raises(ValueError, match="digest mismatch"):
        carry_forward_stage(stage_job(tmp_path, policy, {}))


def test_carry_stage_refuses_an_uncovered_stage(tmp_path) -> None:
    receipt = sealed_stage_receipt(tmp_path, IngestStage.CENSUS)
    policy = IngestConfig.model_validate(config(receipts={"census": [receipt.model_dump(mode="json")]}))
    job = stage_job(tmp_path, policy, {})
    uncovered = StageJob(
        execution=job.execution,
        inputs=StageInputs(
            stage=IngestStage.LICENSE,
            source_id=job.inputs.source_id,
            config_sha256=job.inputs.config_sha256,
            source_revision=job.inputs.source_revision,
            worker_argv_sha256=job.inputs.worker_argv_sha256,
            dependencies={},
            artifacts={},
        ),
        output_root=job.output_root,
    )
    with pytest.raises(ValueError, match="does not cover stage license"):
        carry_forward_stage(uncovered)


def test_carry_stage_binds_a_raw_byte_artifact(tmp_path) -> None:
    """A raw non-JSON receipt (an upstream LICENSE file) rides on its verified byte
    identity alone, recorded as a sealed document (the RST prepare's LICENSE carry)."""
    raw = tmp_path / "LICENSE"
    raw.write_text('Creative Commons Corporation ("Creative Commons") is not a law firm.\n')
    digest = hashlib.sha256(raw.read_bytes()).hexdigest()
    listing = {"census": [{"uri": str(raw), "sha256": digest}]}
    policy = IngestConfig.model_validate(config(receipts=listing))
    outputs = carry_forward_stage(stage_job(tmp_path, policy, {}))
    entry = read_ref(outputs["carry-bindings"])["receipts"][0]
    assert entry["kind"] == "sealed-document"
    assert entry["sha256"] == digest
    assert entry["uri"] == str(raw)


def test_carry_stage_emits_the_receipts_own_outputs(tmp_path) -> None:
    """A stage receipt's outputs derive from the sealed receipt itself: the stage emits
    exactly what the receipt recorded, with no config declaration beside it."""
    real = stored_file(tmp_path, "census-real.json", b"real bytes")
    receipt = sealed_stage_receipt(tmp_path, IngestStage.CENSUS)
    # rebind the sealed receipt's own output to the real bytes
    inputs = StageInputs(
        stage=IngestStage.CENSUS,
        source_id=SOURCE,
        config_sha256=SHA,
        source_revision=REVISION,
        worker_argv_sha256=SHA,
        dependencies={},
        artifacts={},
    )
    sealed = seal_manifest(
        StageReceipt(inputs=inputs, outputs={"out": real}).model_dump(mode="json"),
        str(tmp_path / "census-own-outputs-receipt.json"),
    )
    listing = {"census": [{"uri": sealed.uri, "sha256": sealed.sha256}]}
    policy = IngestConfig.model_validate(config(receipts=listing))
    outputs = carry_forward_stage(stage_job(tmp_path, policy, {}))
    assert outputs["out"].uri == real.uri and outputs["out"].sha256 == real.sha256
    entry = read_ref(outputs["carry-bindings"])["receipts"][0]
    assert entry["outputs"] == {"out": real.sha256}
    assert receipt.uri  # the helper's unrelated receipt stays unused


def test_carry_stage_refuses_a_spoofed_output_declaration(tmp_path) -> None:
    """A config may bind a stage receipt yet declare different bytes for the same output
    name: the declaration must match the receipt's own record sha-for-sha, and the stage
    emits the receipt's bytes — never the declared ones."""
    real = stored_file(tmp_path, "census-real.json", b"real bytes")
    spoofed = stored_file(tmp_path, "census-spoofed.json", b"spoofed bytes")
    inputs = StageInputs(
        stage=IngestStage.CENSUS,
        source_id=SOURCE,
        config_sha256=SHA,
        source_revision=REVISION,
        worker_argv_sha256=SHA,
        dependencies={},
        artifacts={},
    )
    sealed = seal_manifest(
        StageReceipt(inputs=inputs, outputs={"out": real}).model_dump(mode="json"),
        str(tmp_path / "census-spoof-receipt.json"),
    )
    declaration = CarriedReceipt(
        uri=sealed.uri,
        sha256=sealed.sha256,
        outputs={"out": CarriedOutput(uri=spoofed.uri, sha256=spoofed.sha256)},
    )
    policy = IngestConfig.model_validate(config(receipts={"census": [declaration.model_dump(mode="json")]}))
    with pytest.raises(ValueError, match=r"CARRY_APPLICABILITY_FAILED.*receipt's own output is"):
        carry_forward_stage(stage_job(tmp_path, policy, {}))


def test_carry_stage_refuses_a_declared_name_the_receipt_never_recorded(tmp_path) -> None:
    real = stored_file(tmp_path, "census-real.json", b"real bytes")
    other = stored_file(tmp_path, "census-other.json", b"other bytes")
    inputs = StageInputs(
        stage=IngestStage.CENSUS,
        source_id=SOURCE,
        config_sha256=SHA,
        source_revision=REVISION,
        worker_argv_sha256=SHA,
        dependencies={},
        artifacts={},
    )
    sealed = seal_manifest(
        StageReceipt(inputs=inputs, outputs={"out": real}).model_dump(mode="json"),
        str(tmp_path / "census-absent-receipt.json"),
    )
    declaration = CarriedReceipt(
        uri=sealed.uri,
        sha256=sealed.sha256,
        outputs={"unrelated": CarriedOutput(uri=other.uri, sha256=other.sha256)},
    )
    policy = IngestConfig.model_validate(config(receipts={"census": [declaration.model_dump(mode="json")]}))
    with pytest.raises(ValueError, match=r"CARRY_APPLICABILITY_FAILED.*receipt's own output is absent"):
        carry_forward_stage(stage_job(tmp_path, policy, {}))


def test_carry_stage_refuses_the_reserved_output_name(tmp_path) -> None:
    """The carry verifier emits carry-bindings itself; no receipt may carry that name."""
    document = tmp_path / "foreign-receipt.json"
    document.write_text(json.dumps({"kind": "release-census", "measured_tasks": 3754}))
    digest = hashlib.sha256(document.read_bytes()).hexdigest()
    output = CarriedOutput(uri=str(document), sha256=digest)
    listing = {
        "census": [
            {"uri": str(document), "sha256": digest, "outputs": {"carry-bindings": output.model_dump(mode="json")}}
        ]
    }
    policy = IngestConfig.model_validate(config(receipts=listing))
    with pytest.raises(ValueError, match="reserved output name"):
        carry_forward_stage(stage_job(tmp_path, policy, {}))


def test_carry_stage_refuses_an_output_name_two_receipts_carry(tmp_path) -> None:
    """Two listed receipts may not carry the same output name: the carried outputs must
    partition the stage's output names."""
    first = tmp_path / "first.json"
    first.write_text(json.dumps({"kind": "release-census", "n": 1}))
    second = tmp_path / "second.json"
    second.write_text(json.dumps({"kind": "release-census", "n": 2}))
    listing = {
        "census": [
            {
                "uri": str(first),
                "sha256": hashlib.sha256(first.read_bytes()).hexdigest(),
                "outputs": {"out": {"uri": str(first), "sha256": hashlib.sha256(first.read_bytes()).hexdigest()}},
            },
            {
                "uri": str(second),
                "sha256": hashlib.sha256(second.read_bytes()).hexdigest(),
                "outputs": {"out": {"uri": str(second), "sha256": hashlib.sha256(second.read_bytes()).hexdigest()}},
            },
        ]
    }
    policy = IngestConfig.model_validate(config(receipts=listing))
    with pytest.raises(ValueError, match=r"carried by two listed receipts"):
        carry_forward_stage(stage_job(tmp_path, policy, {}))
