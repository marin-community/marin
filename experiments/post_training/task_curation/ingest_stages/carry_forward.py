# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The shared carry-forward verifier: sealed receipts bound by exact-input digest.

One mechanism for atlas-ingest, atlas-repair and atlas-improve: the config's
``carry_forward`` block lists sealed receipts per covered stage by URI + sha256, and each
covered stage runs as a carry-forward verifier that binds them and fails closed on any
mismatch (``CARRY_APPLICABILITY_FAILED``).

Binding semantics. Every listed receipt is bound by byte identity first: its sha256 is
stream-verified against the bytes at its URI, so the pinned receipt is exactly the bound
receipt. A receipt that parses as this graph's ``StageReceipt`` is additionally bound by
exact-input digest: its recorded stage and source identity must match the covered stage,
and every artifact (and dependency) digest it records must be provided by this execution
unchanged — the execution must literally supply the recorded inputs; nothing is carried
by assertion. Receipts of other machinery (release censuses, oracle-filter receipts) and
raw byte artifacts (an upstream LICENSE file) bind
by byte identity and are recorded as sealed documents; the lane composing the config owns
their semantic applicability, and the sealed carry binding carries their identity for
review.
"""

import json
from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError
from rigging.filesystem.storage_path import prefix_join
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.atlas_db_store import AtlasDbStore, configured_atlas_store
from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.ingest_stages.graph import StageJob, execution_pin
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestStage
from experiments.post_training.task_curation.ingest_stages.receipts import (
    STAGE_VERSIONS,
    StageReceipt,
    stored_stage_receipt,
    verify_evidence,
)
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef


def measurement_identity(stage: IngestStage, source_id: str, artifacts: Mapping[str, ArtifactRef]) -> str:
    """The execution-independent input identity of a stage: stage, source, artifact digests.

    The config digest, code revision and worker argv differ across executions by design
    and never participate; two executions measuring the same subject through the same
    stage produce the same identity.
    """
    return canonical_sha256(
        {
            "stage": stage.value,
            "source_id": source_id,
            "artifacts": {name: ref.sha256 for name, ref in sorted(artifacts.items())},
        }
    )


class CarryReceiptBinding(BaseModel):
    """One listed receipt as bound into the covered stage's sealed output."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    uri: str
    sha256: str
    kind: Literal["stage-receipt", "sealed-document"]
    source_id: str | None = None
    input_digest: str | None = None
    provided_artifacts: dict[str, str] = {}
    outputs: dict[str, str] = {}
    """The receipt's declared carried outputs by name; each value is the artifact sha256."""


class CarryBindings(BaseModel):
    """The covered stage's carry-forward output: every listed receipt, bound."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stage: IngestStage
    measurement_identity: str
    receipts: tuple[CarryReceiptBinding, ...]


def bind_carried_receipts(job: StageJob, documents: Mapping[str, bytes]) -> dict[str, ArtifactRef]:
    """Bind the listed receipts for this covered stage by exact-input digest; fail closed.

    Each receipt's declared carried outputs are byte-verified and re-emitted as the stage's
    own outputs, so the graph wires a carried stage's downstream consumers exactly as a live
    run would; the sealed carry binding records every emitted artifact for review.
    """
    stage = job.inputs.stage
    carry = job.execution.policy.carry_forward
    if carry is None or stage not in carry.receipts:
        raise ValueError(f"CARRY_APPLICABILITY_FAILED: the carry-forward input does not cover stage {stage.value}")
    listed = carry.receipts[stage]
    verify_evidence(
        [ArtifactRef(uri=entry.uri, sha256=entry.sha256) for entry in listed]
        + [ArtifactRef(uri=output.uri, sha256=output.sha256) for entry in listed for output in entry.outputs.values()]
    )
    bindings: list[CarryReceiptBinding] = []
    emitted: dict[str, ArtifactRef] = {}

    def claim(names: Mapping[str, ArtifactRef], uri: str) -> None:
        """Refuse the verifier's reserved output name and any name two receipts carry."""
        for name in names:
            if name == "carry-bindings":
                raise ValueError(
                    f"CARRY_APPLICABILITY_FAILED: receipt {uri} carries the reserved output name "
                    "'carry-bindings', which the carry verifier emits itself"
                )
            if name in emitted:
                raise ValueError(
                    f"CARRY_APPLICABILITY_FAILED: {stage.value} output {name!r} is carried by two "
                    "listed receipts; the carried outputs must partition the stage's output names"
                )

    for entry in listed:
        if entry.stage_version is not None and entry.stage_version != STAGE_VERSIONS[stage]:
            raise ValueError(
                f"CARRY_APPLICABILITY_FAILED: receipt {entry.uri} was produced under stage "
                f"version {entry.stage_version}; the current {stage.value} implementation is "
                f"{STAGE_VERSIONS[stage]}"
            )
        reference = ArtifactRef(uri=entry.uri, sha256=entry.sha256)
        try:
            document = json.loads(documents[reference.uri])
        except ValueError:
            # Not a sealed JSON document: a raw byte artifact (an upstream LICENSE file)
            # rides on its verified byte identity alone, recorded for review.
            claim(entry.outputs, entry.uri)
            bindings.append(
                CarryReceiptBinding(
                    uri=entry.uri,
                    sha256=entry.sha256,
                    kind="sealed-document",
                    outputs={name: output.sha256 for name, output in entry.outputs.items()},
                )
            )
            for name, output in entry.outputs.items():
                emitted[name] = ArtifactRef(uri=output.uri, sha256=output.sha256)
            continue
        try:
            receipt = StageReceipt.model_validate(document)
        except ValidationError:
            claim(entry.outputs, entry.uri)
            bindings.append(
                CarryReceiptBinding(
                    uri=entry.uri,
                    sha256=entry.sha256,
                    kind="sealed-document",
                    outputs={name: output.sha256 for name, output in entry.outputs.items()},
                )
            )
            for name, output in entry.outputs.items():
                emitted[name] = ArtifactRef(uri=output.uri, sha256=output.sha256)
            continue
        # The receipt's own recorded outputs are what this stage emits; verify their bytes now
        # that the receipt is parsed.
        verify_evidence(list(receipt.outputs.values()))
        if receipt.inputs.stage is not stage:
            raise ValueError(
                f"CARRY_APPLICABILITY_FAILED: receipt {entry.uri} records stage "
                f"{receipt.inputs.stage.value}, not {stage.value}"
            )
        if receipt.inputs.source_id != job.inputs.source_id:
            raise ValueError(
                f"CARRY_APPLICABILITY_FAILED: receipt {entry.uri} records source "
                f"{receipt.inputs.source_id}, not {job.inputs.source_id}"
            )
        provided = job.inputs.artifacts
        checked: dict[str, str] = {}
        for name, recorded in receipt.inputs.artifacts.items():
            current = provided.get(name)
            if current is None or current.sha256 != recorded.sha256:
                raise ValueError(
                    f"CARRY_APPLICABILITY_FAILED: receipt {entry.uri} records artifact {name} "
                    f"at sha256 {recorded.sha256}; this execution provides "
                    f"{'nothing' if current is None else current.sha256}"
                )
            checked[name] = recorded.sha256
        provided_digests = {ref.sha256 for ref in provided.values()}
        for dependency_stage, recorded in receipt.inputs.dependencies.items():
            if recorded.sha256 not in provided_digests:
                raise ValueError(
                    f"CARRY_APPLICABILITY_FAILED: receipt {entry.uri} records "
                    f"{dependency_stage.value} dependency sha256 {recorded.sha256}; "
                    "this execution provides no artifact with that digest"
                )
        # A stage receipt's carried outputs derive from the receipt itself: the config may
        # not declare bytes beside it. A declared output must match the receipt's own record
        # name-for-name and sha-for-sha; anything else would emit bytes the receipt never
        # produced (the spoof the captain's probe demonstrated).
        claim(receipt.outputs, entry.uri)
        for name, declared in entry.outputs.items():
            recorded = receipt.outputs.get(name)
            if recorded is None or recorded.sha256 != declared.sha256:
                raise ValueError(
                    f"CARRY_APPLICABILITY_FAILED: receipt {entry.uri} declares output {name!r} at "
                    f"sha256 {declared.sha256}, but the receipt's own output is "
                    f"{'absent' if recorded is None else recorded.sha256}"
                )
        bindings.append(
            CarryReceiptBinding(
                uri=entry.uri,
                sha256=entry.sha256,
                kind="stage-receipt",
                source_id=receipt.inputs.source_id,
                input_digest=receipt.inputs.digest(),
                provided_artifacts=checked,
                outputs={name: output.sha256 for name, output in receipt.outputs.items()},
            )
        )
        for name, output in receipt.outputs.items():
            emitted[name] = ArtifactRef(uri=output.uri, sha256=output.sha256)
    output = CarryBindings(
        stage=stage,
        measurement_identity=measurement_identity(stage, job.inputs.source_id, job.inputs.artifacts),
        receipts=tuple(bindings),
    )
    reference = seal_manifest(
        output.model_dump(mode="json"),
        prefix_join(job.output_root, f"{stage.value}/carry-bindings.json"),
    )
    return {"carry-bindings": reference, **emitted}


def carry_forward_from_store(job: StageJob, store: AtlasDbStore) -> dict[str, ArtifactRef]:
    """Reuse only DB-owned passing receipts at the current pin and stage version."""
    stage = job.inputs.stage
    receipt, reference = stored_stage_receipt(store, execution_pin(job.execution), stage, job.inputs.source_id)
    carry = job.execution.policy.carry_forward
    if carry is None or stage not in carry.receipts:
        raise ValueError(f"CARRY_APPLICABILITY_FAILED: no carry request for {stage.value}")
    listed = carry.receipts[stage]
    if len(listed) != 1 or listed[0].uri != reference.uri or listed[0].sha256 != reference.sha256:
        raise ValueError("CARRY_APPLICABILITY_FAILED: listed receipt differs from current DB evidence")
    return bind_carried_receipts(job, {reference.uri: receipt.model_dump_json().encode()})


def carry_forward_stage(job: StageJob) -> dict[str, ArtifactRef]:
    with configured_atlas_store() as store:
        return carry_forward_from_store(job, store)
