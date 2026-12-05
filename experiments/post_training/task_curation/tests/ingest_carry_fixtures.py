# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Local documents for testing the pure carry applicability rules."""

from pathlib import Path

from experiments.post_training.task_curation.ingest_stages.carry_forward import bind_carried_receipts
from experiments.post_training.task_curation.ingest_stages.graph import StageJob
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef


def bind_local_carry(job: StageJob) -> dict[str, ArtifactRef]:
    carry = job.execution.policy.carry_forward
    documents = (
        {}
        if carry is None
        else {entry.uri: Path(entry.uri).read_bytes() for entry in carry.receipts.get(job.inputs.stage, ())}
    )
    return bind_carried_receipts(job, documents)
