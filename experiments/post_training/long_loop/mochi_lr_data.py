# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze an in-training validation sample without rewriting the control's training rows."""

import dataclasses
import hashlib
import json
import random

import pyarrow as pa
import pyarrow.parquet as pq
from iris.cluster.client.job_info import get_job_info
from marin.rl.curriculum import CurriculumValidation, ValidationRow, validation_payload
from rigging.filesystem.storage_path import StoragePath
from rigging.filesystem.transfer import copy
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.curriculum_manifest import curriculum_from_manifest

VALIDATION_SIZE = 200


def prepare_validation_pool(source: str, source_manifest_sha256: str, output: str) -> None:
    """Copy the control files unchanged and add one uniformly sampled validation parquet."""
    if source.startswith("s3://") and get_job_info() is None:
        raise ValueError("Campaign data must be prepared in an Iris CPU job in 08a")
    root, destination = StoragePath(source), StoragePath(output)
    source_bytes = (root / "manifest.json").read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != source_manifest_sha256:
        raise ValueError("The pinned .715 control pool manifest changed")
    manifest = json.loads(source_bytes)
    curriculum = curriculum_from_manifest(manifest)
    total = sum(manifest["train_composition"].values())
    selected = set(random.Random(curriculum.seed).sample(range(total), VALIDATION_SIZE))
    rows, identities = [], []
    offset = 0
    for label, name in sorted(manifest["training_files"].items()):
        with (root / name).open("rb") as stream:
            parquet = pq.ParquetFile(stream)
            for batch in parquet.iter_batches(batch_size=64):
                indices = [index for index in range(batch.num_rows) if offset + index in selected]
                for row in batch.take(pa.array(indices, type=pa.int64())).to_pylist():
                    task = json.loads(row["task_spec"])
                    rows.append(row)
                    identities.append(ValidationRow(label, task["id"], canonical_sha256(task)))
                offset += batch.num_rows
    if offset != total or len(rows) != VALIDATION_SIZE:
        raise ValueError("The control pool's row counts differ from its manifest")
    ordered = sorted(zip(identities, rows, strict=True), key=lambda pair: (pair[0].label, pair[0].id))
    identities = [identity for identity, _ in ordered]
    rows = [row for _, row in ordered]
    destination.mkdirs()
    files = {}
    for name, expected in manifest["files"].items():
        if name in {"curriculum.json", "validation.parquet"}:
            continue
        copy(str(root / name), str(destination / name), no_clobber=True)
        with (destination / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"The control training file changed: {name}")
        files[name] = actual
    validation = CurriculumValidation(VALIDATION_SIZE, curriculum.seed, tuple(identities))
    curriculum = dataclasses.replace(curriculum, validation=validation)
    definition = dataclasses.asdict(curriculum)
    definition.pop("fingerprint")
    payload = json.dumps(definition, indent=2).encode()
    (destination / "curriculum.json").write_bytes(payload)
    files["curriculum.json"] = hashlib.sha256(payload).hexdigest()
    with (destination / "validation.parquet").open("wb") as stream:
        pq.write_table(pa.Table.from_pylist(rows), stream, compression="zstd")
    files["validation.parquet"] = hashlib.sha256((destination / "validation.parquet").read_bytes()).hexdigest()
    result = {
        **manifest,
        "files": files,
        "curriculum": curriculum.identity,
        "curriculum_definition": definition,
        "validation": validation_payload(validation),
        "validation_in_training": True,
        "validation_sampling": "uniform without replacement over sorted source labels and original parquet row order",
        "control_pool": source,
        "control_manifest_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "validation_global_indices": sorted(selected),
    }
    (destination / "manifest.json").write_text(json.dumps(result, indent=2))
