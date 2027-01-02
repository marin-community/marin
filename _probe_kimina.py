#!/usr/bin/env python3
"""In-region structural probe of the pinned Kimina-Prover-Promptset prebuilt release.

Reads only metadata, counts, and one sampled TaskSpec's shape; prints no environment
variables or credential material.
"""

from __future__ import annotations

import json
from collections import Counter

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from experiments.post_training.task_curation.datasets.seed155_lean_math import sources as lean_sources
from experiments.post_training.task_curation.prebuilt import TASK_SPEC_COLUMN, TASK_SPEC_SHA256_COLUMN
from experiments.post_training.task_curation.sources import all_sources

SOURCE_ID = "project-numina:Kimina-Prover-Promptset"


def main() -> None:
    raw = all_sources()[SOURCE_ID]
    try:
        resolved_use = raw.intended_use.value
    except Exception as error:  # noqa: BLE001 - probe reports the declaration state
        resolved_use = f"ERROR: {type(error).__name__}: {error}"
    print(json.dumps({
        "source_id": SOURCE_ID,
        "status": raw.declaration.status,
        "intended_use": resolved_use,
        "config_type": type(raw.config).__name__,
        "config_intended_use": getattr(raw.config, "intended_use", None),
        "expected_rows": raw.config.expected_rows,
        "repo": raw.config.repo,
        "revision": raw.config.revision,
        "tags": list(raw.declaration.tags),
        "declared_type": raw.declaration.type,
    }, default=str, sort_keys=True), flush=True)

    receipt = raw.info.license_receipt
    from finestore.rl.licenses import check_license
    check = check_license(receipt)
    print(json.dumps({
        "license_check": check.model_dump(mode="json"),
        "license_ids": list(receipt.license_ids),
    }, default=str, sort_keys=True), flush=True)

    path = hf_hub_download(
        repo_id=raw.config.repo,
        repo_type="dataset",
        filename="tasks.parquet",
        revision=raw.config.revision,
    )
    parquet = pq.ParquetFile(path)
    print(json.dumps({
        "file": path,
        "num_rows": parquet.metadata.num_rows,
        "num_row_groups": parquet.metadata.num_row_groups,
        "schema": [str(field) for field in parquet.schema_arrow],
    }), flush=True)

    cols = ["path", TASK_SPEC_COLUMN, TASK_SPEC_SHA256_COLUMN]
    sample_rows = []
    rejection_counts = Counter()
    grader_kinds = Counter()
    agent_env_shapes = Counter()
    grader_shapes = Counter()
    control_presence = Counter()
    ids = set()
    for batch in parquet.iter_batches(batch_size=256, columns=[c for c in cols if c in parquet.schema_arrow.names]):
        for row in batch.to_pylist():
            spec = json.loads(row[TASK_SPEC_COLUMN])
            ids.add(spec.get("id"))
            if len(sample_rows) < 3:
                sample_rows.append({k: spec.get(k) for k in ("id", "source", "environment_requirements", "grader", "metadata")})
            grader = spec.get("grader") or {}
            grader_kinds[str(grader.get("kind") or grader.get("type") or type(grader))] += 1
            env = dict(spec.get("environment_requirements") or {})
            agent_env_shapes[json.dumps({k: env.get(k) for k in ("cpus", "memory_mb", "storage_mb", "network", "offline_after_setup", "docker_image", "docker_build", "packages_lock", "package_spec", "required_backend")}, sort_keys=True, default=str)] += 1
            placement = grader.get("placement") if isinstance(grader, dict) else None
            if isinstance(placement, dict):
                genv = dict(placement.get("environment") or {})
                grader_shapes[json.dumps({k: genv.get(k) for k in ("cpus", "memory_mb", "storage_mb", "network", "offline_after_setup", "docker_image", "docker_build", "packages_lock", "package_spec", "required_backend")}, sort_keys=True, default=str)] += 1
            else:
                grader_shapes[json.dumps({"placement": placement if placement is None else type(placement).__name__, "grader_keys": sorted(grader.keys()) if isinstance(grader, dict) else None}, sort_keys=True, default=str)] += 1
            control_presence[json.dumps({k: k in spec for k in ("controls", "reference_solution", "solution")}, sort_keys=True)] += 1
            if "task_sha256" in row:
                pass
    print(json.dumps({
        "unique_ids": len(ids),
        "grader_kinds": dict(grader_kinds),
        "agent_env_shapes_top5": agent_env_shapes.most_common(5),
        "grader_shapes_top5": grader_shapes.most_common(5),
        "control_presence": dict(control_presence),
        "sample_task_shapes": sample_rows,
    }, default=str, sort_keys=True, indent=1), flush=True)


if __name__ == "__main__":
    main()
