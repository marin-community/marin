# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze a small train-only campaign pool from the published native task bank."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import click
import pyarrow as pa
import pyarrow.parquet as pq
from marin.rl.curriculum import CurriculumEntry, CurriculumValidation, RlCurriculum, SamplingMode, SourcePin


@click.command()
@click.option("--training", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--validation", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--output", type=click.Path(path_type=Path), required=True)
def main(training: Path, validation: Path, output: Path) -> None:
    """Publish identities and hashes for 32 deterministic examples from every family."""
    rows = pq.read_table(training).to_pylist()
    held_out = {json.loads(row["task_rollout_spec"])["task"]["id"] for row in pq.read_table(validation).to_pylist()}
    selected = []
    families = sorted({row["family"] for row in rows})
    for family in families:
        candidates = sorted(
            (row for row in rows if row["family"] == family),
            key=lambda row: hashlib.sha256(("42:" + json.loads(row["task_spec"])["id"]).encode()).hexdigest(),
        )
        selected.extend(candidates[:32])
    identities = [json.loads(row["task_spec"])["id"] for row in selected]
    assert len(selected) == 32 * len(families)
    assert not held_out.intersection(identities)
    for row in selected:
        row["teacher_route"] = "mochi-structure-closure"
    output.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(selected), output / "train.parquet")
    curriculum = RlCurriculum(
        name="mochi-structure-closure-marker-smoke",
        version="2026.12.03.1",
        mode=SamplingMode.WEIGHTED,
        entries=(
            CurriculumEntry(
                label="mochi-structure-closure",
                source="mochi-structure-closure",
                version="2026.12.02.1",
                pin=SourcePin(
                    name="native-closure",
                    revision="c8ffa95429cd8043e85233b2a754ec3e7b06fdb347782f5e1ec596c8fbb41023",
                    url="s3://marin-us-east-02a/marin/rl-data/task-selection/mochi-structure-closure-targets/2026.12.02.1",
                ),
                recipe="native-closure-render-v1",
                weight=1.0,
            ),
        ),
        stages=(),
        seed=42,
        validation=CurriculumValidation(size=0, seed=42, rows=()),
    )
    definition = asdict(curriculum)
    definition.pop("fingerprint")
    manifest = {
        "curriculum": curriculum.identity,
        "curriculum_definition": definition,
        "validation": {"size": 0, "seed": 42, "rows": []},
        "files": {"train.parquet": hashlib.sha256((output / "train.parquet").read_bytes()).hexdigest()},
        "composition": {"mochi-structure-closure": len(selected)},
        "train_composition": {"mochi-structure-closure": len(selected)},
        "training_files": {"mochi-structure-closure": "train.parquet"},
        "routes": {"mochi-structure-closure": "nonagentic"},
        "purpose": "train-only two-update marker plumbing smoke; provisional p=0.10",
        "source_parquet_sha256": hashlib.sha256(training.read_bytes()).hexdigest(),
        "validation_parquet_sha256": hashlib.sha256(validation.read_bytes()).hexdigest(),
        "families": {family: 32 for family in families},
        "task_ids": identities,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
