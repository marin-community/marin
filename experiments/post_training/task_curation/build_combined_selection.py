# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build and verify the combined #105 + #115 six-source training selection in-region."""

import hashlib
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import click
import pyarrow.parquet as pq
from fray.current_client import set_current_client
from fray.local_backend import LocalClient
from marin.execution.lazy import run
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.local import artifact_prefix
from experiments.post_training.task_curation.selection import SelectionRecipe, task_selection_step

ARTIFACT_ROOT = "s3://marin-us-east-02a/marin"
RECIPE = Path(__file__).with_name("recipes") / "mochi-combined-105-115.json"
SELECTION_PREFIX = "rl-data/task-selection"


def build_selection(recipe_path: Path = RECIPE) -> dict:
    """Publish the recipe's selection and verify every released task survived."""
    recipe_bytes = recipe_path.read_bytes()
    recipe = SelectionRecipe.model_validate_json(recipe_bytes)
    if recipe.sources or recipe.heldout:
        raise ValueError("The combined mix selects released sources only")
    selection_root = StoragePath(ARTIFACT_ROOT) / SELECTION_PREFIX / recipe.name / recipe.version
    if (selection_root / "summary.json").exists():
        raise FileExistsError(f"Combined selection is already published: {selection_root}")
    client = LocalClient(max_threads=1)
    with ExitStack() as cleanup, set_current_client(client), artifact_prefix(ARTIFACT_ROOT):
        cleanup.callback(client.shutdown)
        [result] = run(task_selection_step({}, recipe), max_concurrent=1, force_run_failed=True)
    if result.path != str(selection_root):
        raise ValueError(f"Unexpected selection output: {result.path}")
    summary = json.loads((selection_root / "summary.json").read_text())
    with (selection_root / "task_manifest.parquet").open("rb") as stream:
        rows = pq.read_table(stream, columns=["task_id", "task_digest", "family"]).to_pylist()
    ids = {row["task_id"] for row in rows}
    digests = {row["task_digest"] for row in rows}
    counts = summary["training_family_counts"]
    if len(rows) != len(ids) or len(rows) != summary["training_rows"] or len(rows) != sum(counts.values()):
        raise ValueError("Selection task manifest is inconsistent with its summary")
    if Counter(row["family"] for row in rows) != counts:
        raise ValueError("Selection family counts disagree with the task manifest")
    if set(counts) != recipe.family_limits.keys():
        raise ValueError(f"Selection families {sorted(counts)} differ from the recipe's")
    if any(count <= 0 for count in counts.values()):
        raise ValueError(f"A selected family is empty: {counts}")
    duplicates = {
        source: count["duplicate"]
        for source, count in summary["source_counts"].items()
        if count["duplicate"] or count["excluded"] or count["heldout_overlap"]
    }
    receipt = {
        "name": recipe.name,
        "version": recipe.version,
        "root": str(selection_root),
        "recipe_sha256": hashlib.sha256(recipe_bytes).hexdigest(),
        "training_rows": len(rows),
        "training_family_counts": counts,
        "source_counts": summary["source_counts"],
        "filtered_sources": duplicates,
        "duplicate_ids": len(rows) - len(ids),
        "duplicate_digests": len(rows) - len(digests),
    }
    (selection_root / "publication-verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


@click.command()
@click.option("--recipe", type=click.Path(path_type=Path, exists=True), default=RECIPE, show_default=True)
def main(recipe: Path) -> None:
    configure_coreweave_s3()
    click.echo(json.dumps(build_selection(recipe)))


if __name__ == "__main__":
    main()
