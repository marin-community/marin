# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a Polaris-only #115 selection in-region, excluding the frozen #115 protocol panel."""

import hashlib
import json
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


def build_selection(recipe_path: Path) -> dict:
    """Publish the selection, then verify it holds only Polaris and no panel task."""
    recipe_bytes = recipe_path.read_bytes()
    recipe = SelectionRecipe.model_validate_json(recipe_bytes)
    if {source.family for source in recipe.released} != {"polaris"} or len(recipe.released) != 1:
        raise ValueError("A Polaris-only selection needs exactly one pinned Polaris release")
    selection_root = StoragePath(ARTIFACT_ROOT) / "rl-data/task-selection" / recipe.name / recipe.version
    client = LocalClient(max_threads=1)
    with ExitStack() as cleanup, set_current_client(client), artifact_prefix(ARTIFACT_ROOT):
        cleanup.callback(client.shutdown)
        [result] = run(task_selection_step({}, recipe), max_concurrent=1, force_run_failed=True)
    if result.path != str(selection_root):
        raise ValueError(f"Unexpected selection output: {result.path}")
    summary = json.loads((selection_root / "summary.json").read_text())
    with (selection_root / "task_manifest.parquet").open("rb") as stream:
        rows = pq.read_table(stream, columns=["task_id", "task_digest", "family"]).to_pylist()
    panel_ids = set()
    for exclusion in recipe.exclusions:
        with StoragePath(exclusion.uri).open("rb") as stream:
            panel_ids |= set(pq.read_table(stream, columns=["task_id"]).column("task_id").to_pylist())
    ids = {row["task_id"] for row in rows}
    assert summary["training_family_counts"].keys() == {"polaris"}
    assert len(rows) == len(ids) == summary["training_rows"]
    receipt = {
        "name": recipe.name,
        "version": recipe.version,
        "root": str(selection_root),
        "recipe_sha256": hashlib.sha256(recipe_bytes).hexdigest(),
        "training_rows": len(rows),
        "source_counts": summary["source_counts"],
        "panel_id_overlap": len(ids & panel_ids),
    }
    assert receipt["panel_id_overlap"] == 0
    (selection_root / "publication-verification.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


@click.command()
@click.option("--recipe", "recipe_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
def main(recipe_path: Path) -> None:
    configure_coreweave_s3()
    print(json.dumps(build_selection(recipe_path), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
