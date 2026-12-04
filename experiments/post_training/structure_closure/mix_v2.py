# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the repaired six-family #105 selection and its frozen #115 panel in-region."""

import hashlib
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import click
import pyarrow.parquet as pq
from fray.current_client import set_current_client
from fray.local_backend import LocalClient
from marin.execution.lazy import run
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.filesystem.transfer import copy

from experiments.post_training.structure_closure.panel import (
    FULL_PER_FAMILY,
    MONITOR_PER_FAMILY,
    ProtocolPanel,
    family_panel,
    family_rows,
    publish_panel,
)
from experiments.post_training.task_curation.local import artifact_prefix
from experiments.post_training.task_curation.selection import SelectionRecipe, task_selection_step

ARTIFACT_ROOT = "s3://marin-us-east-02a/marin"
FAMILIES = frozenset(("calibforge", "curriculum_easy", "math_tir", "polaris", "reasoning_gym", "swe_rebench"))
LOCAL_SUCCESS_FAMILIES = frozenset(("curriculum_easy", "math_tir", "polaris", "reasoning_gym"))


def build_selection(recipe_path: Path) -> dict:
    """Freeze a fresh panel from eligible candidates, exclude it, and verify the final publication."""
    recipe_bytes = recipe_path.read_bytes()
    recipe = SelectionRecipe.model_validate_json(recipe_bytes)
    if "PENDING_CALIBFORGE_V3_PIN" in recipe_bytes.decode():
        raise ValueError("Replace the calibforge v3 release pin before building")
    if recipe.family_limits != dict.fromkeys(FAMILIES) or recipe.sources or recipe.heldout:
        raise ValueError("Mix v2 requires all eligible rows from exactly six released families")
    if {source.family for source in recipe.released} != FAMILIES or len(recipe.released) != len(FAMILIES):
        raise ValueError("Mix v2 requires one pinned release per family")
    panel_source = recipe.exclusions[0]
    if panel_source.rows != len(FAMILIES) * FULL_PER_FAMILY:
        raise ValueError("Mix v2 requires a frozen panel of 64 tasks per family")
    panel_root = StoragePath(panel_source.uri).parent
    selection_root = StoragePath(ARTIFACT_ROOT) / "rl-data/task-selection" / recipe.name / recipe.version
    if (selection_root / "summary.json").exists() or (panel_root / "panel.json").exists():
        raise FileExistsError("Mix v2 selection or panel version is already published")
    candidates = recipe.model_copy(
        update={"name": f"{recipe.name}-mix-v2-candidates", "exclusions": recipe.exclusions[1:]}
    )
    client = LocalClient(max_threads=1)
    with ExitStack() as cleanup, set_current_client(client), artifact_prefix(ARTIFACT_ROOT):
        cleanup.callback(client.shutdown)
        [parent] = run(task_selection_step({}, candidates), max_concurrent=1, force_run_failed=False)
        with TemporaryDirectory(prefix="mix-v2-panel-") as temporary:
            path = Path(temporary) / "train.parquet"
            copy(str(StoragePath(parent.path) / "train.parquet"), str(path))
            panels = tuple(
                family_panel(
                    family_rows(path, family),
                    full_count=FULL_PER_FAMILY,
                    monitor_count=MONITOR_PER_FAMILY,
                    seed=recipe.seed,
                )
                for family in sorted(FAMILIES)
            )
        panel = publish_panel(
            ProtocolPanel(
                tuple(row for part in panels for row in part.full),
                tuple(row for part in panels for row in part.monitor),
            ),
            str(panel_root),
            parent={"name": candidates.name, "version": candidates.version, "root": parent.path},
            seed=recipe.seed,
            local_success_families=LOCAL_SUCCESS_FAMILIES,
        )
        [result] = run(task_selection_step({}, recipe), max_concurrent=1, force_run_failed=False)
    if result.path != str(selection_root):
        raise ValueError(f"Unexpected selection output: {result.path}")
    summary = json.loads((selection_root / "summary.json").read_text())
    with (selection_root / "task_manifest.parquet").open("rb") as stream:
        rows = pq.read_table(stream, columns=["task_id", "task_digest", "family"]).to_pylist()
    ids = {row["task_id"] for row in rows}
    digests = {row["task_digest"] for row in rows}
    panel_ids = {row["task_id"] for row in panel["tasks"]}
    panel_digests = {row["task_digest"] for row in panel["tasks"]}
    counts = summary["training_family_counts"]
    assert len(rows) == len(ids) == summary["training_rows"] == sum(counts.values())
    assert Counter(row["family"] for row in rows) == counts
    assert set(counts) == FAMILIES
    assert all(count["selected"] == count["eligible"] for count in summary["source_counts"].values())
    assert panel["full_family_counts"] == dict.fromkeys(FAMILIES, FULL_PER_FAMILY)
    assert panel["monitor_family_counts"] == dict.fromkeys(FAMILIES, MONITOR_PER_FAMILY)
    assert ids.isdisjoint(panel_ids) and digests.isdisjoint(panel_digests)
    receipt = {
        "name": recipe.name,
        "version": recipe.version,
        "root": str(selection_root),
        "recipe_sha256": hashlib.sha256(recipe_bytes).hexdigest(),
        "panel_root": str(panel_root),
        "panel_sha256": hashlib.sha256((panel_root / "panel.json").read_bytes()).hexdigest(),
        "excluded_panel_ids": len(panel_ids),
        "training_rows": len(rows),
        "training_family_counts": counts,
        "panel_id_overlap": len(ids & panel_ids),
        "panel_digest_overlap": len(digests & panel_digests),
        "source_counts": summary["source_counts"],
    }
    (selection_root / "publication-verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


@click.command()
@click.option("--recipe", type=click.Path(path_type=Path, exists=True), required=True)
def main(recipe: Path) -> None:
    configure_coreweave_s3()
    click.echo(json.dumps(build_selection(recipe)))


if __name__ == "__main__":
    main()
