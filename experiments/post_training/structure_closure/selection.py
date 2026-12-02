# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish existing native closure contracts through Doom's task-selection format."""

import argparse
import hashlib
import json

from finestore.rl.strata import TaskStrata
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.models import TaskRolloutSpec
from skyrl_gym.closure_task import ClosurePrompt
from skyrl_gym.source_task import session_parameters
from skyrl_train.dataset.tasks import TASK_ROLLOUT_COLUMN
from taskcompendium.evaluation.corpus import parquet_rows

from experiments.post_training.mochi_doom_ftpo.cohorts import publish_task_files
from experiments.post_training.rl_compose import SELECTION_ROOT
from experiments.post_training.structure_closure.configuration import DATA_ROOT
from experiments.post_training.structure_closure.render import EXPECTED_CASES, EXPECTED_SOURCE_TASKS


def selection_record(row: dict) -> dict:
    """Preserve the rendered task's private contract and exact Mochi prefill."""
    lowered = TaskRolloutSpec.model_validate_json(row[TASK_ROLLOUT_COLUMN])
    prompt = ClosurePrompt.model_validate(session_parameters(lowered.task).extras)
    digest = hashlib.sha256(json.dumps(prompt.prompt_token_ids, separators=(",", ":")).encode()).hexdigest()
    if digest != row["prompt_token_sha256"] or (prompt.family, prompt.control) != (row["family"], row["control"]):
        raise ValueError(f"Rendered closure identity changed: {row['case_id']}")
    if lowered.harness != "structure_closure" or lowered.task.source.row != row["case_id"]:
        raise ValueError(f"Rendered closure task changed: {row['case_id']}")
    return {
        "task_spec": lowered.task.model_dump_json(),
        **TaskStrata(family=prompt.family, source=lowered.task.source.dataset).model_dump(),
    }


def publish_native_selection(version: str) -> None:
    """Adapt the immutable rendered bank without generating or retokenizing answers."""
    rendered = StoragePath(DATA_ROOT)
    manifest = json.loads((rendered / "manifest.json").read_text())
    files = {}
    source_ids = {}
    for split in ("train", "validation"):
        path = rendered / f"{split}.parquet"
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != manifest["files"][split]["sha256"]:
            raise ValueError(f"Rendered {split} content differs from its manifest")
        rows = list(parquet_rows(path))
        source_ids[split] = {row["source_task_id"] for row in rows}
        case_ids = {row["case_id"] for row in rows}
        if len(rows) != EXPECTED_CASES[split] or len(case_ids) != len(rows):
            raise ValueError(f"Rendered {split} case coverage changed")
        if len(source_ids[split]) != EXPECTED_SOURCE_TASKS[split] or any(row["split"] != split for row in rows):
            raise ValueError(f"Rendered {split} source coverage changed")
        files[split] = [selection_record(row) for row in rows]
    if source_ids["train"] & source_ids["validation"]:
        raise ValueError("Closure source tasks overlap between train and validation")
    files["full_validation"] = files["validation"]
    name = "mochi-structure-closure-native"
    publish_task_files(
        StoragePath(SELECTION_ROOT) / name / version,
        name,
        version,
        files,
        {
            "rendered_root": DATA_ROOT,
            "rendered_manifest": manifest,
            "source_task_overlap": 0,
            "target_selection": "unfiltered baseline bank",
        },
        "Pinned native task contracts; source-disjoint train and full validation; no outcome selection",
    )


if __name__ == "__main__":
    configure_coreweave_s3()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    publish_native_selection(parser.parse_args().version)
