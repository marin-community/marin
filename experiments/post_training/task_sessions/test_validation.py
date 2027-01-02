# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pyarrow.parquet as parquet
import pytest
from taskcompendium.models import TaskSpec

from experiments.post_training.cat_count_canary.data import TRAIN_FILENAME, VALIDATION_FILENAME
from experiments.post_training.task_sessions.validation import ValidationDataConfig, build_run, write_validation_data


def test_validation_parquet_alternates_counting_and_two_turn_math_tasks(tmp_path: Path) -> None:
    write_validation_data(ValidationDataConfig(str(tmp_path), rows=6))

    computed = ["12", "30", "56", "20"]
    for filename, count in ((TRAIN_FILENAME, 6), (VALIDATION_FILENAME, 8)):
        rows = parquet.read_table(tmp_path / filename).to_pylist()
        assert len(rows) == count
        tasks = [TaskSpec.model_validate_json(row["task_spec"]) for row in rows]
        assert [task.grader.mode for task in tasks] == ["ifeval", "math"] * (count // 2)
        counting = [
            [constraint["params"]["frequency"] for constraint in task.grader.parameters["constraints"]]
            for task in tasks
            if task.grader.mode == "ifeval"
        ]
        math = [task.grader.parameters["expected"] for task in tasks if task.grader.mode == "math"]
        assert counting == [list(range(1, n + 1)) for n in (1, 3, 5, 7)][: count // 2]
        assert math == computed[: count // 2]


@pytest.mark.parametrize("mode", ["whole", "step"])
def test_validation_changed_steps_do_not_reuse_cached_output(mode: str) -> None:
    first = build_run(mode=mode, version="2026.10.12", steps=10)
    unchanged = build_run(mode=mode, version="2026.10.12", steps=10)
    changed = build_run(mode=mode, version="2026.10.12", steps=20)

    assert first.path("s3://validation") == unchanged.path("s3://validation")
    assert first.path("s3://validation") != changed.path("s3://validation")
