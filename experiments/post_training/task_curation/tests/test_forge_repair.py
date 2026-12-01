# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The forge-main repair binding: row contracts kept, the row's own oracle as the golden."""

import pytest
from huggingface_hub import hf_hub_download
from pyarrow.parquet import read_table
from taskcompendium.pipeline.models import OracleCommand, RawRow
from taskcompendium.runtime.resources import has_oracle_solution

from experiments.post_training.task_curation.datasets.forge_repair import INGEST_CONVERTER, forge_golden

REPO = "open-athena/forge-main-atlas-20261122-v1"
REVISION = "f5766a0e3da2320d30af7c5d6c245f1f1fa711d5"
FAILING_ROWS = (
    "d31.foundations.evidence_appraisal/23",
    "d11.manufacturing.additive/23",
    "d26.people.succession/10",
    "d09.traffic_operations_control/18",
    "d08.control.vibration/19",
)


@pytest.fixture(scope="module")
def failing_row_specs() -> list[dict]:
    """The five rows whose missing golden excluded the source, loaded from the pinned release."""
    import json

    path = hf_hub_download(REPO, "tasks.parquet", revision=REVISION, repo_type="dataset")
    specs = {}
    for row in read_table(path).to_pylist():
        if row["id"] in FAILING_ROWS:
            specs[row["id"]] = json.loads(row["task_spec"])
    assert len(specs) == len(FAILING_ROWS), "the pinned release no longer carries the five sampled rows"
    return [specs[name] for name in FAILING_ROWS]


def test_the_binding_keeps_row_contracts_and_declares_the_oracle_golden():
    from experiments.post_training.task_curation.datasets.tasktrove.taskspec_repair import convert

    assert INGEST_CONVERTER.convert is convert
    assert INGEST_CONVERTER.controls.golden is forge_golden
    assert INGEST_CONVERTER.grader is None


def test_every_drift_excluded_row_yields_the_oracle_script_golden(failing_row_specs):
    """Each of the five rows carries its oracle; the declared golden runs solve.sh and delivers
    its answer file — the delivery contract the 2026-11-29 controls binding never derived."""
    import json

    from taskcompendium.models import TaskSpec

    for spec in failing_row_specs:
        task = TaskSpec.model_validate_json(json.dumps(spec))
        assert has_oracle_solution(task), f"{task.id} carries no oracle solution"
        golden = forge_golden(task)
        assert isinstance(golden, OracleCommand), f"{task.id}: the oracle golden is not the solve.sh command"
        assert golden.command == "bash /solution/solve.sh"
        assert golden.answer_file is not None
