# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The forge-main repair binding: row contracts kept, the rows' own oracle as the golden."""

import json

import pytest
from huggingface_hub import hf_hub_download
from pyarrow.parquet import read_table
from taskcompendium.models import AnswerType, TaskSpec, VerifyitGrader
from taskcompendium.pipeline.models import OracleCommand, Reply
from taskcompendium.runtime.resources import has_oracle_solution

import experiments.post_training.task_curation.datasets.tasktrove.taskspec_repair as taskspec_repair
from experiments.post_training.task_curation.datasets.forge_repair import INGEST_CONVERTER, forge_golden

REPO = "open-athena/forge-main-atlas-20261122-v1"
REVISION = "f5766a0e3da2320d30af7c5d6c245f1f1fa711d5"
REPLY_ROWS = (
    # The five rows whose missing golden excluded the source, plus the two rows the first
    # repair run's controls refused. Every one grades the reply: the verifyit rows in
    # process, the script rows at their declared answer path.
    "d31.foundations.evidence_appraisal/23",
    "d11.manufacturing.additive/23",
    "d26.people.succession/10",
    "d09.traffic_operations_control/18",
    "d08.control.vibration/19",
    "d06.organismal.behavior/21",
    "d43.revenue.overbooking/11",
)
WORKSPACE_ROWS = (
    # Rows whose grader reads the solve script's captured workspace files.
    "d09.building_plumbing_fire_design/20",
    "d01.discrete.relations-orders/14",
    "d01.algebra.exact-symbolic-evaluation/23",
)


@pytest.fixture(scope="module")
def row_specs() -> dict[str, dict]:
    """Rows loaded from the pinned release: the drift-excluded five and the probe rows."""
    path = hf_hub_download(REPO, "tasks.parquet", revision=REVISION, repo_type="dataset")
    wanted = {*REPLY_ROWS, *WORKSPACE_ROWS}
    specs = {}
    for row in read_table(path).to_pylist():
        if row["id"] in wanted:
            specs[row["id"]] = json.loads(row["task_spec"])
    assert set(specs) == wanted, "the pinned release no longer carries the sampled rows"
    return specs


def test_the_binding_keeps_row_contracts_and_declares_the_oracle_golden():
    assert INGEST_CONVERTER.convert is taskspec_repair.convert
    assert INGEST_CONVERTER.controls.golden is forge_golden
    assert INGEST_CONVERTER.grader is None


@pytest.mark.data_integration
def test_every_drift_excluded_row_yields_its_recorded_answer_reply(row_specs):
    """Each row excluded by the drift run carries its oracle; the declared golden runs the row's
    solve script and submits its recorded answer — the delivery contract the 2026-11-29 controls
    binding never derived and the first repair run hardcoded to the wrong path."""
    for name, spec in row_specs.items():
        if name not in REPLY_ROWS:
            continue
        task = TaskSpec.model_validate_json(json.dumps(spec))
        assert has_oracle_solution(task), f"{task.id} carries no oracle solution"
        golden = forge_golden(task)
        assert golden is not None, f"{task.id}: the oracle golden is missing"
        if isinstance(task.grader, VerifyitGrader):
            assert isinstance(golden, Reply), f"{task.id}: the in-process grader needs a reply golden"
        else:
            assert isinstance(golden, OracleCommand), f"{task.id}: the oracle golden is not the solve.sh command"
            assert golden.command == "bash /solution/solve.sh"
            assert golden.answer_file == "/solution/answer.txt", f"{task.id}: the golden drops the recorded answer"


@pytest.mark.data_integration
def test_every_workspace_graded_row_lets_the_solve_script_files_be_the_submission(row_specs):
    """A workspace-graded row's golden captures the solve script's files; the recorded answer
    file is absent, so a declared answer path would score the unreadable-file zero the first
    repair run recorded on d09.building_plumbing_fire_design/20."""
    for name, spec in row_specs.items():
        if name not in WORKSPACE_ROWS:
            continue
        task = TaskSpec.model_validate_json(json.dumps(spec))
        assert task.answer_type not in {AnswerType.TEXT, AnswerType.NUMBER, AnswerType.JSON}
        golden = forge_golden(task)
        assert isinstance(golden, OracleCommand), f"{task.id}: the oracle golden is not the solve.sh command"
        assert golden.command == "bash /solution/solve.sh"
        assert golden.answer_file is None, f"{task.id}: the captured workspace is the submission"
