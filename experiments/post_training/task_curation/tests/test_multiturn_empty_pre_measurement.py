# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The multiturnchat improve's empty-arm pre-measurement: derivation, verdicts, receipts."""

import json
from collections import Counter

import pytest
from taskcompendium.models import TaskResource, TaskSpec, verifyit_spec
from taskcompendium.pipeline.models import ImportRejection
from taskcompendium.pipeline.sources import row_locator
from verifyit.modes.grade_judge import JudgeConnection
from verifyit.spec import EmptyOutputPolicy

from experiments.post_training.task_curation.datasets.tasktrove import multiturn_empty_pre_measurement as measurement
from experiments.post_training.task_curation.datasets.tasktrove.multiturn_judge import multiturn_checklist_task
from experiments.post_training.task_curation.tests.review_server import JudgeReply
from experiments.post_training.task_curation.tests.test_multiturn_judge import (
    CRITERIA,
    archived_task,
    resource_document,
)

ARCHIVE_LOCATOR = "tasks.parquet:5"


def repaired_task() -> TaskSpec:
    """A served-row spec: the repair's output, its source carrying the archive back-reference."""
    result = multiturn_checklist_task(archived_task())
    assert not isinstance(result, ImportRejection)
    served = result.task
    return served.model_copy(update={"source": served.source.model_copy(update={"row": ARCHIVE_LOCATOR})})


def served_task() -> TaskSpec:
    """A served-row spec at the served pin's recorded 60,000-character context limit."""
    return measurement.patch_context_limit(repaired_task(), measurement.SERVED_CONTEXT_CHAR_LIMIT)


def test_kept_spec_patches_the_context_limit_to_the_candidate_setting() -> None:
    """The kept row's bytes are the candidate's: the judge context limit at 150,000, all else verbatim."""
    patched = measurement.kept_spec(served_task())
    verifier = verifyit_spec(patched.grader)
    assert verifier.context_char_limit == measurement.CANDIDATE_CONTEXT_CHAR_LIMIT
    assert verifier.empty_output is EmptyOutputPolicy.GRADE
    assert len(verifier.criteria) == 1
    served = served_task()
    assert patched.id == served.id
    assert patched.context.events[0].content == served.context.events[0].content


def test_kept_spec_refuses_a_moved_served_pin() -> None:
    """A served row whose recorded 60,000-character limit moved refuses before any judge call."""
    task = measurement.patch_context_limit(served_task(), 59_999)
    with pytest.raises(ValueError, match="context_char_limit=59999"):
        measurement.kept_spec(task)


def test_kept_spec_refuses_an_empty_policy_that_never_reaches_the_judge() -> None:
    """An empty-reply policy that scores locally would measure nothing: the derivation refuses."""
    task = served_task()
    grader = task.grader
    patched_parameters = {**grader.parameters, "empty_output": "zero"}
    task = task.model_copy(update={"grader": grader.model_copy(update={"parameters": patched_parameters})})
    with pytest.raises(ValueError, match="no longer grades empty replies"):
        measurement.kept_spec(task)


def test_kept_spec_refuses_a_multi_criterion_rubric() -> None:
    """The served pin's shape is one conjunction criterion (one judge call per row); anything else moved."""
    task = served_task()
    grader = task.grader
    criterion = grader.parameters["criteria"][0]
    patched_parameters = {**grader.parameters, "criteria": (criterion, criterion)}
    task = task.model_copy(update={"grader": grader.model_copy(update={"parameters": patched_parameters})})
    with pytest.raises(ValueError, match="2 checklist criteria"):
        measurement.kept_spec(task)


def test_derive_population_splits_by_the_archive_classification() -> None:
    """A served row whose archive row classified ok is kept; a rejected archive row rules it out."""
    classifications = {
        ARCHIVE_LOCATOR: "ok",
        "tasks.parquet:6": "deterministic_variant",
        "tasks.parquet:7": "no_positive_criterion",
    }
    ruled_row = repaired_task().model_copy(
        update={"source": repaired_task().source.model_copy(update={"row": "tasks.parquet:6"})}
    )
    no_positive_row = repaired_task().model_copy(
        update={"source": repaired_task().source.model_copy(update={"row": "tasks.parquet:7"})}
    )
    derivation = measurement.derive_population(
        [
            (row_locator(measurement.SERVED_PATH, 0), served_task()),
            (row_locator(measurement.SERVED_PATH, 1), measurement.patch_context_limit(ruled_row, 60_000)),
            (row_locator(measurement.SERVED_PATH, 2), measurement.patch_context_limit(no_positive_row, 60_000)),
        ],
        classifications,
    )
    assert [locator for locator, _ in derivation.kept] == ["tasks.parquet:0"]
    assert derivation.ruled == (
        ("tasks.parquet:1", "deterministic_variant"),
        ("tasks.parquet:2", "no_positive_criterion"),
    )
    kept_verifier = verifyit_spec(derivation.kept[0][1].grader)
    assert kept_verifier.context_char_limit == measurement.CANDIDATE_CONTEXT_CHAR_LIMIT


def test_derive_population_refuses_two_served_rows_claiming_one_archive_row() -> None:
    twin = repaired_task()
    duplicate = measurement.patch_context_limit(twin, 60_000)
    with pytest.raises(ValueError, match="two served rows claim the archive row"):
        measurement.derive_population(
            [
                (row_locator(measurement.SERVED_PATH, 0), served_task()),
                (row_locator(measurement.SERVED_PATH, 1), duplicate),
            ],
            {ARCHIVE_LOCATOR: "ok"},
        )


def test_derive_population_refuses_an_uncovered_archive_back_reference() -> None:
    with pytest.raises(ValueError, match="the classification does not cover"):
        measurement.derive_population(
            [(row_locator(measurement.SERVED_PATH, 0), served_task())], {"tasks.parquet:99": "ok"}
        )


def test_archive_classifications_names_each_row_s_reason() -> None:
    """The classification maps archive locators to the current repair's verdicts."""
    ok_row = archived_task().model_dump_json()
    gated = archived_task()
    extras = (
        TaskResource.model_validate(resource_document("tests/deterministic_criteria.json", json.dumps(CRITERIA))),
        TaskResource.model_validate(resource_document("tests/deterministic_gate", "#!/bin/sh\ntrue\n")),
    )
    gated = gated.model_copy(
        update={"resources": gated.resources.model_copy(update={"verifier": gated.resources.verifier + extras})}
    )
    classifications = measurement.archive_classifications([ok_row, gated.model_dump_json()])
    assert classifications == {
        "tasks.parquet:0": "ok",
        "tasks.parquet:1": "deterministic_variant",
    }


def test_require_counts_refuses_drift() -> None:
    with pytest.raises(ValueError, match="the pins or the converter moved"):
        measurement.require_counts(Counter({"ok": 1900, "deterministic_variant": 54}), {"ok": 1901}, "counts")


def test_empty_verdict_reports_a_defect_through_the_production_control_path(review_server) -> None:
    """A row whose judge scores the empty reply 1 is the DEFECT the ruling must carry."""
    review_server.judge_replies = [JudgeReply("SCORE: 1")]
    connection = JudgeConnection(f"http://127.0.0.1:{review_server.server_port}/v1", "fixture-key")
    task = measurement.kept_spec(served_task())
    verdict = measurement.empty_verdict("tasks.parquet:0", task, connection)
    assert verdict["status"] == "defect"
    assert verdict["locator"] == "tasks.parquet:0"
    assert verdict["task_id"] == task.id
    assert len(review_server.requests) == 1


def test_empty_verdict_passes_a_zero_score(review_server) -> None:
    review_server.judge_replies = [JudgeReply("SCORE: 0")]
    connection = JudgeConnection(f"http://127.0.0.1:{review_server.server_port}/v1", "fixture-key")
    verdict = measurement.empty_verdict("tasks.parquet:0", measurement.kept_spec(served_task()), connection)
    assert verdict["status"] == "pass"


def test_empty_verdict_redrives_an_unparseable_reply_to_a_real_verdict(review_server) -> None:
    review_server.judge_replies = [JudgeReply("no score line here"), JudgeReply("SCORE: 0")]
    connection = JudgeConnection(f"http://127.0.0.1:{review_server.server_port}/v1", "fixture-key")
    verdict = measurement.empty_verdict_with_redrive("tasks.parquet:0", measurement.kept_spec(served_task()), connection)
    assert verdict["status"] == "pass"
    assert verdict["redrives"] == 1


def test_empty_verdict_records_missing_after_the_redrive_bound(review_server) -> None:
    review_server.judge_replies = [JudgeReply("never a score")] * (measurement.INFRA_REDRIVE_ATTEMPTS * 2)
    connection = JudgeConnection(f"http://127.0.0.1:{review_server.server_port}/v1", "fixture-key")
    verdict = measurement.empty_verdict_with_redrive("tasks.parquet:0", measurement.kept_spec(served_task()), connection)
    assert verdict["status"] == "missing"
    assert verdict["redrives"] == measurement.INFRA_REDRIVE_ATTEMPTS - 1


def test_empty_verdicts_seals_every_outcome_in_population_order(review_server) -> None:
    review_server.judge_replies = [JudgeReply("SCORE: 1"), JudgeReply("SCORE: 0")]
    connection = JudgeConnection(f"http://127.0.0.1:{review_server.server_port}/v1", "fixture-key")
    rows = [
        ("tasks.parquet:0", measurement.kept_spec(served_task())),
        ("tasks.parquet:1", measurement.kept_spec(served_task())),
    ]
    receipt = measurement.empty_verdicts(rows, connection, run=2, parallel=1)
    assert [outcome["status"] for outcome in receipt["outcomes"]] == ["defect", "pass"]
    assert [outcome["run"] for outcome in receipt["outcomes"]] == [2, 2]
    assert [outcome["locator"] for outcome in receipt["outcomes"]] == ["tasks.parquet:0", "tasks.parquet:1"]
    assert [outcome["locator"] for outcome in receipt["defects"]] == ["tasks.parquet:0"]


def test_main_refuses_a_run_index_outside_the_two_independent_runs() -> None:
    with pytest.raises(ValueError, match="two independent runs"):
        measurement.main(["--run", "3", "--output", "s3://bucket/receipt.json"])


def test_main_refuses_a_nonpositive_parallelism() -> None:
    with pytest.raises(ValueError, match="--parallel must be at least 1"):
        measurement.main(["--run", "1", "--output", "s3://bucket/receipt.json", "--parallel", "0"])


def test_main_refuses_a_local_output_path(monkeypatch, tmp_path) -> None:
    """A receipt is durable evidence: it refuses to seal on a workstation disk.

    The first live run passed a storage URI through argparse's ``Path`` type, which
    collapsed ``s3://`` to a local ``s3:/`` directory; the guard keeps that from
    recurring.
    """
    monkeypatch.setattr(measurement, "configure_coreweave_s3", lambda: None)
    monkeypatch.setattr(measurement, "get_secret", lambda name: "fixture-key")
    local = str(tmp_path / "receipt.json")
    with pytest.raises(ValueError, match=r"--output must be a gs://, s3:// or mirror:// storage URI"):
        measurement.main(["--run", "1", "--output", local])


def test_main_refuses_a_missing_judge_credential(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(measurement, "configure_coreweave_s3", lambda: None)
    monkeypatch.setattr(measurement, "get_secret", lambda name: None)
    with pytest.raises(ValueError, match=r"missing TOGETHER_API_KEY: source ~/Documents/secrets\.env"):
        measurement.main(["--run", "1", "--output", "s3://bucket/receipt.json"])


def test_main_refuses_once_the_ruling_lands_the_source(monkeypatch, tmp_path) -> None:
    """The module is a pre-measurement: it refuses after the ruled document carries the source."""
    monkeypatch.setattr(measurement, "configure_coreweave_s3", lambda: None)
    monkeypatch.setattr(measurement, "get_secret", lambda name: "fixture-key")
    monkeypatch.setattr(
        measurement,
        "load_ruled_exclusions",
        lambda source_id: ("a landed entry",),
    )
    with pytest.raises(ValueError, match="already carries"):
        measurement.main(["--run", "1", "--output", "s3://bucket/receipt.json"])
