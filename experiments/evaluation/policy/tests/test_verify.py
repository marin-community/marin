# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compliance checks validate records and real FineStore archives against policy rules and thresholds."""

from dataclasses import replace

import pytest
from evalrecords.policy_release import PolicyRelease, ReleasedRun, record_sha256
from evalrecords.policy_runs import Verdict, json_differences
from evalrecords.records import PromptFormat, RunStatus, evaluation_identity
from evalrecords.rollout_results import score_curated_record
from marin.evaluation.dataset_evaluator import run_max_tokens
from rigging.filesystem.factory import open_url as real_open_url
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.evaluation.corpus import EvaluationCase, chat_item
from taskcompendium.evaluation.selection import SelectionStatus, _context_decision
from taskcompendium.grader import verifyit_package
from taskcompendium.models import PlainText, Source, TextMessage
from taskcompendium.pipeline.models import RawRow
from verifyit.spec import ExactSpec

from experiments.evaluation.curated import selection_dataset
from experiments.evaluation.policy.commands import _verify_released_record
from experiments.evaluation.policy.identity import CheckoutState
from experiments.evaluation.policy.plan import SubmitRun, plan_launch, record_model
from experiments.evaluation.policy.schema import ComplianceThresholds
from experiments.evaluation.policy.tests.support import (
    EVALUATIONS,
    HEAD_CHECKOUT,
    POLICY,
    plan_for,
    with_run_overrides,
    write_archive,
    write_policy_record,
)
from experiments.evaluation.policy.verify import check_record, find_record


def test_compliant_full_run_and_protocol_exclusions_pass(qwen, tmp_path):
    records = str(tmp_path / "records")
    planned = plan_for(qwen, {"mrcr-32k"}, records_prefix=records)["mrcr-32k"]
    record = write_policy_record(planned)
    write_archive(
        record.results_path, EVALUATIONS["mrcr-32k"], context_window=qwen.serve.max_model_len, items=2, excluded=3
    )
    check = check_record(record, planned, POLICY, step_succeeded=True)
    assert check.verdict is Verdict.VALID
    assert check.problems == ()
    assert check.warnings == ()


def test_undecided_items_and_unfinished_trials_fail_compliance(qwen, tmp_path):
    records = str(tmp_path / "records")
    planned = plan_for(qwen, {"aime24"}, records_prefix=records)["aime24"]
    trials = selection_dataset(EVALUATIONS["aime24"], PromptFormat.CHAT).protocol.trials.count

    undecided_record = write_policy_record(planned, attempt=1)
    write_archive(
        undecided_record.results_path,
        EVALUATIONS["aime24"],
        context_window=qwen.serve.max_model_len,
        items=2,
        total_rows=5,
    )
    undecided_check = check_record(undecided_record, planned, POLICY, step_succeeded=True)
    assert undecided_check.verdict is Verdict.INVALID
    assert any("undecided" in problem for problem in undecided_check.problems)

    unfinished_record = write_policy_record(planned, attempt=2)
    write_archive(
        unfinished_record.results_path,
        EVALUATIONS["aime24"],
        context_window=qwen.serve.max_model_len,
        items=2,
        trials=trials - 1,
    )
    unfinished_check = check_record(unfinished_record, planned, POLICY, step_succeeded=True)
    assert unfinished_check.verdict is Verdict.INVALID
    assert any("never finished" in problem for problem in unfinished_check.problems)

    empty_record = write_policy_record(planned, attempt=3)
    write_archive(
        empty_record.results_path,
        EVALUATIONS["aime24"],
        context_window=qwen.serve.max_model_len,
        items=0,
        excluded=5,
    )
    empty_check = check_record(empty_record, planned, POLICY, step_succeeded=True)
    assert empty_check.verdict is Verdict.INVALID
    assert any("admitted no trials" in problem for problem in empty_check.problems)


def test_shrink_output_cap_equal_to_context_window_passes_selection_and_compliance(qwen, tmp_path):
    records = str(tmp_path / "records")
    window = qwen.serve.max_model_len
    assert window is not None
    target = EVALUATIONS["aime24"]
    capped = with_run_overrides(target, max_tokens=window)
    policy = replace(POLICY, evaluations=tuple(capped if e is target else e for e in POLICY.evaluations))
    planned = plan_for(qwen, {"aime24"}, records_prefix=records, policy=policy)["aime24"]

    # Verify the worker-resolved budget shrinks per item under SHRINK instead of excluding it.
    assert planned.eval_ref.curated is not None
    worker_budget = run_max_tokens(window, planned.eval_ref.curated.settings, qwen)
    protocol = selection_dataset(capped, PromptFormat.CHAT).protocol
    row = RawRow(
        id="t0",
        source=Source(dataset="test", revision="rev1", row="rows.jsonl:0", importer_revision="1"),
        data={},
    )
    task = conversation_task(
        row,
        events=(TextMessage(role="user", content="1234567890"),),
        package=verifyit_package(ExactSpec(expected=("1",))),
        answer_format=PlainText(),
    )
    case = EvaluationCase(item=chat_item(task, response_selection="final_only"), task=task)

    class _CharTokenizer:
        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            return list(range(len(text)))

        def apply_chat_template(
            self, conversation: list[dict], *, tokenize: bool, add_generation_prompt: bool, **kwargs
        ):
            return self.encode("".join(message["content"] for message in conversation))

    decision = _context_decision(case, protocol, "d", window, worker_budget, _CharTokenizer(), 0)
    assert decision.record.status is SelectionStatus.SELECTED
    assert decision.record.max_tokens == window - 10 - 64

    record = write_policy_record(planned, policy=policy)
    write_archive(record.results_path, capped, context_window=window)
    check = check_record(record, planned, policy, step_succeeded=True)
    assert check.verdict is Verdict.VALID, check.problems


@pytest.mark.parametrize(
    ("case", "expected_fragment"),
    [
        pytest.param("failed_status", "infra_failed", id="failed-status"),
        pytest.param("missing_step_marker", "step did not finish", id="missing-step-marker"),
        pytest.param("missing_archive", "run descriptor", id="missing-archive"),
        pytest.param("wrong_window", "server window", id="wrong-server-window"),
        pytest.param("archive_window_mismatch", "archive window", id="archive-window-mismatch"),
        pytest.param("wrong_results_path", "archive path", id="foreign-results-path"),
        pytest.param("dirty_checkout", "uncommitted changes", id="dirty-checkout"),
    ],
)
def test_noncompliant_runs_report_problems(qwen, tmp_path, case, expected_fragment):
    records = str(tmp_path / "records")
    planned = plan_for(qwen, {"math500"}, records_prefix=records)["math500"]
    checkout = (
        CheckoutState(commit=HEAD_CHECKOUT.commit, dirty_tree="0badf00d") if case == "dirty_checkout" else HEAD_CHECKOUT
    )
    status = RunStatus.INFRA_FAILED if case == "failed_status" else RunStatus.SUCCEEDED
    foreign_path = str(tmp_path / "other" / "results") if case == "wrong_results_path" else None
    record = write_policy_record(
        planned,
        checkout=checkout,
        status=status,
        step_succeeded=(case != "missing_step_marker"),
        results_path=foreign_path,
        served_window=32_768 if case == "wrong_window" else None,
    )
    if case not in {"failed_status", "missing_archive"}:
        window = 32_768 if case in {"wrong_window", "archive_window_mismatch"} else qwen.serve.max_model_len
        write_archive(record.results_path, EVALUATIONS["math500"], context_window=window)
    check = check_record(record, planned, POLICY, step_succeeded=(case != "missing_step_marker"))
    assert check.verdict is Verdict.INVALID
    assert any(expected_fragment in problem for problem in check.problems)


def test_policy_thresholds_control_length_stop_and_scored_warnings(qwen, tmp_path):
    records = str(tmp_path / "records")
    planned = plan_for(qwen, {"math500"}, records_prefix=records)["math500"]
    record = write_policy_record(planned)
    # 1 of 3 scored replies stopped at length (33%), 3 of 4 selected scored (75%, 1 invalid_task).
    write_archive(
        record.results_path,
        EVALUATIONS["math500"],
        context_window=qwen.serve.max_model_len,
        items=4,
        stop_reasons=("length", "stop", "stop", "stop"),
        outcomes=("graded", "graded", "graded", "invalid_task"),
    )
    strict = check_record(record, planned, POLICY, step_succeeded=True)
    assert strict.verdict is Verdict.VALID
    assert len(strict.warnings) == 2

    relaxed_policy = replace(
        POLICY, thresholds=ComplianceThresholds(max_length_stop_fraction=0.50, min_scored_fraction=0.70)
    )
    relaxed = check_record(record, planned, relaxed_policy, step_succeeded=True)
    assert relaxed.verdict is Verdict.VALID
    assert relaxed.warnings == ()


def test_policy_thresholds_flag_timeout_stops_and_unlock_rerun(qwen, tmp_path):
    records = str(tmp_path / "records")
    planned = plan_for(qwen, {"ds-1000-local"}, records_prefix=records)["ds-1000-local"]
    record = write_policy_record(planned)
    write_archive(
        record.results_path,
        EVALUATIONS["ds-1000-local"],
        context_window=qwen.serve.max_model_len,
        items=4,
        stop_reasons=("total_turn_timeout", "total_turn_timeout", "stop", "stop"),
    )
    flagged = check_record(record, planned, POLICY, step_succeeded=True)
    assert flagged.verdict is Verdict.VALID
    assert len(flagged.warnings) == 1

    # Flagged runs can be rerun with --rerun.
    rerun_plan = plan_launch(
        POLICY,
        qwen,
        baseline=True,
        checkout=HEAD_CHECKOUT,
        evaluations={"ds-1000-local"},
        rerun={record.run_id},
        records_prefix=records,
    )
    assert rerun_plan.decisions["ds-1000-local"] == SubmitRun(attempt=2, replaces=record.run_id)

    relaxed_policy = replace(POLICY, thresholds=ComplianceThresholds(max_timeout_stop_fraction=0.50))
    relaxed = check_record(record, planned, relaxed_policy, step_succeeded=True)
    assert relaxed.verdict is Verdict.VALID
    assert relaxed.warnings == ()


def test_infra_failure_limits_enforce_chat_and_agent_caps_independently_and_warn_on_partial_coverage(qwen, tmp_path):
    records = str(tmp_path / "records")
    planned = plan_for(qwen, {"math500", "ds-1000-local"}, records_prefix=records)
    chat_record = write_policy_record(planned["math500"])
    agent_record = write_policy_record(planned["ds-1000-local"])
    for record, name in ((chat_record, "math500"), (agent_record, "ds-1000-local")):
        write_archive(
            record.results_path,
            EVALUATIONS[name],
            context_window=qwen.serve.max_model_len,
            items=4,
            outcomes=("graded", "graded", "graded", "infra_error"),
        )

    # Default policy (0% chat / 0% agent) rejects both.
    assert check_record(chat_record, planned["math500"], POLICY, step_succeeded=True).verdict is Verdict.INVALID
    assert check_record(agent_record, planned["ds-1000-local"], POLICY, step_succeeded=True).verdict is Verdict.INVALID

    # Raising chat tolerance admits math500 with a coverage warning while keeping ds-1000-local invalid.
    chat_tolerant = replace(
        POLICY,
        thresholds=ComplianceThresholds(
            min_scored_fraction=0.70,
            max_chat_infra_failure_fraction=0.25,
            max_agent_infra_failure_fraction=0.0,
        ),
    )
    chat_check = check_record(chat_record, planned["math500"], chat_tolerant, step_succeeded=True)
    assert chat_check.verdict is Verdict.VALID
    assert len(chat_check.warnings) == 1
    assert (
        check_record(agent_record, planned["ds-1000-local"], chat_tolerant, step_succeeded=True).verdict
        is Verdict.INVALID
    )

    # Raising agent tolerance admits ds-1000-local with a coverage warning while keeping math500 invalid.
    agent_tolerant = replace(
        POLICY,
        thresholds=ComplianceThresholds(
            min_scored_fraction=0.70,
            max_chat_infra_failure_fraction=0.0,
            max_agent_infra_failure_fraction=0.25,
        ),
    )
    agent_check = check_record(agent_record, planned["ds-1000-local"], agent_tolerant, step_succeeded=True)
    assert agent_check.verdict is Verdict.VALID
    assert len(agent_check.warnings) == 1
    assert check_record(chat_record, planned["math500"], agent_tolerant, step_succeeded=True).verdict is Verdict.INVALID


def test_json_differences_distinguishes_booleans_from_ints_and_missing_from_none():
    assert json_differences({"flag": True, "opt": None}, {"flag": 1}, "x") == [
        "x.flag: ran 1, policy gives true",
        "x.opt: missing, policy gives null",
    ]
    assert json_differences({"a": 1}, {"a": 1, "b": None}, "x") == ["x.b: unexpected null"]
    assert json_differences({"a": 1, "b": [1, 2]}, {"a": 1, "b": [1, 2]}, "x") == []


def test_record_model_rejects_baseline_name_spoofing_another_location(qwen, tmp_path):
    records = str(tmp_path / "records")
    planned = plan_for(qwen, {"aime24"}, records_prefix=records)["aime24"]
    record = write_policy_record(planned)
    spoofed = record.model_copy(update={"model": record.model.model_copy(update={"location": "s3://elsewhere/qwen"})})
    with pytest.raises(ValueError, match="declares at"):
        record_model(POLICY, spoofed)


def test_record_model_round_trips_supplied_non_baseline_model(qwen, tmp_path):
    records = str(tmp_path / "records")
    supplied = replace(qwen, name="qwen-step-500")
    planned = plan_for(supplied, {"aime24"}, records_prefix=records, baseline=False)["aime24"]
    record = write_policy_record(planned)
    target = record_model(POLICY, record)
    assert not target.baseline
    assert target.model == supplied


def test_check_record_rejects_served_window_below_protocol_even_when_model_len_unset(qwen, tmp_path):
    records = str(tmp_path / "records")
    native = replace(qwen, name="qwen-native", serve=replace(qwen.serve, max_model_len=None, auto_overrides=False))
    planned = plan_for(native, {"mrcr-32k"}, records_prefix=records, baseline=False)["mrcr-32k"]
    record = write_policy_record(planned, served_window=16_384)
    write_archive(record.results_path, EVALUATIONS["mrcr-32k"], context_window=16_384)
    check = check_record(record, planned, POLICY, step_succeeded=True)
    assert check.verdict is Verdict.INVALID
    assert any("below benchmark window" in problem for problem in check.problems)


def test_curated_evaluation_identity_keeps_empty_tasks_key_before_and_after_scoring(qwen, tmp_path):
    records = str(tmp_path / "records")
    planned = plan_for(qwen, {"math500"}, records_prefix=records)["math500"]
    record = write_policy_record(planned)
    write_archive(record.results_path, EVALUATIONS["math500"], context_window=qwen.serve.max_model_len)
    scored = score_curated_record(record)
    assert scored.evaluation.tasks
    launch_identity = evaluation_identity(planned.eval_ref)
    assert launch_identity["tasks"] == []
    assert evaluation_identity(scored.evaluation) == launch_identity


def test_find_record_checks_later_prefixes_after_storage_error_and_fails_on_corrupt_json(qwen, tmp_path, monkeypatch):
    records = str(tmp_path / "records")
    corrupt_records = tmp_path / "corrupt"
    planned = plan_for(qwen, {"aime24"}, records_prefix=records)["aime24"]
    record = write_policy_record(planned)
    corrupt_file = corrupt_records / record.run_id / "record.json"
    corrupt_file.parent.mkdir(parents=True)
    corrupt_file.write_text("{not valid json")

    def flaky_open(url: str, mode: str = "r", **kwargs):
        if url.startswith("gs://forbidden/"):
            raise PermissionError("Forbidden")
        if url.startswith("gs://expired/"):
            raise ValueError("Invalid token")
        return real_open_url(url, mode, **kwargs)

    monkeypatch.setattr("experiments.evaluation.policy.verify.open_url", flaky_open)
    found, prefix = find_record(record.run_id, ("gs://forbidden/evals", "gs://expired/evals", records))
    assert found.run_id == record.run_id
    assert prefix == records
    with pytest.raises(FileNotFoundError) as exc_info:
        find_record("missing-run", ("gs://forbidden/evals", "gs://expired/evals", records))
    assert "gs://forbidden/evals" in str(exc_info.value)
    assert "gs://expired/evals" in str(exc_info.value)
    with pytest.raises(ValueError):
        find_record(record.run_id, (str(corrupt_records), records))


def test_verify_released_record_rejects_pinned_run_from_wrong_prefix_or_stale_copy(qwen, tmp_path):
    pinned_prefix = str(tmp_path / "pinned")
    stale_prefix = str(tmp_path / "stale")
    planned = plan_for(qwen, {"aime24"}, records_prefix=pinned_prefix)["aime24"]
    good = write_policy_record(planned)
    write_archive(good.results_path, EVALUATIONS["aime24"], context_window=qwen.serve.max_model_len)
    stale_planned = plan_for(qwen, {"aime24"}, records_prefix=stale_prefix)["aime24"]
    stale = write_policy_record(stale_planned, status=RunStatus.INFRA_FAILED, step_succeeded=False)
    assert stale.run_id == good.run_id

    manifest = PolicyRelease(
        version=POLICY.version,
        commit=HEAD_CHECKOUT.commit,
        baselines=(qwen.name,),
        runs=(
            ReleasedRun(
                model=qwen.name,
                evaluation="aime24",
                run_id=good.run_id,
                records_prefix=pinned_prefix,
                inputs_digest=planned.inputs_digest,
                commit=HEAD_CHECKOUT.commit,
                record_sha256=record_sha256(pinned_prefix, good.run_id),
                archive_version="1",
            ),
        ),
    )
    assert _verify_released_record(manifest, good, pinned_prefix).verdict is Verdict.VALID
    stale_check = _verify_released_record(manifest, stale, stale_prefix)
    assert stale_check.verdict is Verdict.INVALID
