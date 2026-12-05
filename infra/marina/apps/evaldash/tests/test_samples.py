# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from evaldash.attempt_transcript import conversations_trajectory
from evaldash.fixtures import build_native_fixtures
from evaldash.samples import SampleKind, fetch_artifact, fetch_samples, list_sample_tasks
from evalrecords.records import MetricKind
from finestore.layout import BlobTables, build_uri
from finestore.rl.rollouts import (
    ModelGeneration,
    RolloutArtifact,
    RolloutAttempt,
    RolloutConversation,
    RolloutGrade,
    RolloutLog,
    RolloutMessage,
    RolloutMetric,
    RolloutOutcome,
    RolloutRecord,
    RolloutTokenUsage,
    ScoredChoice,
    TaskInputRow,
    rollout_message,
    rollout_message_from_dict,
)
from finestore.store import DataStore
from rltypes.grading import GraderSource, GradeVerdict, Outcome
from rltypes.rollouts import ChatMessage


def _write_rollouts(root: str, records: list[RolloutRecord], artifacts: dict[str, bytes] | None = None) -> None:
    log = RolloutLog(root)
    try:
        log.write(records, artifacts or {})
    finally:
        log.close()


def _attempt(
    *,
    task: str,
    doc_id: str,
    metrics: dict[str, float],
    passed: bool | None = None,
    harness: str = "lm-eval",
    attempt_id: str = "run-1",
    retry_index: int = 0,
    grades: list[RolloutGrade] | None = None,
    choices: list[ScoredChoice] | None = None,
    artifacts: list[RolloutArtifact] | None = None,
    target_text: str | None = None,
) -> RolloutAttempt:
    first_score = next(iter(metrics.values()), None)
    status = Outcome.GRADED if metrics else Outcome.UNAVAILABLE
    return RolloutAttempt(
        attempt_id=attempt_id,
        rollout_id=f"{task}/{doc_id}/{retry_index}",
        phase="eval",
        evaluation=task,
        evaluation_step=-1,
        group_id=f"{task}:{doc_id}",
        repetition_index=0,
        retry_index=retry_index,
        task_id=doc_id,
        native_uid=doc_id,
        harness=harness,
        input_row=TaskInputRow(uri=task, identity=doc_id),
        grades=grades or [],
        outcome=RolloutOutcome(status=status, reward=first_score),
        passed=passed,
        target_text=target_text,
        choices=choices,
        artifacts=artifacts or [],
        metrics=[RolloutMetric(name=name, value=value) for name, value in metrics.items()],
    )


def _conversation(
    messages: list[dict[str, object]],
    *,
    generated_at: dict[int, ModelGeneration] | None = None,
    attempt_id: str = "a",
    rollout_id: str = "r",
    conversation_index: int = 0,
) -> RolloutConversation:
    generations = generated_at or {}
    return RolloutConversation(
        attempt_id=attempt_id,
        rollout_id=rollout_id,
        conversation_index=conversation_index,
        messages=[rollout_message_from_dict(msg, generations.get(idx)) for idx, msg in enumerate(messages)],
    )


def test_sample_reader_returns_typed_filtered_page(tmp_path) -> None:
    root = str(tmp_path / "results")
    records = [
        RolloutRecord(
            _attempt(task="arc", doc_id="correct", metrics={"acc_norm,none": 1.0}, passed=True, target_text="A"),
            (
                _conversation(
                    [{"role": "user", "content": "Question one"}, {"role": "assistant", "content": "A"}],
                    generated_at={1: ModelGeneration(stop_reason="stop")},
                    attempt_id="run-1",
                    rollout_id="arc/correct/0",
                ),
            ),
        ),
        RolloutRecord(
            _attempt(task="arc", doc_id="incorrect", metrics={"acc_norm,none": 0.0}, passed=False, target_text="A"),
            (
                _conversation(
                    [{"role": "user", "content": "Question two"}, {"role": "assistant", "content": "B"}],
                    generated_at={1: ModelGeneration(stop_reason="stop")},
                    attempt_id="run-1",
                    rollout_id="arc/incorrect/0",
                ),
            ),
        ),
    ]
    _write_rollouts(root, records)

    tasks = list_sample_tasks(root)
    page = fetch_samples(root, "arc", offset=0, limit=1, correct="incorrect")

    assert tasks.model_dump(mode="json") == {
        "available": True,
        "error": None,
        "tasks": [{"task": "arc", "files": 1}],
    }
    assert page.primary_metric == "acc_norm,none"
    assert page.counts.model_dump() == {"all": 2, "correct": 1, "incorrect": 1, "ungraded": 0}
    assert page.total == 1
    assert page.offset == 0
    assert page.limit == 1
    assert [row.doc_id for row in page.rows] == ["incorrect"]


@pytest.mark.parametrize("declared", ["f1", "f1,none"])
def test_sample_reader_uses_the_declared_primary_metric(tmp_path, declared) -> None:
    root = str(tmp_path / "results")
    _write_rollouts(
        root,
        [
            RolloutRecord(
                _attempt(task="drop", doc_id="1", metrics={"exact_match,none": 0.0, "f1,none": 0.5}, passed=False), ()
            )
        ],
    )

    page = fetch_samples(root, "drop", offset=0, limit=1, correct="all", primary_metric_name=declared)

    assert page.primary_metric == "f1,none"


def test_mrcr_sample_scores_select_accuracy_under_declared_alias(tmp_path) -> None:
    root = str(tmp_path / "results")
    _write_rollouts(
        root,
        [
            RolloutRecord(_attempt(task="mrcr", doc_id="0", metrics={"accuracy": 0.25, "prefix_hit": 1.0}), ()),
            RolloutRecord(_attempt(task="mrcr", doc_id="1", metrics={"accuracy": 1.0, "prefix_hit": 1.0}), ()),
        ],
    )

    page = fetch_samples(root, "mrcr", offset=0, limit=10, correct="incorrect", primary_metric_name="mrcr_accuracy")
    assert page.primary_metric == "accuracy"
    assert page.counts.model_dump() == {"all": 2, "correct": 1, "incorrect": 1, "ungraded": 0}
    assert [row.doc_id for row in page.rows] == ["0"]
    assert page.rows[0].grading is not None
    assert page.rows[0].grading.score == 0.25
    assert page.rows[0].correct is False


def test_artifact_fetch_rejects_unsupported_and_raw_filesystem_uris(tmp_path) -> None:
    results = tmp_path / "results"
    results.mkdir()
    secret = tmp_path / "secret.json"
    secret.write_text('{"secret": true}')

    for bad_uri in (
        str(secret),
        f"{results}/trajectories/../../secret.json",
        "sotopia-summary://../secret",
        "harbor-verifier://trial/../../result.json",
        "evaluation-attempt://evaluation/attempts/0.json",
    ):
        artifact = fetch_artifact(str(results), bad_uri)
        assert artifact.available is False
        assert artifact.text is None
        assert artifact.reason == "unsupported artifact URI"


def test_artifact_fetch_missing_blob_and_size_cap_degrade(tmp_path) -> None:
    root = str(tmp_path / "results")
    with DataStore.open(root) as store:
        big_uri = store.write_object("blobs/big.json", b"x" * 4096)
        store.seal()

    missing = fetch_artifact(root, "finestore://blobs/absent.json")
    assert missing.available is False
    assert missing.text is None
    assert missing.reason is not None

    capped = fetch_artifact(root, big_uri, max_bytes=1024)
    assert capped.available is False
    assert capped.truncated is True
    assert capped.text is None


def test_artifact_fetch_without_results_path_degrades() -> None:
    artifact = fetch_artifact(None, "finestore://blobs/trajectory.json")

    assert artifact.available is False
    assert artifact.reason == "run has no results_path"


def test_ungraded_sample_reads_back_with_empty_metrics(tmp_path) -> None:
    root = str(tmp_path / "results")
    _write_rollouts(root, [RolloutRecord(_attempt(task="gsm8k", doc_id="1", metrics={}, passed=None), ())])

    page = fetch_samples(root, "gsm8k", offset=0, limit=10, correct="all")
    assert page.available
    assert page.counts.ungraded == 1
    assert page.primary_metric is None
    assert page.rows[0].metrics == {}
    assert page.rows[0].correct is None


def test_fetch_artifact_keys_cache_by_run(tmp_path) -> None:
    uri = "finestore://blobs/trial-1/trajectory.json"
    run_a = str(tmp_path / "a" / "results")
    run_b = str(tmp_path / "b" / "results")
    for root, tag in ((run_a, "a"), (run_b, "b")):
        with DataStore.open(root) as store:
            stored_uri = store.write_object("trial-1/trajectory.json", json.dumps({"run": tag}).encode())
            assert stored_uri == uri
            store.seal()

    first = fetch_artifact(run_a, uri)
    second = fetch_artifact(run_b, uri)
    assert first.available and second.available
    assert json.loads(first.text)["run"] == "a"
    assert json.loads(second.text)["run"] == "b"


def test_sotopia_summary_blob_is_available_and_ignores_superseded_retry(tmp_path) -> None:
    root = str(tmp_path / "results")
    task = "hf://open-athena/sotopia-hard-harbor"
    old_blob = "rollout-artifacts/run-1/sotopia/0/agent/sotopia-summary.json"
    new_blob = "rollout-artifacts/run-1/sotopia/1/agent/sotopia-summary.json"
    summary = {
        "transcript": [
            [{"sender": "Environment", "receiver": "Alice", "message": "Your goal is to negotiate."}],
            [{"sender": "Alice", "receiver": "Environment", "message": "Hello."}],
        ],
        "reasoning": "The agent partly met its goal.",
        "scores": [{"goal": 4.0}, {"goal": 2.0}],
        "overall_scores": [0.309, 0.2],
        "evaluated_agent_index": 0,
        "agent_ids": ["Alice", "Bob"],
        "models": ["candidate", "partner"],
        "environment_id": "environment-1",
        "combo_id": "combo-1",
        "context_budget": {"max_input_tokens": 32768, "max_prompt_tokens": 1200, "rejected_requests": 0},
    }
    superseded = _attempt(
        task=task,
        doc_id="sotopia-01h7vkqht745xap1a4ddv8h4",
        metrics={"reward": 0.1},
        passed=False,
        harness="harbor",
        retry_index=0,
        artifacts=[
            RolloutArtifact(
                path="agent/sotopia-summary.json",
                uri=build_uri(BlobTables.DESCRIPTORS, old_blob),
                size_bytes=20,
            )
        ],
    )
    latest = _attempt(
        task=task,
        doc_id="sotopia-01h7vkqht745xap1a4ddv8h4",
        metrics={"reward": 0.309},
        passed=False,
        harness="harbor",
        retry_index=1,
        artifacts=[
            RolloutArtifact(
                path="agent/sotopia-summary.json",
                uri=build_uri(BlobTables.DESCRIPTORS, new_blob),
                size_bytes=len(json.dumps(summary)),
            )
        ],
    )
    _write_rollouts(
        root,
        [RolloutRecord(superseded, ()), RolloutRecord(latest, ())],
        {
            old_blob: json.dumps({"transcript": [[{"sender": "Alice", "message": "Old attempt"}]]}).encode(),
            new_blob: json.dumps(summary).encode(),
        },
    )

    page = fetch_samples(root, task, offset=0, limit=10, correct="all", primary_metric_name="reward")

    assert page.counts.all == 1
    assert page.rows[0].trajectory_uri is None
    assert page.rows[0].summary_uri == build_uri(BlobTables.DESCRIPTORS, new_blob)
    assert page.rows[0].metrics == {"reward": 0.309}
    artifact = fetch_artifact(root, page.rows[0].summary_uri)
    assert artifact.available
    assert artifact.media_type == "application/json"
    assert json.loads(artifact.text) == summary


def test_publication_metric_overrides_saved_binary_verdict_and_keeps_missing_scores_ungraded(tmp_path) -> None:
    root = str(tmp_path / "results")
    choices = [ScoredChoice(label="A", text="a", is_selected=True), ScoredChoice(label="B", text="b", is_target=True)]
    _write_rollouts(
        root,
        [
            RolloutRecord(
                _attempt(
                    task="piqa",
                    doc_id="normalized",
                    metrics={"acc": 0.0, "acc_norm": 1.0},
                    passed=False,
                    harness="likelihood",
                    choices=choices,
                ),
                (),
            ),
            RolloutRecord(
                _attempt(
                    task="piqa",
                    doc_id="missing",
                    metrics={"acc": 1.0},
                    passed=True,
                    harness="likelihood",
                    choices=choices,
                ),
                (),
            ),
        ],
    )

    page = fetch_samples(
        root,
        "piqa",
        offset=0,
        limit=10,
        correct="all",
        primary_metric_name="acc_norm",
        primary_metric_kind=MetricKind.BINARY,
    )

    assert page.counts.model_dump() == {"all": 2, "correct": 1, "incorrect": 0, "ungraded": 1}
    by_id = {row.doc_id: row for row in page.rows}
    assert by_id["normalized"].correct is True
    assert by_id["normalized"].grading is not None
    assert by_id["normalized"].grading.score == 1.0
    assert by_id["normalized"].grading.metric == "acc_norm"
    assert by_id["missing"].correct is None
    assert by_id["missing"].grading is not None
    assert by_id["missing"].grading.score is None
    original = fetch_samples(root, "piqa", offset=0, limit=10, correct="all")
    assert {row.doc_id: row.correct for row in original.rows} == {"normalized": False, "missing": True}


def test_continuous_publication_samples_keep_scores_without_binary_verdicts(tmp_path) -> None:
    root = str(tmp_path / "results")
    _write_rollouts(
        root,
        [
            RolloutRecord(
                _attempt(task="truthfulqa_mc2", doc_id=str(i), metrics={"acc": value}, passed=bool(value)),
                (),
            )
            for i, value in enumerate([0.0, 1.0])
        ],
    )

    page = fetch_samples(
        root,
        "truthfulqa_mc2",
        offset=0,
        limit=10,
        correct="all",
        primary_metric_name="acc",
        primary_metric_kind=MetricKind.CONTINUOUS,
    )

    assert page.counts.model_dump() == {"all": 2, "correct": None, "incorrect": None, "ungraded": 0}
    assert [row.grading.score for row in page.rows] == [0.0, 1.0]
    assert all(row.correct is None and row.grading.passed is None for row in page.rows)


def test_repeat_aggregate_sample_metric_selects_trial_accuracy(tmp_path) -> None:
    root = str(tmp_path / "results")
    _write_rollouts(
        root,
        [
            RolloutRecord(_attempt(task="aime24", doc_id=str(i), metrics={"accuracy": score}), ())
            for i, score in enumerate((1.0, 0.0))
        ],
    )

    page = fetch_samples(
        root,
        "aime24",
        offset=0,
        limit=10,
        correct="all",
        primary_metric_name="accuracy_avg",
        primary_metric_kind=MetricKind.BINARY,
    )

    assert page.available is True
    assert page.primary_metric == "accuracy"
    assert page.counts.model_dump() == {"all": 2, "correct": 1, "incorrect": 1, "ungraded": 0}


def test_missing_selected_sample_metric_is_reported_without_using_saved_verdict(tmp_path) -> None:
    root = str(tmp_path / "results")
    _write_rollouts(
        root,
        [RolloutRecord(_attempt(task="piqa", doc_id="0", metrics={"acc": 1.0}, passed=True), ())],
    )

    page = fetch_samples(
        root,
        "piqa",
        offset=0,
        limit=10,
        correct="all",
        primary_metric_name="acc_norm",
        primary_metric_kind=MetricKind.BINARY,
    )
    assert page.available is False
    assert page.error is not None
    assert page.rows == ()


def test_verifier_output_returns_written_stdout_and_marks_unwritten_stderr(tmp_path) -> None:
    root = str(tmp_path / "results")
    stdout_blob = "rollout-artifacts/run-1/fix-git/verifier/test-stdout.txt"
    stdout_bytes = b"FAILED tests/test_outputs.py::test_merge"
    attempt = _attempt(
        task="terminal-bench",
        doc_id="fix-git",
        metrics={"reward": 0.0},
        passed=False,
        harness="harbor",
        artifacts=[
            RolloutArtifact(
                path="verifier/test-stdout.txt",
                uri=build_uri(BlobTables.DESCRIPTORS, stdout_blob),
                size_bytes=len(stdout_bytes),
            )
        ],
    )
    _write_rollouts(root, [RolloutRecord(attempt, ())], {stdout_blob: stdout_bytes})

    row = fetch_samples(root, "terminal-bench", offset=0, limit=10, correct="all").rows[0]

    assert row.verifier_uris is not None
    stdout = fetch_artifact(root, row.verifier_uris.stdout)
    assert stdout.available is True
    assert stdout.text == "FAILED tests/test_outputs.py::test_merge"
    assert stdout.uri == row.verifier_uris.stdout

    stderr = fetch_artifact(root, row.verifier_uris.stderr)
    assert stderr.available is False
    assert stderr.reason == "not written by this trial"
    assert fetch_artifact(root, "").reason == "not written by this trial"


def test_curated_generation_sample_links_its_attempt_conversation(tmp_path) -> None:
    build_native_fixtures(str(tmp_path))
    results = str(tmp_path / "native-fixture-gsm8k-0shot" / "results")

    row, other = fetch_samples(results, "gsm8k-0shot", offset=0, limit=2, correct="all").rows
    assert row.trajectory_uri is not None and other.trajectory_uri is not None
    artifact = fetch_artifact(results, row.trajectory_uri)
    capped = fetch_artifact(results, other.trajectory_uri, max_bytes=16)

    assert not capped.available
    assert artifact.available
    assert not fetch_artifact(results, "rollout-conversation://missing/absent").available
    user, agent = json.loads(artifact.text)["steps"]
    assert (user["source"], agent["source"]) == ("user", "agent")
    assert agent["message"].startswith("The answer is")
    assert "adding the terms" in agent["reasoning_content"]
    assert agent["metrics"] == {"prompt_tokens": 16, "completion_tokens": 8}


def test_conversations_trajectory_attaches_turns_and_tool_results_to_the_replies_that_made_them() -> None:
    call = {"id": "call-1", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}
    messages = [
        {"role": "system", "content": "Use the shell."},
        {"role": "user", "content": "How many files are in /tmp?"},
        {"role": "assistant", "content": "None."},
        {"role": "user", "content": "List the files."},
        {"role": "assistant", "content": "", "reasoning_content": "Look first.", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call-1", "content": "a.txt"},
        {"role": "assistant", "content": "There is one file."},
    ]
    conversation = _conversation(
        messages,
        generated_at={
            4: ModelGeneration(
                stop_reason="tool_calls",
                usage=RolloutTokenUsage(prompt_tokens=10, completion_tokens=2),
            ),
            6: ModelGeneration(
                stop_reason="stop",
                usage=RolloutTokenUsage(prompt_tokens=14, completion_tokens=5),
            ),
        },
    )

    trajectory = conversations_trajectory([conversation])

    assert [step["source"] for step in trajectory["steps"]] == ["system", "user", "agent", "user", "agent", "agent"]
    example, called = trajectory["steps"][2], trajectory["steps"][4]
    assert example["reasoning_content"] is None
    assert example["metrics"] == {}
    assert called["reasoning_content"] == "Look first."
    assert called["tool_calls"] == [{"tool_call_id": "call-1", "function_name": "bash", "arguments": {"command": "ls"}}]
    assert called["observation"]["results"] == [{"source_call_id": "call-1", "content": "a.txt"}]
    assert trajectory["final_metrics"] == {"total_prompt_tokens": 24, "total_completion_tokens": 7}


def test_conversations_trajectory_preserves_role_and_generation_for_invalid_message_json() -> None:
    conversation = RolloutConversation(
        attempt_id="a",
        rollout_id="r",
        conversation_index=0,
        messages=[
            rollout_message(ChatMessage(role="user", content="Say hi.")),
            RolloutMessage(
                message=None,
                invalid_message_json=json.dumps({"role": "assistant", "content": "bad \ud800 text"}),
                generation=ModelGeneration(
                    prompt_token_ids=[],
                    response_token_ids=[],
                    request_options_json="{}",
                    stop_reason="stop",
                    usage=RolloutTokenUsage(prompt_tokens=5, completion_tokens=3),
                    reasoning="thought",
                ),
            ),
        ],
    )

    trajectory = conversations_trajectory([conversation])

    user, agent = trajectory["steps"]
    assert (user["source"], agent["source"]) == ("user", "agent")
    assert agent["message"] == "bad \ud800 text"
    assert agent["reasoning_content"] == "thought"
    assert agent["metrics"] == {"prompt_tokens": 5, "completion_tokens": 3}
    assert agent["annotations"] == {"stop_reason": "stop"}
    assert trajectory["final_metrics"] == {"total_prompt_tokens": 5, "total_completion_tokens": 3}


def test_evaldash_browses_and_renders_canonical_rollout_attempts_and_conversations(tmp_path) -> None:
    root = str(tmp_path / "results")
    gen_attempt = RolloutAttempt(
        attempt_id="run-1",
        rollout_id="bench/0/0",
        phase="eval",
        evaluation="bench",
        evaluation_step=-1,
        group_id="ds:0",
        repetition_index=0,
        retry_index=0,
        task_id="t1",
        native_uid="0",
        harness="shell",
        input_row=TaskInputRow(uri="ds", index=0, identity="0"),
        usage=RolloutTokenUsage(prompt_tokens=8, completion_tokens=3),
        grades=[
            RolloutGrade(
                source=GraderSource.TASK_GRADING,
                status=Outcome.GRADED,
                score=1.0,
                verdict=GradeVerdict.PASS,
                method="taskcompendium:script",
                metric="accuracy",
            )
        ],
        outcome=RolloutOutcome(status=Outcome.GRADED, reward=1.0),
        passed=True,
        artifacts=[
            RolloutArtifact(
                path="verifier/test-stdout.txt",
                uri=build_uri(BlobTables.DESCRIPTORS, "verifier/t1/stdout.txt"),
                size_bytes=5,
            )
        ],
        metrics=[RolloutMetric(name="accuracy", value=1.0)],
    )
    gen_conv = RolloutConversation(
        attempt_id="run-1",
        rollout_id="bench/0/0",
        conversation_index=0,
        messages=[
            rollout_message(ChatMessage(role="user", content="Solve it.")),
            rollout_message(
                ChatMessage(role="assistant", content="Done."),
                ModelGeneration(
                    stop_reason="stop",
                    reasoning="plan",
                    usage=RolloutTokenUsage(prompt_tokens=8, completion_tokens=3),
                ),
            ),
        ],
    )
    mcq_attempt = RolloutAttempt(
        attempt_id="run-1",
        rollout_id="mcq/0/0",
        phase="eval",
        evaluation="mcq",
        evaluation_step=-1,
        group_id="ds:1",
        repetition_index=0,
        retry_index=0,
        task_id="t2",
        native_uid="1",
        harness="likelihood",
        input_row=TaskInputRow(uri="ds", index=1, identity="1"),
        grades=[
            RolloutGrade(
                source=GraderSource.TASK_GRADING,
                status=Outcome.GRADED,
                score=0.0,
                verdict=GradeVerdict.FAIL,
                method="taskcompendium:likelihood",
                metric="accuracy",
            )
        ],
        outcome=RolloutOutcome(status=Outcome.GRADED, reward=0.0),
        passed=False,
        choices=[
            ScoredChoice(label="0", text="yes", loglikelihood=-0.2, is_selected=True),
            ScoredChoice(label="1", text="no", loglikelihood=-1.0, is_target=True),
        ],
        metrics=[RolloutMetric(name="accuracy", value=0.0)],
    )
    mcq_conv = RolloutConversation(
        attempt_id="run-1",
        rollout_id="mcq/0/0",
        conversation_index=0,
        messages=[rollout_message(ChatMessage(role="user", content="Yes or no?"))],
    )
    _write_rollouts(
        root,
        [RolloutRecord(gen_attempt, (gen_conv,)), RolloutRecord(mcq_attempt, (mcq_conv,))],
        {"verifier/t1/stdout.txt": b"PASS\n"},
    )

    tasks = list_sample_tasks(root)
    assert tasks.available and [t.task for t in tasks.tasks] == ["bench", "mcq"]

    page = fetch_samples(root, "bench", offset=0, limit=10, correct="all")
    assert page.available and page.counts.all == 1 and page.counts.correct == 1
    [row] = page.rows
    assert row.kind is SampleKind.AGENTIC
    assert row.trajectory_uri == "rollout-conversation://run-1/bench/0/0"
    assert row.verifier_uris is not None and row.verifier_uris.stdout.startswith("finestore://")
    traj = fetch_artifact(root, row.trajectory_uri)
    assert traj.available and json.loads(traj.text)["steps"][1]["reasoning_content"] == "plan"
    stdout = fetch_artifact(root, row.verifier_uris.stdout)
    assert stdout.available and stdout.text == "PASS\n"
    stderr = fetch_artifact(root, row.verifier_uris.stderr)
    assert not stderr.available and stderr.reason == "not written by this trial"

    mcq_page = fetch_samples(root, "mcq", offset=0, limit=10, correct="all")
    [mcq_row] = mcq_page.rows
    assert mcq_row.kind is SampleKind.MULTIPLE_CHOICE
    assert (mcq_row.prompt_text, mcq_row.model_choice, mcq_row.target_choice) == ("Yes or no?", 0, 1)


def test_evaldash_rollout_multi_filter_uses_selected_filter_correctness(tmp_path) -> None:
    root = str(tmp_path / "results")
    attempt = RolloutAttempt(
        attempt_id="legacy-1",
        rollout_id="gsm8k/0/0",
        phase="eval",
        evaluation="gsm8k",
        evaluation_step=-1,
        group_id="gsm8k:0",
        repetition_index=0,
        retry_index=0,
        task_id="0",
        native_uid="0",
        harness="lm-eval",
        input_row=TaskInputRow(uri=root, identity="0"),
        grades=[
            RolloutGrade(
                source=GraderSource.TASK_GRADING,
                status=Outcome.GRADED,
                score=1.0,
                verdict=GradeVerdict.PASS,
                method="lm-eval:exact_match",
                metric="exact_match",
                filter="flexible-extract",
                extracted="42",
            ),
            RolloutGrade(
                source=GraderSource.TASK_GRADING,
                status=Outcome.GRADED,
                score=0.0,
                verdict=GradeVerdict.FAIL,
                method="lm-eval:exact_match",
                metric="exact_match",
                filter="strict-match",
                extracted="[invalid]",
            ),
        ],
        outcome=RolloutOutcome(status=Outcome.GRADED, reward=1.0),
        passed=True,
        metrics=[RolloutMetric(name="exact_match", value=1.0)],
    )
    _write_rollouts(root, [RolloutRecord(attempt, ())])

    default_page = fetch_samples(root, "gsm8k", offset=0, limit=10, correct="all")
    assert default_page.extraction_filters == ("flexible-extract", "strict-match")
    assert default_page.extraction_filter == "flexible-extract"
    assert (default_page.counts.correct, default_page.counts.incorrect, default_page.rows[0].correct) == (1, 0, True)

    strict = fetch_samples(root, "gsm8k", offset=0, limit=10, correct="incorrect", extraction_filter="strict-match")
    assert strict.extraction_filter == "strict-match"
    assert (strict.counts.correct, strict.counts.incorrect, strict.total) == (0, 1, 1)
    assert strict.rows[0].correct is False and strict.rows[0].metrics["exact_match"] == 0.0


def test_conversations_trajectory_shows_history_once_when_each_request_starts_a_conversation() -> None:
    def conv(messages: list[dict[str, object]], reasoning: str) -> RolloutConversation:
        return _conversation(messages, generated_at={len(messages) - 1: ModelGeneration(reasoning=reasoning)})

    task = [{"role": "system", "content": "Use the shell."}, {"role": "user", "content": "Fix the bug."}]
    call = {"id": "call-1", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}
    looked = {"role": "assistant", "content": "", "tool_calls": [call]}
    listing = {"role": "tool", "tool_call_id": "call-1", "content": "a.py"}
    rejected = {"role": "assistant", "content": "It is fixed."}
    correction = {"role": "user", "content": "Tool call error:\n\n<error>\nNo tool calls found.\n</error>"}
    resent_call = {"id": "call-1", "type": "function", "function": {"name": "bash", "arguments": '{"command":"ls"}'}}
    sent_back = [
        *task,
        {"role": "assistant", "content": None, "tool_calls": [resent_call], "reasoning": "Look first."},
        listing,
    ]
    conversations = [
        conv([*task, looked], "Look first."),
        conv([*sent_back, rejected], "Done, I think."),
        conv([*sent_back, correction, {"role": "assistant", "content": "Patching."}], "Patch it."),
        conv([{"role": "user", "content": "Summarize the fix."}, {"role": "assistant", "content": "Done."}], ""),
    ]

    steps = conversations_trajectory(conversations, harness="mini-swe-agent")["steps"]

    assert [step["source"] for step in steps] == ["system", "user", "agent", "agent", "user", "agent", "user", "agent"]
    assert [step["reasoning_content"] for step in steps if step["source"] == "agent"] == [
        "Look first.",
        "Done, I think.",
        "Patch it.",
        "",
    ]
    assert steps[2]["observation"]["results"] == [{"source_call_id": "call-1", "content": "a.py"}]
    assert "not_run" not in steps[2].get("annotations", {})
    assert "No tool calls found." in steps[3]["annotations"]["not_run"]


def test_conversations_trajectory_keeps_a_turn_that_repeats_an_earlier_one() -> None:
    def conv(prompt_tokens: int) -> RolloutConversation:
        return _conversation(
            [{"role": "user", "content": "Is it done?"}, {"role": "assistant", "content": "Yes."}],
            generated_at={1: ModelGeneration(usage=RolloutTokenUsage(prompt_tokens=prompt_tokens, completion_tokens=0))},
        )

    trajectory = conversations_trajectory([conv(5), conv(7)])

    assert [step["source"] for step in trajectory["steps"]] == ["user", "agent", "agent"]
    assert trajectory["final_metrics"]["total_prompt_tokens"] == 12


def test_mini_swe_agent_format_error_marks_the_reply_not_run() -> None:
    mini_swe = pytest.importorskip("rolloutengine.agents.mini_swe.agent")
    task = [{"role": "user", "content": "Fix the bug."}]
    reply = {"role": "assistant", "content": "It is fixed."}
    conversations = [
        _conversation([*task, reply], generated_at={1: ModelGeneration()}),
        _conversation([*task, mini_swe.FormatError("No tool calls found.").message]),
    ]

    assert (
        "No tool calls found."
        in conversations_trajectory(conversations, harness="mini-swe-agent")["steps"][1]["annotations"]["not_run"]
    )


def test_conversations_trajectory_shows_messages_kept_by_a_compaction_once() -> None:
    def conv(messages: list[dict[str, object]]) -> RolloutConversation:
        return _conversation(messages, generated_at={len(messages) - 1: ModelGeneration()})

    def call(name: str) -> dict[str, object]:
        tool_call = {"id": name, "function": {"name": "bash", "arguments": "{}"}}
        return {"role": "assistant", "content": "", "tool_calls": [tool_call]}

    def result(name: str) -> dict[str, object]:
        return {"role": "tool", "tool_call_id": name, "content": f"{name} output"}

    start = [{"role": "system", "content": "Use the shell."}, {"role": "user", "content": "Fix the bug."}]
    summary = {"role": "user", "content": "Earlier work, summarized."}
    conversations = [
        conv([*start, call("a")]),
        conv([*start, call("a"), result("a"), call("b")]),
        conv([start[0], summary, call("b"), result("b"), call("c")]),
    ]

    steps = conversations_trajectory(conversations)["steps"]

    assert [step["source"] for step in steps] == ["system", "user", "agent", "agent", "user", "agent"]
    assert steps[4]["message"] == "Earlier work, summarized."
    assert steps[4]["annotations"] == {
        "context": "resumes the conversation as of step 1",
        "then_sent_again": "steps 4",
    }
    assert steps[3]["observation"]["results"] == [{"source_call_id": "b", "content": "b output"}]


def test_conversations_trajectory_reads_terminus_replies_as_commands_and_their_terminal_output() -> None:
    def reply(**fields: object) -> dict[str, str]:
        return {"role": "assistant", "content": json.dumps(fields)}

    task = {"role": "user", "content": "Solve the task. Reply with JSON."}
    listed = reply(analysis="Nothing yet.", plan="List files.", commands=[{"keystrokes": "ls\n", "duration": 0.1}])
    screen = {"role": "user", "content": "New Terminal Output:\nroot@box:/app# ls\na.py"}
    broken = {"role": "assistant", "content": '{"analysis": "Write it.", "commands": [{"keystrokes": "cat > a.py'}
    rejection = {
        "role": "user",
        "content": (
            "Previous response had parsing errors:\n"
            "ERROR: Invalid JSON: Expecting ',' delimiter: line 1 column 60 (char 59)"
            " | Content preview: '{\"analysis\"'...\n\n"
            "Please fix these issues and provide a proper JSON response."
        ),
    }
    prefixed = {
        "role": "assistant",
        "content": "<tool_call>\n" + reply(analysis="Done.", plan="", commands=[], task_complete=True)["content"],
    }
    messages = [task, listed, screen, broken, rejection, prefixed]
    conversations = [
        _conversation(messages, generated_at={1: ModelGeneration(), 3: ModelGeneration(), 5: ModelGeneration()}),
        _conversation([task, {"role": "assistant", "content": "Summary so far."}]),
    ]

    trajectory = conversations_trajectory(conversations, harness="terminus-2")
    prompt, ran, unread, finished, summary = trajectory["steps"]

    assert trajectory["agent"] == {"name": "terminus-2"}
    assert prompt["source"] == "user"
    assert ran["message"] == "**Analysis**\n\nNothing yet.\n\n**Plan**\n\nList files."
    assert ran["tool_calls"] == [
        {"tool_call_id": None, "function_name": "bash_command", "arguments": {"keystrokes": "ls\n", "duration": 0.1}}
    ]
    assert ran["observation"]["results"] == [{"content": screen["content"]}]
    assert (unread["message"], unread["tool_calls"]) == (broken["content"], [])
    assert "Invalid JSON: Expecting ',' delimiter: line 1 column 60 (char 59)" in unread["annotations"]["not_run"]
    assert "Content preview" not in unread["annotations"]["not_run"]
    assert unread["observation"]["results"] == [{"content": rejection["content"]}]
    assert finished["message"] == "**Before the JSON**\n\n<tool_call>\n\n**Analysis**\n\nDone."
    assert finished["annotations"]["task_complete"] == "true"
    assert summary["annotations"] == {
        "context": "resumes the conversation as of step 1",
        "origin": "prompt, not a model turn",
    }


def test_evaldash_reads_unmigrated_legacy_samples_and_loose_parquets_in_memory(tmp_path) -> None:
    sample_schema = pa.schema(
        [
            ("task", pa.string()),
            ("doc_id", pa.string()),
            ("kind", pa.string()),
            ("prompt_text", pa.string()),
            ("output", pa.string()),
            ("extracted", pa.string()),
            ("target_text", pa.string()),
            ("metrics", pa.map_(pa.string(), pa.float64())),
            ("correct", pa.bool_()),
            ("doc", pa.string()),
            ("trial_id", pa.string()),
            ("filter", pa.string()),
        ]
    )
    sample_row = {
        "task": "mmlu",
        "doc_id": "0",
        "kind": "generation",
        "prompt_text": "What is 2 + 2?",
        "output": "4",
        "extracted": "4",
        "target_text": "4",
        "metrics": [("accuracy", 1.0)],
        "correct": True,
        "doc": "{}",
        "trial_id": "0",
        "filter": "",
    }

    archive_root = tmp_path / "legacy-samples-archive"
    with DataStore.open(str(archive_root)) as store:
        store.table("samples", primary_key=("task", "doc_id", "trial_id", "filter"), schema=sample_schema).extend(
            [sample_row]
        )

    before_archive = sorted(str(p.relative_to(archive_root)) for p in archive_root.rglob("*"))
    tasks = list_sample_tasks(str(archive_root))
    assert tasks.available is True
    assert [t.task for t in tasks.tasks] == ["mmlu"]
    page = fetch_samples(str(archive_root), "mmlu", offset=0, limit=10, correct="all")
    assert page.available is True
    assert len(page.rows) == 1
    assert page.rows[0].output == "4"
    assert page.rows[0].correct is True
    assert page.rows[0].trajectory_uri is not None
    artifact = fetch_artifact(str(archive_root), page.rows[0].trajectory_uri)
    assert artifact.available is True
    assert "What is 2 + 2?" in (artifact.text or "")
    assert sorted(str(p.relative_to(archive_root)) for p in archive_root.rglob("*")) == before_archive

    loose_root = tmp_path / "loose-parquets"
    loose_root.mkdir()
    pq.write_table(pa.Table.from_pylist([sample_row], schema=sample_schema), loose_root / "samples_mmlu.parquet")
    before_loose = sorted(str(p.relative_to(loose_root)) for p in loose_root.rglob("*"))
    loose_tasks = list_sample_tasks(str(loose_root))
    assert loose_tasks.available is True
    assert [(t.task, t.files) for t in loose_tasks.tasks] == [("mmlu", 1)]
    loose_page = fetch_samples(str(loose_root), "mmlu", offset=0, limit=10, correct="all")
    assert loose_page.available is True
    assert len(loose_page.rows) == 1
    assert loose_page.rows[0].output == "4"
    assert loose_page.rows[0].trajectory_uri is not None
    loose_artifact = fetch_artifact(str(loose_root), loose_page.rows[0].trajectory_uri)
    assert loose_artifact.available is True
    assert sorted(str(p.relative_to(loose_root)) for p in loose_root.rglob("*")) == before_loose
