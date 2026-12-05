# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math

import pyarrow as pa
import pytest
from finestore.reader import ReadView
from finestore.rl.rollouts import (
    ModelGeneration,
    RolloutAttempt,
    RolloutConversation,
    RolloutGrade,
    RolloutLog,
    RolloutMetric,
    RolloutOutcome,
    RolloutRecord,
    RolloutTokenUsage,
    ScoredChoice,
    TaskInputRow,
    UnmigratedRolloutStorageError,
    create_rollout_tables,
    iter_rollout_attempts,
    iter_rollouts,
    model_turn_from_message,
    require_rollout_storage,
    rollout_conversation,
    rollout_json,
    rollout_message,
    rollout_message_from_dict,
    rollout_message_to_dict,
)
from finestore.rl.strata import TaskEvaluationIdentity, TaskStrata
from finestore.store import DataStore
from rltypes.grading import GraderSource, GradeVerdict, Outcome
from rltypes.rollouts import ChatMessage, ConversationRecord, ModelTurn, RolloutStep, TokenUsage, Transition


def test_openai_message_round_trips_tool_calls_reasoning_attributes_and_structured_content() -> None:
    assistant = {
        "role": "assistant",
        "content": [{"type": "text", "text": "calling"}],
        "reasoning_content": "plan first",
        "tool_calls": [
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "bash", "arguments": '{"cmd": "ls"}', "strict": True},
            }
        ],
        "name": "solver",
    }
    encoded = rollout_message_from_dict(assistant)

    assert encoded.message is not None
    assert encoded.message.reasoning_content == "plan first"
    assert encoded.message.content is None
    assert rollout_message_to_dict(encoded) == assistant


def test_rollout_json_encodes_non_finite_floats_as_null_and_replaces_lone_surrogates() -> None:
    assert json.loads(rollout_json({"score": math.nan, "inf": math.inf})) == {"score": None, "inf": None}
    malformed = {"role": "assistant", "content": "bad \ud800 text", "score": math.nan}
    encoded = rollout_message_from_dict(malformed)

    assert encoded.message is not None
    assert encoded.invalid_message_json is None
    assert rollout_message_to_dict(encoded) == {"role": "assistant", "content": "bad \ufffd text", "score": None}


def test_conversation_round_trip_keeps_wire_message_and_provider_reasoning_separate() -> None:
    prompt = ChatMessage(role="user", content="What is 6 * 7?")
    reply = ChatMessage(role="assistant", content="42")
    turn = ModelTurn(
        message=reply,
        prompt_token_ids=(1, 2),
        response_token_ids=(3,),
        logprobs=(-0.1,),
        stop_reason="stop",
        text="<think>think</think>42",
        reasoning="think",
        refusal="none",
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
    )
    record = ConversationRecord(
        messages=(prompt, reply),
        prompt_token_ids=(1, 2),
        response_token_ids=(3,),
        loss_mask=(1,),
        logprobs=(-0.1,),
        steps=(RolloutStep(turn, Transition(done=True), response_end=0, message_index=1),),
    )

    conv = rollout_conversation(record, attempt_id="a", rollout_id="r", conversation_index=0)
    [generated] = conv.generated_messages()
    restored = model_turn_from_message(generated)

    assert generated.message is not None
    assert generated.message.reasoning_content is None
    assert restored == turn


def test_rollout_log_round_trips_unified_eval_and_likelihood_attempts(tmp_path) -> None:
    store_uri = str(tmp_path / "rollouts")
    attempt = RolloutAttempt(
        attempt_id="eval-run-1",
        rollout_id="bench/0/0",
        phase="eval",
        evaluation="mmlu",
        evaluation_step=-1,
        group_id="dataset-sha:row:0",
        repetition_index=0,
        retry_index=0,
        seed=42,
        task_id="task-1",
        native_uid="row:0",
        data_source="mmlu",
        task_identity=TaskEvaluationIdentity(
            panel_name="core",
            panel_version="v1",
            strata=TaskStrata(family="knowledge", agentic=False),
            task_digest="abc",
        ),
        groups={"subject": "algebra"},
        harness="likelihood",
        input_row=TaskInputRow(uri="dataset-sha", index=0, identity="row:0"),
        usage=RolloutTokenUsage(prompt_tokens=12, completion_tokens=1),
        grades=[
            RolloutGrade(
                source=GraderSource.TASK_GRADING,
                status=Outcome.GRADED,
                score=1.0,
                verdict=GradeVerdict.PASS,
                method="taskcompendium:likelihood",
                metric="accuracy",
                extracted="A",
            )
        ],
        outcome=RolloutOutcome(status=Outcome.GRADED, reward=1.0),
        passed=True,
        target_text="A",
        choices=[
            ScoredChoice(label="A", text="42", loglikelihood=-0.1, is_greedy=True, is_target=True, is_selected=True),
            ScoredChoice(label="B", text="43", loglikelihood=-2.0, is_greedy=False),
        ],
        metrics=[RolloutMetric(name="accuracy", value=1.0)],
    )
    conversation = RolloutConversation(
        attempt_id="eval-run-1",
        rollout_id="bench/0/0",
        conversation_index=0,
        messages=[
            rollout_message(ChatMessage(role="user", content="6 * 7 = ?")),
            rollout_message(
                ChatMessage(role="assistant", content="42"),
                ModelGeneration(model="test-model", cost_usd=0.001, stop_reason="stop"),
            ),
        ],
    )
    log = RolloutLog(store_uri)
    try:
        log.write([RolloutRecord(attempt, (conversation,))], {})
    finally:
        log.close()

    [restored_attempt] = list(iter_rollout_attempts(store_uri, evaluation="mmlu", task_id="task-1"))
    assert restored_attempt == attempt
    [restored_record] = list(iter_rollouts(store_uri, evaluation="mmlu"))
    assert restored_record.attempt == attempt
    assert restored_record.conversations == (conversation,)
    restored_turn = model_turn_from_message(restored_record.conversations[0].messages[1])
    assert restored_turn.prompt_token_ids == ()
    assert restored_turn.stop_reason == "stop"


@pytest.mark.parametrize("legacy_table", ["evaluations", "evaluation_attempts", "samples"])
def test_require_rollout_storage_rejects_legacy_tables(tmp_path, legacy_table: str) -> None:
    root = str(tmp_path / legacy_table)
    with DataStore.open(root) as store:
        table = store.table(legacy_table, primary_key=("id",), schema=pa.schema([("id", pa.string())]))
        table.extend([{"id": "1"}])
    with pytest.raises(UnmigratedRolloutStorageError, match=legacy_table) as exc_info:
        require_rollout_storage(ReadView(root))
    assert f"uv run experiments/evaluation/migrations/zephyr_migrate_rollouts.py --run --in-place --root {root}" in str(
        exc_info.value
    )


def test_require_rollout_storage_rejects_run_descriptor_without_rollout_attempts_and_accepts_empty_canonical(
    tmp_path,
) -> None:
    legacy_root = str(tmp_path / "run-without-rollouts")
    with DataStore.open(legacy_root) as store:
        store.write_object("evaluation/run.json", b'{"datasets": []}')
    with pytest.raises(UnmigratedRolloutStorageError, match="rollout_attempts") as exc_info:
        require_rollout_storage(ReadView(legacy_root))
    assert (
        f"uv run experiments/evaluation/migrations/zephyr_migrate_rollouts.py --run --in-place --root {legacy_root}"
        in str(exc_info.value)
    )

    canonical_root = str(tmp_path / "empty-canonical")
    with DataStore.open(canonical_root) as store:
        with store.transaction() as tx:
            tx.write_object("evaluation/run.json", b'{"datasets": []}')
            create_rollout_tables(tx)
    require_rollout_storage(ReadView(canonical_root))
