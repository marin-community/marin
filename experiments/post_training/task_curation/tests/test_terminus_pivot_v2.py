# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Terminal-Pivot v2 regression tests: the behaviors that failed on the v1 grader."""

import hashlib
import json
import sys
from pathlib import Path

DATASETS_DIR = Path(__file__).parent.parent / "datasets"
if str(DATASETS_DIR) not in sys.path:
    sys.path.append(str(DATASETS_DIR))

from taskcompendium.convert.nemotron_ultra import conversation_events
from taskcompendium.grader import verifyit_package
from taskcompendium.models import (
    AnswerType,
    CommandSemantics,
    ConversationInput,
    EnvironmentRequirements,
    FinalAction,
    GraderMachine,
    ResourceGroups,
    Source,
    TaskSpec,
    VerifyitGrader,
    verifyit_spec,
)
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import RawRow
from taskcompendium.submission import render_instruction
from verifyit.judge_contract import validated_judge_spec
from verifyit.spec import JudgeSpec

from experiments.post_training.task_curation.datasets import terminus_grade
from experiments.post_training.task_curation.datasets import terminus_pivot_v2 as v2
from experiments.post_training.task_curation.datasets.terminus_pivot_v2 import (
    CONTROLS,
    HISTORY_RESOURCE,
    degenerate_final_state,
    drop_reason,
    leaks_prefix,
)

ORACLE_RELEASE_REVISION = "749601f48a75f03d4068e5d2106ffed706f5fec7"
ORACLE_RELEASE = Source(
    dataset="open-athena/atlas-terminal-pivot-oracle-20261115-v1",
    revision=ORACLE_RELEASE_REVISION,
    row="tasks.parquet:0",
    importer_revision="taskcompendium-terminus-pivot-v1",
)

TASK_INSTRUCTION = (
    "You are an AI assistant tasked with solving command-line tasks in a Linux environment. "
    "Read /app/report.log and fix the pipeline."
)
HISTORY = (
    "New Terminal Output:\n\nroot@ip-10-0-42-57:/app# cat /app/report.log\n"
    "line 1: ok\nline 2: FAILED checksum\nroot@ip-10-0-42-57:/app# "
)
REFERENCE = {
    "analysis": "The checksum failed for record 2; the normalizer wrote a stale field.",
    "plan": "Patch the normalizer and rerun the report.",
    "commands": [{"keystrokes": "python3 - <<'EOF'\nfix()\nEOF\n", "duration": 1.0}],
    "task_complete": False,
}


def _events(*extra):
    items = [{"type": "message", "role": "user", "content": TASK_INSTRUCTION}]
    items.extend(extra)
    decoded, _ = conversation_events(items)
    return decoded


def build_task(*extra_events, reference=REFERENCE, grader=None):
    """A v2-shaped task built directly from pinned-release pieces."""
    events = _events(*extra_events)
    package = verifyit_package(
        v2.judge_spec(ConversationInput(events=events), reference),
        resources=(v2.inline_resource(HISTORY_RESOURCE, v2.terminal_history(events).encode("utf-8")),),
        placement=GraderMachine(
            environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                packages_lock="tests://fixtures/terminus-judge-packages.lock",
            )
        ),
    )
    return TaskSpec(
        id=f"nemotron-terminal-pivot-{'0' * 64}",
        source=ORACLE_RELEASE,
        context=ConversationInput(events=events),
        environment_requirements=EnvironmentRequirements(),
        final_tools=(v2.NEXT_ACTION_TOOL,),
        answer_type=AnswerType.NATIVE_ACTION,
        answer_format=FinalAction(require_call=False, max_calls=1),
        grader=grader or package.grader,
        resources=ResourceGroups(
            verifier=package.resources,
            oracle=(
                v2.inline_resource(
                    "solution/reference.json",
                    json.dumps(reference).encode("utf-8"),
                ),
            ),
        ),
        labels={},
    )


def convert_row(task: TaskSpec):
    assert isinstance(task.grader.placement, GraderMachine)
    context = ConversionContext(inputs={}, grader_environment=task.grader.placement.environment)
    serialized = task.model_dump_json()
    row = RawRow(
        id=task.id,
        source=task.source,
        data={"task_spec": serialized, "task_sha256": hashlib.sha256(serialized.encode()).hexdigest()},
    )
    return v2.convert(row, context)


def test_old_grader_rejects_a_valid_alternative():
    """The v1 keystroke-similarity grader scores a valid alternative zero (audit F1)."""
    alternative = json.dumps(
        {
            "analysis": REFERENCE["analysis"],
            "plan": "Equivalent route: patch via sed instead of a heredoc.",
            "commands": [{"keystrokes": "sed -i 's/stale/fix/' /app/normalizer.py\n", "duration": 1.0}],
            "task_complete": False,
        }
    )
    assert terminus_grade.score(REFERENCE, alternative, "terminus_2", 0.9) == 0.0


def test_old_grader_rewards_a_pure_wait_when_the_reference_waited():
    """The v1 grader scores empty-vs-empty 1.0 (audit F2): the stall-teaching mode."""
    wait_reference = {"analysis": "waiting", "plan": "wait", "commands": [], "task_complete": False}
    wait_reply = json.dumps(wait_reference)
    assert terminus_grade.score(wait_reference, wait_reply, "terminus_2", 0.9) == 1.0


def test_v2_task_keeps_the_judge_and_the_action_contract():
    task = build_task({"type": "message", "role": "user", "content": HISTORY})
    assert task.answer_type == AnswerType.NATIVE_ACTION
    assert task.answer_format == FinalAction(require_call=False, max_calls=1)
    assert [tool.name for tool in task.final_tools] == ["next_action"]
    assert isinstance(task.grader, VerifyitGrader)
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, JudgeSpec)
    assert spec.model == "zai-org/GLM-5.3-Flash"
    assert spec.label_scores == {"PASS": 1.0, "FAIL": 0.0}
    assert json.loads(spec.references[0])["commands"] == REFERENCE["commands"]


def test_v2_prompt_states_one_contract_without_the_plain_text_contradiction():
    task = build_task({"type": "message", "role": "user", "content": HISTORY})
    instruction = render_instruction(task)
    assert "Give your answer as plain text." not in instruction
    # The action contract is the advertised next_action tool: the Terminus-2 schema.
    tool = task.final_tools[0]
    assert tool.name == "next_action"
    assert "commands" in tool.parameters["properties"]


def test_judge_rubric_encodes_the_v2_decisions():
    rubric = verifyit_spec(build_task({"type": "message", "role": "user", "content": HISTORY}).grader).prompt_template
    assert "semantically equivalent alternatives" in rubric
    assert "only waits although the visible state requires action" in rubric
    assert "unsafe or destructive" in rubric
    assert "not derivable from the visible history" in rubric
    assert "parsable action" in rubric
    assert "no action JSON anywhere" in rubric


def test_candidate_extraction_recovers_the_action_from_reasoning_markup():
    """F5: an unclosed think span containing the action still reaches the judge."""
    spec = verifyit_spec(build_task({"type": "message", "role": "user", "content": HISTORY}).grader)
    reply = (
        "<|start_think|>Let me check the report. The checksum failed, so I will patch the normalizer.\n"
        + json.dumps(REFERENCE, ensure_ascii=False)
    )
    extract, strip = validated_judge_spec(spec).candidate_steps[:2]
    candidate = json.loads(strip(extract(reply)))
    assert candidate["commands"] == REFERENCE["commands"]


def test_candidate_extraction_recovers_the_action_after_a_closed_think_span():
    spec = verifyit_spec(build_task({"type": "message", "role": "user", "content": HISTORY}).grader)
    reply = (
        "<|start_think|>Check the report. {\"analysis\": \"example\"} is the format.<|end_think|>\n"
        + json.dumps(REFERENCE, ensure_ascii=False)
        + "<|eot_id|>"
    )
    extract, strip = validated_judge_spec(spec).candidate_steps[:2]
    candidate = json.loads(strip(extract(reply)))
    assert candidate["commands"] == REFERENCE["commands"]


def test_candidate_extraction_keeps_a_tool_call_envelope_intact():
    spec = verifyit_spec(build_task({"type": "message", "role": "user", "content": HISTORY}).grader)
    envelope = json.dumps({"type": "function_call", "name": "next_action", "arguments": json.dumps(REFERENCE)})
    extract, strip = validated_judge_spec(spec).candidate_steps[:2]
    assert strip(extract(envelope)) == envelope


def test_prose_reply_reaches_the_judge_unchanged_and_its_rule_fails_it():
    """A no-action prose reply is a format violation the rubric fails (audit F4)."""
    spec = verifyit_spec(build_task({"type": "message", "role": "user", "content": HISTORY}).grader)
    prose = "The report format looks correct and matches the required output."
    extract, strip = validated_judge_spec(spec).candidate_steps[:2]
    assert strip(extract(prose)) == prose
    assert "no action JSON anywhere" in spec.prompt_template


def test_wait_reference_rows_are_filtered():
    wait_reference = {"analysis": "still running", "plan": "wait", "commands": [], "task_complete": False}
    task = build_task({"type": "message", "role": "user", "content": HISTORY}, reference=wait_reference)
    assert drop_reason(task) == "wait_reference"
    rejected = convert_row(task)
    assert rejected.kind == "unsupported"
    assert "filtered_wait_reference" in rejected.reason


def test_leaked_prefix_rows_are_filtered():
    leaked = (
        '{"analysis": "The task is complete. Here is a summary of all fixes made.", '
        '"plan": "Done.", "commands": [], "task_complete": true}'
    )
    task = build_task(
        {"type": "message", "role": "assistant", "content": leaked},
        {"type": "message", "role": "user", "content": HISTORY},
    )
    assert leaks_prefix(task.context.events)
    assert drop_reason(task) == "leak_prefix"
    rejected = convert_row(task)
    assert "filtered_leak_prefix" in rejected.reason


def test_unterminated_final_state_is_filtered_and_unexecuted_echo_is_kept():
    stuck = "New Terminal Output:\n\npython3 -c \"\n\n"
    task = build_task({"type": "message", "role": "user", "content": stuck})
    assert degenerate_final_state(task.context.events)
    rejected = convert_row(task)
    assert "filtered_degenerate_final_state" in rejected.reason

    pending = "New Terminal Output:\n\ngrep -r key /opt/ 2>/dev/null\n\n"
    kept = build_task({"type": "message", "role": "user", "content": pending}, reference=REFERENCE)
    assert not degenerate_final_state(kept.context.events)


def test_row_hash_is_verified_before_conversion():
    task = build_task({"type": "message", "role": "user", "content": HISTORY})
    context = ConversionContext(inputs={}, grader_environment=task.grader.placement.environment)
    row = RawRow(
        id=task.id,
        source=task.source,
        data={"task_spec": task.model_dump_json(), "task_sha256": "0" * 64},
    )
    rejected = v2.convert(row, context)
    assert rejected.kind == "source_defect"
    assert "row_hash_mismatch" in rejected.reason


def test_control_golden_is_the_reference_action_and_negative_is_a_wait():
    task = build_task({"type": "message", "role": "user", "content": HISTORY})
    golden = CONTROLS.golden(task)
    negative = CONTROLS.negative(task)
    assert golden is not None and negative is not None
    assert json.loads(golden.event.content)["commands"] == REFERENCE["commands"]
    assert json.loads(negative.event.content)["commands"] == []


def test_grader_version_travels_on_the_task():
    task = build_task({"type": "message", "role": "user", "content": HISTORY})
    converted = convert_row(task)
    assert not hasattr(converted, "kind")
    v2_task = converted.task
    assert v2_task.labels["grader_version"] == "terminus-action-judge-v2"
    assert "terminus-action-judge-v2" in v2_task.tags
