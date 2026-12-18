# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Capture the Nemotron Ultra graders' rewards and verifier specs before the verifyit fold.

Run against the pre-fold checkout, with the local grader image built (see
``tests/local_grader.py``)::

    uv run python -m experiments.post_training.task_curation.scripts.capture_ultra_grading_golden

Writes ``tests/fixtures/nemotron_ultra/grading_golden.json``. The replayed fixture proves that
folding the grading into verifyit kept every component's verdict: the rewards come from the
pre-fold script graders, and the specs prove the judge and math contracts are byte-identical.
The Lean entries are the pre-fold lean-image assertions, because that image is not built here;
``scripts`` records where each entry came from.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from taskcompendium.convert.code import CODE_GRADER_MEMORY_MB
from taskcompendium.grading_result import Outcome
from taskcompendium.models import AssistantToolCalls, ConversationToolCall, TaskSpec, TextMessage, verifyit_spec
from taskcompendium.pipeline.models import Reply
from verifyit.spec import render_spec

from experiments.post_training.task_curation.datasets.nemotron_ultra.components import pipeline_name
from experiments.post_training.task_curation.datasets.nemotron_ultra.graders import rdkit_golden
from experiments.post_training.task_curation.tests.conversion import converted_task
from experiments.post_training.task_curation.tests.local_grader import grade, local_grader_machines
from experiments.post_training.task_curation.tests.ultra_rows import COMPONENT_ROWS, RECIPES

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/nemotron_ultra/grading_golden.json"

STRUCTURED_TOOL = "ultra_v3_agentic_rl_step73_structured_outputs_v2"
STDIN_BUFFER_SUM = "```python\nimport sys\na, b = map(int, sys.stdin.buffer.read().split())\nprint(a + b)\n```"
SCHEDULE = '[{"event_id": 0, "start_time": "10:30", "duration": 30}]'
EARLY_SCHEDULE = '[{"event_id": 0, "start_time": "09:00", "duration": 30}]'
BULLETS = "- apple\n- pear\n- plum"


def reply(content: str) -> Reply:
    return Reply(TextMessage(role="assistant", content=content))


def report_call(count: object) -> Reply:
    return Reply(
        AssistantToolCalls(calls=(ConversationToolCall(call_id="1", name="report", arguments={"count": count}),))
    )


def task(path: str, lock: Path) -> TaskSpec:
    blend = "mopd" if path == STRUCTURED_TOOL else "rlvr2"
    converted = converted_task(RECIPES[pipeline_name(blend, path)], COMPONENT_ROWS[path])
    # The conversion fixtures name a stand-in lock; the local grader image was built from this one,
    # so point the grading placement at it. The image supplies the packages either way.
    placement = getattr(converted.grader, "placement", None)
    if placement is None:
        return converted
    environment = placement.environment.model_copy(update={"packages_lock": str(lock)})
    return converted.model_copy(
        update={
            "grader": converted.grader.model_copy(
                update={"placement": placement.model_copy(update={"environment": environment})}
            )
        }
    )


def lean_rows() -> list[dict[str, Any]]:
    """The pre-fold Lean assertions from ``test_nemotron_ultra_grading.py``, which needs its own image."""
    assertions = (("```lean4\nby trivial\n```", 1.0), ("```lean4\nby no_such_tactic\n```", 0.0))
    return [
        {
            "component": "ultra_sft_step3200_lean",
            "reply": content,
            "status": Outcome.GRADED.value,
            "reward": reward,
            "source": (
                "test_nemotron_ultra_grading.py::test_lean_grader_compiles_the_proof_and_rejects_invalid_or_incomplete_proofs"
            ),
        }
        for content, reward in assertions
    ]


def rdkit_rows(lock: Path) -> list[dict[str, Any]]:
    graded = task("ultra_sft_step3200_rdkit", lock)
    golden = rdkit_golden(graded)
    assert isinstance(golden.event, TextMessage)
    wrong = golden.event.content.replace("\\boxed{", "\\boxed{9").replace("((", "((9")
    return [
        {"component": "ultra_sft_step3200_rdkit", "reply": golden.event.content, "expected": 1.0},
        {"component": "ultra_sft_step3200_rdkit", "reply": wrong, "expected": 0.0},
    ]


REPLY_MATRIX: dict[str, list[Reply]] = {
    "ultra_sft_step3200_calendar_v2": [
        reply(f"<think>Plan.</think>{SCHEDULE}"),
        reply(EARLY_SCHEDULE),
        reply("I cannot schedule that."),
    ],
    "ultra_sft_step3200_ds2_freeform": [reply(BULLETS), reply("apple, pear and plum"), reply("")],
    "ultra_sft_step3200_stem_mcqa": [reply("\\boxed{B}"), reply("\\boxed{A}"), reply("Answer: B"), reply("")],
    "ultra_sft_step3200_comp_coding": [
        reply(STDIN_BUFFER_SUM),
        reply("```python\nprint(0)\n```"),
        reply("I cannot write that program."),
    ],
    "ultra_sft_step3200_structured_outputs_v2": [
        reply('{"count": 3}'),
        reply('```json\n{"count": 3}\n```'),
        reply('{"count": "three"}'),
        reply(""),
    ],
    STRUCTURED_TOOL: [report_call(3), report_call("three")],
    "ultra_sft_step3200_reasoning_gym": [
        reply("x = 50 - 8, so <answer>42</answer>"),
        reply("Work through the grid.\n\n## Answer\n\n**The result is 42.**\n\n---\nExtra notes."),
        reply("<answer>58</answer>"),
        reply("I need to find the prime factorization."),
    ],
}

JUDGE_AND_MATH = (
    "ultra_sft_step3200_abstention",
    "ultra_sft_step3200_instruction_following",
    "ultra_sft_step3200_jailbreak",
    "ultra_sft_step3200_math_cot",
    "ultra_sft_step3200_math_tir",
    "ultra_sft_step3200_multichallenge_len40k",
    "ultra_sft_step3200_tau_pivot",
    "ultra_sft_step3200_toolcall_schema",
    "language_mixing_hs3_ultra_genrm_fmt",
)


def captured_rewards(machines, lock: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path, replies in REPLY_MATRIX.items():
        graded = task(path, lock)
        for submission in replies:
            result = grade(graded, submission, machines, CODE_GRADER_MEMORY_MB)
            assert isinstance(submission.event, TextMessage | AssistantToolCalls)
            content = submission.event.content if isinstance(submission.event, TextMessage) else ""
            rows.append(
                {
                    "component": path,
                    "reply": content,
                    "tool_call": (
                        None
                        if isinstance(submission.event, TextMessage)
                        else [call.model_dump(mode="json") for call in submission.event.calls]
                    ),
                    "status": result.status.value,
                    "reward": result.reward,
                }
            )
    for row in rdkit_rows(lock):
        result = grade(task(row["component"], lock), reply(row["reply"]), machines, CODE_GRADER_MEMORY_MB)
        rows.append(
            {
                "component": row["component"],
                "reply": row["reply"],
                "tool_call": None,
                "status": result.status.value,
                "reward": result.reward,
                "expected": row["expected"],
            }
        )
    rows.extend(lean_rows())
    return rows


def captured_specs(lock: Path) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for path in JUDGE_AND_MATH:
        grader = task(path, lock).grader
        spec = verifyit_spec(grader)
        specs.append({"component": path, "mode": spec.__class__.__name__, "spec": render_spec(spec)})
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True, help="requirements.lock of the local grader image")
    args = parser.parse_args()
    machines = local_grader_machines()
    rewards = captured_rewards(machines, args.lock)
    payload = {"rewards": rewards, "specs": captured_specs(args.lock)}
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"wrote {FIXTURE} with {len(payload['rewards'])} reward entries")


if __name__ == "__main__":
    main()
