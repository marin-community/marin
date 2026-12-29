# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for QcPanelJudge evidence-packet construction (grader_config + truncation policy)."""

import json
from collections.abc import Mapping
from typing import Any

import pytest
from finestore.rl.curation import Verdict
from taskcompendium.pipeline.assessment_review import TOOL_NAME

from experiments.post_training.atlas_v2.adapters.llm_judges import (
    DEFAULT_MAX_PROMPT_CHARS,
    QcPanelJudge,
    build_qc_packet,
)
from experiments.post_training.atlas_v2.models import GraderType, TaskSpec


def _make_task(*, task_id: str, prompt: str, grader_config: dict[str, Any]) -> TaskSpec:
    return TaskSpec(
        task_id=task_id,
        prompt=prompt,
        reference_solution="<|start_think|>Check workspace.<|end_think|>",
        grader_type=GraderType.RULE_BASED,
        grader_config=grader_config,
        intended_use="eval",
        has_golden_control=True,
        metadata={"source_id": "Marin:thoughtcrime"},
    )


def test_build_qc_packet_includes_grader_config_and_untruncated_long_prompt() -> None:
    grader_cfg = {
        "recipe_name": "thoughtcrime",
        "taskcompendium_spec": {
            "grader": {"kind": "verifyit", "mode": "reasoning_markup"},
            "answer_format": {"kind": "final_action", "require_call": False},
        },
    }
    long_prompt = "x" * 120_000  # > old 48k cap, well inside 256k-token budget
    packet = build_qc_packet(_make_task(task_id="tc-1", prompt=long_prompt, grader_config=grader_cfg))

    assert packet["omissions"] == []
    payload = json.loads(packet["packet_json"])["task"]
    assert payload["prompt"] == long_prompt
    assert payload["grader_config"]["taskcompendium_spec"]["grader"]["mode"] == "reasoning_markup"
    assert payload["grader_config"]["taskcompendium_spec"]["answer_format"]["kind"] == "final_action"


def test_qc_panel_judge_truncation_records_omissions_and_instructs_unknown_never_bad() -> None:
    captured_bodies: list[Mapping[str, Any]] = []

    class _CaptureChatClient:
        priority = "bulk"

        def complete(self, body: Mapping[str, Any]) -> dict[str, Any]:
            captured_bodies.append(body)
            user_msg = json.loads(body["messages"][1]["content"])
            tid = user_msg["task_id"]
            verdict = Verdict.UNKNOWN.value if user_msg["omissions"] else Verdict.GOOD.value
            return {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": TOOL_NAME,
                                        "arguments": json.dumps(
                                            {
                                                "task_id": tid,
                                                "verdict": verdict,
                                                "explanation": "Target may lie in omitted middle span.",
                                                "evidence_ids": ["task"],
                                            }
                                        ),
                                    },
                                }
                            ],
                        },
                    }
                ]
            }

    oversized_prompt = "A" * (DEFAULT_MAX_PROMPT_CHARS + 50_000)
    tasks = [
        _make_task(task_id="ok-1", prompt="short prompt", grader_config={"grader": {"mode": "mrcr"}}),
        _make_task(task_id="mrcr-1", prompt=oversized_prompt, grader_config={"grader": {"mode": "mrcr"}}),
    ]
    judge = QcPanelJudge(_CaptureChatClient(), model_id="Qwen/Qwen3.6-35B-A3B")
    result = judge.review_panel(tasks)

    assert len(captured_bodies) == 2
    system_prompt = captured_bodies[1]["messages"][0]["content"]
    assert "NEVER a defect" in system_prompt
    assert "verdict='unknown'" in system_prompt

    user_payload = json.loads(captured_bodies[1]["messages"][1]["content"])
    assert len(user_payload["omissions"]) == 1
    assert user_payload["omissions"][0]["field"] == "prompt"
    assert "...[truncated middle]..." in user_payload["evidence"]["task"]["prompt"]
    assert user_payload["evidence"]["task"]["grader_config"] == {"grader": {"mode": "mrcr"}}
    by_id = {row["task_id"]: row for row in result.rows}
    assert by_id["mrcr-1"]["verdict"] == Verdict.UNKNOWN.value
    assert result.defective_task_ids == []


def test_qc_panel_judge_includes_grader_scope_rule_for_format_only_graders() -> None:
    captured_bodies: list[Mapping[str, Any]] = []

    class _CaptureChatClient:
        priority = "bulk"

        def complete(self, body: Mapping[str, Any]) -> dict[str, Any]:
            captured_bodies.append(body)
            user_msg = json.loads(body["messages"][1]["content"])
            return {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": TOOL_NAME,
                                        "arguments": json.dumps(
                                            {
                                                "task_id": user_msg["task_id"],
                                                "verdict": Verdict.GOOD.value,
                                                "explanation": "Format-only reasoning_markup grader is valid.",
                                                "evidence_ids": ["task"],
                                            }
                                        ),
                                    },
                                }
                            ],
                        },
                    }
                ]
            }

    task = _make_task(
        task_id="thoughtcrime-1",
        prompt="Analyze data files in /workspace/ to compute hypermethylation ratio.",
        grader_config={
            "recipe_name": "thoughtcrime",
            "taskcompendium_spec": {"grader": {"kind": "verifyit", "mode": "reasoning_markup"}},
        },
    )
    judge = QcPanelJudge(_CaptureChatClient(), model_id="Qwen/Qwen3.6-35B-A3B")
    result = judge.review_panel([task])

    assert len(captured_bodies) == 1
    system_prompt = captured_bodies[0]["messages"][0]["content"]
    assert "Grader-scope rule:" in system_prompt
    assert "reasoning_markup" in system_prompt
    assert "NOT defects for a format-only grader" in system_prompt
    assert result.defective_task_ids == []


def test_qc_panel_judge_allows_high_unknown_verdict_share_when_unavailable_within_tolerance() -> None:
    """QC never blocks on uncertain ('unknown') verdicts; only >5% unavailable reviews fail."""

    class _MixedUnknownClient:
        priority = "bulk"

        def complete(self, body: Mapping[str, Any]) -> dict[str, Any]:
            user_msg = json.loads(body["messages"][1]["content"])
            tid = user_msg["task_id"]
            # 40% unknown verdicts, 10% bad, 50% good; 0% unavailable.
            idx = int(tid.split("-")[1])
            if idx < 4:
                verdict = Verdict.UNKNOWN.value
            elif idx == 4:
                verdict = Verdict.BAD.value
            else:
                verdict = Verdict.GOOD.value
            return {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": TOOL_NAME,
                                        "arguments": json.dumps(
                                            {
                                                "task_id": tid,
                                                "verdict": verdict,
                                                "explanation": f"Verdict {verdict}.",
                                                "evidence_ids": ["task"],
                                            }
                                        ),
                                    },
                                }
                            ],
                        },
                    }
                ]
            }

    tasks = [_make_task(task_id=f"t-{i}", prompt=f"Task {i}", grader_config={}) for i in range(10)]
    judge = QcPanelJudge(_MixedUnknownClient(), model_id="Qwen/Qwen3.6-35B-A3B")
    result = judge.review_panel(tasks)

    assert result.unavailable_count == 0
    assert result.uncertain_count == 4
    assert result.verdict == "SOME_ISSUES"  # 1 bad / 6 non-unknown = 16.7%
    assert result.defective_task_ids == ["t-4"]


def test_qc_panel_judge_fails_when_unavailable_share_exceeds_tolerance() -> None:
    """Unanswered assessments above the 5% tolerance abort the panel with no verdict."""

    class _PartiallyUnavailableClient:
        priority = "bulk"

        def complete(self, body: Mapping[str, Any]) -> dict[str, Any]:
            tid = json.loads(body["messages"][1]["content"])["task_id"]
            if tid in {"t-1", "t-2"}:
                return {"choices": []}
            return {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": TOOL_NAME,
                                        "arguments": json.dumps(
                                            {
                                                "task_id": tid,
                                                "verdict": Verdict.GOOD.value,
                                                "explanation": "Answerable and unambiguous.",
                                                "evidence_ids": ["task"],
                                            }
                                        ),
                                    },
                                }
                            ],
                        },
                    }
                ]
            }

    tasks = [_make_task(task_id=f"t-{i}", prompt=f"Task {i}", grader_config={}) for i in range(20)]
    judge = QcPanelJudge(_PartiallyUnavailableClient(), model_id="Qwen/Qwen3.6-35B-A3B")

    with pytest.raises(ValueError, match="unavailable tolerance"):
        judge.review_panel(tasks)
