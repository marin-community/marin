# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One recorded rollout converts to Harmony and renders through Mochi's tool-calling template."""

from experiments.mathtir_teacher_rollouts import convert, records

TOOL = {
    "type": "function",
    "function": {
        "name": "stateful_python_code_exec",
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}}},
    },
}


def rollout() -> records.RolloutRecord:
    return records.RolloutRecord(
        task_id="demo",
        task_sha256="sha",
        task_index=0,
        source_dataset="source",
        source_revision="revision",
        attempt=3,
        try_index=1,
        rollout_id="rollout",
        status=records.KEPT_GRADED,
        stop_reason="stop",
        conversations=[
            {
                "messages": [
                    {"role": "user", "content": "Compute 17*23 and answer in \\boxed{}."},
                    {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "I should use the python tool.",
                        "tool_calls": [
                            {
                                "id": "call_0",
                                "type": "function",
                                "function": {"name": "stateful_python_code_exec", "arguments": '{"code": "17*23"}'},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_0", "content": "391"},
                    {
                        "role": "assistant",
                        "content": "The product is 391.\n\\boxed{391}",
                        "reasoning_content": "The tool returned 391.",
                    },
                ],
                "steps": [{"message_index": 1, "metadata": {}}, {"message_index": 3, "metadata": {}}],
            }
        ],
        tool_definitions=[TOOL],
        turns=2,
        tool_calls=1,
        finish_reasons=["tool_calls", "stop"],
        prompt_tokens=10,
        completion_tokens=20,
        grade_status="graded",
        grade_reward=1.0,
        grade_error=None,
        grade_diagnostics={},
        grade_source="task_grading",
        failure=None,
        metrics={},
        sampling={},
        server={},
        started_at="",
        duration_seconds=1.0,
        job_id="job",
        commit="commit",
    )


def test_conversion_splits_thinking_from_the_answer():
    document = convert.chat_row(rollout())
    shapes = [
        (str(message["role"].value), message.get("channel"), message.get("recipient"))
        for message in document["messages"]
    ]
    assert shapes == [
        ("user", None, None),
        ("assistant", "analysis", None),
        ("assistant", "commentary", "functions.stateful_python_code_exec"),
        ("tool", "commentary", "assistant"),
        ("assistant", "analysis", None),
        ("assistant", "final", None),
    ]
    assert document["outcome"] == "solved"


def test_mochi_template_renders_thinking_and_the_tool_exchange():
    check = convert.render_check(rollout())
    rendered = check.pop("rendered")
    assert check | {"rendered": None} == {
        "task_id": "demo",
        "attempt": 3,
        "chars": len(rendered),
        "reasoning": True,
        "tool_call": True,
        "tool_response": True,
        "rendered": None,
    }
    assert "<|start_think|>I should use the python tool.<|end_think|>" in rendered
    assert '<tool_call>\n{"name": "stateful_python_code_exec", "arguments": {"code":"17*23"}}\n</tool_call>' in rendered
    assert '<tool_response name="stateful_python_code_exec">391</tool_response>' in rendered
    assert "\\boxed{391}" in rendered
