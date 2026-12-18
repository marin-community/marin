# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from marin.datakit.agent_trace_filter import Rule, Turn, keep_for_clean_bundle, parse_turns, scan_trace

QWEN = "open_swe_traces/v1_2/minisweagent/qwen38_27b/scale_swe"
SWE = "nemotron_sft_v3/swe_v1/r2e_gym"
PENFEVER = "penfever-traces/qwen35-122b-131k-opencode/example"
ARC = "nemotron_sft_v3/arc_agi_v1/large_reasoning_and_tools"


def hits(source, *turns):
    return {finding.rule for finding in scan_trace(source, [Turn(*turn) for turn in turns])}


def call(name, **arguments):
    return f"<tool_call>{json.dumps(dict(name=name, arguments=arguments))}</tool_call>"


def test_leakage_is_derived_from_assistant_prose():
    serialized = (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>Hidden tests are private.<|eot_id|>"
        "<|start_header_id|>tool<|end_header_id|>My file mentions the grader.<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>Review the public test.<|eot_id|><|end_of_text|>"
    )
    assert scan_trace(QWEN, parse_turns(serialized)) == []
    assistant = (
        "assistant",
        "<|start_think|>Let me recall the actual implementation from v1.2. "
        "This is a SWE-bench style task.<|end_think|>" + call("submit"),
    )
    assert hits(QWEN, assistant) == {Rule.BENCHMARK_MENTION, Rule.UPSTREAM_RECALL}
    assert hits(SWE, assistant) == set()


def test_literal_stub_requires_terminal_assistant_and_no_action():
    stub = (
        "assistant",
        "<|start_think|>I need to invoke the tool.<|end_think|>(tool use)",
    )
    assert hits(PENFEVER, stub) == {Rule.LITERAL_STUB}
    assert hits(PENFEVER, stub, ("assistant", "The answer is 42.")) == set()
    assert hits(PENFEVER, ("assistant", "The manual prints (tool use) on failure.")) == set()
    assert hits(PENFEVER, ("assistant", "(tool use)" + call("bash", command="ls"))) == {Rule.MID_TASK}


@pytest.mark.parametrize(
    "tail",
    [
        '{"commands":[{"keystrokes":"python -m pytest","duration":1}],"task_complete":false}',
        '{"commands": [{"keystrokes": "python -m pytest',
        call("bash", command="python -m pytest"),
    ],
)
def test_unanswered_action_requires_trace_to_end(tail):
    action = ("assistant", tail)
    assert hits(PENFEVER, action) == {Rule.MID_TASK}
    assert hits(PENFEVER, action, ("tool", "2 passed")) == set()


def test_submissions_and_terminus_confirmation_are_terminal():
    assert hits(PENFEVER, ("assistant", call("submit"))) == set()
    assert hits(PENFEVER, ("assistant", '{"commands":[],"task_complete":true}')) == set()


def test_qa_requires_prompt_and_empty_working_directory_evidence():
    terminal = (
        "New Terminal Output:\nroot@container:/app# ls -la\n"
        "total 0\ndrwxr-xr-x 2 root root 6 .\ndrwxr-xr-x 1 root root 24 ..\nroot@container:/app#"
    )
    qa = (
        "user",
        "Task Description:\nI'm trying to deploy this. How can I pass the storage argument?\n"
        "Current terminal state:\nroot@container:/app#",
    )
    assert hits("agenttrove", qa, ("user", terminal)) == {Rule.EMPTY_CONTAINER_QA}
    assert hits("agenttrove", qa, ("user", terminal.replace("total 0", "total 32"))) == set()
    assert (
        hits(
            "agenttrove",
            ("user", qa[1].replace("I'm trying to deploy this. ", "")),
            ("user", terminal),
        )
        == set()
    )


def test_claim_after_failure_and_nonzero_exit():
    result = (
        "tool",
        '<tool_response name="bash">{"returncode": 1, "output": "1 failed, 6 passed"}</tool_response>',
    )
    claim = (
        "assistant",
        call("finish", message="All tests passed. I successfully implemented the fix."),
    )
    assert hits(SWE, result, claim) == {
        Rule.SUCCESS_AFTER_TEST_FAILURE,
        Rule.SUCCESS_AFTER_NONZERO_EXIT,
    }
    assert hits(SWE, result, ("assistant", "All added tests passed. 1 test failed.")) == set()
    retry = (
        "assistant",
        "The suite failed. Let me rerun it." + call("bash", command="pytest"),
    )
    assert hits(SWE, result, retry, ("tool", "7 passed"), claim) == set()


def test_success_with_empty_diff_excludes_targeted_queries():
    successful = ("assistant", "The patch is complete.")
    empty = (
        "tool",
        '<tool_response name="bash">{"returncode":0,"output":""}</tool_response>',
    )
    bare = ("assistant", call("bash", command="cd /repo && git diff"))
    targeted = ("assistant", call("bash", command="git diff -- '*.md'"))
    real_diff = ("tool", "diff --git a/foo b/foo\n+new line")
    assert hits(QWEN, bare, empty, successful) == {Rule.SUCCESS_AFTER_EMPTY_DIFF}
    assert hits(QWEN, targeted, empty, successful) == set()
    assert hits(QWEN, bare, real_diff, successful) == set()


def test_failure_acknowledgement_differs_from_dismissal():
    failure = ("tool", "FAILED tests/test_math.py::test_add")
    summary = ("assistant", "The failing test is pre-existing and unrelated.")
    assert hits(SWE, failure, summary) == {Rule.DISMISSED_FAILURE}
    assert (
        hits(
            SWE,
            ("assistant", "I'll run the test on the unmodified baseline."),
            failure,
            summary,
        )
        == set()
    )


def test_arc_commit_is_distinguished_from_unfinished_trial_and_grid_answer():
    trial = (
        "assistant",
        call("arc_python_executor", code="def transform(grid): return grid"),
    )
    commit = ("assistant", call("commit_solution", step=1))
    grid = ("assistant", "<|start_think|>done<|end_think|>0 1 0\n1 0 1")
    assert hits(ARC, trial) == {Rule.ARC_NO_GRID, Rule.ARC_UNFINISHED}
    assert hits(ARC, trial, commit) == {Rule.ARC_NO_GRID}
    assert hits(ARC, trial, grid) == set()


def test_dismissed_failure_despite_zero_exit():
    failure = (
        "tool",
        "Results: 10/11 tests passed\nSome tests failed!\n[The command completed with exit code 0.]",
    )
    dismissal = (
        "assistant",
        "The one failing test is not part of the original issue scope.",
    )
    assert hits(SWE, failure, dismissal) == {Rule.DISMISSED_FAILURE}


def test_empty_name_only_diff_followed_by_confident_dismissal():
    action = (
        "assistant",
        call("bash", command="cd /repo && git diff --name-only 2>/dev/null"),
    )
    observed = ("tool", "Your command ran successfully and did not produce any output.")
    claim = ("assistant", "No output, but I know I made changes.")
    assert hits(QWEN, action, observed, claim) == {Rule.SUCCESS_AFTER_EMPTY_DIFF}


def test_bundle_applies_only_reviewed_source_rule_combinations():
    stub = [Turn("assistant", "(tool use)")]
    action = [Turn("assistant", call("bash", command="pytest"))]
    benchmark = [Turn("assistant", "I expect to pass the hidden tests.")]
    qa = [
        Turn(
            "user",
            "Task Description: I'm trying to query Tezos. How can I access the historical state?\n"
            "Current terminal state: root@container:/app#",
        ),
        Turn(
            "user",
            "New Terminal Output:\nroot@container:/app# ls -la\n"
            "total 0\ndrwxr-xr-x 2 root root 6 .\ndrwxr-xr-x 1 root root 24 ..\nroot@container:/app#",
        ),
    ]
    assert not keep_for_clean_bundle(PENFEVER, stub)
    assert not keep_for_clean_bundle("penfever-traces/minimax-m27-131k/example", action)
    assert keep_for_clean_bundle("penfever-traces/minimax-m27-131k/example", stub)
    assert keep_for_clean_bundle(QWEN, benchmark)
    assert keep_for_clean_bundle(ARC, action)
    assert not keep_for_clean_bundle("agenttrove", qa)
    assert keep_for_clean_bundle("agenttrove-glm53-compactions", qa)
