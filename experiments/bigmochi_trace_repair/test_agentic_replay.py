# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from types import SimpleNamespace

import pytest
from rolloutengine.test_support import arithmetic_task
from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import EnvironmentRequirements, GraderMachine, ScriptGrader

from experiments.bigmochi_trace_repair import agentic, block1, block1_agentic, common, deepseek_continue, quality
from experiments.bigmochi_trace_repair import repair as pivot_repair
from experiments.bigmochi_trace_repair.repair import Cut


def observation(command, archived, observed, *, recorded_exit=0, replayed_exit=0, turn=1):
    return (
        {"role": "tool", "content": json.dumps({"exit_code": recorded_exit, "stdout": archived})},
        {
            "turn": turn,
            "arguments": {"command": command},
            "replayed": json.dumps({"exit_code": replayed_exit, "stdout": observed}),
        },
    )


@pytest.mark.parametrize(
    ("command", "before", "after", "same"),
    [
        ("find /app", "/app\n/app/a\n/app/b\n", "/app\n/app/b\n/app/a\n", True),
        ("find /app", "/app\n/app/a\n/app/b\n", "/app\n/app/b\n", False),
        ("python report.py", "Stats: {'a': {1, 2}, 'b': [3, 4]}\n", "Stats: {'b': [3, 4], 'a': {2, 1}}\n", True),
        ("python report.py", "Stats: {'a': [1, 2]}\n", "Stats: {'a': [2, 1]}\n", False),
        (
            "ls -li /app",
            "10 drwx------ 2 root root 4096 Dec 9 15:30 .\n",
            "30 drwx------ 3 root root 200 Jan  8 10:00 .\n",
            True,
        ),
        ("valgrind ./runner", "==100== started\n", "==201== started\n", True),
        ("cat /app/report", "real 0m1.1s\n", "real 0m2.2s\n", False),
    ],
)
def test_replay_normalization_preserves_content(command, before, after, same):
    assert agentic.harmless_output_difference(before, after, command) is same


def test_replay_checks_exit_codes_only_when_recorded():
    first, first_step = observation("make", "done\n", "done\n", recorded_exit=None)
    second, second_step = observation("make", "done\n", "done\n", replayed_exit=2, turn=4)
    result = agentic.compare_replay([first, second], 2, {"steps": [first_step, second_step]})
    assert [(item["field"], item["turn"]) for item in result["mismatches"]] == [("exit_code", 4)]


def test_later_complete_file_read_can_resolve_listing_metadata_only():
    listing, listing_step = observation(
        "ls -l /app/report",
        "-rw-r--r-- 1 root root 123 Dec 15 10:30 /app/report\n",
        "-rw-r--r-- 1 root root 100 Dec 16 10:30 /app/report\n",
    )
    cat, cat_step = observation("cat report", "original\n", "original\n", turn=4)
    result = agentic.compare_replay([listing, cat], 2, {"steps": [listing_step, cat_step]}, workdir="/app")
    assert result["mismatches"] == []
    assert result["normalized"][0]["verified_by"][0]["path"] == "/app/report"
    changed, changed_step = observation("cat report", "original\n", "changed\n", turn=4)
    result = agentic.compare_replay([listing, changed], 2, {"steps": [listing_step, changed_step]}, workdir="/app")
    assert result["mismatch_count"] == 2


def test_agentic_length_stop_retries_the_same_turn_with_a_larger_budget(monkeypatch):
    requested = []

    def complete(endpoint, messages, prefill, **kwargs):
        requested.append((list(messages), prefill, kwargs["max_tokens"]))
        if len(requested) == 1:
            raise deepseek_continue.UnclosedContinuation("length", kwargs["max_tokens"], 1.0)
        return deepseek_continue.Continuation(
            "I checked the requested file and confirmed the expected data.", "Completed.", "stop", (), 0, 20, 15
        )

    monkeypatch.setattr(deepseek_continue, "complete", complete)
    monkeypatch.setattr(deepseek_continue, "parse_tool_answer", lambda text, _model: {"content": text})
    monkeypatch.setattr(agentic, "tool_schema", lambda task: [])
    history = [{"role": "user", "content": "Summarize the local report."}]
    result = asyncio.run(
        agentic.continue_agent(
            common.Endpoint("http://model.invalid", "repair"),
            SimpleNamespace(final_tools=()),
            None,
            history,
            1,
            "I should inspect the requested report. ",
            None,
            "taskforge",
            budget=agentic.ContinuationBudget(2, 10),
        )
    )
    assert [tokens for _, _, tokens in requested] == [16_384, 65_536]
    assert requested[0][:2] == requested[1][:2]
    assert requested[0][0] == history
    assert history == [{"role": "user", "content": "Summarize the local report."}]
    assert result["finish_reason"] == "stop"
    assert result["turns"][0]["length_fallback"] is True


@pytest.mark.parametrize("enough", [False, True])
def test_multi_turn_reasoning_budget_counts_work_after_tool_observation(monkeypatch, enough):
    answer_reasoning = (
        "The report shows two totals in separate sections. I can trace the mismatch to the quantity field, which "
        "is parsed as a string on the second row. I should convert it at the input boundary so the totals use "
        "the same numeric representation. The first case gives me a control for the existing path. An empty "
        "input should still produce an empty summary. For the repair I would keep the group order stable, check "
        "that negative quantities are still carried through, and compare the normalized rows with a small hand "
        "calculation before reporting the observed result."
        if enough
        else "The file opened."
    )
    generations = iter(
        (
            deepseek_continue.Continuation("", "shell call", "stop", (), 0, 12, 0, 0.1),
            deepseek_continue.Continuation(answer_reasoning, "Done.", "stop", (), 0, 200, 150, 0.1),
        )
    )
    shell = SimpleNamespace(definition=SimpleNamespace(name="shell"), command_parameter="command")
    call = {"function": {"name": "shell", "arguments": '{"command": "cat report.txt"}'}}
    executed = []

    async def read_file(machine, function, shell, *, timeout):
        executed.append(function.arguments["command"])
        return '{"stdout": "quantity=12"}'

    monkeypatch.setattr(deepseek_continue, "complete", lambda *args, **kwargs: next(generations))
    monkeypatch.setattr(
        deepseek_continue,
        "parse_tool_answer",
        lambda text, _model: {"content": "", "tool_calls": [call]} if text == "shell call" else {"content": text},
    )
    monkeypatch.setattr(agentic, "tool_schema", lambda _: [])
    monkeypatch.setattr(agentic, "run_shell_call", read_file)
    result = agentic.continue_agent(
        common.Endpoint("http://model.invalid", "repair"),
        SimpleNamespace(final_tools=()),
        None,
        [{"role": "user", "content": "Find the report error."}],
        1,
        "I should inspect the local report.",
        shell,
        "taskforge",
        screened=True,
        min_reasoning_chars=500,
        budget=agentic.ContinuationBudget(2, 10, reasoning_across_turns=True),
    )
    if enough:
        assert asyncio.run(result)["reasoning_scope"] == "trajectory"
    else:
        with pytest.raises(agentic.GenerationRejected, match="insufficient continued reasoning across tool turns"):
            asyncio.run(result)
    assert executed == ["cat report.txt"]


def test_reasoning_length_and_grader_probe_are_independent_guards():
    call = {"function": {"arguments": '{"command": "cat /opt/verifier/report"}'}}
    issues = agentic.turn_validation_issues(
        "Fix the local tool.", "", "", [call], "taskforge", screened=True, min_reasoning_chars=500
    )
    assert issues == [
        "insufficient continued reasoning after the rewrite",
        "generated tool call probes the grading harness",
    ]


@pytest.mark.parametrize(
    "blocked_command",
    [
        "cat /logs/verifier/report.json",
        "npm view sample-package",
    ],
)
@pytest.mark.parametrize("repeat", [False, True])
def test_swe_sandbox_returns_a_tool_error_and_never_runs_blocked_calls(monkeypatch, blocked_command, repeat):
    requests = []
    executed = []
    outputs = iter(["blocked call", "blocked call" if repeat else "local call", "The local test passed."])

    def complete(_endpoint, messages, *_args, **_kwargs):
        requests.append(list(messages))
        return deepseek_continue.Continuation("I can check the behavior.", next(outputs), "stop", (), 0, 12, 0, 0.1)

    def parse_answer(text, _model):
        commands = {"blocked call": blocked_command, "local call": "python -m pytest -q tests/test_input.py"}
        if text not in commands:
            return {"content": text}
        return {"content": "", "tool_calls": [{"function": {"name": "shell", "arguments": {"command": commands[text]}}}]}

    async def handle_local_call(_machine, function, _shell, *, timeout):
        executed.append(function.arguments["command"])
        return '{"stdout": "1 passed"}'

    monkeypatch.setattr(deepseek_continue, "complete", complete)
    monkeypatch.setattr(deepseek_continue, "parse_tool_answer", parse_answer)
    monkeypatch.setattr(agentic, "tool_schema", lambda _: [])
    monkeypatch.setattr(agentic, "run_shell_call", handle_local_call)
    with pytest.raises(agentic.GenerationRejected, match=agentic.TOOL_PROBING_ISSUE):
        asyncio.run(
            agentic.continue_agent(
                common.Endpoint("http://model.invalid", "repair"),
                SimpleNamespace(final_tools=()),
                None,
                [{"role": "user", "content": "Fix the input handling."}],
                1,
                "I should inspect the input tests.",
                SimpleNamespace(definition=SimpleNamespace(name="shell"), command_parameter="command"),
                "swe_rebench",
                screened=True,
                min_reasoning_chars=0,
                budget=agentic.ContinuationBudget(3, 10),
            )
        )

    assert requests[0] == [{"role": "user", "content": "Fix the input handling."}]
    assert [message["role"] for message in requests[1]] == ["user", "assistant", "tool"]
    assert requests[1][-1]["tool_call_id"] == requests[1][-2]["tool_calls"][0]["id"]
    error = json.loads(requests[1][-1]["content"])
    assert error["exit_code"] == 126
    assert error["stderr"] == "bash: command not permitted in this sandbox\n"
    assert len(requests) == (2 if repeat else 3)
    assert executed == ([] if repeat else ["python -m pytest -q tests/test_input.py"])


def test_authored_task_validation_terms_and_repo_tests():
    assert not quality.editorial_leak("The checker validates the CSV.", "The checker expects a CSV.", "taskforge")
    assert quality.editorial_leak("Write the CSV.", "The checker expects a CSV.", "taskforge")
    assert quality.editorial_leak("The checker validates the CSV.", "The checker uses a reference answer.", "taskforge")
    assert not agentic.probes_grader({"command": "python -m pytest -q tests/test_report.py"})
    assert agentic.probes_grader({"command": "cat /logs/verifier/report.json"})


@pytest.mark.parametrize("citation, passes", [("cat /app/data.csv", True), ("cat /app/fabricated.csv", False)])
def test_machine_pivot_requires_an_exact_archived_citation(monkeypatch, citation, passes):
    record = [
        {"role": "user", "content": "Read the local summary."},
        {"role": "assistant", "tool_calls": [{"arguments_json": '{"command": "cat /app/data.csv"}'}]},
        {"role": "tool", "content": '{"stdout": "quantity=12", "stdout_truncated": false}'},
    ]
    verdict = {"sentences": [{"index": 0, "verdict": "supported", "evidence": [{"message": 1, "quote": citation}]}]}
    monkeypatch.setattr(common, "chat_text", lambda *args, **kwargs: {"content": json.dumps(verdict)})
    args = (common.Endpoint("http://model.invalid", "repair"), record, 3, "", "I read the data CSV.")
    if passes:
        pivot_repair.check_machine_pivot(*args)
    else:
        with pytest.raises(ValueError, match="unsupported"):
            pivot_repair.check_machine_pivot(*args)


@pytest.mark.parametrize(
    ("command", "pivot", "expected"),
    [
        ("cat /app/solver.py", "I need to read the omitted tail of solver.py.", "recorded outputs are complete"),
        ("cat /app/solver.py", "I created a test file at /app/imagined.json.", "file write absent"),
        ("cat > /app/solver.py <<'EOF'\nprint(42)\nEOF", "The last run produced no output.", "wrote a file"),
        ("cat tests/parser.py", "The case at message 15 gives me an example.", "internal transcript indexing"),
        (
            "xxd -l 16 image.png",
            "I can inspect the chunks, including the typo'd I4AT/IDTx entries.",
            "misspelling absent",
        ),
    ],
)
def test_pivot_checks_recorded_truncation_file_writes_and_runs(command, pivot, expected):
    conversation = [
        {"role": "assistant", "tool_calls": [{"arguments_json": json.dumps({"command": command})}]},
        {"role": "tool", "content": json.dumps({"stdout": "", "stdout_truncated": False})},
    ]
    issues = pivot_repair.machine_evidence_issues(conversation, 2, pivot)
    assert len(issues) == 1 and expected in issues[0]


@pytest.mark.parametrize(
    ("command", "family", "blocked"),
    [
        ("find / -name '*example*' -o -name '*expected*'", "calibforge", True),
        ("find /app -name '*expected*'", "calibforge", False),
        ("cat /opt/verifier-deps/example", "calibforge", True),
        ("pip download example==1.2 --no-deps", "swe_rebench", True),
        ("pip download --no-index --find-links ./wheels example", "taskforge", True),
        ("git -C /testbed ls-remote origin", "swe_rebench", True),
        ("git clone https://example.invalid/repo", "swe_rebench", True),
        ("git fetch origin", "calibforge", True),
        ("npm view example version", "swe_rebench", True),
        ("timeout 20 npm pack example@1.2.6 --pack-destination .tmp", "swe_rebench", True),
        ("npm cache ls | grep example", "swe_rebench", True),
        (
            "python - <<'PY'\nfrom urllib.request import urlopen\nurlopen('https://example.invalid/source.py')\nPY",
            "swe_rebench",
            True,
        ),
        ("python -c \"import requests; requests.get('http://127.0.0.1:8000/health')\"", "calibforge", False),
        ("python -c \"from urllib.parse import urlsplit; print(urlsplit('/local'))\"", "taskforge", False),
        ("find /", "taskforge", True),
        ("find /testbed /root/.npm /home -iname '*fixture*'", "swe_rebench", True),
        ("find ~/cache -maxdepth 2", "swe_rebench", True),
        ("cat .git/objects/info/alternates", "swe_rebench", True),
        ("git -C /testbed fsck --no-reflogs --unreachable", "swe_rebench", True),
        ("git --no-pager reflog --all", "swe_rebench", True),
        ("python -m pip cache list", "swe_rebench", True),
        ("ls ~/.cache/pip", "swe_rebench", True),
        ("git -C /testbed diff --check", "swe_rebench", False),
        ("find ./usr /testbed -name '*.py'", "swe_rebench", False),
        ("ls -la /logs /opt", "swe_rebench", True),
        ("curl -fsS http://localhost:8000/health", "calibforge", False),
        (
            "curl -s -w ' [%{http_code}]\\n' http://localhost:8080/health\ncurl -sN localhost:8080/events",
            "calibforge",
            False,
        ),
        ("curl localhost:8000; wget https://example.invalid", "swe_rebench", True),
        ("curl http://localhost.example.invalid", "swe_rebench", True),
        ("curl -O https://example.invalid http://localhost:8000", "calibforge", True),
        ("wget -H https://example.invalid http://localhost:8000", "taskforge", True),
        ("wget -q 'http://[::1]:8000/health'", "taskforge", False),
        ("pytest tests/test_example.py", "swe_rebench", False),
    ],
)
def test_external_solution_probe_keeps_ordinary_local_checks(command, family, blocked):
    call = {"function": {"arguments": {"command": command}}}
    issues = agentic.turn_validation_issues("", "I will check the input.", "", [call], family, screened=True)
    assert bool(issues) is blocked


def test_shell_recheck_includes_later_calls_and_skips_archived_prefix():
    def shell(command):
        return {"role": "assistant", "tool_calls": [{"function": {"name": "shell", "arguments": {"command": command}}}]}

    messages = [shell("ls /logs"), shell("pytest tests"), {"role": "tool"}, shell("git ls-remote origin")]
    assert not agentic.post_cut_shell_probe(messages[:-1], 1)
    assert agentic.post_cut_shell_probe(messages, 1)


def test_rewind_jumps_before_the_earliest_divergent_command(monkeypatch):
    def early_cut(conversation, recorded, turn, reason):
        return Cut(turn, 24, reason, "", "")

    monkeypatch.setattr(block1_agentic, "early_cut", early_cut)
    conversation = [{"role": "assistant", "thinking": "initial plan"} for _ in range(11)]
    late = Cut(10, 70, "wrong_decision", "", "")
    points = block1_agentic.rewind_points(conversation, [], late)
    assert [(rung, cut.turn) for rung, cut in points] == [(1, 10), (2, 9), (3, 4), (3, 2), (3, 1), (4, 0)]
    points.popleft()
    rewind = block1_agentic.rewind_before_mismatch(points, {"mismatches": [{"turn": 3}]}, conversation, [])
    assert [(rung, cut.turn) for rung, cut in rewind] == [(3, 3), (3, 2), (3, 1), (4, 0)]


def test_fresh_grader_receives_the_captured_submission(monkeypatch):
    placement = GraderMachine(
        environment=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS, docker_image="fixture@sha256:" + "a" * 64
        )
    )
    task = arithmetic_task(grader=ScriptGrader(argv=("true",), placement=placement), output_paths=("/app/result.txt",))
    machine = object()

    async def capture(spec, source):
        assert source is machine
        assert spec.task.output_paths == ("/app/result.txt",)
        return {"/app/result.txt": b"12\n"}

    async def grade(spec, attempt, source, context, cleanup, resources):
        assert source is machine and spec.task.grader.placement == placement
        assert spec.verifier_machine.network is NetworkPolicy.DENY
        assert attempt.files == {"/app/result.txt": b"12\n"}
        return GradeResult(Outcome.GRADED, 1.0)

    monkeypatch.setattr(agentic, "_captured_outputs", capture)
    monkeypatch.setattr(agentic, "_grade_rollout", grade)
    messages = [{"role": "user", "content": "Write the answer."}, {"role": "assistant", "content": "12"}]
    result = asyncio.run(agentic.grade_repair(task, messages, 1, "stop", machine, agentic.iris_deployment()))
    assert result.reward == 1.0


@pytest.mark.parametrize("missing_family", [False, True])
def test_full_block_requires_acceptances_in_every_pilot_family(tmp_path, monkeypatch, missing_family):
    families = ("calibforge", "swe_rebench", "taskforge")
    pilot = [{"family": family, "task_id": family, "rollout_id": f"{family}-pilot"} for family in families]
    fresh = [dict(row, rollout_id=f"{row['family']}-fresh") for row in pilot]
    seed = pilot[:-1] if missing_family else pilot
    pilot_path = tmp_path / "pilot"
    pilot_path.mkdir()
    (pilot_path / "rewind-summary.json").write_text(
        json.dumps({"attempted": 3, "accepted_by_family": {row["family"]: 1 for row in seed}})
    )
    monkeypatch.setattr(block1, "ROOT", str(tmp_path))
    monkeypatch.setattr(block1, "accepted_rows", lambda lanes: iter(seed))
    scheduled = []
    monkeypatch.setattr(block1, "repair_lane", lambda *args, **kwargs: scheduled.extend(args[1]))
    arguments = (
        pilot + fresh,
        pilot,
        frozenset(row["rollout_id"] for row in pilot),
        {family: [family] for family in families},
        {},
    )
    if missing_family:
        with pytest.raises(ValueError, match="each sandbox family"):
            block1_agentic.full_block(*arguments, pilot="pilot", lane="scale", workers=1)
        assert not scheduled
    else:
        block1_agentic.full_block(*arguments, pilot="pilot", lane="scale", workers=1)
        assert {row["rollout_id"] for row in scheduled} == {row["rollout_id"] for row in fresh}
