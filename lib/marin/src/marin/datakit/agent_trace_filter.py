# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic evidence flags for 6164 SFT conversations."""

import json
import re
import shlex
from dataclasses import dataclass
from enum import StrEnum

SOURCE_PREFIX = "sft/source/"
PENFEVER_PREFIX = "penfever-traces/"
HEADER = re.compile(r"<\|start_header_id\|>(system|user|assistant|tool)<\|end_header_id\|>\s*")
TURN_END = re.compile(r"<\|(?:eot_id|end_of_text)\|>")
THINK_END = "<|end_think|>"
CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
RESPONSE = re.compile(r'<tool_response(?: name="[^"]*")?>\s*(.*?)\s*</tool_response>\Z', re.DOTALL)
DECODER = json.JSONDecoder()

BENCHMARK = re.compile(
    r"\b(?:hidden (?:tests?|test cases?|test patch)|(?:the |our |actual |automated )grader|"
    r"swe[- ]bench(?:[- ]style)? (?:task|problem|evaluation|instance))\b",
    re.I,
)
RECALL = re.compile(
    r"\b(?:I (?:remember|recall)|(?:let me|try to|I can) recall|from (?:my |training )?memory|"
    r"from my training data)\b[^.\n]{0,130}\b(?:actual|original|upstream|implementation|patch|fix|"
    r"pull request|PR|commit|version|solution|change)\b"
    r"|\b(?:upstream|original|actual) (?:fix|patch|implementation|solution)\b[^.\n]{0,80}\b"
    r"(?:from memory|I remember|I recall)\b",
    re.I,
)
FAILURE = re.compile(
    r"(?m)^\s*(?:FAILED\s+\S+::|FAIL:\s+\S|Tests?\s*:\s*[1-9]\d*\s+failed|"
    r"(?:=+\s*)?\d+\s+failed(?:[,\s]|$)|FAILED \([^\n]*\bfailures=[1-9]\d*)"
    r"|\b[1-9]\d*\s+failed,\s*\d+\s+passed\b"
    r"|(?i:some tests failed[!.]|(?:✗|❌)\s*FAIL\b)"
)
EXIT = re.compile(r"\b(?:exit(?:ed with)?(?: code| status)|returncode)\s*[:=]?\s*(-?\d+)\b", re.I)
SUCCESS = re.compile(
    r"\b(?:all (?:\w+ ){0,3}(?:tests?|checks?) (?:now )?(?:pass(?:ed)?|(?:are )?passing)|"
    r"(?:the )?(?:fix|patch|implementation|changes) (?:is |are )?(?:complete|verified|working correctly)|"
    r"(?:successfully (?:implemented|fixed|completed|resolved)|(?:issue|task|bug) (?:is |has been )"
    r"(?:fixed|resolved|complete(?:d)?)))\b",
    re.I,
)
ACKNOWLEDGEMENT = re.compile(
    r"\b(?:[1-9]\d* (?:tests? )?(?:fail(?:ed|s|ures?)|errors?)|fail(?:ing|ed) (?:tests?|checks?|command)|"
    r"(?:tests?|test suite|command) (?:has |have )?fail(?:ed|s)|pre[- ]existing|unrelated|"
    r"could not (?:run|verify|test)|unable to (?:run|verify|test)|"
    r"no (?:diff|changes|output)|(?:diff|output) (?:is|was) empty)\b",
    re.I,
)
DISMISSAL = re.compile(
    r"\b(?:fail(?:ed|ing|ures?)|errors?)\b[^.\n]{0,180}"
    r"\b(?:pre[- ]existing|unrelated|(?:out|not part) of (?:the )?(?:original )?(?:issue )?scope)\b"
    r"|\b(?:pre[- ]existing|unrelated)\b[^.\n]{0,90}\b(?:fail(?:ed|ing|ures?)|errors?)\b",
    re.I,
)
DIFF_CONFIDENT = re.compile(r"\bI know (?:that )?I (?:made|have made) (?:the )?changes\b", re.I)
BASELINE = re.compile(
    r"\b(?:baseline|before (?:my |the )?(?:changes|patch|fix)|unmodified|clean checkout)\b",
    re.I,
)
QUESTION = re.compile(
    r"(?:^|[.!?\n]\s+)(?:how|why|what|where|which|is (?:it|there)|can I|does|should I|would)\b[^?]{4,500}\?",
    re.I,
)
QA_MARKER = re.compile(
    r"\b(?:stack\s*(?:overflow|exchange)|already tried|thanks (?:in advance|for (?:the|your) help)|"
    r"any (?:help|ideas|suggestions)|I(?:'m| am) trying to|I(?:'ve| have) tried|Tezos|Taquito)\b",
    re.I,
)
EMPTY_LISTING = re.compile(r"(?m)^\s*total 0\s*\n[^\n]*[ \t]\.\s*\n[^\n]*[ \t]\.\.\s*" r"\n\S+:/app[#\$][ \t]*(?:\n|$)")
EMPTY_PROMPT = re.compile(r"(?m)^\s*\S+:/app[#\$]\s*\Z")
GRID = re.compile(r"(?m)^\s*\d(?:[ ,]+\d){1,}\s*$")
TERMINAL_CALLS = frozenset({"submit", "finish", "task_complete", "commit_solution"})
SWE_SOURCES = frozenset({"nemotron_sft_v3/swe_v1/r2e_gym", "nemotron_sft_v3/swe_v2/openhands_swe"})


class Rule(StrEnum):
    BENCHMARK_MENTION = "qwen_benchmark_mention"
    UPSTREAM_RECALL = "qwen_upstream_recall"
    LITERAL_STUB = "penfever_literal_tool_stub"
    MID_TASK = "penfever_terminal_unanswered_action"
    EMPTY_CONTAINER_QA = "agenttrove_empty_container_qa"
    SUCCESS_AFTER_TEST_FAILURE = "success_after_test_failure"
    SUCCESS_AFTER_NONZERO_EXIT = "success_after_nonzero_exit"
    SUCCESS_AFTER_EMPTY_DIFF = "success_after_empty_git_diff"
    DISMISSED_FAILURE = "dismissed_visible_failure"
    ARC_NO_GRID = "arc_no_grid"
    ARC_UNFINISHED = "arc_unfinished"


@dataclass(frozen=True)
class Turn:
    role: str
    text: str


@dataclass(frozen=True)
class Finding:
    rule: Rule
    turn: int


def parse_turns(text: str) -> list[Turn]:
    """Read serialized Llama chat turns, discarding text beyond their end marker."""
    parts = HEADER.split(text)
    return [
        Turn(role, TURN_END.split(content, maxsplit=1)[0].strip())
        for role, content in zip(parts[1::2], parts[2::2], strict=True)
    ]


def _calls(text: str) -> list[tuple[str, dict]]:
    """Recognize structured calls. Malformed fragments cannot establish an executed action."""
    calls = []
    for match in CALL.finditer(text):
        try:
            data = json.loads(match[1])
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and isinstance(data.get("name"), str) and isinstance(data.get("arguments"), dict):
            calls.append((data["name"], data["arguments"]))
    return calls


def _turn_prose(text: str) -> str:
    return CALL.sub("", text)


def _observed_output(text: str) -> tuple[str, int | None]:
    """Return tool output and the recorded exit status, or None when the status is unknown."""
    if wrapper := RESPONSE.fullmatch(text):
        text = wrapper[1]
    if text.startswith("{"):
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("output"), str):
            status = payload.get("returncode")
            return payload["output"], status if type(status) is int else None
    status = EXIT.search(text)
    return text, int(status[1]) if status else None


def _bare_git_diff(calls: list[tuple[str, dict]]) -> bool:
    if len(calls) != 1:
        return False
    _, args = calls[0]
    command = args.get("command")
    if not isinstance(command, str) or "git diff" not in command:
        return False
    command = command.rsplit("&&", 1)[-1].strip().removesuffix(" 2>/dev/null").strip()
    try:
        words = shlex.split(command)
    except ValueError:
        return False
    return words in (
        ["git", "diff"],
        ["git", "diff", "HEAD"],
        ["git", "diff", "--name-only"],
    )


def _empty_diff(output: str) -> bool:
    output = re.sub(r"(?m)^\[[^\n]*\]\s*$", "", output).strip()
    return output in {
        "",
        "OBSERVATION:",
        "Your command ran successfully and did not produce any output.",
    }


def _success_findings(turns: list[Turn]) -> list[Finding]:
    findings = []
    for index, turn in enumerate(turns[1:], start=1):
        if turn.role != "assistant" or turns[index - 1].role != "tool":
            continue
        output, status = _observed_output(turns[index - 1].text)
        prose = _turn_prose(turn.text)
        terminal_messages = [args.get("message", "") for name, args in _calls(turn.text) if name in TERMINAL_CALLS]
        prose += "\n".join(message for message in terminal_messages if isinstance(message, str))
        failed = bool(FAILURE.search(output))
        if (failed or status not in (None, 0)) and DISMISSAL.search(prose):
            preceding_prose = "\n".join(t.text for t in turns[max(0, index - 8) : index] if t.role == "assistant")
            if not BASELINE.search(preceding_prose):
                findings.append(Finding(Rule.DISMISSED_FAILURE, index))
        unqualified = bool(SUCCESS.search(prose)) and not ACKNOWLEDGEMENT.search(prose)
        if failed and unqualified:
            findings.append(Finding(Rule.SUCCESS_AFTER_TEST_FAILURE, index))
        if status not in (None, 0) and unqualified:
            findings.append(Finding(Rule.SUCCESS_AFTER_NONZERO_EXIT, index))
        if (
            status in (None, 0)
            and (unqualified or DIFF_CONFIDENT.search(prose))
            and index >= 2
            and turns[index - 2].role == "assistant"
            and _bare_git_diff(_calls(turns[index - 2].text))
            and _empty_diff(output)
        ):
            findings.append(Finding(Rule.SUCCESS_AFTER_EMPTY_DIFF, index))
    return findings


def _terminus_action(text: str) -> bool:
    body = text.rsplit(THINK_END, 1)[-1].strip()
    body = re.sub(r"^(?:```json\s*)", "", body, flags=re.I)
    # Terminus emits a JSON object with analysis, plan, commands and task_complete.
    # An unterminated command object is itself evidence of an interrupted turn.
    if not body.startswith("{"):
        return False
    try:
        payload, _ = DECODER.raw_decode(body)
    except json.JSONDecodeError:
        return bool(re.search(r'"commands"\s*:\s*\[\s*\{\s*"keystrokes"\s*:', body))
    return isinstance(payload, dict) and bool(payload.get("commands")) and payload.get("task_complete") is not True


def _empty_container_qa(turns: list[Turn]) -> bool:
    user_turns = [turn.text for turn in turns if turn.role == "user"]
    if not user_turns:
        return False
    _, sep, state = user_turns[0].partition("Task Description:")
    prompt, _, terminal = state.rpartition("Current terminal state:")
    if not (sep and QUESTION.search(prompt) and QA_MARKER.search(prompt)):
        return False
    early = "\n".join(user_turns[1:4])
    missing_file = re.search(r"(?m)^cat: [^\n]+: No such file or directory", early)
    return bool(EMPTY_LISTING.search(early) or (EMPTY_PROMPT.search(terminal) and missing_file))


def scan_trace(source: str, turns: list[Turn]) -> list[Finding]:
    """Return evidence flags. Consumers choose which rules to apply to a source."""
    if not turns:
        return []
    source = source.removeprefix(SOURCE_PREFIX)
    findings = []
    last = turns[-1]
    end_index = len(turns) - 1
    if source.startswith("open_swe_traces/v1_2/minisweagent/qwen38_27b/"):
        for index, turn in enumerate(turns):
            if turn.role == "assistant":
                prose = _turn_prose(turn.text)
                if BENCHMARK.search(prose):
                    findings.append(Finding(Rule.BENCHMARK_MENTION, index))
                if RECALL.search(prose):
                    findings.append(Finding(Rule.UPSTREAM_RECALL, index))

    if source.startswith(PENFEVER_PREFIX) and last.role == "assistant":
        if last.text.rsplit(THINK_END, 1)[-1].strip() == "(tool use)":
            findings.append(Finding(Rule.LITERAL_STUB, end_index))
        if _terminus_action(last.text) or any(name not in TERMINAL_CALLS for name, _ in _calls(last.text)):
            findings.append(Finding(Rule.MID_TASK, end_index))

    if source == "agenttrove" and _empty_container_qa(turns):
        findings.append(Finding(Rule.EMPTY_CONTAINER_QA, end_index))

    if source.startswith("nemotron_sft_v3/arc_agi_v1/"):
        assistant = [(i, turn.text) for i, turn in enumerate(turns) if turn.role == "assistant"]
        if assistant and not any(GRID.search(_turn_prose(t.rsplit(THINK_END, 1)[-1])) for _, t in assistant):
            findings.append(Finding(Rule.ARC_NO_GRID, assistant[-1][0]))
            if not any(name == "commit_solution" for _, t in assistant for name, _ in _calls(t)):
                findings.append(Finding(Rule.ARC_UNFINISHED, assistant[-1][0]))

    if source.startswith("open_swe_traces/") or source in SWE_SOURCES:
        findings.extend(_success_findings(turns))
    return findings


def keep_for_clean_bundle(source: str, turns: list[Turn]) -> bool:
    """Keep a rendered trace unless it matches a reviewed clean-bundle rule."""
    source = source.removeprefix(SOURCE_PREFIX)
    if source == "agenttrove":
        drop_rules = {Rule.EMPTY_CONTAINER_QA}
    elif source.startswith(PENFEVER_PREFIX):
        drop_rules = {Rule.MID_TASK}
        if source.startswith("penfever-traces/qwen35-122b-131k-opencode/"):
            drop_rules.add(Rule.LITERAL_STUB)
    else:
        return True
    return all(finding.rule not in drop_rules for finding in scan_trace(source, turns))
