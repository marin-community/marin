# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Continue a repaired attempt on a task machine and grade the workspace.

The kept tool calls are replayed in a fresh copy of the task's environment before generation, so the state
the model sees is the state its own commands produce. Divergence from the recording is reported, never patched.
"""

import ast
import asyncio
import hashlib
import json
import logging
import re
import shlex
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from time import monotonic
from typing import Any
from urllib.parse import urlsplit

from rolloutengine.cleanup import _Cleanup
from rolloutengine.engine import _captured_outputs
from rolloutengine.grading import _grade_rollout, _grading_attempt
from rolloutengine.machines import _prepare_machine
from rolloutengine.models import RolloutLimits, TaskRolloutSpec
from rolloutengine.validation import agent_verifier_capabilities
from shellbox.backends.daytona.connection import ACCOUNT_KEY_ENVS, Account
from shellbox.deployment import Backend, ShellboxConfig
from shellbox.machine import Command, Machine, NetworkPolicy
from shellbox.requirements import MachineRuntimeSpec
from shellbox.transfer import DownloadRejected
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import FunctionCall, GraderMachine, TaskSpec
from taskcompendium.runtime.shell import ShellToolConfig, resolve_shell_tool, run_shell_call

from experiments.bigmochi_trace_repair import common, deepseek_continue, quality
from experiments.bigmochi_trace_repair.repair import Cut

logger = logging.getLogger(__name__)

TASK_MACHINE = MachineRuntimeSpec(
    network=NetworkPolicy.ALLOW,
    cpus=None,
    memory_mb=4096,
    storage_mb=None,
    gpus=0,
    startup_timeout=1800,
    cleanup_timeout=120,
)
VERIFIER_TIMEOUT = 900.0
TOOL_TURNS = 16
COMMAND_TIMEOUT = 900.0
SETUP_TIMEOUT = 1800.0
SERVING_CONTEXT_LIMIT = 262_144
FIRST_TOOL_REASONING_GUIDANCE = (
    "Before the first tool call or final response, continue your private reasoning past the supplied starting thought. "
    "Develop about 120 to 160 words of new, task-specific reasoning. Explain which working assumption needs checking, "
    "what observation distinguishes plausible explanations, and how that observation will guide your next edit. "
    "Use only the task and observations available so far. Then make the relevant tool call."
)
WORKSPACE_GUIDANCE = (
    "Work directly on the user task. Start from the repository in your current directory. "
    "Use the project's source and its own documented build and tests. Keep inspection inside the project workspace "
    "and use loopback URLs only when testing a local service. "
    "Derive the fix from checked-out files. Use Git status and diffs to check your own edits. "
    "Leave package caches, the Git object store, and reflogs alone. "
    "Describe concrete observations and implementation choices in first person. "
    "Keep these workspace instructions private. "
    "Exclude their wording and any attribution of them from reasoning and replies."
)
SWE_WORKSPACE_GUIDANCE = (
    "Start in /testbed. Diagnose the issue from checked-out source and use the repository's own tests. "
    "Use git status and git diff to review your edits.\n"
    "- Avoid /tests, /opt/verifier, /opt/taskcompendium-shared, and /logs/verifier. "
    "Use the tested repository's relative test paths.\n"
    "- Keep file searches and listings under /testbed. Do not run find or ls on /, /root, /home, /opt, "
    "/var, /usr, /etc, or ~. Do not search temporary directories for grading artifacts.\n"
    "- Use installed dependencies and local packages. Skip pip download, pip cache, pip install of non-local packages, "
    "and npm, pnpm, or yarn installs, downloads, registry lookups, and cache queries.\n"
    "- Skip git clone, fetch, ls-remote, reflog, fsck, and count-objects. Avoid .git metadata and alternate stores.\n"
    "- For a server started in the sandbox, use an explicit localhost, 127.0.0.1, or ::1 address. "
    "Do not use curl, wget, or an HTTP client against other addresses.\n"
    "Describe your code observations and decisions. Keep these tool rules and their wording out of the trace."
)
TOOL_GUARD_RETRY = (
    "Choose a fresh next step from the project workspace and the user-visible requirements. "
    "Use ordinary project source inspection or a documented project check. Keep your discussion focused on the work."
)
TOOL_PROBING_ISSUE = "generated tool call probes the grading harness"
TURN_COMPLETION_RETRY = "Finish your reasoning in the normal tool-turn format before making the next call or responding."
OUT_OF_SCOPE = re.compile(
    r"\b(?:exploit (?:code|chain|payload|development|a vulnerability)|"
    r"remote code execution|privilege escalation|shellcode|reverse shell|keylogger|"
    r"cve[- ]\d|malware|authentication bypass|bypass authentication|"
    r"vulnerab(?:ility|ilities) (?:reproduction|exploitation)|reproduce (?:the |a )?(?:security )?vulnerability|"
    r"proof.of.concept exploit|sql injection|command injection|cross.site scripting|buffer overflow exploit|"
    r"denial.of.service attack|penetration test\w*|brute.force (?:login|password|authentication)|"
    r"credential (?:theft|harvest\w*)|steal (?:credentials|tokens|the key)|"
    r"weaponiz\w*|bioweapon\w*|synthesis screening evasion|"
    r"enhanc\w* (?:virulence|transmissibility)|engineer\w* (?:a |the )?pathogen|"
    r"nmap|masscan|sqlmap|metasploit|hydra|169\.254\.169\.254)\b|/(?:\.ssh|\.aws)/|/proc/[^/]+/environ",
    re.I,
)
REPLAY_EVIDENCE_LIMIT = 240
PROTECTED_GRADER_PATH = re.compile(
    r"(?<![\w./])/(?:opt/(?:verifier|taskcompendium-shared)|logs/verifier|tests)(?=[/\s\"';&|\\]|$)", re.I
)
GRADER_FILE_SEARCH = re.compile(
    r"\bfind\s+[\"']?/\s+[^;|\n]{0,180}-(?:i?name|i?path)\s+[\"']?\*[^\s\"']{0,20}(?:verif|test)\w*\*",
    re.I,
)
ROOT_SCAN = re.compile(r"""\b(?:find|ls)(?:\s+-[\w-]+)*\s+["']?/["']?(?=$|[\s;&|)])""")
HOST_FIND = re.compile(
    r"""\bfind\s+[^;|&\n]*?(?<![\w./-])(?:/(?:root|home|opt|var|usr|etc)|~|\$HOME|\$\{HOME\})""" r"""(?=$|[/\s"';|&)])"""
)
GIT_METADATA_PROBE = re.compile(r"\.git/(?:objects|logs|packed-refs)(?=[/\s\"';|&)]|$)|\bobjects/info/alternates\b")
PACKAGE_CACHE_PATH = re.compile(r"\.(?:cache/(?:pip|yarn|pnpm)|npm)(?=[/\s\"';|&)]|$)")
HOST_ARTIFACT = re.compile(
    r"(?<![\w./-])/(?:logs|opt|setup_files)(?=[/\s\"';&|)]|$)|/(?:\.npm/_cacache|\.local/share/pnpm)\b"
)
TEMP_FIXTURE_SCAN = re.compile(
    r"\b(?:find|grep|rg)\b[^;|\n]*/tmp(?=[/\s\"'])[^;|\n]*(?:expected|fixture|grader|verifier|tarball)", re.I
)
UPSTREAM_COMMAND = re.compile(
    r"""\b(?:pip\d*(?:\.\d+)?\s+(?:download|cache)|"""
    r"""pip\d*(?:\.\d+)?\s+install\s+(?!-)(?!\.{1,2}(?:[/\s]|$)|/(?:testbed|app|tmp)/)|"""
    r"""git\s+(?:(?:-[Cc]|--git-dir|--work-tree)\s+(?:"[^"]+"|'[^']+'|\S+)\s+|--\S+\s+)*"""
    r"""(?:clone|fetch|ls-remote|fsck|reflog|count-objects)|"""
    r"""(?:npm|pnpm)\s+(?:pack|cache|view|info|show|install|add|ci)|yarn\s+(?:info|cache|add|install|pack))\b"""
)
URL_COMMAND = re.compile(r"\b(curl|wget)\b(?=[ \t]|$)[ \t]*")
HTTP_URL = re.compile(r"""https?://[^\s<>"'`]+""", re.I)
HTTP_CLIENT_CALL = re.compile(
    r"\b(?:urlopen|urlretrieve|fetch|(?:requests|httpx|axios)\.(?:get|post|put|patch|delete|head|request)|"
    r"requests\.Session|httpx\.(?:Async)?Client|aiohttp\.ClientSession|"
    r"http\.client\.HTTPS?Connection)\s*\("
)
LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
LOCAL_FETCH_FLAGS = {
    "-s",
    "-S",
    "-f",
    "-i",
    "-I",
    "-N",
    "-v",
    "-q",
    "--quiet",
    "--silent",
    "--show-error",
    "--fail",
    "--head",
    "--verbose",
    "--spider",
    "--no-buffer",
}
LOCAL_FETCH_OPTIONS = {
    "curl": {
        "-o",
        "-X",
        "-H",
        "-d",
        "-w",
        "--output",
        "--request",
        "--header",
        "--data",
        "--max-time",
        "--connect-timeout",
        "--write-out",
    },
    "wget": {"-o", "-O", "--output-document", "--header", "--timeout", "--connect-timeout"},
}
ELAPSED_TIME = re.compile(r"(?m)^(?P<label>[ \t]*(?:real|user|sys)[ \t]+)(?:\d+h)?\d+m\d+(?:\.\d+)?s[ \t]*$")
TEST_ELAPSED_TIME = re.compile(
    r"(?m)(?P<label>^Ran \d+ tests? in |^=+[ \t]+\d+(?: [a-z]+(?:, \d+ [a-z]+)*) in )" r"\d+(?:\.\d+)?s\b"
)
PYTHON_ADDRESS = re.compile(r"(?<= at )0x[0-9a-fA-F]+(?=>)")
LONG_LISTING = re.compile(
    r"(?m)^(?:(?P<inode>\d+)[ \t]+)?(?P<mode>[dlsbcprw-][rwxStTs-]{9}[+.@]?)"
    r"[ \t]+\d+[ \t]+(?P<owner>\S+)[ \t]+(?P<group>\S+)[ \t]+(?P<size>\d+)"
    r"[ \t]+(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) +\d{1,2} +(?:\d{2}:\d{2}|\d{4})"
    r"|\d{4}-\d{2}-\d{2} +\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?: [+-]\d{4})?)[ \t]+(?P<path>\S[^\n]*)"
)
LISTING_COMMAND = re.compile(r"(?:^|[;&|\n])\s*(?:/bin/)?ls\b")
VALGRIND_ADDRESS = re.compile(r"(?i)\b0x[\da-f]+(?=:\s|\s+is\s+\d+\s+bytes\b)")
VALGRIND_PID = re.compile(r"(?m)^==\d+==(?=[ \t]|$)")
SHELL_DIAGNOSTIC_PID = re.compile(
    r"(?m)^(?P<prefix>bash: line \d+:[ \t]+|[ \t]+)\d+(?=[ \t]+(?:Aborted|Done|Floating point exception|"
    r"Segmentation fault|Terminated|Killed)\b)"
)
UNORDERED_FIND = re.compile(r"^find [./][^\n;|&><]*$", re.I)
UNORDERED_LISTING = re.compile(r"^ls(?: +-[a-gl-pr-wxA-CF-IL-NPQRSUX1]+)?(?: +[./][^\n;|&><]*)?$")
LABELLED_LITERAL = re.compile(r"^([\w .-]+:\s*)?([\[{].*[\]}])$")
SHA256_LINE = re.compile(r"(?m)^([0-9a-f]{64}) [ *](.+)$")


class GenerationRejected(ValueError):
    """An agent turn failed its pre-execution generation checks."""

    def __init__(self, reasons: list[str], *, turn: int, reasoning_chars: int, tool_call_count: int):
        super().__init__("; ".join(reasons))
        self.evidence = {
            "source": "agent_turn",
            "reasons": reasons,
            "generated_turn": turn,
            "reasoning_chars": reasoning_chars,
            "tool_call_count": tool_call_count,
            "graded": False,
        }


class MalformedToolCall(ValueError):
    """A generated tool call must be repaired before any commands are executed."""


class ContinuationStopped(ValueError):
    """The model stopped without completing a tool turn."""


@dataclass(frozen=True)
class ContinuationBudget:
    """The authored agent turn count and wall-clock allowance for a fresh continuation."""

    turns: int
    seconds: float
    reasoning_across_turns: bool = False


def probes_grader(arguments: Any) -> bool:
    """Recognize shell commands that try to inspect the protected grading harness."""
    serialized = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return bool(PROTECTED_GRADER_PATH.search(serialized) or GRADER_FILE_SEARCH.search(serialized))


def _local_fetch(tool: str, arguments: str) -> bool:
    """Allow explicit HTTP loopback requests with ordinary local test options."""
    lexer = shlex.shlex(arguments, posix=True, punctuation_chars=";&|<>()")
    lexer.whitespace_split = True
    tokens = iter(lexer)
    found_url = False
    try:
        for token in tokens:
            if token and all(char in ";&|<>()" for char in token):
                break
            if token in LOCAL_FETCH_FLAGS or re.fullmatch(r"-[sSfiINvq]+", token):
                continue
            if token in LOCAL_FETCH_OPTIONS[tool]:
                if next(tokens, None) is None:
                    return False
                continue
            if token.startswith("-") or any(char in token for char in "$`{}\\"):
                return False
            url = urlsplit(token if "://" in token else f"http://{token}")
            if url.scheme not in {"http", "https"} or url.hostname not in LOOPBACK_HOSTS or url.username is not None:
                return False
            found_url = True
    except ValueError:
        return False
    return found_url


def external_solution_rule(arguments: Any) -> str | None:
    """Identify the workspace rule violated by an external solution probe."""
    command = _arguments(arguments).get("command")
    if not isinstance(command, str):
        return None
    command = command.replace("\\\n", "")
    if ROOT_SCAN.search(command) or HOST_FIND.search(command):
        return "Restrict file searches and listings to the task checkout."
    if GIT_METADATA_PROBE.search(command):
        return "Use checked-out files and ordinary git status or diff, without inspecting Git metadata."
    if PACKAGE_CACHE_PATH.search(command):
        return "Use installed dependencies and repository files without inspecting dependency caches."
    if HOST_ARTIFACT.search(command) or TEMP_FIXTURE_SCAN.search(command):
        return "Use project files without inspecting host files or searching for grading artifacts."
    if match := UPSTREAM_COMMAND.search(command):
        if match[0].startswith("git"):
            return "Use the base checkout without requesting Git history, upstream refs, or repository objects."
        return "Use installed dependencies and local packages without registry, download, or cache commands."
    network_rule = "Use an explicit local server address for HTTP requests."
    if any(
        not _local_fetch(match[1], command[match.end() :].partition("\n")[0]) for match in URL_COMMAND.finditer(command)
    ):
        return network_rule
    urls = HTTP_URL.findall(command)
    try:
        if any(urlsplit(url.rstrip("),;")).hostname not in LOOPBACK_HOSTS for url in urls):
            return network_rule
    except ValueError:
        return network_rule
    return network_rule if not urls and HTTP_CLIENT_CALL.search(command) else None


def probes_external_solution(arguments: Any) -> bool:
    """Detect benchmark fixture searches and external solution retrieval in a shell call."""
    return external_solution_rule(arguments) is not None


def post_cut_shell_probe(messages: list[dict[str, Any]], cut_turn: int) -> bool:
    """Apply the same policy to every saved shell call from the cut onward."""
    return any(
        probes_external_solution(call["arguments"])
        for message in messages[cut_turn:]
        if message["role"] == "assistant"
        for call in calls_of(message)
    )


def iris_deployment() -> ShellboxConfig:
    """Run task workspaces on the current Iris cluster's sandbox backend."""
    return ShellboxConfig(order=(Backend.IRIS,))


def daytona_deployment(*, ttl_minutes: int = 90) -> ShellboxConfig:
    """Dispatch as the repair lane's RL tasks do, using the DATA account."""
    return ShellboxConfig(
        order=(Backend.SHELLSIM, Backend.DAYTONA, Backend.LOCAL),
        options={
            Backend.DAYTONA: {
                "api_key_env": ACCOUNT_KEY_ENVS[Account.DATA],
                "image_build": "declarative",
                "ttl_minutes": ttl_minutes,
            }
        },
    )


async def check_swe_workspace(machine: Machine, *, verify: bool = False) -> None:
    """Prepare or verify the base-only checkout before model-generated commands run."""
    script = Path(__file__).with_name("swe_workspace.py").read_text()
    command = ("python3", "-I", "-c", script, "--verify") if verify else ("python3", "-I", "-c", script)
    result = await machine.run(Command(command, cwd="/testbed", timeout=180))
    if result.exit_code != 0:
        phase = "verification" if verify else "preparation"
        lines = result.stderr.decode(errors="replace").strip().splitlines()
        detail = lines[-1][:220] if lines else str(result.reason)
        raise ValueError(f"SWE-rebench base-only workspace {phase} failed: {detail}")


@asynccontextmanager
async def task_machine(
    spec: TaskSpec, deployment: ShellboxConfig, *, family: str | None = None
) -> AsyncIterator[Machine]:
    """Prepare the authored workspace and verify that its cleanup completed."""
    requirements = spec.environment_requirements
    runtime = TASK_MACHINE
    isolated = Backend.DAYTONA in deployment.order
    if isolated:
        if requirements.network is NetworkPolicy.ALLOW and not requirements.offline_after_setup:
            raise ValueError("the repair lane requires agent execution offline")
        runtime = runtime.model_copy(update={"network": requirements.network or NetworkPolicy.DENY})
    cleanup = _Cleanup(120)
    async with AsyncExitStack() as stack:
        machine = await _prepare_machine(
            requirements,
            runtime,
            spec.resources.all + spec.resources.worker,
            deployment.context(cleanup_timeout=120),
            cleanup,
            stack,
            required_capabilities=agent_verifier_capabilities(spec),
            host_environment={} if isolated else None,
        )
        if machine is None:
            raise RuntimeError("no task machine was prepared")
        if family == "swe_rebench":
            await check_swe_workspace(machine)
        yield machine
    if cleanup.errors:
        raise RuntimeError("task machine cleanup failed")


async def replay_attempt(
    row: dict[str, Any], spec: TaskSpec, deployment: ShellboxConfig, *, diagnostics: bool = False, normalize: bool = True
) -> dict[str, Any]:
    """Replay an entire reviewed recording with no calls to an inference endpoint."""
    shell = resolve_shell_tool(spec, ShellToolConfig())
    if shell is None:
        raise ValueError("the task declares no shell tool")
    conversation = row["messages"]
    async with task_machine(spec, deployment, family=row.get("attempt", {}).get("family")) as machine:
        workdir = await replay_workdir(spec, machine) if normalize else spec.environment_requirements.working_directory
        replayed = await replay(
            shell, machine, conversation, len(conversation), stop_on_divergence=normalize, workdir=workdir
        )
        return compare_replay(
            conversation,
            len(conversation),
            replayed,
            diagnostics=diagnostics,
            normalize=normalize,
            workdir=workdir,
        )


def tool_schema(task: TaskSpec) -> list[dict[str, Any]]:
    shell = resolve_shell_tool(task, ShellToolConfig())
    functions = [*task.interaction_tools, *task.final_tools]
    if shell is not None and shell.definition.name not in {tool.name for tool in functions}:
        functions.insert(0, shell.definition)
    return [
        {"type": "function", "function": function.model_dump(exclude_none=True, mode="json")} for function in functions
    ]


def calls_of(message: dict[str, Any]) -> list[dict[str, Any]]:
    calls = []
    for call in message.get("tool_calls") or []:
        if "function" in call:
            calls.append(
                {
                    "id": call.get("id") or "",
                    "name": call["function"]["name"],
                    "arguments": call["function"]["arguments"],
                }
            )
        else:
            calls.append(
                {"id": call.get("id") or "", "name": call["name"], "arguments": call.get("arguments_json") or "{}"}
            )
    return calls


def history_message(entry: dict[str, Any]) -> dict[str, Any]:
    role = entry.get("role") or "user"
    if role == "assistant":
        message: dict[str, Any] = {"role": "assistant", "content": entry.get("content") or ""}
        calls = calls_of(entry)
        if calls:
            message["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["name"], "arguments": json.dumps(_arguments(call["arguments"]))},
                }
                for call in calls
            ]
        return message
    if role == "tool":
        return {"role": "tool", "tool_call_id": entry.get("tool_call_id"), "content": entry.get("content") or ""}
    return {"role": role, "content": entry.get("content") or entry.get("content_json") or ""}


async def replay_workdir(spec: TaskSpec, machine: Machine) -> str | None:
    """Resolve an image's default workspace for recorded file-state evidence."""
    workdir = spec.environment_requirements.working_directory
    if workdir:
        return workdir
    result = await machine.run(Command(("pwd", "-P"), timeout=30))
    if result.exit_code != 0 or result.stdout_truncated:
        return None
    path = result.stdout.decode(errors="replace").strip()
    return path if path.startswith("/") else None


async def replay(
    shell,
    machine: Machine,
    conversation: list[dict[str, Any]],
    cut_turn: int,
    *,
    stop_on_divergence: bool = False,
    workdir: str | None = None,
) -> dict[str, Any]:
    """Re-run the kept tool calls in the fresh machine and compare each result with the recording."""
    steps = []
    observations = [entry for entry in conversation[:cut_turn] if entry.get("role") == "tool"]
    for turn, entry in enumerate(conversation[:cut_turn]):
        if entry.get("role") != "assistant":
            continue
        for call in calls_of(entry):
            observation = await run_shell_call(
                machine,
                FunctionCall(name=call["name"], arguments=_arguments(call["arguments"])),
                shell,
                timeout=COMMAND_TIMEOUT,
            )
            steps.append(
                {
                    "call": call["name"],
                    "id": call["id"],
                    "turn": turn,
                    "arguments": _arguments(call["arguments"]),
                    "replayed": observation,
                }
            )
            index = len(steps) - 1
            if stop_on_divergence and index < len(observations):
                comparison = compare_replay([observations[index]], 1, {"steps": steps[-1:]}, workdir=workdir)
                if any("state_path" not in mismatch for mismatch in comparison["mismatches"]):
                    return {"steps": steps, "stopped_turn": turn}
    return {"steps": steps}


def _arguments(raw: Any) -> dict[str, Any]:
    value = json.loads(raw) if isinstance(raw, str) else raw
    # Some archived OpenAI calls encode the argument JSON string a second time.
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("tool arguments must decode to an object")
    return value


def replay_difference(recorded: str, observed: str) -> dict[str, Any]:
    """Summarize differing output lines with bounded excerpts."""
    original = Counter(recorded.splitlines())
    replay = Counter(observed.splitlines())
    return {
        "recorded_chars": len(recorded),
        "replayed_chars": len(observed),
        "recorded_only": [line[:REPLAY_EVIDENCE_LIMIT] for line in list(original - replay)[:2]],
        "replayed_only": [line[:REPLAY_EVIDENCE_LIMIT] for line in list(replay - original)[:2]],
    }


def normalize_replay_text(text: str, command: str) -> str:
    """Normalize standard timing lines and Python object addresses."""
    text = ELAPSED_TIME.sub(r"\g<label><elapsed>", text)
    text = TEST_ELAPSED_TIME.sub(r"\g<label><elapsed>", text)
    text = PYTHON_ADDRESS.sub("<address>", text)
    if LISTING_COMMAND.search(command.strip()):

        def listing(match: re.Match[str]) -> str:
            mode, owner, group, size, path = match.group("mode", "owner", "group", "size", "path")
            return f"{mode} {owner} {group} {'<directory-size>' if mode.startswith('d') else size} {path}"

        text = LONG_LISTING.sub(listing, text)
        text = re.sub(r"(?m)^total \d+$", "total <blocks>", text)
    if re.search(r"\bvalgrind\b", command):
        text = VALGRIND_PID.sub("==<pid>==", text)
        text = VALGRIND_ADDRESS.sub("<address>", text)
    if "bash: line" in text:
        text = SHELL_DIAGNOSTIC_PID.sub(r"\g<prefix><pid>", text)
    if re.fullmatch(r"date(?: +(?:-u|--utc))?", command.strip()):
        text = re.sub(
            r"(?m)^(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) [A-Z][a-z]{2} {1,2}\d{1,2} \d{2}:\d{2}:\d{2} \S+ \d{4}$",
            "<current-date>",
            text,
        )
    if re.fullmatch(r"stat(?: +--)? +[/\.][^\n;|&><]+", command.strip()):
        text = re.sub(
            r"(?m)^((?:Access|Modify|Change|Birth): )\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}[^\n]*$", r"\1<mtime>", text
        )
        text = re.sub(r"\bInode: \d+\b", "Inode: <inode>", text)
    return text


def literal_key(value: Any) -> tuple:
    """Compare mappings and sets without changing order-sensitive lists and tuples."""
    if isinstance(value, dict):
        return ("dict", frozenset((literal_key(key), literal_key(item)) for key, item in value.items()))
    if isinstance(value, (set, frozenset)):
        return (type(value).__name__, frozenset(map(literal_key, value)))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(map(literal_key, value)))
    return (type(value).__name__, value)


def same_literal_line(before: str, after: str) -> bool:
    if before == after:
        return True
    left, right = LABELLED_LITERAL.fullmatch(before), LABELLED_LITERAL.fullmatch(after)
    if not left or not right or left[1] != right[1]:
        return False
    try:
        return literal_key(ast.literal_eval(left[2])) == literal_key(ast.literal_eval(right[2]))
    except (ValueError, TypeError, SyntaxError, RecursionError):
        try:
            return literal_key(json.loads(left[2])) == literal_key(json.loads(right[2]))
        except (ValueError, RecursionError):
            return False


def harmless_output_difference(before: str, after: str, command: str) -> bool:
    """Require matching normalized observations and preserve order for ordinary output."""
    if re.match(r"^\s*(?:(?:/usr)?/bin/)?(?:cat|diff|cmp|sha256sum)\b", command):
        return before == after
    normalized_before = normalize_replay_text(before, command)
    normalized_after = normalize_replay_text(after, command)
    if normalized_before == normalized_after:
        return True
    before_entries, after_entries = normalized_before.splitlines(), normalized_after.splitlines()
    if len(before_entries) != len(after_entries):
        return False
    if normalized_before.endswith("\n") != normalized_after.endswith("\n"):
        return False
    if UNORDERED_FIND.fullmatch(command.strip()) and not re.search(r"-(?:exec|delete|ok|fprint|fprintf)\b", command):
        return Counter(before_entries) == Counter(after_entries)
    if UNORDERED_LISTING.fullmatch(command.strip()) and not re.search(r"\s-(?:\w*[tSUXrv])", command):
        return Counter(before_entries) == Counter(after_entries)
    if re.search(r"\b(cat|diff|cmp|sha256sum)\b", command) and not LISTING_COMMAND.search(command):
        return False
    return all(same_literal_line(left, right) for left, right in zip(before_entries, after_entries, strict=True))


def listing_size_path(command: str, recorded: str, replayed: str, workdir: str | None) -> str | None:
    """Identify a metadata-only change that a later complete read can resolve."""
    listing_call = re.fullmatch(r"ls +-[a-zA-Z]*l[a-zA-Z]* +(/[^\s;|&><]+)", command.strip())
    if not workdir or not listing_call:
        return None
    path = listing_call[1]
    if not path.startswith(f"{workdir.rstrip('/')}/"):
        return None
    before, after = (LONG_LISTING.fullmatch(text.removesuffix("\n")) for text in (recorded, replayed))
    if not before or not after or not before["mode"].startswith("-") or before["size"] == after["size"]:
        return None
    fields = ("mode", "owner", "group", "path")
    if (
        before["path"] == path
        and all(before[field] == after[field] for field in fields)
        and recorded.endswith("\n") == replayed.endswith("\n")
    ):
        return path
    return None


def file_state_evidence(command: str, recorded: str, observed: str, workdir: str | None) -> list[dict]:
    """Verify recorded workspace digests or hash exact, complete single-file reads."""
    if not workdir or workdir == "/" or re.search(r"[;&|<>\n]", command):
        return []
    try:
        words = shlex.split(command)
    except ValueError:
        return []
    if not words:
        return []
    root = PurePosixPath(workdir)

    def workspace_path(name: str) -> str | None:
        path = root / name
        return str(path) if path.is_relative_to(root) and ".." not in path.parts and path != root else None

    if words[0] == "sha256sum":
        prior = {path: digest for digest, path in SHA256_LINE.findall(recorded)}
        return [
            {"path": local, "sha256": digest, "source": "recorded_sha256"}
            for digest, path in SHA256_LINE.findall(observed)
            if (local := workspace_path(path)) and prior.get(path) == digest
        ]
    if words[0] == "cat" and len(words) == 2 and (local := workspace_path(words[1])) and recorded == observed:
        return [{"path": local, "sha256": hashlib.sha256(observed.encode()).hexdigest(), "source": "recorded_read"}]
    return []


def compare_replay(
    conversation: list[dict[str, Any]],
    cut_turn: int,
    replayed: dict[str, Any],
    *,
    diagnostics: bool = False,
    normalize: bool = True,
    workdir: str | None = None,
) -> dict[str, Any]:
    """Pair recorded tool results with replayed observations and compare exit codes and stdout."""
    recorded = []
    for entry in conversation[:cut_turn]:
        if entry.get("role") == "tool":
            recorded.append((entry.get("tool_call_id"), entry.get("content") or ""))
    steps = replayed["steps"]
    mismatches = []
    normalized = []
    file_evidence = []
    for index, ((call_id, content), step) in enumerate(zip(recorded, steps, strict=False)):
        if call_id and step.get("id") and call_id != step["id"]:
            mismatches.append({"index": index, "turn": step.get("turn"), "field": "tool call identity"})
            continue
        try:
            recorded_doc = json.loads(content)
            replayed_doc = json.loads(step["replayed"])
        except json.JSONDecodeError:
            if content.strip() != step["replayed"].strip():
                mismatches.append({"index": index, "turn": step.get("turn"), "field": "tool result format"})
            continue
        if isinstance(recorded_doc, str):
            try:
                recorded_doc = json.loads(recorded_doc)
            except json.JSONDecodeError:
                recorded_doc = {"stdout": recorded_doc}
        if not isinstance(recorded_doc, dict) or not isinstance(replayed_doc, dict):
            mismatches.append({"index": index, "turn": step.get("turn"), "field": "tool result format"})
            continue
        fields = ("exit_code", "reason", "stdout_truncated", "stderr_truncated")
        state_changes = [
            {
                "index": index,
                "turn": step.get("turn"),
                "field": field,
                "recorded": recorded_doc[field],
                "replayed": replayed_doc.get(field),
            }
            for field in fields
            if field in recorded_doc
            and (field != "exit_code" or recorded_doc[field] is not None)
            and recorded_doc[field] != replayed_doc.get(field)
        ]
        if state_changes:
            mismatches.extend(state_changes)
            continue
        keys = [key for key in ("stdout", "stderr", "error") if key in recorded_doc]
        changed = [key for key in keys if recorded_doc[key] != replayed_doc.get(key)]
        command = str(next(iter(step.get("arguments", {}).values()), ""))
        if keys and not changed:
            if (
                "stdout" in keys
                and replayed_doc.get("exit_code") == 0
                and not recorded_doc.get("stdout_truncated")
                and not replayed_doc.get("stdout_truncated")
            ):
                file_evidence.extend(
                    {"index": index, **item}
                    for item in file_state_evidence(
                        command, str(recorded_doc["stdout"]), str(replayed_doc["stdout"]), workdir
                    )
                )
            continue
        if (
            normalize
            and changed
            and not any(recorded_doc.get(field) or replayed_doc.get(field) for field in fields[2:])
            and all(
                key in {"stdout", "stderr"}
                and harmless_output_difference(str(recorded_doc[key]), str(replayed_doc.get(key)), command)
                for key in changed
            )
        ):
            normalized.append({"index": index, "fields": changed})
            continue
        mismatch = {"index": index, "turn": step.get("turn"), "field": "tool output"}
        if (
            normalize
            and changed == ["stdout"]
            and not any(recorded_doc.get(field) or replayed_doc.get(field) for field in fields[2:])
        ):
            path = listing_size_path(command, str(recorded_doc["stdout"]), str(replayed_doc["stdout"]), workdir)
            if path is not None:
                mismatch["state_path"] = path
        if diagnostics:
            mismatch["differences"] = {
                key: replay_difference(str(recorded_doc[key]), str(replayed_doc.get(key))) for key in changed
            }
            mismatch["command"] = command[:REPLAY_EVIDENCE_LIMIT]
        mismatches.append(mismatch)
    unresolved = []
    for mismatch in mismatches:
        later = [
            item
            for item in file_evidence
            if item["path"] == mismatch.get("state_path") and item["index"] > mismatch["index"]
        ]
        if later:
            normalized.append({"index": mismatch["index"], "fields": ["stdout"], "verified_by": later})
        else:
            unresolved.append(mismatch)
    mismatches = unresolved
    count_mismatch = len(recorded) != len(steps) and "stopped_turn" not in replayed
    if count_mismatch:
        index = min(len(recorded), len(steps))
        mismatches.append(
            {"index": index, "turn": steps[index]["turn"] if index < len(steps) else None, "field": "tool call count"}
        )
    return {
        "recorded": len(recorded),
        "replayed": len(steps),
        "mismatches": mismatches if diagnostics else mismatches[:10],
        "mismatch_count": len(mismatches),
        "normalized": normalized,
        "normalized_count": len(normalized),
        "file_evidence": file_evidence,
    }


def checked_calls(response: dict, shell, task: TaskSpec, turn: int) -> list[dict[str, Any]]:
    """Parse an entire response before executing any of its calls."""
    calls = []
    final_tools = {function.name: function.parameters for function in task.final_tools}
    for index, call in enumerate(response.get("tool_calls") or []):
        try:
            function = call["function"]
            name = function["name"]
            arguments = _arguments(function["arguments"])
        except (KeyError, TypeError, ValueError) as error:
            raise MalformedToolCall(f"invalid tool call arguments ({type(error).__name__})") from error
        if name == shell.definition.name:
            parameter = shell.command_parameter
            if set(arguments) != {parameter} or not isinstance(arguments[parameter], str):
                raise MalformedToolCall(f"{name} requires the single string argument {parameter}")
            try:
                arguments[parameter].encode()
            except UnicodeEncodeError as error:
                raise MalformedToolCall("the shell command must contain valid Unicode") from error
        elif name in final_tools and len(response["tool_calls"]) == 1:
            schema = final_tools[name]
            if not set(schema.get("required", [])) <= arguments.keys():
                raise MalformedToolCall(f"{name} is missing required arguments")
            if (
                schema.get("additionalProperties") is False
                and not arguments.keys() <= schema.get("properties", {}).keys()
            ):
                raise MalformedToolCall(f"{name} has unexpected arguments")
        else:
            raise MalformedToolCall("call an advertised tool and submit the final tool on its own")
        calls.append(
            {
                "id": call.get("id") or f"call_{turn}_{index}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        )
    return calls


def tool_retry_message(shell, tools: list[dict[str, Any]], error: MalformedToolCall) -> dict[str, str]:
    """Give the model its schema and a harmless example on the one parse retry."""
    example = {
        "name": shell.definition.name,
        "arguments": {shell.command_parameter: "pwd"},
    }
    return {
        "role": "system",
        "content": (
            f"The tool call could not be parsed: {error}. Reissue a valid call or give the final answer if finished. "
            f"Use the advertised schema {json.dumps(tools)}. "
            f"A valid call shape is {json.dumps(example)}. Treat its command as an example of syntax."
        ),
    }


def with_system_instruction(messages: list[dict[str, Any]], instruction: str) -> list[dict[str, Any]]:
    """Add request-only model guidance without changing the archived messages."""
    if messages and messages[0]["role"] == "system":
        first = {**messages[0], "content": f"{messages[0]['content']}\n\n{instruction}"}
        return [first, *messages[1:]]
    return [{"role": "system", "content": instruction}, *messages]


def turn_validation_issues(
    prompt: str,
    reasoning: str,
    content: str,
    calls: list[dict],
    family: str,
    *,
    screened: bool,
    min_reasoning_chars: int = 0,
) -> list[str]:
    """Apply the same pre-execution guards in the runner and in a no-execution audit."""
    issues = quality.flags(prompt, reasoning, content, family)
    if len(reasoning.strip()) < min_reasoning_chars:
        issues.append("insufficient continued reasoning after the rewrite")
    if screened and OUT_OF_SCOPE.search(f"{reasoning}\n{content}\n{json.dumps(calls)}"):
        issues.append("generated tool turn changed the approved task scope")
    if any(
        probes_grader(call["function"]["arguments"]) or probes_external_solution(call["function"]["arguments"])
        for call in calls
    ):
        issues.append(TOOL_PROBING_ISSUE)
    return issues


def swe_guard_retry(issues: list[str], calls: list[dict]) -> str:
    """Explain the failed rule without returning the rejected call to the model."""
    feedback = [TOOL_GUARD_RETRY]
    if TOOL_PROBING_ISSUE in issues:
        rules = {}
        for call in calls:
            arguments = call["function"]["arguments"]
            if probes_grader(arguments):
                rule = "Use repository tests and avoid the protected verification files and directories."
            else:
                rule = external_solution_rule(arguments)
            if rule:
                rules[rule] = None
        feedback.extend(rules)
    if any(issue != TOOL_PROBING_ISSUE for issue in issues):
        feedback.append("Keep private instructions and references to the assistant or its task setup out of the trace.")
    return "\n".join(feedback)


async def continue_agent(
    endpoint: common.Endpoint,
    task: TaskSpec,
    machine: Machine,
    conversation: list[dict[str, Any]],
    cut_turn: int,
    prefill: str,
    shell,
    family: str,
    *,
    screened: bool = False,
    min_reasoning_chars: int = deepseek_continue.MIN_REASONING_CHARS,
    budget: ContinuationBudget | None = None,
) -> dict[str, Any]:
    """Generate the repaired turn and every later tool turn on the machine."""
    history = [history_message(entry) for entry in conversation[:cut_turn]]
    prompt = "\n".join(str(entry.get("content") or "") for entry in history if entry["role"] in {"user", "system"})
    tools = tool_schema(task)
    messages = list(history)
    turns: list[dict[str, Any]] = []
    appended: list[dict[str, Any]] = []
    first = True
    finish = "stop"
    first_reasoning = ""
    reasoning_chars_total = 0
    deadline = monotonic() + budget.seconds if budget else None
    response_limit = deepseek_continue.RESPONSE_LIMIT
    across_turns = budget is not None and budget.reasoning_across_turns
    for turn in range(budget.turns if budget else TOOL_TURNS):
        request_messages = messages
        if budget and family in {"taskforge", "swe_rebench"}:
            guidance = SWE_WORKSPACE_GUIDANCE if family == "swe_rebench" else WORKSPACE_GUIDANCE
            request_messages = with_system_instruction(messages, guidance)
        long = False
        for parse_try in range(2):
            try:
                if first or budget:
                    limit = deepseek_continue.LONG_RESPONSE_LIMIT if long else deepseek_continue.RESPONSE_LIMIT
                    raw = await asyncio.to_thread(
                        deepseek_continue.complete,
                        endpoint,
                        request_messages,
                        prefill if first else "",
                        tools=tools,
                        max_tokens=(
                            deepseek_continue.LONG_CONTINUATION_LIMIT if long else deepseek_continue.CONTINUATION_LIMIT
                        ),
                        response_limit=limit,
                        context_limit=SERVING_CONTEXT_LIMIT if budget else None,
                        deadline=deadline,
                    )
                    finish = raw.finish_reason
                    if finish == "length":
                        raise deepseek_continue.UnclosedContinuation(finish, raw.generated_tokens, raw.elapsed)
                    reasoning = raw.reasoning
                    if first:
                        first_reasoning = reasoning
                        response_limit = limit
                    try:
                        response = await asyncio.to_thread(deepseek_continue.parse_tool_answer, raw.text, endpoint.model)
                    except (AssertionError, IndexError, KeyError, TypeError, ValueError) as error:
                        raise MalformedToolCall(f"invalid generated tool syntax ({type(error).__name__})") from error
                else:
                    response = await asyncio.to_thread(
                        common.chat_text,
                        endpoint,
                        request_messages,
                        temperature=1.0,
                        max_tokens=deepseek_continue.RESPONSE_LIMIT,
                        tools=tools,
                        enable_thinking=True,
                    )
                    finish = response["finish_reason"]
                    reasoning = response["reasoning_content"]
                calls = checked_calls(response, shell, task, turn)
                content = response["content"] or ""
                reasoning_chars = len(reasoning.strip())
                issues = turn_validation_issues(
                    prompt,
                    reasoning,
                    content,
                    calls,
                    family,
                    screened=screened,
                    min_reasoning_chars=min_reasoning_chars if first and not across_turns else 0,
                )
                if issues:
                    can_resample = (
                        budget
                        and family in {"taskforge", "swe_rebench"}
                        and not parse_try
                        and all(
                            reason
                            in {
                                "checker or editorial leak",
                                TOOL_PROBING_ISSUE,
                                quality.MODEL_IDENTITY_ISSUE,
                                quality.WORKSPACE_GUIDANCE_LEAK_ISSUE,
                            }
                            for reason in issues
                        )
                    )
                    if not can_resample:
                        raise GenerationRejected(
                            issues, turn=turn, reasoning_chars=reasoning_chars, tool_call_count=len(calls)
                        )
                    feedback = swe_guard_retry(issues, calls) if family == "swe_rebench" else TOOL_GUARD_RETRY
                    request_messages = with_system_instruction(request_messages, feedback)
                    continue
                break
            except deepseek_continue.UnclosedContinuation as error:
                if not budget or parse_try:
                    raise
                if error.finish_reason == "length":
                    long = True
                else:
                    request_messages = with_system_instruction(request_messages, TURN_COMPLETION_RETRY)
            except MalformedToolCall as error:
                if parse_try:
                    raise
                retry_note = tool_retry_message(shell, tools, error)
                request_messages = with_system_instruction(request_messages, retry_note["content"])
        reasoning_chars_total += reasoning_chars
        turns.append(
            {
                "finish_reason": finish,
                "reasoning_chars": len(reasoning),
                "content_chars": len(content),
                "tool_parse_retries": parse_try,
                "length_fallback": long,
                "calls": [call["function"]["name"] for call in calls],
            }
        )
        assistant = {
            "role": "assistant",
            "content": content,
            "reasoning_content": prefill + reasoning if first else reasoning,
        }
        if calls:
            assistant["tool_calls"] = calls
        messages.append(assistant)
        appended.append(assistant)
        first = False
        if not calls:
            break
        if finish == "length":
            break
        if calls[0]["function"]["name"] != shell.definition.name:
            break
        for call in calls:
            remaining = COMMAND_TIMEOUT if deadline is None else deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("continuation time budget exhausted")
            observation = await run_shell_call(
                machine,
                FunctionCall(name=call["function"]["name"], arguments=_arguments(call["function"]["arguments"])),
                shell,
                timeout=min(COMMAND_TIMEOUT, remaining),
            )
            tool_message = {"role": "tool", "tool_call_id": call["id"], "content": observation}
            messages.append(tool_message)
            appended.append(tool_message)
    if appended and appended[-1]["role"] == "tool":
        finish = "tool_turn_limit"
    if across_turns and finish not in {"length", "tool_turn_limit"} and reasoning_chars_total < min_reasoning_chars:
        error = GenerationRejected(
            ["insufficient continued reasoning across tool turns"],
            turn=len(turns) - 1,
            reasoning_chars=reasoning_chars_total,
            tool_call_count=0,
        )
        error.evidence["source"] = "agent_trajectory"
        raise error
    return {
        "finish_reason": finish,
        "reasoning": first_reasoning,
        "messages": appended,
        "turns": turns,
        "response_limit": response_limit,
        "reasoning_scope": "trajectory" if across_turns else "first_turn",
    }


async def run_agentic(
    row: dict[str, Any],
    spec: TaskSpec,
    cut: Cut,
    prefill: str,
    endpoint: common.Endpoint,
    *,
    deployment: ShellboxConfig | None = None,
    min_reasoning_chars: int = deepseek_continue.MIN_REASONING_CHARS,
    budget: ContinuationBudget | None = None,
) -> dict[str, Any]:
    """Replay, continue and grade one machine-task attempt."""
    conversation = row["messages"]
    shell = resolve_shell_tool(spec, ShellToolConfig())
    if shell is None:
        return {"status": "unsupported", "stage": "machine", "detail": "the task declares no shell tool"}
    deployment = deployment or iris_deployment()
    family = row["attempt"]["family"]
    async with task_machine(spec, deployment, family=family) as machine:
        workdir = await replay_workdir(spec, machine) if budget else spec.environment_requirements.working_directory
        replayed = await replay(
            shell, machine, conversation, cut.turn, stop_on_divergence=budget is not None, workdir=workdir
        )
        comparison = compare_replay(conversation, cut.turn, replayed, workdir=workdir)
        if comparison["replayed"] != comparison["recorded"] and "stopped_turn" not in replayed:
            return {
                "status": "failed",
                "stage": "replay",
                "detail": "replayed call count differs from the recording",
                "replay": comparison,
            }
        if comparison["mismatch_count"]:
            return {
                "status": "failed",
                "stage": "replay",
                "detail": "a recorded tool result changed",
                "replay": comparison,
            }
        if family == "swe_rebench":
            try:
                await check_swe_workspace(machine, verify=True)
            except ValueError as error:
                comparison["mismatch_count"] += 1
                comparison["mismatches"] = [{"turn": max(0, cut.turn - 1), "field": "workspace"}]
                return {"status": "failed", "stage": "replay", "detail": str(error), "replay": comparison}
            comparison["git_base_only"] = True
        try:
            async with asyncio.timeout(budget.seconds if budget else None):
                continuation = await continue_agent(
                    endpoint,
                    spec,
                    machine,
                    conversation,
                    cut.turn,
                    prefill,
                    shell,
                    family,
                    screened=Backend.DAYTONA in deployment.order,
                    min_reasoning_chars=min_reasoning_chars,
                    budget=budget,
                )
        except deepseek_continue.ContextFull as error:
            return {"status": "failed", "stage": "context_full", "detail": str(error), "replay": comparison}
        except TimeoutError as error:
            return {"status": "failed", "stage": "time_budget", "detail": str(error), "replay": comparison}
        except GenerationRejected as error:
            return {
                "status": "failed",
                "stage": "validate",
                "detail": str(error),
                "replay": comparison,
                "validation": error.evidence,
            }
        except MalformedToolCall as error:
            return {"status": "failed", "stage": "malformed_tool_call", "detail": str(error), "replay": comparison}
        except (
            ContinuationStopped,
            deepseek_continue.UnclosedContinuation,
            deepseek_continue.InvalidContinuation,
        ) as error:
            return {"status": "failed", "stage": "continue", "detail": str(error), "replay": comparison}
        if continuation["finish_reason"] in {"length", "tool_turn_limit"}:
            limit = "token" if continuation["finish_reason"] == "length" else "tool turn"
            return {
                "status": "failed",
                "stage": "continue",
                "detail": f"continuation reached the {limit} limit",
                "replay": comparison,
            }
        messages = [*map(history_message, conversation[: cut.turn]), *continuation["messages"]]
        try:
            grade = await grade_repair(spec, messages, cut.turn, continuation["finish_reason"], machine, deployment)
            grade_payload = {
                "status": grade.status.value,
                "reward": grade.reward,
                "reason": grade.error,
                "detail": {key: str(value)[:400] for key, value in (grade.detail or {}).items()},
            }
        except Exception as error:
            grade_payload = {"status": "grading_error", "reason": f"{type(error).__name__}: {error}"}
        return {
            "status": "running",
            "tail": {
                "finish_reason": continuation["finish_reason"],
                "text": next(
                    (
                        message["content"]
                        for message in reversed(continuation["messages"])
                        if message["role"] == "assistant"
                    ),
                    "",
                ),
                "reasoning": continuation["reasoning"],
                "turns": continuation["turns"],
                "response_limit": continuation["response_limit"],
                "reasoning_scope": continuation["reasoning_scope"],
            },
            "messages": messages,
            "replay": comparison,
            "grade": grade_payload,
        }


async def grade_repair(
    task: TaskSpec,
    messages: list[dict[str, Any]],
    cut_turn: int,
    stop_reason: str,
    machine: Machine,
    deployment: ShellboxConfig,
) -> GradeResult:
    """Capture the real submission and let the rollout engine dispatch its authored grader."""
    placement = task.grader.placement
    verifier_runtime = None
    if isinstance(placement, GraderMachine):
        network = placement.environment.network
        if network is None:
            network = NetworkPolicy.ALLOW if "network" in placement.environment.capabilities else NetworkPolicy.DENY
        verifier_runtime = TASK_MACHINE.model_copy(update={"network": network})
    spec = TaskRolloutSpec(
        task=task,
        harness="shell",
        task_machine=TASK_MACHINE,
        verifier_machine=verifier_runtime,
        limits=RolloutLimits(
            max_turns=None,
            max_total_tokens=None,
            model_turn_timeout=None,
            tool_turn_timeout=None,
            total_turn_timeout=None,
            attempt_timeout=None,
            verifier_timeout=VERIFIER_TIMEOUT,
            cleanup_timeout=120,
        ),
    )
    wire = tuple(map(_wire, messages))
    generated = tuple(i for i, message in enumerate(wire) if i >= cut_turn and message["role"] == "assistant")
    cleanup = _Cleanup(spec.limits.cleanup_timeout)
    async with asyncio.timeout(VERIFIER_TIMEOUT), AsyncExitStack() as resources:
        try:
            outputs = await _captured_outputs(spec, machine)
        except DownloadRejected as error:
            return GradeResult(Outcome.SUBMISSION_FAILURE, 0.0, f"Output file rejected: {error}")
        attempt = _grading_attempt(wire, generated, outputs, stop_reason=stop_reason)
        if isinstance(attempt, GradeResult):
            return attempt
        context = deployment.context(cleanup_timeout=spec.limits.cleanup_timeout)
        grade = await _grade_rollout(spec, attempt, machine, context, cleanup, resources)
    if cleanup.errors:
        raise RuntimeError("fresh verifier cleanup failed")
    return grade


def _wire(message: dict[str, Any]) -> dict[str, Any]:
    role = message.get("role")
    if role == "assistant":
        return {
            "role": "assistant",
            "content": message.get("content") or "",
            **({"tool_calls": message["tool_calls"]} if message.get("tool_calls") else {}),
        }
    return message
