# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Require a task's prompt to name every output its grader reads.

The static ingest stage inspects one ``TaskSpec`` and extracts the outputs the verifier
depends on: workspace files the grader reads, and the answer formats or markers its
declared specification demands. Every extracted requirement must appear in the task's
prompt or in text the agent can read from its environment. A grader whose required paths
are built dynamically, or whose program is not a readable verifier resource, leaves the
contract undecidable and reports ``UNKNOWN``; those rows route to the QC rubric item
``QC_CRITERION``.

A failed check routes its row to repair, never to rejection: the source stays Pending for
repair and is never Excluded for it.
"""

import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import PurePosixPath

import yaml
from shellbox.machine import DEFAULT_MACHINE_WORKDIR
from verifyit.spec import (
    CsvColumnsSpec,
    GotestSpec,
    JsonSchemaSpec,
    JunitSpec,
    MathProfile,
    MathSpec,
    PytestSpec,
    SchemaFormat,
    ScriptSpec,
    Spec,
    StdioSpec,
    XmlElementsSpec,
)

from taskcompendium.models import (
    GraderMachine,
    NoGrader,
    ScriptGrader,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
    grader_workspace,
    judge_spec,
    verifyit_answer_file,
    verifyit_spec,
)
from taskcompendium.pipeline.models import PROMPT_CONTRACT_CHECK, CheckResult, CheckStatus
from taskcompendium.runtime.grading import JUDGE_SPEC_PATH, SPEC_PATH, STATE_PATH
from taskcompendium.runtime.resources import resource_bytes

QC_CRITERION = "does the prompt specify every output the grader needs?"
"""The rubric item an undecidable row is routed to."""

WORKSPACE_ROOTS = ("/app", "/workspace")
"""Directories a task's agent workspace is conventionally mounted at."""

SYSTEM_ROOTS = ("/bin", "/dev", "/etc", "/lib", "/lib64", "/nix", "/proc", "/sbin", "/sys", "/tmp", "/usr", "/var")
"""Paths the environment supplies; the solver is never asked to write them."""

PRIVATE_ROOTS = ("/tests", "/logs", "/solution")
"""Grader and oracle roots the solver cannot write."""

RUNTIME_PATHS = (JUDGE_SPEC_PATH, SPEC_PATH, STATE_PATH, "/logs/verifier/verdict.json")
"""Files the grading runtime writes for the grader."""

FILE_SUFFIXES = frozenset(
    {
        "c",
        "cc",
        "cfg",
        "cpp",
        "csv",
        "db",
        "gif",
        "go",
        "h",
        "hpp",
        "html",
        "ini",
        "ipynb",
        "java",
        "jl",
        "jpg",
        "js",
        "json",
        "jsonl",
        "md",
        "pdf",
        "php",
        "png",
        "py",
        "r",
        "rb",
        "rs",
        "sh",
        "sql",
        "sqlite",
        "svg",
        "tex",
        "toml",
        "ts",
        "tsv",
        "txt",
        "xml",
        "yaml",
        "yml",
    }
)
"""Suffixes that make a quoted token a file rather than prose."""

MAX_INSTRUCTION_CHARS = 400_000
"""Longest mounted text instruction the checker reads."""

MAX_PROGRAM_CHARS = 400_000
"""Longest grader program the checker reads."""

MAX_SCANNED_PROGRAMS = 8
"""Programs the checker follows from one grader entry point."""

MAX_DECLARED_KEYS = 12
"""Declared answer keys the checker requires by name."""

INLINE_PROGRAM = "inline command"
"""The label of a program the grader passes as its own command string."""

QUOTED = re.compile(r'"(?P<double>[^"\n]{1,200})"|\'(?P<single>[^\'\n]{1,200})\'|`(?P<backtick>[^`\n]{1,200})`')
WRITE_CONTEXT = re.compile(
    r"open\s*\([^)\n]*[\"'](?:w|wb|a|ab|x|xb)[\"']|write_text|write_bytes|\.write\s*\(|json\.dump\s*\("
    r"|shutil\.copy|mkdir|makedirs|touch\b|(?:^|[^<])>\s*[\"']?(?:/|[\w.-]+/|[\w-]+\.\w+)|\bcp\s|\bmv\s",
    re.IGNORECASE,
)
"""A line that produces a file rather than reading an existing one."""

PATH_CONTEXT = re.compile(
    r"open\s*\(|\bPath\s*\(|read_text|read_bytes|write_text|write_bytes|exists\s*\(|isfile|isdir"
    r"|\bcat\s|<\s*[\"']?$|\bcp\s|\bmv\s|\btar\s|shutil|pytest|\bpython3?\s",
    re.IGNORECASE,
)
"""A line that uses a bare file name as a path rather than as a value to compare."""
PROGRAM_MENTION = re.compile(r"[\w./-]+\.(?:py|sh)\b")
DYNAMIC_READ = re.compile(r"\b(?:glob|iglob|rglob|walk|scandir|listdir|iterdir)\s*\(")
DYNAMIC_PATH = re.compile(r"\{[^{}]*\}|\$\{[^}]*\}|%\([^)]*\)[sdrf]|%[sdrf]\b")
SCHEMA_FORMATS = {SchemaFormat.JSON: "json", SchemaFormat.YAML: "yaml", SchemaFormat.TOML: "toml"}
DIRECTORY_ASSIGNMENT = re.compile(r"(?m)^\s*([A-Za-z_]\w*)\s*=\s*(?:Path|PurePosixPath)\(\s*[\"'](/[^\"']+)[\"']\s*\)")
PATH_ASSIGNMENT = re.compile(r"(?m)^\s*([A-Za-z_]\w*)\s*(?::[^=]+)?=\s*[\"'](/[^\"']+)[\"']\s*$")
JOINED_PATH = re.compile(
    r"(?:Path|PurePosixPath)\(\s*[\"'](/[^\"']+)[\"']\s*\)\s*/\s*[\"']([^\"'\n]+)[\"']"
    r"|os\.path\.join\(\s*[\"'](/[^\"']+)[\"']\s*,\s*[\"']([^\"'\n]+)[\"']"
)
JOINED_DIRECTORY = re.compile(r"\b([A-Za-z_]\w*)\s*/\s*[\"']([^\"'\n]+)[\"']")
"""Path-join shapes graders use to name one file in a fixed workspace directory."""
SCHEMA_FORMATS = {SchemaFormat.JSON: "json", SchemaFormat.YAML: "yaml", SchemaFormat.TOML: "toml"}
"""The answer format each declared schema format demands by name."""
"""The answer format each declared schema format demands by name."""


class OutputContractKind(StrEnum):
    WORKSPACE_PATH = "workspace_path"
    """A file the solver must leave in the workspace."""

    ANSWER_FORMAT = "answer_format"
    """An answer marker, tag, key or serialization the grader reads."""


class ContractStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class OutputContract:
    """One output the grader depends on, with the tokens that satisfy a mention of it."""

    kind: OutputContractKind
    value: str
    """The requirement as reported when the prompt omits it."""
    origin: str
    """Where the grader's dependency was read from."""
    matches: tuple[str, ...] = ()

    def named_by(self, text: str) -> bool:
        tokens = self.matches or (self.value,)
        if self.kind is OutputContractKind.WORKSPACE_PATH:
            return any(_path_named(text, token) for token in tokens)
        return any(_marker_named(text, token) for token in tokens)


@dataclass(frozen=True)
class PromptContract:
    """Every extracted requirement, the ones no visible text names, and undecidable reasons."""

    requirements: tuple[OutputContract, ...]
    missing: tuple[OutputContract, ...]
    unknown: tuple[str, ...] = ()

    @property
    def status(self) -> ContractStatus:
        if self.unknown:
            return ContractStatus.UNKNOWN
        return ContractStatus.FAIL if self.missing else ContractStatus.PASS


def _marker_named(text: str, marker: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(marker)}(?![A-Za-z0-9_])", text, re.IGNORECASE) is not None


def _path_named(text: str, token: str) -> bool:
    """A path is named by itself or by its base name, so a workspace-relative mention counts."""
    if token.startswith("/"):
        if token in text:
            return True
        token = PurePosixPath(token).name
    return re.search(rf"(?<![\w./-]){re.escape(token)}(?![\w/])", text) is not None


def readable_text(payload: bytes, limit: int) -> str:
    """Decode bounded text a program or instruction can be read from; binary content reads empty."""
    if len(payload) > limit or b"\0" in payload:
        return ""
    try:
        return payload.decode()
    except UnicodeDecodeError:
        return ""


def solver_text(task: TaskSpec) -> str:
    """All text the solver can read: the conversation and its mounted text resources."""
    parts = [event.content for event in task.context.events if isinstance(event, TextMessage)]
    for resource in (*task.resources.all, *task.resources.worker):
        content = readable_text(resource_bytes(resource), MAX_INSTRUCTION_CHARS)
        if content:
            parts.append(content)
    return "\n".join(parts)


def _verifier_texts(task: TaskSpec) -> dict[str, str]:
    texts = {}
    for resource in task.resources.verifier:
        content = readable_text(resource_bytes(resource), MAX_PROGRAM_CHARS)
        if content:
            texts[resource.path] = content
    return texts


def _resolve_program(token: str, texts: dict[str, str]) -> str | None:
    """Match an argv entry or a source mention to a readable verifier resource."""
    candidate = token.removeprefix("/tests/").removeprefix("./")
    if candidate in texts:
        return candidate
    name = PurePosixPath(candidate).name
    return next((path for path in texts if PurePosixPath(path).name == name), None)


def _resolve_module(module: str, texts: dict[str, str]) -> str | None:
    """Match a ``-m`` module path to its readable source under the tests directory."""
    return _resolve_program(module.replace(".", "/") + ".py", texts)


def _path_like(token: str) -> bool:
    """A token names a file only when its last segment carries a known suffix.

    Placeholders are removed first, so a formatted path is still recognized as a path before
    it makes the program's read set undecidable; prose in braces is not a path at all.
    """
    name = DYNAMIC_PATH.sub("X", PurePosixPath(token).name).replace("*", "X").replace("?", "X")
    head, _, suffix = name.rpartition(".")
    return bool(head) and suffix.lower() in FILE_SUFFIXES


def _quoted_paths(source: str) -> tuple[list[str], list[str]]:
    """Literal file paths a program names, and the path templates or globs it builds dynamically.

    A quoted token is a file only when its last segment carries a known suffix, so unit
    strings and media types ("mW/m2", "application/json") stay out of the contract. A shell
    expansion names no fixed file and a formatted template names a whole read set, which
    makes the program's contract undecidable.
    """
    literals, dynamic = [], []
    for match in QUOTED.finditer(source):
        token = next(value for value in match.groupdict().values() if value is not None).strip()
        if not token or "://" in token or " " in token or token.startswith("-"):
            continue
        if not _path_like(token) or ".." in PurePosixPath(token).parts:
            continue
        if DYNAMIC_PATH.search(token) or "*" in token or "?" in token:
            dynamic.append(token)
            continue
        if "$" in token:
            continue
        literals.append(token)
    return literals, dynamic


def _under(path: str, roots: tuple[str, ...]) -> bool:
    candidate = PurePosixPath(path)
    return any(candidate.is_relative_to(root) for root in roots)


def _workspace_roots(task: TaskSpec) -> tuple[str, ...]:
    """Directories the solver may write: the declared workspace and declared output parents."""
    roots = list(WORKSPACE_ROOTS)
    roots.append(_program_workspace(task))
    if task.environment_requirements.working_directory:
        roots.append(task.environment_requirements.working_directory)
    roots.extend(str(PurePosixPath(path).parent) for path in task.output_paths)
    return tuple(root for root in dict.fromkeys(roots) if _workspace_shaped(root))


def _workspace_shaped(root: str) -> bool:
    """A workspace root is a named directory below the filesystem root, never "/" itself."""
    return root.startswith("/") and len(PurePosixPath(root).parts) >= 2


def _joined_paths(source: str) -> tuple[dict[str, bool], set[str]]:
    """Files a program names by joining a fixed directory with a file name, and their file parts.

    Each is keyed by its absolute path with whether the joining line writes it, so a prepared
    file is environment content rather than a solver deliverable.
    """
    directories = dict(DIRECTORY_ASSIGNMENT.findall(source))
    joined: dict[str, bool] = {}
    files: set[str] = set()
    for line in source.splitlines():
        written = WRITE_CONTEXT.search(line) is not None
        for inline_base, inline_file, call_base, call_file in JOINED_PATH.findall(line):
            base, name = (inline_base or call_base), (inline_file or call_file)
            if not _path_like(name):
                continue
            joined[f"{base.rstrip('/')}/{name}"] = written
            files.add(name)
        for variable, name in JOINED_DIRECTORY.findall(line):
            if variable in directories and _path_like(name):
                joined[f"{directories[variable].rstrip('/')}/{name}"] = written
                files.add(name)
    return joined, files


def _path_context(source: str, literal: str) -> bool:
    """Whether a bare file name is used in a path expression, not compared as a value."""
    return any(literal in line and PATH_CONTEXT.search(line) for line in source.splitlines())


def _line_contains(source: str, literal: str, marker: str) -> bool:
    """Whether ``literal`` appears on a line that also names ``marker``, such as ``__file__``."""
    return any(literal in line and marker in line for line in source.splitlines())


def _runtime_provided(task: TaskSpec) -> set[str]:
    """Files the grading runtime writes for the grader rather than the solver."""
    provided = set(RUNTIME_PATHS)
    grader = task.grader
    if isinstance(grader, ScriptGrader):
        provided.add(grader.conversation_path)
        if grader.answer_path is not None:
            provided.add(grader.answer_path)
    elif isinstance(grader, VerifyitGrader) and grader.placement is not None:
        answer = verifyit_answer_file(verifyit_spec(grader))
        if answer is not None:
            provided.add(answer)
    judge = judge_spec(grader)
    if judge is not None and judge.output:
        provided.add(judge.output)
    return provided


def _environment_provided(task: TaskSpec, roots: tuple[str, ...]) -> set[str]:
    """Absolute paths the agent's environment supplies rather than the solver."""
    provided = _runtime_provided(task)
    for resource in (*task.resources.all, *task.resources.worker):
        provided.add(resource.path)
        provided.update(str(PurePosixPath(root) / resource.path) for root in roots)
    for command in task.environment_requirements.setup_commands:
        literals, _ = _quoted_paths(command)
        provided.update(literals)
    return provided


def _is_agent_output(candidate: str, provided: set[str], roots: tuple[str, ...], declared: tuple[str, ...]) -> bool:
    """Whether a read path is an output the solver must produce.

    The agent's machine supplies image content, mounted inputs and runtime files; those are
    not requirements. A read path outside every workspace root is environment content too,
    because the solver is not asked to write there. A declared output path is a requirement
    wherever it lives.
    """
    if candidate in provided or candidate in declared:
        return False
    if _under(candidate, PRIVATE_ROOTS) or _under(candidate, SYSTEM_ROOTS):
        return False
    return _under(candidate, roots) or not candidate.startswith("/")


def _requirement(kind: OutputContractKind, value: str, origin: str, matches: tuple[str, ...]) -> OutputContract:
    return OutputContract(kind=kind, value=value, origin=origin, matches=tuple(dict.fromkeys(matches)))


def _path_requirement(path: str, origin: str, roots: tuple[str, ...]) -> OutputContract:
    matches = [path]
    if path.startswith("/"):
        matches.append(PurePosixPath(path).name)
        matches.extend(
            str(PurePosixPath(path).relative_to(root)) for root in roots if PurePosixPath(path).is_relative_to(root)
        )
    return _requirement(OutputContractKind.WORKSPACE_PATH, path, origin, tuple(matches))


def _declared_keys(payload: str) -> tuple[str, ...] | None:
    """The schema's required keys, or ``None`` when the schema itself is unreadable."""
    try:
        parsed = yaml.safe_load(payload)
    except yaml.YAMLError:
        return None
    if not isinstance(parsed, dict):
        return None
    required = parsed.get("required", [])
    if not isinstance(required, list):
        return None
    keys = tuple(str(key) for key in required if isinstance(key, str) and 0 < len(key) <= 40)
    return keys[:MAX_DECLARED_KEYS]


def _command_contracts(command: str, origin: str) -> list[OutputContract]:
    """The files a workspace command names, quoted or as plain shell words."""
    literals, _ = _quoted_paths(command)
    words = [
        word
        for word in re.split(r"\s+", command)
        if _path_like(word) and ".." not in PurePosixPath(word).parts and not DYNAMIC_PATH.search(word)
    ]
    return [_path_requirement(token, origin, WORKSPACE_ROOTS) for token in dict.fromkeys((*literals, *words))]


def _declared_spec_contracts(task: TaskSpec, texts: dict[str, str]) -> tuple[list[OutputContract], list[str]]:
    """Formats, tags, keys and candidate files the declared verifier specification names."""
    grader = task.grader
    if not isinstance(grader, VerifyitGrader):
        return [], []
    spec: Spec = verifyit_spec(grader)
    contracts: list[OutputContract] = []
    unknown: list[str] = []
    if isinstance(spec, JsonSchemaSpec):
        answer_format = SCHEMA_FORMATS[spec.format]
        contracts.append(
            _requirement(
                OutputContractKind.ANSWER_FORMAT, f"{answer_format} answer", "verifyit json-schema", (answer_format,)
            )
        )
        schema = _resolve_program(spec.schema, texts)
        keys = () if schema is None else _declared_keys(texts[schema])
        if schema is None:
            unknown.append(f"the JSON schema {spec.schema} is not a readable verifier resource")
        elif keys is None:
            unknown.append(f"the JSON schema {spec.schema} declares no readable required keys")
        else:
            contracts.extend(
                _requirement(OutputContractKind.ANSWER_FORMAT, f"schema key {key}", "verifyit json-schema", (key,))
                for key in keys
            )
    elif isinstance(spec, XmlElementsSpec):
        contracts.extend(
            _requirement(OutputContractKind.ANSWER_FORMAT, f"XML element {name}", "verifyit xml-elements", (name,))
            for name in spec.required
        )
        if spec.any_of:
            contracts.append(
                _requirement(
                    OutputContractKind.ANSWER_FORMAT,
                    f"one of the XML elements {', '.join(spec.any_of)}",
                    "verifyit xml-elements",
                    spec.any_of,
                )
            )
    elif isinstance(spec, CsvColumnsSpec):
        contracts.append(_requirement(OutputContractKind.ANSWER_FORMAT, "CSV answer", "verifyit csv-columns", ("csv",)))
        contracts.extend(
            _requirement(OutputContractKind.ANSWER_FORMAT, f"CSV column {name}", "verifyit csv-columns", (name,))
            for name in spec.required
        )
        if spec.any_of:
            contracts.append(
                _requirement(
                    OutputContractKind.ANSWER_FORMAT,
                    f"one of the CSV columns {', '.join(spec.any_of)}",
                    "verifyit csv-columns",
                    spec.any_of,
                )
            )
    elif isinstance(spec, MathSpec) and spec.profile is MathProfile.BOXED:
        contracts.append(_requirement(OutputContractKind.ANSWER_FORMAT, "\\boxed{} answer", "verifyit math", ("boxed",)))
    elif isinstance(spec, PytestSpec):
        contracts.extend(
            _requirement(OutputContractKind.WORKSPACE_PATH, module, "verifyit pytest candidate module", (module,))
            for module in spec.candidate_modules
        )
        if not spec.candidate_modules:
            unknown.append("the pytest grader declares no candidate module the solver must write")
    elif isinstance(spec, StdioSpec | JunitSpec):
        contracts.extend(_command_contracts(spec.command, "verifyit workspace command"))
        contracts.extend(
            _command_contracts(spec.build, "verifyit workspace build") if isinstance(spec, StdioSpec) else []
        )
        if not contracts:
            unknown.append("the workspace command names no file the solver must write")
    elif isinstance(spec, GotestSpec):
        contracts.extend(_command_contracts(" ".join(spec.args), "verifyit gotest arguments"))
        if not contracts:
            unknown.append("the gotest grader names no file the solver must write")
    elif isinstance(spec, ScriptSpec):
        if _resolve_program(spec.path, texts) is None:
            unknown.append(f"the verifyit script {spec.path} is not a readable verifier resource")
    return contracts, unknown


def _program_contracts(
    task: TaskSpec, texts: dict[str, str], roots: tuple[str, ...], provided: set[str]
) -> tuple[list[OutputContract], list[str]]:
    """Workspace paths read by a script grader's programs, and undecidable reasons."""
    grader = task.grader
    contracts: list[OutputContract] = []
    unknown: list[str] = []
    declared = task.output_paths
    queue: list[tuple[str, str]] = []
    if isinstance(grader, ScriptGrader):
        tokens = list(grader.argv)
        if isinstance(grader.placement, GraderMachine):
            for command in grader.placement.collect:
                tokens.extend(command.argv)
            contracts.extend(
                _path_requirement(artifact.source, "grader artifact", roots)
                for artifact in grader.placement.artifacts
                if not _under(artifact.source, (*PRIVATE_ROOTS, *SYSTEM_ROOTS))
            )
        for index, token in enumerate(tokens):
            if resolved := _resolve_program(token, texts):
                queue.append((resolved, texts[resolved]))
            queue.extend(
                (resolved, texts[resolved])
                for mention in PROGRAM_MENTION.findall(token)
                if (resolved := _resolve_program(mention, texts)) is not None
            )
            if index and tokens[index - 1] in {"-c", "--command", "-e", "--eval", "-"}:
                queue.append((INLINE_PROGRAM, token))
            if index and tokens[index - 1] == "-m" and (module := _resolve_module(token, texts)) is not None:
                queue.append((module, texts[module]))
            if token.startswith("/") and _is_agent_output(token, provided, roots, declared):
                contracts.append(_path_requirement(token, "grader command line", roots))
    elif isinstance(grader, VerifyitGrader):
        spec = verifyit_spec(grader)
        if isinstance(spec, ScriptSpec) and (program := _resolve_program(spec.path, texts)) is not None:
            queue.append((program, texts[program]))
    dynamic = False
    scanned: set[str] = set()
    workspace = _program_workspace(task)
    while queue and len(scanned) < MAX_SCANNED_PROGRAMS:
        label, source = queue.pop()
        if label in scanned:
            continue
        scanned.add(label)
        literals, templates = _quoted_paths(source)
        program_reads_dynamically = bool(templates) or DYNAMIC_READ.search(source) is not None
        dynamic = dynamic or program_reads_dynamically
        joined, joined_files = _joined_paths(source)
        for path, written in joined.items():
            if written:
                provided.add(path)
            elif not program_reads_dynamically and _is_agent_output(path, provided, roots, declared):
                contracts.append(_path_requirement(path, f"grader program {label}", roots))
        produced = {literal for literal in literals if _written(source, literal)}
        for literal in literals:
            if not literal.startswith("/") and literal in joined_files:
                continue  # The join above decides this file's absolute path.
            if _line_contains(source, literal, "__file__"):
                continue  # A grader-local file lives beside the program, not in the workspace.
            if not literal.startswith("/") and not _path_context(source, literal):
                continue  # A bare name compared as a value is not a workspace path.
            path = literal if literal.startswith("/") else str(PurePosixPath(workspace) / literal)
            if literal in produced:
                provided.add(path)
                continue
            if program_reads_dynamically:
                # The program's whole read set is undecidable, so its literals are not a fixed contract.
                continue
            if _is_agent_output(path, provided, roots, declared):
                contracts.append(_path_requirement(path, f"grader program {label}", roots))
        queue.extend(
            (nested, texts[nested])
            for mention in PROGRAM_MENTION.findall(source)
            if (nested := _resolve_program(mention, texts)) is not None and nested not in scanned
        )
    if isinstance(grader, ScriptGrader) and not scanned and not contracts:
        unknown.append("the grader program is not a readable verifier resource")
    if dynamic:
        unknown.append("the grader program builds the paths it reads dynamically")
    return contracts, unknown


def _written(source: str, literal: str) -> bool:
    """Whether the program produces ``literal``, directly or through a variable that holds it."""
    names = {name for name, path in PATH_ASSIGNMENT.findall(source) if path == literal}
    return any(
        (literal in line or any(re.search(rf"\b{re.escape(name)}\b", line) for name in names))
        and WRITE_CONTEXT.search(line)
        for line in source.splitlines()
    )


def _program_workspace(task: TaskSpec) -> str:
    """The directory a relative read resolves in: the grader's, the task's, or the machine's."""
    return grader_workspace(task.grader) or task.environment_requirements.working_directory or DEFAULT_MACHINE_WORKDIR


def output_contracts(task: TaskSpec) -> tuple[tuple[OutputContract, ...], tuple[str, ...]]:
    """Extract every declared output and undecidable reason from one task."""
    if isinstance(task.grader, NoGrader):
        return (), ()
    texts = _verifier_texts(task)
    roots = _workspace_roots(task)
    provided = _environment_provided(task, roots)
    contracts = [_path_requirement(path, "declared output path", roots) for path in task.output_paths]
    spec_contracts, unknown = _declared_spec_contracts(task, texts)
    program_contracts, program_unknown = _program_contracts(task, texts, roots, provided)
    contracts.extend(spec_contracts)
    contracts.extend(program_contracts)
    return tuple(dict.fromkeys(contracts)), tuple(dict.fromkeys((*unknown, *program_unknown)))


def prompt_contract(task: TaskSpec) -> PromptContract:
    """Check that the prompt or environment text names every extracted output."""
    requirements, unknown = output_contracts(task)
    visible = solver_text(task)
    missing = tuple(requirement for requirement in requirements if not requirement.named_by(visible))
    return PromptContract(requirements, missing, unknown)


def prompt_contract_check(task: TaskSpec) -> CheckResult:
    """Report the static output contract as a curation check result."""
    contract = prompt_contract(task)
    if contract.status is ContractStatus.UNKNOWN:
        detail = "; ".join(contract.unknown)
        if contract.missing:
            detail += "; also unnamed: " + ", ".join(item.value for item in contract.missing)
        return CheckResult(check=PROMPT_CONTRACT_CHECK, status=CheckStatus.UNKNOWN, detail=detail)
    if contract.status is ContractStatus.FAIL:
        unnamed = "; ".join(f"{item.value} ({item.origin})" for item in contract.missing)
        return CheckResult(
            check=PROMPT_CONTRACT_CHECK,
            status=CheckStatus.FAIL,
            detail=f"No prompt or environment text names {unnamed}; repair the prompt, then resume",
        )
    named = ", ".join(item.value for item in contract.requirements) or "no grader output"
    return CheckResult(check=PROMPT_CONTRACT_CHECK, status=CheckStatus.PASS, detail=f"Named: {named}")
