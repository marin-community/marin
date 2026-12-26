# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Apply reviewed, hash-pinned repairs to directory-capture pytest tasks (#12449)."""

import ast
import hashlib
import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import accumulate

from shellbox.context import ShellboxContext
from shellbox.image import InlineFile
from verifyit.spec import PytestSpec

from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import (
    AnswerType,
    GraderMachine,
    GradingAttempt,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
    grader_environment,
    verifyit_spec,
)
from taskcompendium.pipeline.controls import control_machine_spec
from taskcompendium.pipeline.models import Controls
from taskcompendium.pipeline.repair_records import RepairFinding
from taskcompendium.runtime.grading import grade_empty_in_sandbox, grade_in_sandbox
from taskcompendium.runtime.resources import inline_resource, resource_bytes

REPAIR_ID = "pytest.missing-submission-import"
REPAIR_VERSION = "1"

_MISSING_IMPORT_PREFIX = "pytest tests require modules missing from the grader environment: "
_WORKSPACE_NAME = re.compile(r"(?<![\w/])/app/([A-Za-z_]\w*)(\.py)?(?!\w|\.\w)")
_PACKAGE_WORD = re.compile(r"\b(?:package|pacote)\b", re.IGNORECASE)
_WRITE_VERB = re.compile(r"\b(?:create|implement|write|save|place|build)\b", re.IGNORECASE)
_FILE_INSTRUCTION = re.compile(r"\b(?:create|implement|write|save|place)\b.*\b(?:file|module)\b", re.IGNORECASE)
_FILE_DESCRIPTION = re.compile(r"^\s*(?:[-*]\s+)?a\s+(?:single\s+)?(?:python\s+)?(?:file|module)\s+at\s+", re.IGNORECASE)
_PACKAGE_DESCRIPTION = re.compile(r"^\s*(?:[-*]\s+)?(?:a\s+(?:python\s+)?package|um\s+pacote)\b", re.IGNORECASE)
_PROVIDED = re.compile(r"\b(?:existing|provided|preinstalled|already installed|do not modify)\b", re.IGNORECASE)
_SOLUTION_REFERENCE = re.compile(r"\bsolution\.py\b|/app/solution\b|\b(?:from|import)\s+solution\b")
_APP_LAYOUT = re.compile(r"\b(?:package|project|directory) layout\b.*\b(?:under|in|at)\s+`?/app/?`?(?![\w/])", re.I)
_RELATIVE_DIRECTORY = re.compile(r"^(?P<indent>[ \t]*)[-*][ \t]+`?(?P<name>[A-Za-z_]\w*)/`?(?:\s|$)")
_INIT_FILE = re.compile(r"^[ \t]*[-*][ \t]+`?__init__\.py\b")


class ImportFindingKind(StrEnum):
    MISSING_DECLARATION = "missing_declaration"
    TEST_IMPORT_MISMATCH = "test_import_mismatch"
    UNATTRIBUTED = "unattributed"


@dataclass(frozen=True)
class ImportFinding:
    kind: ImportFindingKind
    missing_modules: tuple[str, ...]
    prompt_modules: tuple[str, ...]
    add_candidate_modules: tuple[str, ...] = ()
    record: RepairFinding | None = None


@dataclass(frozen=True)
class VerifierEdit:
    """Replace a reviewed verifier source file, never an agent or oracle file."""

    path: str
    original_sha256: str
    replacement: bytes


@dataclass(frozen=True)
class PytestTaskRepair:
    """One task's reviewed fixes; omitted fields leave the original contract intact.

    Module declarations come from the public task contract. A test replacement
    fixes a reviewed prompt/test mismatch.
    """

    task_sha256: str
    candidate_modules: tuple[str, ...] | None = None
    verifier_edits: tuple[VerifierEdit, ...] = ()


@dataclass(frozen=True)
class RepairVerification:
    original_empty: GradeResult
    original_correct: GradeResult | None
    repaired_empty: GradeResult
    repaired_correct: GradeResult | None
    verified_task: TaskSpec | None


def _pytest_grader(task: TaskSpec) -> VerifyitGrader | None:
    grader = task.grader
    if (
        task.output_paths != ("/app",)
        or task.answer_type != AnswerType.FILE
        or not isinstance(grader, VerifyitGrader)
        or grader.mode != "pytest"
        or not isinstance(grader.placement, GraderMachine)
    ):
        return None
    return grader


def _module_overlap(left: str, right: str) -> bool:
    return left == right or left.startswith(right + ".") or right.startswith(left + ".")


def _missing_imports(empty: GradeResult) -> tuple[str, ...]:
    message = empty.error or ""
    if empty.status != Outcome.INVALID_TASK or not message.startswith(_MISSING_IMPORT_PREFIX):
        return ()
    missing = tuple(message.removeprefix(_MISSING_IMPORT_PREFIX).split(", "))
    if any(not all(part.isidentifier() for part in module.split(".")) for module in missing):
        return ()
    return missing


def find_missing_declarations(
    task: TaskSpec, empty: GradeResult, public_deliverables: tuple[str, ...]
) -> tuple[str, ...]:
    """Find only confirmed ownership gaps in a forced empty replay's Verifyit verdict.

    ``public_deliverables`` must come from a reviewed source contract independent
    of the traceback. Do not classify mixed failures or invent module ownership.
    A missing parent package returns the declared public child, not a broader
    namespace. An empty result is a non-match, not a clean bill of health.
    """
    grader = _pytest_grader(task)
    if grader is None or not public_deliverables or not (missing := _missing_imports(empty)):
        return ()

    spec = verifyit_spec(grader)
    assert isinstance(spec, PytestSpec)
    additions = set()
    for module in missing:
        if any(_module_overlap(module, declared) for declared in spec.candidate_modules):
            return ()
        owners = {name for name in public_deliverables if name == module or name.startswith(module + ".")}
        if not owners:
            return ()
        additions.update(owners)
    return tuple(sorted(additions))


def _prompt_modules(text: str, declared: tuple[str, ...]) -> tuple[str, ...]:
    modules = set()
    for line in text.splitlines():
        if _PROVIDED.search(line):
            continue
        for match in _WORKSPACE_NAME.finditer(line):
            name, suffix = match.groups()
            if f"app.{name}" not in declared:
                continue
            if suffix == ".py" and (_FILE_INSTRUCTION.search(line) or _FILE_DESCRIPTION.search(line)):
                modules.add(name)
            elif suffix is None and (
                (_PACKAGE_WORD.search(line) and (_WRITE_VERB.search(line) or _PACKAGE_DESCRIPTION.search(line)))
                or re.search(rf"(?m)^\s*[-*]\s+`?{re.escape(name)}/__init__\.py\b", text)
            ):
                modules.add(name)
    return tuple(sorted(modules))


def _relative_packages(text: str) -> set[str]:
    """Read package directories from an explicit /app layout with a nested __init__.py."""
    packages = set()
    lines = text.splitlines()
    for index, heading in enumerate(lines):
        if not _APP_LAYOUT.search(heading) or _PROVIDED.search(heading):
            continue
        for position in range(index + 1, min(index + 25, len(lines))):
            line = lines[position]
            if line.strip() and not line.lstrip().startswith(("- ", "* ")):
                break
            match = _RELATIVE_DIRECTORY.match(line)
            if not match or _PROVIDED.search(line):
                continue
            indent = len(match["indent"])
            for child in lines[position + 1 : position + 8]:
                if not child.strip():
                    continue
                if len(child) - len(child.lstrip(" \t")) <= indent:
                    break
                if _INIT_FILE.match(child) and not _PROVIDED.search(child):
                    packages.add(match["name"])
                    break
    return packages


def _selected_tests(task: TaskSpec, spec: PytestSpec) -> Iterator[tuple[str, bytes]]:
    paths = {path.removeprefix("/tests/").removeprefix("../tests/") for path in spec.paths}
    for resource in task.resources.verifier:
        if resource.path not in paths or not isinstance(resource.source, InlineFile):
            continue
        yield resource.path, resource_bytes(resource)


def _literal_import(node: ast.AST) -> ast.Constant | None:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "importlib"
        and node.func.attr == "import_module"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ):
        return node.args[0]
    return None


def _verifier_imports(task: TaskSpec, spec: PytestSpec, module: str) -> bool:
    def matches(name: str) -> bool:
        return name == module or name.startswith(module + ".")

    for path, source in _selected_tests(task, spec):
        try:
            tree = ast.parse(source, filename=path)
        except (SyntaxError, ValueError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and matches(node.module):
                return True
            if isinstance(node, ast.Import) and any(matches(alias.name) for alias in node.names):
                return True
            if (literal := _literal_import(node)) is not None:
                name = literal.value
                if isinstance(name, str) and matches(name):
                    return True
    return False


def detect_pytest_missing_submission_import(task: TaskSpec, empty: GradeResult) -> ImportFinding | None:
    """Detect submission import defects after a forced-empty pytest replay.

    Corroborate explicit paths with the existing `app.` declaration. For a
    relative /app package layout, require both a listed __init__.py and an
    import of that package from a selected verifier. Results suggest repairs;
    they do not authorize changes or admission.
    """
    grader = _pytest_grader(task)
    if grader is None or not (missing := _missing_imports(empty)):
        return None
    spec = verifyit_spec(grader)
    assert isinstance(spec, PytestSpec)
    text = "\n".join(
        event.content for event in task.context.events if isinstance(event, TextMessage) and event.role == "user"
    )
    public = _prompt_modules(text, spec.candidate_modules)
    relative = {name for name in _relative_packages(text) if name in missing and _verifier_imports(task, spec, name)}
    public = tuple(sorted(set(public) | relative))

    def detected(kind: ImportFindingKind, additions: tuple[str, ...] = ()) -> ImportFinding:
        record = RepairFinding(
            repair_id=REPAIR_ID,
            repair_version=REPAIR_VERSION,
            defect=kind,
            source=task.source,
            input_sha256=canonical_sha256(task.model_dump(mode="json")),
        )
        return ImportFinding(kind, missing, public, additions, record)

    if additions := find_missing_declarations(task, empty, public):
        return detected(ImportFindingKind.MISSING_DECLARATION, additions)
    if (
        missing == ("solution",)
        and public
        and not _SOLUTION_REFERENCE.search(text)
        and not any(_module_overlap("solution", module.removeprefix("app.")) for module in spec.candidate_modules)
        and _verifier_imports(task, spec, "solution")
    ):
        return detected(ImportFindingKind.TEST_IMPORT_MISMATCH)
    return ImportFinding(ImportFindingKind.UNATTRIBUTED, missing, public)


def _rewrite_solution_imports(source: bytes, target: str) -> bytes:
    """Change only AST-confirmed solution imports, preserving local names and other bytes."""
    text = source.decode("utf-8")
    tree = ast.parse(text)
    offsets = list(accumulate((len(line) for line in source.splitlines(keepends=True)), initial=0))
    edits = []
    replacement = target.encode()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "solution" and node.level == 0:
            start = offsets[node.lineno - 1] + node.col_offset
            assert node.end_lineno is not None and node.end_col_offset is not None
            stop = offsets[node.end_lineno - 1] + node.end_col_offset
            segment = source[start:stop]
            patched, count = re.subn(rb"^(from[ \t]+)solution(?=[ \t]+import\b)", rb"\g<1>" + replacement, segment)
            if count != 1:
                raise ValueError("Unsupported syntax for a solution import")
            edits.append((start, stop, patched))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "solution":
                    start = offsets[alias.lineno - 1] + alias.col_offset
                    stop = start + len(b"solution")
                    edits.append((start, stop, replacement if alias.asname else replacement + b" as solution"))
        elif (literal := _literal_import(node)) is not None and literal.value == "solution":
            start = offsets[literal.lineno - 1] + literal.col_offset
            assert literal.end_lineno is not None and literal.end_col_offset is not None
            stop = offsets[literal.end_lineno - 1] + literal.end_col_offset
            edits.append((start, stop, repr(target).encode()))
    for start, stop, patched in sorted(edits, reverse=True):
        source = source[:start] + patched + source[stop:]
    return source


def propose_repair(task: TaskSpec, finding: ImportFinding, replacement_module: str | None = None) -> PytestTaskRepair:
    """Convert a detector finding into an exact repair, without executing or publishing it."""
    grader = _pytest_grader(task)
    if grader is None:
        raise ValueError("Expected a directory-capture pytest file task")
    spec = verifyit_spec(grader)
    assert isinstance(spec, PytestSpec)
    task_sha256 = canonical_sha256(task.model_dump(mode="json"))
    if finding.record != RepairFinding(
        repair_id=REPAIR_ID,
        repair_version=REPAIR_VERSION,
        defect=finding.kind,
        source=task.source,
        input_sha256=task_sha256,
    ):
        raise ValueError("Repair finding does not match the current input")
    if finding.kind == ImportFindingKind.MISSING_DECLARATION and finding.add_candidate_modules:
        return PytestTaskRepair(
            task_sha256,
            candidate_modules=tuple(dict.fromkeys((*spec.candidate_modules, *finding.add_candidate_modules))),
        )
    if finding.kind != ImportFindingKind.TEST_IMPORT_MISMATCH:
        raise ValueError("No supported repair for this finding")
    if (
        not replacement_module
        or not all(part.isidentifier() for part in replacement_module.split("."))
        or replacement_module.split(".")[0] not in finding.prompt_modules
    ):
        raise ValueError("A reviewed replacement import within a prompt-declared module is required")
    edits = []
    for path, source in _selected_tests(task, spec):
        patched = _rewrite_solution_imports(source, replacement_module)
        if patched != source:
            edits.append(VerifierEdit(path, hashlib.sha256(source).hexdigest(), patched))
    if not edits:
        raise ValueError("No supported solution import to rewrite")
    # The verifier imports from the workspace root; an app-qualified declaration
    # does not classify the corresponding unqualified missing import as a submission failure.
    modules = None
    if not any(_module_overlap(module, replacement_module) for module in spec.candidate_modules):
        modules = (*spec.candidate_modules, replacement_module)
    return PytestTaskRepair(task_sha256, candidate_modules=modules, verifier_edits=tuple(edits))


def apply_repair(task: TaskSpec, repair: PytestTaskRepair) -> TaskSpec:
    """Build an unpublished candidate without relaxing the common grader."""
    original = task.model_dump(mode="json")
    if canonical_sha256(original) != repair.task_sha256:
        raise ValueError(f"Repair input changed: {task.id}")
    grader = _pytest_grader(task)
    if grader is None:
        raise ValueError(f"Repair requires a directory-capture pytest file task: {task.id}")
    resources = list(task.resources.verifier)
    modules = repair.candidate_modules
    if modules is not None:
        if (
            not modules
            or len(set(modules)) != len(modules)
            or any(not all(part.isidentifier() for part in module.split(".")) for module in modules)
        ):
            raise ValueError("Candidate modules must be distinct, explicit Python module names")
        grader = grader.model_copy(update={"parameters": {**grader.parameters, "candidate_modules": list(modules)}})

    edited = set()
    for edit in repair.verifier_edits:
        if not edit.path.endswith(".py") or edit.path in edited:
            raise ValueError(f"Expected a single replacement per Python verifier file: {edit.path}")
        matches = [index for index, resource in enumerate(resources) if resource.path == edit.path]
        if len(matches) != 1:
            raise ValueError(f"Expected one existing verifier file: {edit.path}")
        index = matches[0]
        resource = resources[index]
        if hashlib.sha256(resource_bytes(resource)).hexdigest() != edit.original_sha256:
            raise ValueError(f"Verifier file changed: {edit.path}")
        ast.parse(edit.replacement, filename=edit.path)
        resources[index] = resource.model_copy(update={"source": inline_resource(edit.path, edit.replacement).source})
        edited.add(edit.path)

    updated = task.model_copy(
        update={"grader": grader, "resources": task.resources.model_copy(update={"verifier": tuple(resources)})}
    )
    candidate = TaskSpec.model_validate_json(updated.model_dump_json())
    if candidate.model_dump(mode="json") == original:
        raise ValueError(f"Repair makes no change: {task.id}")
    return candidate


async def verify_repair(
    original: TaskSpec,
    candidate: TaskSpec,
    correct_submission: GradingAttempt | None,
    machines: ShellboxContext,
    memory_mb: int,
) -> RepairVerification:
    """Replay both tasks in the unchanged grader environment and qualify the repair."""
    environment = grader_environment(original.grader)
    if environment is None or environment != grader_environment(candidate.grader):
        raise ValueError("Pytest repair requires an unchanged grader environment")
    request = control_machine_spec(environment, Controls(memory_mb=memory_mb))
    before_empty = await grade_empty_in_sandbox(original, machines, request)
    after_empty = await grade_empty_in_sandbox(candidate, machines, request)
    if correct_submission is None:
        return RepairVerification(before_empty, None, after_empty, None, None)
    before_correct = await grade_in_sandbox(original, correct_submission, machines, request)
    after_correct = await grade_in_sandbox(candidate, correct_submission, machines, request)
    result = RepairVerification(before_empty, before_correct, after_empty, after_correct, None)
    before = ((before_empty.status, before_empty.reward), (before_correct.status, before_correct.reward))
    after = ((after_empty.status, after_empty.reward), (after_correct.status, after_correct.reward))
    expected = ((Outcome.GRADED, 0.0), (Outcome.GRADED, 1.0))
    determinate = {Outcome.GRADED, Outcome.INVALID_TASK}
    if all(status in determinate for status, _ in before) and before != expected and after == expected:
        return replace(result, verified_task=candidate)
    return result
