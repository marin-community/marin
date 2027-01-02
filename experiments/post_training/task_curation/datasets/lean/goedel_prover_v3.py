# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""PrincetonPLI/Goedel-Prover-V3-train Lean 4 theorem-proving tasks (single-reply and agentic).

Each upstream row is a proved Lean 4 agent trajectory where the statement lived in
``/work/Main.lean`` inside the training sandbox. Both converters extract the unmodified
``Main.lean`` from the first pre-edit read on segment 0 that shows the whole file, freeze the
protected declaration with ``statement_contract``, and grade proofs via Lean 4.34.1 kernel
replay:

- **Single-reply (non-agentic)** (``goedel-prover-v3-{iter1,iter2}``, ``convert_goedel_prover_v3``):
  emits a one-shot ``proof_task`` with no shell or Lean compiler, graded by ``lean_grade.py``
  replaying the reply's last fenced Lean block. Its ``CurationRecipe.name`` and ``SourceInfo.id``
  stay unchanged so released task IDs and artifact hashes remain stable; it is explicitly tagged
  ``single-reply`` and ``non-agentic``. The cohort this converter freezes is pinned in
  ``goedel_prover_v3_release.py``.
- **Agentic (compiler-interactive)** (``goedel-prover-v3-agentic-{iter1,iter2}``,
  ``convert_goedel_prover_v3_agentic``): emits a shell ``workspace_task`` with the pinned
  Lean v4.34.1 + Mathlib + ``lean-verify`` image, ``/work/Main.lean`` seeded with the frozen
  statement and ``sorry``, one ``bash`` tool, and multi-turn compiler feedback, graded by
  ``lean_workspace_grade.py`` on the final ``/work/Main.lean``.

A read shows the whole file when the sandbox did not cut its output and the text it gives has the
byte size that an ``ls -l`` of ``Main.lean`` has printed so far, its own output included: the lines
``nl -ba`` or ``cat -n`` numbered from 1, or the end of the output when ``cat Main.lean`` ends the
command. Without a listed size, only a command that prints the file and nothing else, through no
pipe or partial reader such as ``head``, ``tail``, ``sed`` or ``awk``, counts. The protected
declaration is named by its full name; the file declares it by its last components inside its
``namespace`` blocks, so the extractor picks the declaration whose own namespace completes the
name, and ``statement_contract`` checks that the two agree.

A row without such a read before its first edit freezes no task. That is what keeps a statement
taken from a truncated or reordered view out of a reference, the defect a QC census found in sixteen
published tasks (https://github.com/marin-community/marin/issues/13487).
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import unsupported
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.datasets.environments import LEAN_KERNEL_GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.lean.lean_grade import Contract
from experiments.post_training.task_curation.datasets.lean.proofs import (
    LEADING_OPTIONS,
    LEAN_GRADER_MEMORY_MB,
    LEAN_PROOF_CONTROLS,
    current_namespace,
    proof_task,
    statement_contract,
)
from experiments.post_training.task_curation.datasets.lean.workspace import (
    LEAN_DAYTONA_STORAGE_MB,
    lean_workspace_task,
    sorry_workspace_proof,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

REPO = "PrincetonPLI/Goedel-Prover-V3-train"
REVISION = "2205e193110016515f81a5a799e2526910159add"
ITERATIONS = ("iter1", "iter2")
RECIPE_VERSION = "3"
"""The recipe version: whole-file ``Main.lean`` reads and namespace-aware target matching."""

EVAL_OVERLAP_FILE = Path(__file__).resolve().parent / "goedel_prover_v3_overlap.json"
EVAL_OVERLAP = frozenset(json.loads(EVAL_OVERLAP_FILE.read_text())["overlapping"])
"""Rows that state one of the frozen Lean eval problems (miniF2F, ProofNet-Verified, PutnamBench,
IMO-LeanProofBench), as ``goedel_overlap.py`` finds them at the pinned revisions; rerun it, and bump
the recipe's ``version``, when an eval set changes."""


def source_file(iteration: str) -> str:
    """The upstream file of one split, relative to the dataset root."""
    return f"{iteration}/train.parquet"


def input_sha256() -> dict[str, str]:
    """The pinned upstream files' sha256, as ``goedel_prover_v3_overlap.json`` records them."""
    inputs = json.loads(EVAL_OVERLAP_FILE.read_text())["inputs"]
    return {source_file(iteration): inputs[source_file(iteration)]["sha256"] for iteration in ITERATIONS}


PROTECTED_DECLARATION = re.compile(r"The protected declaration is ([^\s.]+(?:\.[^\s.]+)*)\.")
MAIN_LEAN_MENTION = re.compile(r"(?<![\w.-])(?:/work/)?Main\.lean\b")
MAIN_LEAN_WRITE = re.compile(
    r"(?:>>?\s*(?:/work/)?Main\.lean|\btee\b[^;&|]*Main\.lean|\bsed\s+-i\b|\bpython3?\b|\bperl\b|"
    r"\bmv\b[^;&|]*Main\.lean|\bcp\b[^;&|]*Main\.lean)"
)
MAIN_LEAN = r"(?:\./|/work/)?Main\.lean"
NUMBERED_VIEW = re.compile(
    rf"(?:\bnl\s+-ba|\bcat\s+-n)\s+{MAIN_LEAN}"
    r"(?:\s*\|\s*(?:sed\s+-n\s+(?P<q>['\"]?)1,\d+p(?P=q)|head\s+(?:-n\s*)?-?\d+))?\s*(?:&&|;|$)"
)
"""A numbered view of ``Main.lean``, perhaps of its first lines only, which the listed size then tells apart."""
PLAIN_VIEW = re.compile(rf"(?:cd\s+\S+\s*&&\s*)?cat\s+{MAIN_LEAN}\s*")
NUMBERED_ALONE = re.compile(rf"(?:cd\s+\S+\s*&&\s*)?(?:nl\s+-ba|cat\s+-n)\s+{MAIN_LEAN}\s*")
LAST_CAT = re.compile(rf"(?:^|&&|;)\s*cat\s+{MAIN_LEAN}\s*$")
PARTIAL_READER = re.compile(r"[|`<>]|\$\(|\b(?:sed|head|tail|awk|cut|fold|less|more|grep)\b")
"""Anything that could show only part of the file or change the text of a view."""
NUMBERED_LINE = re.compile(r"^ *(\d+)\t(.*)$")
LS_SIZE = re.compile(
    rf"^[-l][rwxsStT-]{{9}}[+.@]?\s+\d+\s+\S+\s+\S+\s+(?P<size>\d+)\s+\S+\s+\d+\s+[\d:]+\s+{MAIN_LEAN}$",
    re.MULTILINE,
)
"""``Main.lean``'s byte size in an ``ls -l`` listing."""
TRUNCATED = re.compile(r"\[output truncated at \d+ bytes\]")
SORRY_END = re.compile(r":=\s*(?:by\s+)?sorry\b")
ROOT_PREFIX = "_root_."
"""How a declaration names itself outside the namespace it sits in."""


def _tool_output(content: Any) -> str | None:
    """A tool call's whole output, or ``None`` if the sandbox kept only its head and tail or cut it.

    A payload that is not JSON is the sandbox's raw output; the listed size, not the payload's
    shape, is what admits a view."""
    if not isinstance(content, str):
        return None
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        parsed = {"output": content}
    output = parsed.get("output") if isinstance(parsed, dict) else None
    if not isinstance(output, str) or "output_head" in parsed or TRUNCATED.search(output):
        return None
    return output


def _bash_command(call: dict[str, Any]) -> str | None:
    """The call's bash command, or ``None`` when its arguments cannot be read."""
    args = (call.get("function") or {}).get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    return args.get("command", "") if isinstance(args, dict) else None


def _numbered_lines(output: str) -> str | None:
    """The text of the lines a numbered view printed, from line 1 until the numbering stops."""
    lines: list[str] = []
    for line in output.split("\n"):
        numbered = NUMBERED_LINE.match(line)
        if numbered is not None and int(numbered.group(1)) == len(lines) + 1:
            lines.append(numbered.group(2))
        elif lines:
            break
    return "\n".join(lines) + "\n" if lines else None


def _whole_file(command: str, output: str, sizes: list[int]) -> str | None:
    """The text of ``Main.lean`` if ``command`` showed all of it in ``output``, else ``None``.

    The listed size decides when there is one: ``sizes`` are the sizes ``ls -l`` printed for the file
    so far, and the last is its size. Without one, only a command that prints the file and nothing
    else counts, and a numbered view must start at line 1 and stay contiguous."""
    command = command.strip()
    if NUMBERED_VIEW.search(command):
        text = _numbered_lines(output)
        if text is None or not sizes:
            return text if NUMBERED_ALONE.fullmatch(command) else None
        if len(text.encode()) == sizes[-1]:
            return text
        return text[:-1] if len(text.encode()) - 1 == sizes[-1] else None
    if not sizes:
        return output if PLAIN_VIEW.fullmatch(command) else None
    if PARTIAL_READER.search(command) or LAST_CAT.search(command) is None:
        return None
    data = output.encode()
    start = len(data) - sizes[-1]
    if start < 0 or (start > 0 and data[start - 1 : start] != b"\n"):
        return None
    return data[start:].decode()


def _full_name(text: str, decl: re.Match[str]) -> str | None:
    """The name ``decl`` declares, its namespace included, or ``None`` when the scopes before it cannot be read."""
    written = decl["name"]
    if written.startswith(ROOT_PREFIX):
        return written[len(ROOT_PREFIX) :]
    namespace = current_namespace(text[: decl.start()])
    if isinstance(namespace, ImportRejection):
        return None
    return ".".join([*namespace, written])


def _named_declaration(text: str, decls: list[re.Match[str]], target: str) -> re.Match[str]:
    """The declaration among ``decls`` that ``target`` names in its own namespace.

    The file writes a name without the namespace around it, so the full name decides: the last
    declaration named exactly ``target``, else the last whose full name ends with it, else the last
    candidate, which ``statement_contract`` rejects by the full name it found."""
    named = [(decl, _full_name(text, decl)) for decl in decls]
    exact = [decl for decl, name in named if name == target]
    if exact:
        return exact[-1]
    resolved = [decl for decl, name in named if name is not None and name.endswith(f".{target}")]
    return (resolved or decls)[-1]


def _slice_statement(text: str, target: str) -> tuple[str, str] | None:
    """Slice ``(prefix, formal_statement)`` through the ``sorry`` of the declaration that ``target``
    names in its namespace, by its full name or a trailing part of it."""
    parts = target.split(".")
    names = "|".join(re.escape(".".join(parts[start:])) for start in range(len(parts)))
    target_decl = re.compile(
        rf"^[ \t]*{LEADING_OPTIONS}(?:protected\s+)?(?:theorem|lemma)\s+"
        rf"(?P<name>(?:_root_\.)?(?:{names}))(?![\w'.!?])",
        re.MULTILINE,
    )
    decls = list(target_decl.finditer(text))
    if not decls:
        return None
    decl = _named_declaration(text, decls, target)
    sorry = SORRY_END.search(text, decl.start())
    if sorry is None:
        return None
    return text[: decl.start()].strip(), text[decl.start() : sorry.end()].strip()


def _extract_main_lean(messages: list[dict[str, Any]], target: str) -> tuple[str, str] | None:
    """Extract ``(prefix, formal_statement)`` from the first pre-edit read that shows the whole ``Main.lean``."""
    tool_outputs = {
        msg.get("tool_call_id"): _tool_output(msg.get("content"))
        for msg in messages
        if msg.get("role") == "tool" and msg.get("tool_call_id")
    }
    sizes: list[int] = []
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or ():
            command = _bash_command(call)
            if command is None:
                # Unreadable arguments could hide a write to Main.lean; no later read is trustworthy.
                return None
            output = tool_outputs.get(call.get("id"))
            if MAIN_LEAN_MENTION.search(command) and MAIN_LEAN_WRITE.search(command):
                return None
            if output is None:
                continue
            sizes.extend(int(size) for size in LS_SIZE.findall(output))
            if (text := _whole_file(command, output, sizes)) is not None:
                return _slice_statement(text, target)
    return None


def is_initial_segment(data: dict[str, Any], _context: ConversionContext | None) -> bool:
    """Whether the row is the trajectory's initial segment, the only one with a pre-edit file."""
    return data.get("segment") == 0


def protected_target(data: dict[str, Any]) -> str | None:
    """The declaration the row's first user prompt names, when it names one."""
    messages = data.get("messages")
    if not isinstance(messages, list):
        return None
    first_user = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
    target_match = PROTECTED_DECLARATION.search(first_user)
    return target_match.group(1) if target_match else None


HEREDOC_WRITE_PATTERNS = (
    re.compile(
        r"cat\s+<<\s*['\"]?([A-Za-z0-9_]+)['\"]?\s*>\s*(?:/work/)?Main\.lean\s*\n(.*?)\n\1(?:\s|$)",
        re.DOTALL,
    ),
    re.compile(
        r"cat\s*>\s*(?:/work/)?Main\.lean\s*<<\s*['\"]?([A-Za-z0-9_]+)['\"]?\s*\n(.*?)\n\1(?:\s|$)",
        re.DOTALL,
    ),
)


LEAN_COMPILE_MAIN = re.compile(r"\blean\b[^\n]*Main\.lean")


def _tool_result(content: Any) -> tuple[int | None, str]:
    if not isinstance(content, str):
        return None, ""
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return None, content
    if isinstance(parsed, dict):
        rc = parsed.get("returncode")
        out = parsed.get("output") if isinstance(parsed.get("output"), str) else ""
        return (rc if isinstance(rc, int) else None), out
    return None, content


EVIDENCE_KEYS = ("task_id", "key", "task_source", "kind", "run", "group_id")


@dataclass(frozen=True)
class ExtractedProblem:
    """Frozen Lean contract, target declaration name, and source evidence for one row."""

    contract: Contract
    target: str
    evidence: dict[str, Any]


def _is_clean_compile(result: tuple[int | None, str]) -> bool:
    rc, out = result
    return rc == 0 and "error:" not in out and "declaration uses" not in out


def extract_golden_main_lean(messages: list[dict[str, Any]]) -> str | None:
    """Return the last unedited, clean-compiling ``Main.lean`` heredoc write from a proved trajectory."""
    tool_results = {
        msg.get("tool_call_id"): _tool_result(msg.get("content"))
        for msg in messages
        if msg.get("role") == "tool" and msg.get("tool_call_id")
    }
    last_heredoc: str | None = None
    last_clean = False
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or ():
            command = _bash_command(call)
            if not command:
                continue
            matched = False
            for pattern in HEREDOC_WRITE_PATTERNS:
                for match in pattern.finditer(command):
                    last_heredoc = match.group(2)
                    last_clean = False
                    matched = True
            if matched:
                if LEAN_COMPILE_MAIN.search(command) and _is_clean_compile(tool_results.get(call.get("id"), (None, ""))):
                    last_clean = True
                continue
            if MAIN_LEAN_WRITE.search(command):
                last_heredoc = None
                last_clean = False
            elif last_heredoc is not None and LEAN_COMPILE_MAIN.search(command):
                if _is_clean_compile(tool_results.get(call.get("id"), (None, ""))):
                    last_clean = True
    return last_heredoc if (last_heredoc and last_clean and "sorry" not in last_heredoc) else None


def _goedel_contract_and_evidence(row: RawRow) -> ExtractedProblem | ImportRejection:
    """Extract the frozen statement contract, target name, and evidence for one segment-0 row."""
    data = row.data
    if data.get("key") in EVAL_OVERLAP:
        return unsupported("eval_overlap", "The row states a problem of the frozen Lean eval set")
    messages = data.get("messages")
    if not isinstance(messages, list):
        return unsupported("missing_messages", "Trajectory messages are missing")
    target = protected_target(data)
    if target is None:
        return unsupported("missing_protected_declaration", "No protected declaration named in user prompt")

    extracted = _extract_main_lean(messages, target)
    if extracted is None:
        return unsupported("missing_main_lean", "Initial unmodified Main.lean was not found in pre-edit tool outputs")
    prefix, formal_statement = extracted

    contract = statement_contract(prefix, formal_statement, target)
    if isinstance(contract, ImportRejection):
        return contract

    evidence = {key: data[key] for key in EVIDENCE_KEYS if data.get(key) is not None}
    return ExtractedProblem(contract=contract, target=target, evidence=evidence)


def convert_goedel_prover_v3(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    """Convert one segment-0 Goedel-Prover-V3 row into a single-reply (non-agentic) Lean proof TaskSpec."""
    extracted = _goedel_contract_and_evidence(row)
    if isinstance(extracted, ImportRejection):
        return extracted
    return proof_task(row, context, extracted.contract, f"Prove `{extracted.target}` in Lean 4.", extracted.evidence)


def convert_goedel_prover_v3_agentic(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    """Convert one segment-0 Goedel-Prover-V3 row into a compiler-interactive ``/work/Main.lean`` workspace task."""
    extracted = _goedel_contract_and_evidence(row)
    if isinstance(extracted, ImportRejection):
        return extracted
    return lean_workspace_task(
        row, context, extracted.contract, f"Prove `{extracted.target}` in Lean 4.", extracted.evidence
    )


GOEDEL_AGENTIC_CONTROLS = Controls(
    negative=sorry_workspace_proof,
    memory_mb=LEAN_GRADER_MEMORY_MB,
    storage_mb=LEAN_DAYTONA_STORAGE_MB,
)


def sources() -> list[RlDataSource[CurationRecipe]]:
    single_reply = [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.PRINCETON_PLI,
                upstream_dataset="Goedel-Prover-V3-train",
                upstream_name=f"{REPO} · {iteration} (single-reply)",
                subset=iteration,
                build_path="Lean kernel replay (single-reply)",
                task_format=TaskFormat.TASKCOMPENDIUM,
                family="math-proof",
                tags=(
                    "lean",
                    "theorem-proving",
                    "rlvr",
                    "single-turn",
                    "single-reply",
                    "non-agentic",
                    "license:cc-by-sa-4.0",
                ),
                notes=(
                    "Single-reply, non-agentic Lean 4.34.1 + Mathlib theorem-proving tasks (one-shot "
                    "proof_task with no shell/compiler) extracted from PrincetonPLI/Goedel-Prover-V3-train "
                    "trajectories; validation split held out. Recipe name and SourceInfo.id stay unchanged "
                    "to preserve released task and artifact identity; see the @agentic variant for "
                    "compiler-interactive /work/Main.lean workspace tasks."
                ),
            ),
            config=CurationRecipe(
                name=f"goedel-prover-v3-{iteration}",
                source=HfSource(
                    REPO,
                    REVISION,
                    (source_file(iteration),),
                    SourceFormat.PARQUET,
                    select=is_initial_segment,
                ),
                convert=convert_goedel_prover_v3,
                version=RECIPE_VERSION,
                intended_use=IntendedUse.TRAIN,
                controls=LEAN_PROOF_CONTROLS,
                grader=LEAN_KERNEL_GRADER_PACKAGES,
            ),
        )
        for iteration in ITERATIONS
    ]
    agentic = [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.PRINCETON_PLI,
                upstream_dataset="Goedel-Prover-V3-train",
                upstream_name=f"{REPO} · {iteration} (agentic)",
                subset=iteration,
                variant="agentic",
                build_path="Lean kernel replay (agentic workspace)",
                task_format=TaskFormat.TASKCOMPENDIUM,
                family="math-proof",
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "Measured on Daytona RL (4 vCPU / 8 GiB / 10 GiB): agent and grader share one "
                    "digest-pinned Lean v4.34.1 + Mathlib + lean-verify image"
                ),
                daytona_execution_failures=0,
                tags=("lean", "theorem-proving", "rlvr", "agentic", "compiler", "license:cc-by-sa-4.0"),
                notes=(
                    "Compiler-interactive agentic Lean 4.34.1 + Mathlib workspace tasks (/work/Main.lean, "
                    "bash tool, multi-turn lean -j1 Main.lean feedback) matching the Goedel-Prover-V3 SFT "
                    "trace setup, frozen from the same whole-file Main.lean reads as the single-reply "
                    "converter; graded by kernel replay on final /work/Main.lean in a separate clean "
                    "grader machine (4 vCPU / 8 GiB / 10 GiB)."
                ),
            ),
            config=CurationRecipe(
                name=f"goedel-prover-v3-agentic-{iteration}",
                source=HfSource(
                    REPO,
                    REVISION,
                    (source_file(iteration),),
                    SourceFormat.PARQUET,
                    select=is_initial_segment,
                ),
                convert=convert_goedel_prover_v3_agentic,
                version="1",
                intended_use=IntendedUse.TRAIN,
                controls=GOEDEL_AGENTIC_CONTROLS,
                grader=None,
            ),
        )
        for iteration in ITERATIONS
    ]
    return [*single_reply, *agentic]
