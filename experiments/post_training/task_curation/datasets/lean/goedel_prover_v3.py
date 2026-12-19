# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""PrincetonPLI/Goedel-Prover-V3-train Lean 4 theorem-proving tasks (single-reply and agentic).

Each upstream row is a proved Lean 4 agent trajectory where the statement lived in
``/work/Main.lean`` inside the training sandbox. Both variants extract the unmodified
``Main.lean`` from the first pre-edit inspection tool output on segment 0 and freeze the
protected declaration with ``statement_contract``:

- **Single-reply (non-agentic)** (``goedel-prover-v3-{iter1,iter2}``, ``convert_goedel_prover_v3``):
  emits a one-shot ``proof_task`` with no shell or Lean compiler, graded by ``lean_grade.py``
  replaying the reply's last fenced Lean block. Its ``CurationRecipe.name`` and ``SourceInfo.id``
  stay unchanged so released task IDs and artifact hashes remain stable; it is explicitly tagged
  ``single-reply`` and ``non-agentic``.
- **Agentic (compiler-interactive)** (``goedel-prover-v3-agentic-{iter1,iter2}``,
  ``convert_goedel_prover_v3_agentic``): emits a shell ``workspace_task`` with the pinned
  Lean v4.34.1 + Mathlib + ``lean-verify`` image, ``/work/Main.lean`` seeded with the frozen
  statement and ``sorry``, one ``bash`` tool, and multi-turn compiler feedback, graded by
  ``lean_workspace_grade.py`` on the final ``/work/Main.lean``. Applies the #13487 QC repair and
  exclusion registry in ``goedel_qc_repair.py``.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import source_defect, unsupported
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.datasets.environments import LEAN_KERNEL_GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.lean.goedel_qc_repair import (
    EXCLUSIONS,
    REPAIRS,
    legacy_row_id,
    repair_prefix,
)
from experiments.post_training.task_curation.datasets.lean.lean_grade import Contract
from experiments.post_training.task_curation.datasets.lean.proofs import (
    LEADING_OPTIONS,
    LEAN_GRADER_MEMORY_MB,
    LEAN_PROOF_CONTROLS,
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

EVAL_OVERLAP_FILE = Path(__file__).resolve().parent / "goedel_prover_v3_overlap.json"
EVAL_OVERLAP = frozenset(json.loads(EVAL_OVERLAP_FILE.read_text())["overlapping"])
"""Rows that state one of the frozen Lean eval problems (miniF2F, ProofNet-Verified, PutnamBench,
IMO-LeanProofBench), as ``goedel_overlap.py`` finds them at the pinned revisions; rerun it, and bump
the recipe's ``version``, when an eval set changes."""

PROTECTED_DECLARATION = re.compile(r"The protected declaration is ([^\s.]+(?:\.[^\s.]+)*)\.")
MAIN_LEAN_MENTION = re.compile(r"(?<![\w.-])(?:/work/)?Main\.lean\b")
MAIN_LEAN_WRITE = re.compile(
    r"(?:>>?\s*(?:/work/)?Main\.lean|\btee\b[^;&|]*Main\.lean|\bsed\s+-i\b|\bpython3?\b|\bperl\b|"
    r"\bmv\b[^;&|]*Main\.lean|\bcp\b[^;&|]*Main\.lean)"
)
MAIN_LEAN_READ = re.compile(r"\b(?:cat|nl|sed|head|awk)\b[^;&|]*Main\.lean")
NL_PREFIX = re.compile(r"^[ \t]*\d+\t")
LEAN_START = re.compile(r"^[ \t]*(?:import\s|/-|module\b|set_option\s|open\s|theorem\s|lemma\s)")
SORRY_END = re.compile(r":=\s*(?:by\s+)?sorry\b")


def _tool_output(content: Any) -> str:
    if not isinstance(content, str):
        return ""
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return content
    if isinstance(parsed, dict) and isinstance(parsed.get("output"), str):
        return parsed["output"]
    return content


def _bash_command(call: dict[str, Any]) -> str | None:
    """The call's bash command, or ``None`` when its arguments cannot be read."""
    args = (call.get("function") or {}).get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    return args.get("command", "") if isinstance(args, dict) else None


def _slice_statement(raw_output: str, target: str) -> tuple[str, str] | None:
    """Strip ``nl`` prefixes and slice ``(prefix, formal_statement)`` through the target's ``sorry``."""
    target_decl = re.compile(
        rf"^[ \t]*{LEADING_OPTIONS}(?:theorem|lemma)\s+{re.escape(target)}(?![\w'.!?])",
        re.MULTILINE,
    )
    lines = [NL_PREFIX.sub("", line) for line in raw_output.splitlines()]
    start = next((i for i, line in enumerate(lines) if LEAN_START.match(line)), None)
    if start is None:
        return None
    candidate = "\n".join(lines[start:])
    decl = target_decl.search(candidate)
    if decl is None:
        return None
    sorry = SORRY_END.search(candidate, decl.start())
    if sorry is None:
        return None
    prefix = candidate[: decl.start()].strip()
    formal_statement = candidate[decl.start() : sorry.end()].strip()
    return prefix, formal_statement


def _extract_main_lean(messages: list[dict[str, Any]], target: str) -> tuple[str, str] | None:
    """Extract ``(prefix, formal_statement)`` from the first pre-edit ``Main.lean`` read output."""
    tool_outputs = {
        msg.get("tool_call_id"): _tool_output(msg.get("content"))
        for msg in messages
        if msg.get("role") == "tool" and msg.get("tool_call_id")
    }
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or ():
            command = _bash_command(call)
            if command is None:
                # Unreadable arguments could hide a write to Main.lean; no later read is trustworthy.
                return None
            if not MAIN_LEAN_MENTION.search(command):
                continue
            if MAIN_LEAN_WRITE.search(command):
                return None
            if not MAIN_LEAN_READ.search(command):
                continue
            raw_output = tool_outputs.get(call.get("id"), "")
            if not raw_output:
                continue
            extracted = _slice_statement(raw_output, target)
            if extracted is not None:
                return extracted
    return None


def _is_initial_segment(data: dict[str, Any], _context: ConversionContext | None) -> bool:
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


def _goedel_contract_and_evidence(row: RawRow, *, apply_qc_repair: bool = False) -> ExtractedProblem | ImportRejection:
    """Extract the frozen statement contract, target name, and evidence for one segment-0 row."""
    data = row.data
    if data.get("key") in EVAL_OVERLAP:
        return unsupported("eval_overlap", "The row states a problem of the frozen Lean eval set")
    registry_id = legacy_row_id(row) if apply_qc_repair else None
    if registry_id is not None and registry_id in EXCLUSIONS:
        return source_defect("qc_excluded_reference", EXCLUSIONS[registry_id])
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
    if registry_id is not None and registry_id in REPAIRS:
        prefix = repair_prefix(prefix, REPAIRS[registry_id])

    contract = statement_contract(prefix, formal_statement, target)
    if isinstance(contract, ImportRejection):
        return contract

    evidence = {key: data[key] for key in EVIDENCE_KEYS if data.get(key) is not None}
    return ExtractedProblem(contract=contract, target=target, evidence=evidence)


def convert_goedel_prover_v3(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    """Convert one segment-0 Goedel-Prover-V3 row into a single-reply (non-agentic) Lean proof TaskSpec."""
    extracted = _goedel_contract_and_evidence(row, apply_qc_repair=False)
    if isinstance(extracted, ImportRejection):
        return extracted
    return proof_task(row, context, extracted.contract, f"Prove `{extracted.target}` in Lean 4.", extracted.evidence)


def convert_goedel_prover_v3_agentic(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    """Convert one segment-0 Goedel-Prover-V3 row into a compiler-interactive ``/work/Main.lean`` workspace task."""
    extracted = _goedel_contract_and_evidence(row, apply_qc_repair=True)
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
                    (f"{iteration}/train.parquet",),
                    SourceFormat.PARQUET,
                    select=_is_initial_segment,
                ),
                convert=convert_goedel_prover_v3,
                version="2",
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
                    "trace setup, with #13487 QC repairs and exclusions applied; graded by kernel replay "
                    "on final /work/Main.lean in a separate clean grader machine (4 vCPU / 8 GiB / 10 GiB)."
                ),
            ),
            config=CurationRecipe(
                name=f"goedel-prover-v3-agentic-{iteration}",
                source=HfSource(
                    REPO,
                    REVISION,
                    (f"{iteration}/train.parquet",),
                    SourceFormat.PARQUET,
                    select=_is_initial_segment,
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
