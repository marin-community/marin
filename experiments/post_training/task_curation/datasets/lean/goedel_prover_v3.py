# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""PrincetonPLI/Goedel-Prover-V3-train Lean 4 theorem-proving tasks.

Each upstream row is a proved Lean 4 agent trajectory where the statement lived in
``/work/Main.lean`` inside the training sandbox. This converter extracts the unmodified
``Main.lean`` from the first pre-edit inspection tool output on segment 0, freezes the
protected declaration with ``statement_contract``, and grades proofs via Lean 4.34.1
kernel replay (``proof_task``).

The header extraction is the root cause of the invalid frozen references a QC pass
found in the converted release; the repaired population is
``open-athena/goedel-prover-v3-train-iter12-qc-repair-20261215-v1``, and
``datasets/lean/goedel_qc_repair.py`` records the per-task transform and why each
unrepairable defect cannot be recovered from the upstream trajectories.
"""

import json
import re
from pathlib import Path
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import unsupported
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.datasets.environments import LEAN_KERNEL_GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.lean.proofs import (
    LEADING_OPTIONS,
    LEAN_PROOF_CONTROLS,
    proof_task,
    statement_contract,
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


def convert_goedel_prover_v3(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    """Convert one segment-0 Goedel-Prover-V3 trajectory row into a Lean proof TaskSpec."""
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

    evidence = {
        key: data[key]
        for key in ("task_id", "key", "task_source", "kind", "run", "group_id")
        if data.get(key) is not None
    }
    return proof_task(row, context, contract, f"Prove `{target}` in Lean 4.", evidence)


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.PRINCETON_PLI,
                upstream_dataset="Goedel-Prover-V3-train",
                upstream_name=f"{REPO} · {iteration}",
                subset=iteration,
                build_path="Lean kernel replay",
                task_format=TaskFormat.TASKCOMPENDIUM,
                family="math-proof",
                tags=("lean", "theorem-proving", "rlvr", "single-turn", "license:cc-by-sa-4.0"),
                notes=(
                    "Lean 4.34.0 + Mathlib v4.34.0 theorem-proving tasks extracted from "
                    "PrincetonPLI/Goedel-Prover-V3-train trajectories; validation split held out."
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
                version="1",
                intended_use=IntendedUse.TRAIN,
                controls=LEAN_PROOF_CONTROLS,
                grader=LEAN_KERNEL_GRADER_PACKAGES,
            ),
        )
        for iteration in ITERATIONS
    ]
