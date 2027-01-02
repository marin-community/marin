# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""PrincetonPLI/Goedel-Prover-V3-train Lean 4 theorem-proving tasks.

Each upstream row is a proved Lean 4 agent trajectory where the statement lived in
``/work/Main.lean`` inside the training sandbox. This converter extracts the unmodified
``Main.lean`` from the first pre-edit read on segment 0 that shows the whole file, freezes the
protected declaration with ``statement_contract``, and grades proofs via Lean 4.34.1
kernel replay (``proof_task``).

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
published tasks (https://github.com/marin-community/marin/issues/13487). The cohort this converter
freezes is pinned in ``goedel_prover_v3_release.py``.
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
    LEAN_BUILD_PATH,
    LEAN_PROOF_CONTROLS,
    LEAN_PROOF_FAMILY,
    current_namespace,
    proof_task,
    statement_contract,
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
                build_path=LEAN_BUILD_PATH,
                task_format=TaskFormat.TASKCOMPENDIUM,
                family=LEAN_PROOF_FAMILY,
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
