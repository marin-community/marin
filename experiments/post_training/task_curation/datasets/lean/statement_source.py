# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze a theorem declared in a complete Lean file into the kernel-replay contract.

Several Lean releases ship a complete Lean file per task: the imports and prefix, one theorem
declaration and either a ``sorry`` placeholder or a complete proof. The shared contract helpers in
:mod:`lean.proofs` freeze a statement when the prefix and the declaration are already separate. This
module locates the declaration in the file, keeps the prefix and leading options with it, and
normalizes the proof to ``sorry`` so the same contract serves statement-only and proof-bearing rows.
"""

from __future__ import annotations

import re

from taskcompendium.convert.answers import source_defect
from taskcompendium.pipeline.models import ImportRejection

from experiments.post_training.task_curation.datasets.lean.lean_grade import (
    CODE,
    Contract,
    lean_tokens,
)
from experiments.post_training.task_curation.datasets.lean.proofs import (
    LEADING_OPTION_LINE,
    SORRY_END,
    statement_contract,
)


def code_mask(source: str) -> str:
    """``source`` with comments, strings and character literals blanked at their positions.

    Line breaks are preserved so the result has the same length and positions as ``source``. Names
    in ``«»`` stay readable because Lean reads them as identifiers.
    """
    pieces: list[str] = []
    for kind, text in lean_tokens(source):
        if kind == CODE or text.startswith("«"):
            pieces.append(text)
        else:
            pieces.append("".join("\n" if char == "\n" else " " for char in text))
    return "".join(pieces)


THEOREM_DECLARATION = re.compile(
    r"(?<![\w'.!?])(?:protected\s+|private\s+)?(?P<keyword>theorem|lemma)\s+"
    r"(?P<name>(?:_root_\.)?[A-Za-z_\u00a1-\uffff][\w'.!?\u00a1-\uffff]*)"
)


def declaration_start(source: str, keyword_start: int) -> int:
    """The line start of the declaration, including leading option/attribute lines."""
    line_start = source.rfind("\n", 0, keyword_start) + 1
    start = line_start
    while start > 0:
        previous_end = start - 1
        previous_start = source.rfind("\n", 0, previous_end) + 1
        previous = source[previous_start:previous_end].strip()
        if previous and LEADING_OPTION_LINE.match(previous):
            start = previous_start
            continue
        break
    return start


def top_level_separator(masked: str, start: int) -> int | None:
    """The theorem declaration's top-level ``:=`` separator, preferring one followed by ``by``."""
    depth = 0
    index = start
    first: int | None = None
    while index < len(masked) - 1:
        char = masked[index]
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0 and masked.startswith(":=", index):
            if first is None:
                first = index
            if re.match(r"\s+by\b", masked[index + 2 :]):
                return index
        index += 1
    return first


def _declarations(source: str) -> list[tuple[int, str]]:
    masked = code_mask(source)
    return [(match.start(), match.group("name")) for match in THEOREM_DECLARATION.finditer(masked)]


def _matches_target(declared: str, target: str) -> bool:
    name = declared.removeprefix("_root_.")
    return target == name or target.endswith(f".{name}") or name.endswith(f".{target}")


def _resolve_declaration(source: str, target: str | None) -> tuple[int, str] | ImportRejection:
    declarations = _declarations(source)
    if not declarations:
        return source_defect("no_theorem", "No theorem or lemma declaration found in the Lean file")
    if target is None:
        if len(declarations) != 1:
            return source_defect(
                "multiple_theorems",
                f"Expected one theorem declaration, found {[name for _, name in declarations]}",
            )
        return declarations[0]
    matches = [(start, name) for start, name in declarations if _matches_target(name, target)]
    if not matches:
        return source_defect("missing_target", f"The Lean file declares no theorem matching {target!r}")
    if len(matches) > 1:
        return source_defect(
            "ambiguous_target",
            f"The Lean file declares several theorems matching {target!r}: {[name for _, name in matches]}",
        )
    return matches[0]


def freeze_statement(source: str, *, target: str | None = None) -> Contract | ImportRejection:
    """The kernel-replay contract of the theorem declared with a ``sorry`` in a complete Lean file.

    ``target`` names the theorem, as its declaration name or a dotted suffix of it; when omitted the
    file must declare exactly one theorem.
    """
    resolved = _resolve_declaration(source, target)
    if isinstance(resolved, ImportRejection):
        return resolved
    keyword_start, declared = resolved
    start = declaration_start(source, keyword_start)
    masked = code_mask(source)
    match = SORRY_END.search(masked, keyword_start)
    if match is None:
        return source_defect("no_sorry_proof", "The statement must end in a single sorry proof to replace")
    statement_end = match.end()
    formal_statement = source[start:statement_end].strip()
    if not formal_statement.endswith("sorry"):
        formal_statement = formal_statement.rstrip() + " sorry"
    prefix = source[:start].strip()
    contract_target = target if target is not None else declared
    return statement_contract(prefix, formal_statement, contract_target)


def freeze_proved_statement(source: str, *, target: str | None = None) -> Contract | ImportRejection:
    """The kernel-replay contract of a proved theorem in a complete Lean file, replacing its proof with ``sorry``."""
    resolved = _resolve_declaration(source, target)
    if isinstance(resolved, ImportRejection):
        return resolved
    keyword_start, declared = resolved
    start = declaration_start(source, keyword_start)
    separator = top_level_separator(code_mask(source), keyword_start)
    if separator is None:
        return source_defect("no_statement_separator", "The theorem declaration has no top-level `:=`")
    formal_statement = f"{source[start:separator].rstrip()} := sorry"
    prefix = source[:start].strip()
    contract_target = target if target is not None else declared
    return statement_contract(prefix, formal_statement, contract_target)


def split_theorems(source: str) -> tuple[str, list[tuple[str, str]]]:
    """The prefix before the first theorem and each theorem declaration block as ``(name, text)``.

    Only the declaration lines are split: everything before the first theorem (imports, helpers and
    definitions) is the shared prefix. The last block runs to the end of the file, so it may include
    trailing namespace closers; :func:`freeze_statement` reads only the theorem declaration.
    """
    declarations = _declarations(source)
    if not declarations:
        return source.strip(), []
    starts = [declaration_start(source, keyword_start) for keyword_start, _ in declarations]
    prefix = source[: starts[0]].strip()
    blocks: list[tuple[str, str]] = []
    for index, (_, name) in enumerate(declarations):
        end = starts[index + 1] if index + 1 < len(starts) else len(source)
        blocks.append((name, source[starts[index] : end].strip()))
    return prefix, blocks
