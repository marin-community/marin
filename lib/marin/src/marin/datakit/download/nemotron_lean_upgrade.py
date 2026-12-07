# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Carry the Lean v4.34.1 upgrade of Nemotron-Math-Proofs-v1 proofs into the source conversations.

The source's proofs target Lean and Mathlib v4.12; Marin's Lean grader runs v4.34.1. The upgrade dataset records how
each source proof passes on v4.34.1 (`verified_by`) and the file that passed (`lean`). That file is rebuilt from the
row, with comments and docstrings dropped and a normalized header, so it does not replace the answer. Instead, the token
spans that the upgrade changed are copied into the answer, which then matches the upgraded file token for token while
keeping its comments and layout. Each copy of the theorem statement in the prompt is ported the same way. Renamed
lemmas and the old `∑ x in s` binder are rewritten in the rest of the conversation, so the reasoning names what the
answer uses.
"""

import difflib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import msgspec
from rigging.filesystem.storage_path import prefix_join
from zephyr.readers import open_file

UPGRADE_DATASET_ID = "robertboy18/Nemotron-Math-Proofs-Lean-v4.34.1"
UPGRADE_REVISION = "d0de90c015c8ba74bfcb10f14001983cbd179f94"
UPGRADE_FILE = "proofs.jsonl.gz"
# `verified_by` values whose proof is the source's own: unchanged, or passing only with a 120-second time limit.
# The other values except `mechanical` mark proofs that a model rewrote, which the source's reasoning does not describe.
UNCHANGED_PROOF_VERIFICATIONS = frozenset({"as_is", "retry_120s"})
# Passes after verified renames such as `div_le_iff` to `div_le_iff₀` and `∑ x in s` to `∑ x ∈ s`.
RENAMED_PROOF_VERIFICATION = "mechanical"

_LEAN_BLOCK = re.compile(r"```lean4?\n(.*?)```", re.S)
_COMMENT = re.compile(r"/-.*?-/|--[^\n]*", re.S)
# The upgrade rewrites these lines, so they are not compared.
_HEADER_LINE = re.compile(r"^(?:import|set_option maxHeartbeats|open)\b[^\n]*$", re.M)
_TOKEN = re.compile(r"[^\W\d][\w.'!?]*|\d+(?:\.\d+)?|:=|<;>|[^\s\w]")
_NAME = re.compile(r"[^\W\d][\w.'!?]*")
_DECLARATION_KEYWORDS = frozenset({"theorem", "lemma"})
_BINDER_IN = re.compile(r"([∑∏]\s*(?:[^\W\d][\w']*|\([^()\n]*\)))\s+in(\s)")


@dataclass(frozen=True)
class RenamedProof:
    """The v4.34.1 file of a proof that passes after renames."""

    theorem_name: str
    lean: str


@dataclass(frozen=True)
class LeanUpgrade:
    """Source rows, by `uuid`, whose own proof passes on v4.34.1."""

    unchanged: frozenset[str]
    renamed: Mapping[str, RenamedProof]


_Change = tuple[tuple[str, ...], tuple[str, ...]]


def load_lean_upgrade(upgrade_path: str) -> LeanUpgrade:
    """Load the rows that keep their own proof from a download of the upgrade dataset."""
    unchanged: set[str] = set()
    renamed: dict[str, RenamedProof] = {}
    decoder = msgspec.json.Decoder()
    with open_file(prefix_join(upgrade_path, UPGRADE_FILE), "rt") as lines:
        for line in lines:
            proof = decoder.decode(line)
            if proof["verified_by"] in UNCHANGED_PROOF_VERIFICATIONS:
                unchanged.add(proof["uuid"])
            elif proof["verified_by"] == RENAMED_PROOF_VERIFICATION:
                renamed[proof["uuid"]] = RenamedProof(theorem_name=proof["name"], lean=proof["lean"])
    return LeanUpgrade(unchanged=frozenset(unchanged), renamed=renamed)


class _Token(NamedTuple):
    text: str
    start: int
    end: int


def _code_tokens(code: str) -> list[_Token]:
    """Lean tokens of `code` with their character spans, skipping comments and header lines."""
    masked = code
    for pattern in (_COMMENT, _HEADER_LINE):
        masked = pattern.sub(lambda match: " " * len(match.group()), masked)
    return [_Token(match.group(), match.start(), match.end()) for match in _TOKEN.finditer(masked)]


def _texts(tokens: Sequence[_Token]) -> list[str]:
    return [token.text for token in tokens]


def _copy_changes(
    original: str, original_tokens: Sequence[_Token], upgraded: str, upgraded_tokens: Sequence[_Token]
) -> tuple[str, list[_Change]]:
    """Replace each token span of `original` that differs from `upgraded` with the upgraded text.

    Returns the new text and the (original, upgraded) token sequences of each change. Text outside the changed spans,
    including comments, keeps its original form.
    """
    if not original_tokens:
        return original, []
    matcher = difflib.SequenceMatcher(a=_texts(original_tokens), b=_texts(upgraded_tokens), autojunk=False)
    position = original_tokens[0].start
    pieces = [original[:position]]
    changes: list[_Change] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        start = original_tokens[i1].start if i1 < len(original_tokens) else original_tokens[-1].end
        end = original_tokens[i2 - 1].end if i2 > i1 else start
        text = upgraded[upgraded_tokens[j1].start : upgraded_tokens[j2 - 1].end] if j2 > j1 else ""
        if tag == "insert":
            text = (" " if start > 0 and not original[start - 1].isspace() else "") + text + " "
        pieces += [original[position:start], text]
        position = end
        changes.append((tuple(_texts(original_tokens[i1:i2])), tuple(_texts(upgraded_tokens[j1:j2]))))
    pieces.append(original[position:])
    return "".join(pieces), changes


def _statement_span(tokens: Sequence[_Token], theorem_name: str) -> tuple[int, int] | None:
    """Token range from `theorem <name>` through the `:=` that ends its statement."""
    texts = _texts(tokens)
    for index in range(len(texts) - 1):
        if texts[index] in _DECLARATION_KEYWORDS and texts[index + 1] == theorem_name:
            end = next((i for i in range(index + 2, len(texts)) if texts[i] == ":="), None)
            return None if end is None else (index, end + 1)
    return None


def _upgraded_statements(text: str, proof: RenamedProof, statement: Sequence[_Token]) -> tuple[str, int] | None:
    """Port each Lean block's copy of the theorem statement; return the text and the number of copies.

    Returns None when a copy does not match the upgraded statement after the changes.
    """
    pieces, position, ported = [], 0, 0
    for block in _LEAN_BLOCK.finditer(text):
        code = block.group(1)
        tokens = _code_tokens(code)
        span = _statement_span(tokens, proof.theorem_name)
        if span is None:
            continue
        start, end = span
        new_statement, _ = _copy_changes(code[: tokens[end - 1].end], tokens[start:end], proof.lean, statement)
        new_code = new_statement + code[tokens[end - 1].end :]
        new_tokens = _code_tokens(new_code)
        new_span = _statement_span(new_tokens, proof.theorem_name)
        if new_span is None or _texts(new_tokens[new_span[0] : new_span[1]]) != _texts(statement):
            return None
        pieces += [text[position : block.start(1)], new_code]
        position = block.end(1)
        ported += 1
    pieces.append(text[position:])
    return "".join(pieces), ported


def _renames(changes: Sequence[_Change], upgraded_tokens: Sequence[_Token]) -> dict[str, str]:
    """Lemma renames from the answer's changes: one name to one name, where the old name no longer occurs."""
    remaining = set(_texts(upgraded_tokens))
    renames: dict[str, str] = {}
    conflicting = set()
    for old, new in changes:
        if len(old) != 1 or len(new) != 1 or not _NAME.fullmatch(old[0]) or not _NAME.fullmatch(new[0]):
            continue
        # A plain word such as `in` or `abs` also occurs in prose.
        if "_" not in old[0] and "." not in old[0]:
            continue
        if renames.setdefault(old[0], new[0]) != new[0]:
            conflicting.add(old[0])
    return {old: new for old, new in renames.items() if old not in conflicting and old not in remaining}


def _rewrite_prose(text: str, renames: Mapping[str, str], binder_in: bool) -> str:
    for old, new in renames.items():
        text = re.sub(rf"(?<![\w.']){re.escape(old)}(?![\w'!?])", new, text)
    if binder_in:
        text = _BINDER_IN.sub(r"\1 ∈\2", text)
    return text


def upgrade_messages(messages: Sequence[dict], proof: RenamedProof) -> list[dict] | None:
    """Return the conversation with the upgrade's renames, or None when they do not carry over exactly.

    The final Lean block of the last message (the answer) must equal the upgraded file after the changes, ignoring
    comments, header lines and whitespace. Every copy of the theorem statement in the earlier messages must equal the
    upgraded statement, and at least one copy must exist. Renamed lemmas and the old binder syntax are rewritten in
    all other text, including the reasoning.
    """
    answer = messages[-1]
    blocks = list(_LEAN_BLOCK.finditer(answer.get("content") or ""))
    if answer.get("role") != "assistant" or not blocks:
        return None
    upgraded_tokens = _code_tokens(proof.lean)
    statement_span = _statement_span(upgraded_tokens, proof.theorem_name)
    if statement_span is None:
        return None
    code = blocks[-1].group(1)
    new_code, changes = _copy_changes(code, _code_tokens(code), proof.lean, upgraded_tokens)
    if _texts(_code_tokens(new_code)) != _texts(upgraded_tokens):
        return None
    renames = _renames(changes, upgraded_tokens)
    binder_in = any("in" in old and "∈" in new for old, new in changes) and _BINDER_IN.search(proof.lean) is None

    statement = upgraded_tokens[statement_span[0] : statement_span[1]]
    upgraded: list[dict] = []
    copies = 0
    for message in messages[:-1]:
        content = message.get("content")
        if isinstance(content, str):
            result = _upgraded_statements(content, proof, statement)
            if result is None:
                return None
            content, ported = result
            copies += ported
            message = {**message, "content": _rewrite_prose(content, renames, binder_in)}
        upgraded.append(_with_prose_rewritten(message, "reasoning_content", renames, binder_in))
    if copies == 0:
        return None

    content = answer["content"]
    block = blocks[-1]
    answer = {
        **answer,
        "content": (
            _rewrite_prose(content[: block.start(1)], renames, binder_in)
            + new_code
            + _rewrite_prose(content[block.end(1) :], renames, binder_in)
        ),
    }
    upgraded.append(_with_prose_rewritten(answer, "reasoning_content", renames, binder_in))
    return upgraded


def _with_prose_rewritten(message: dict, field: str, renames: Mapping[str, str], binder_in: bool) -> dict:
    value = message.get(field)
    if not isinstance(value, str):
        return dict(message)
    return {**message, field: _rewrite_prose(value, renames, binder_in)}
