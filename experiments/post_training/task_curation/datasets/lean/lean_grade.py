# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade a Lean proof of a frozen theorem statement by kernel replay.

The task's contract, ``/tests/config.json``, holds the statement file's ``prefix`` (imports, ``open``s,
helper declarations and the ``namespace``s and ``section``s around the theorem), the theorem ``statement`` up
to its final ``:=``, and the ``target`` theorem's fully qualified name, which every step below uses. The
graded part of the reply is its last ``lean4`` or ``lean`` code block, else its last code block, else the
whole reply. It is either a proof term or, if it declares the target itself, by its full name or a dotted
suffix of it, a whole file. Such a file is compiled as written after the prefix's imports, with only its own
header (a ``module`` line and its imports) left out, so it compiles as a plain file, whose object file keeps the
proofs that step 5 replays.

Each grade runs in a fresh sandbox, in five steps:

1. Root compiles the reference: the statement proved by ``sorry``, plus a check, run by Lean, that the
   target is a theorem, that only its proof uses ``sorry``, and that the file declares no axiom
   (``native_decide`` adds one). It also exports the reference's proof data, the compiled kernel terms.
2. A random unprivileged uid compiles the candidate. Compiling runs any code the reply contains, so
   everything this uid writes is untrusted. Both files are named ``Task.lean``, so private names agree.
3. The same uid runs Prime Intellect's ``lean-export``, which turns the compiled file into JSON proof data,
   and root copies the data.
4. Root compares the two exports: every declaration of the frozen prefix that is not the target and was
   not Lean's own (see ``is_auxiliary``) must be back, with the same kind, universe parameters, elaborated
   type and, for a definition, elaborated value. ``lean-verify`` only compares a target's dependencies, so a
   changed helper that the target never uses would otherwise pass.
5. Root runs ``lean-verify``, which replays the target in the kernel against the reference. The proof
   scores 1 only if it proves the reference's statement, keeps the reference's other declarations, and
   uses no axioms beyond ``propext``, ``Classical.choice`` and ``Quot.sound``.

Before step 1, ``/tests``, which can hold a reference proof the reply must not see, is made root-only, and
the machine's world-writable directories are closed to the candidate's uid. Before root copies the proof
data, every process of the candidate's uid is killed, and once the data is copied, the candidate's directory
is removed within its own allowance, so nothing the reply started or wrote can starve step 4 of CPU or disk.
The sandbox itself stops every process and frees the disk when the grade ends.

The reward on stdout is 0 for anything the proof causes: a failed or crashed compile or export, running
out of time or space, missing proof data, files that take longer to remove than the cleanup's allowance, a
reply that changes or drops a declaration of the frozen prefix, ``lean-verify`` running out of its allowance
on the proof data, or a rejection by ``lean-verify``. Any other
failure (a broken reference or tool, ``lean-verify`` exiting without a verdict, a malformed verdict, the
overall deadline) exits non-zero, so the pipeline records an infrastructure error. RL training skips those
rollouts, and a reply can still reach one with proof data that makes ``lean-verify`` fail, for example by
running it out of memory. Details go to stderr as JSON.
"""

import json
import os
import re
import resource
import secrets
import signal
import stat
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

TESTS = Path("/tests")
CONFIG = TESTS / "config.json"
ANSWER = Path("/app/answer.txt")
LEAN_ROOT = Path("/opt/lean")
VERIFY_BIN = LEAN_ROOT / "verify/.lake/build/bin/lean-verify"
EXPORT_BIN = LEAN_ROOT / "verify/.lake/build/bin/lean-export"
SETPRIV = Path("/usr/bin/setpriv")
RM = Path("/usr/bin/rm")
"""Removes the candidate's directory: unlike ``shutil.rmtree`` before Python 3.13, it has no depth limit."""
WORK = Path("/tmp/lean-grade")
MODULE_FILE = "Task.lean"
OBJECT_FILE = "Task.olean"
PROOF_DATA = "proof.json"
"""The file ``lean-export`` writes and ``lean-verify`` reads."""
LEAN_VERSION = "4.34.1"
"""The Lean release ``lean.Dockerfile`` installs (``LEAN_TOOLCHAIN``); the candidate's uid must run it."""
LEAN_THREADS = "--threads=4"
"""Bounds each compile's threads, which count against the candidate uid's process limit."""

CANDIDATE_UIDS = range(20000, 60000)
"""Where each grade's candidate uid is drawn from at random: process limits count every process of a uid
on the host, so a fixed uid would let one grade starve another. Two grades on one host share a uid with
probability 1 in 40,000, which neither can see."""
SHARED_DIRECTORIES = ("/tmp", "/var/tmp", "/run/lock", "/dev/shm")
"""The machine's world-writable directories, closed to the candidate's uid before any step runs."""
ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
TARGET_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_'.!?₀-₉]*")
"""A target name that is safe to write into the reference check as a Lean string."""
LEAN_ERROR = re.compile(rb"^" + re.escape(MODULE_FILE.encode()) + rb":\d+:\d+: error", re.MULTILINE)
"""A Lean error diagnostic in the compiled file, which tells a failed compile from a crashed one."""
EXPORT_REJECTIONS = ("malformed object file:", "proof data is too large", "invalid header", "incompatible header")
"""What ``lean-export`` prints when the object file it was given is not one it accepts; any other failure of
the export is a crash on the candidate's object file, which scores 0 as well."""
MISSING_TARGET = "target is not declared in the reference"
"""``lean-verify``'s reason when the reference lacks the target, which the reference check should prevent."""

STEP_SECONDS = {
    "reference": 90.0,
    "reference_export": 30.0,
    "candidate": 120.0,
    "export": 30.0,
    "cleanup": 30.0,
    "verify": 120.0,
}
"""Each step's own allowance. The candidate's compile or export, the cleanup of the candidate's files and the
verify step exceeding their allowances score 0: the reference depends only on the task and is compiled before the
reply is graded, and the candidate's processes are stopped before the replay, so what takes ``lean-verify`` longer
than its allowance is the proof data. The reference and its export exceeding their allowances are infrastructure
errors. The ProofNet-Verified references compiled in 12.6 s at the median and 33 s at most, and the verify step of
39 accepted Goedel-Prover-V3 proofs took 6.2 s at the median and 14 s at most, and 35 s on the task whose prefix is
slowest to replay, so all have room for a busy machine."""
STEP_MARGIN_SECONDS = 5.0
"""A step is stopped at its own allowance only while the overall deadline leaves this much more, so that a step
that runs to its allowance still ends before the deadline."""
DEADLINE_SECONDS = 450.0
"""From the script's start to its verdict: the step allowances (420 s) plus 30 s for the checks and copies between
them, so that it binds only when the machine itself is slow. The task's scorer timeout leaves a margin above it."""
MAX_REPLY = 1 << 20
"""Largest reply read, in bytes."""
MAX_PROOF = 1 << 16
"""Longest proof graded, in bytes."""
MAX_FILE = 1 << 28
"""Largest file the candidate's uid may write."""
MAX_PROOF_DATA = 1 << 27
"""Largest exported proof data root copies for ``lean-verify``, in bytes."""
MAX_PROCESSES = 1024
"""Processes and threads the candidate's uid may run."""
OUTPUT_TAIL = 4000
"""Bytes of a step's output kept for diagnostics."""
FENCE = re.compile(r"```[ \t]*+(?P<language>[\w+-]*+)[ \t]*+\n(?P<code>.*?)```", re.DOTALL)
"""A fenced code block and its language tag; the possessive quantifiers keep a long run of blanks linear."""
LEAN_ID_REST = (
    "A-Za-z0-9_'!?"
    "\u03b1-\u03ba\u03bc-\u03c9\u0391-\u039f\u03a1\u03a2\u03a4-\u03a9\u03ca-\u03fb\u1f00-\u1ffe\u2100-\u214f"
    "\U0001d49c-\U0001d59f\u2080-\u2089\u2090-\u209c\u1d62-\u1d6a"
)
"""The characters Lean allows after the first one of an identifier (``isIdRest``), as a regex class body."""
COMMENT_OR_STRING = re.compile(
    r'"(?:\\.|\\\Z|[^"\\])*(?:"|\Z)'
    rf"|(?<![{LEAN_ID_REST}])'(?:\\(?:x[0-9a-fA-F]{{2}}|u\{{[0-9a-fA-F]{{1,6}}\}}|.)|[^'\\\n])'"
    r"|«[^»]*+(?:»|\Z)|--[^\n]*|/-",
    re.DOTALL,
)
"""A Lean string literal (one left open runs to the end), a character literal, a name in ``«»`` (one left open
runs to the end), a line comment, or the start of a block comment. A ``'`` after an identifier character is part
of that identifier, so it starts no character literal. The patterns that read the reply match within a line or
run to the end, so each reads it in linear time."""
EMPTIED = {'"': '""', "'": "' '", "«": "«»"}
"""What a string, a character literal and a ``«»`` name become when ``without_comments`` empties them."""
NOT_LINE_BREAK = re.compile(r"[^\n]")
WORD = re.compile(r"\S+")
"""A word of a file's header, read after its comments: a keyword or a module name."""
HEADER_MODIFIERS = ("public", "meta")


@dataclass(frozen=True)
class FileHeader:
    """A Lean file's header, read as Lean reads it: an optional ``module``, then imports, each ``import`` naming
    one module, optionally after ``public`` and ``meta`` and with ``all`` after it. The module system's words,
    ``module``, ``public``, ``meta`` and ``all``, may only be used in a ``module`` file."""

    module: bool
    imports: tuple[str, ...]
    plain: bool
    """Whether the header uses none of the module system's words."""
    private_imports: bool
    """Whether an ``import all`` reads another module's private part."""
    end: int
    """Where the file's first command starts, as a position in the file itself."""
    alone: bool
    """Whether that command starts on a line of its own, after the header's last word."""


def file_header(source: str) -> FileHeader:
    """The header of the Lean file ``source``; positions are read on its text with comments blanked out, so
    ``end`` is a position in ``source``. A word the grammar does not expect starts the first command."""
    text = blank_comments(source)
    words, pending = WORD.finditer(text), []

    def peek(index: int) -> re.Match[str] | None:
        while len(pending) <= index and (word := next(words, None)) is not None:
            pending.append(word)
        return pending[index] if index < len(pending) else None

    module = (first := peek(0)) is not None and first.group() == "module"
    imports, plain, private, last = [], not module, False, first.end() if module else 0
    if module:
        pending.pop(0)
    while True:
        modifiers = 0
        while modifiers < len(HEADER_MODIFIERS) and (word := peek(modifiers)) and word.group() in HEADER_MODIFIERS:
            modifiers += 1
        if (keyword := peek(modifiers)) is None or keyword.group() != "import":
            break
        name = modifiers + 1
        if (word := peek(name)) is not None and word.group() == "all":
            private, name = True, name + 1
        if (module_name := peek(name)) is None:
            break
        imports.append(module_name.group())
        plain = plain and modifiers == 0 and not private
        last = module_name.end()
        del pending[: name + 1]
    end = rest.start() if (rest := peek(0)) is not None else len(source)
    alone = not (module or imports) or end == len(source) or "\n" in text[last:end]
    return FileHeader(module, tuple(imports), plain, private, end, alone)


REFERENCE_CHECK = """
run_cmd do
  let env ← _root_.Lean.MonadEnv.getEnv
  let target := _root_.String.toName "{target}"
  let .some info := env.find? target | throwError "the reference declares no constant {{target}}"
  unless info matches .thmInfo _ do throwError "{{target}} is not a theorem"
  let own := env.constants.map₂.toList
  if let .some (name, _) := own.find? (·.2 matches .axiomInfo _) then
    throwError "the reference declares the axiom {{name}}"
  if let .some (name, _) := own.find? (·.2.type.hasSorry) then
    throwError "the statement of {{name}} uses sorry"
  let sorried := own.filterMap fun (name, ci) =>
    if ((ci.value? (allowOpaque := _root_.Bool.true)).map (·.hasSorry)).getD _root_.Bool.false then .some name
    else .none
  unless sorried == [target] do
    throwError "only the proof of {{target}} may be sorry, but these use it: {{sorried}}"
"""
"""Appended to the reference: Lean, not text matching, establishes what the reply must prove. It runs inside the
prefix's namespaces, so every global it names by name is written from the root (``_root_``), where a prefix's own
declarations cannot shadow it; the rest is reached by dot notation or by the expected type."""


class Stop(StrEnum):
    """Why the grader stopped a step before it exited."""

    TIMEOUT = "timeout"
    """The step used its own allowance."""
    DEADLINE = "deadline"
    """The overall deadline came first: an infrastructure error, whichever step it was."""


class GraderFailure(Exception):
    """The grader, not the proof, failed: reported as an infrastructure error."""


@dataclass(frozen=True)
class Contract:
    """What the reply must prove: ``statement`` after ``prefix``, with ``target`` the fully qualified name of the
    theorem to replay."""

    prefix: str
    statement: str
    target: str

    @classmethod
    def from_config(cls, config: object) -> "Contract":
        if not isinstance(config, dict) or set(config) != {"prefix", "statement", "target"}:
            raise GraderFailure(f"malformed contract: {config!r}"[:500])
        if not all(isinstance(config[key], str) for key in config):
            raise GraderFailure("contract fields must be text")
        contract = cls(**config)
        if TARGET_NAME.fullmatch(contract.target) is None or not contract.statement.rstrip().endswith(":="):
            raise GraderFailure(f"malformed contract target or statement for {contract.target!r}")
        if file_header(contract.prefix).module:
            raise GraderFailure("the contract's prefix is a module, whose object file keeps no proofs to replay")
        return contract


@dataclass(frozen=True)
class StepResult:
    """How one step ended, and where its output is."""

    exit_code: int | None
    """The step's exit code; ``None`` when the step was stopped."""
    stopped: Stop | None
    """Why the step was stopped; ``None`` when it exited."""
    log: Path
    """The step's stderr, and its stdout unless captured separately."""
    stdout: Path | None

    def tail(self) -> str:
        with self.log.open("rb") as log:
            log.seek(max(0, self.log.stat().st_size - OUTPUT_TAIL))
            return log.read().decode("utf-8", "replace")


def proof_block(reply: str) -> str:
    """The reply's last ``lean4``/``lean`` block, else its last code block, else the whole reply."""
    blocks = [(match["language"].lower(), match["code"]) for match in FENCE.finditer(reply)]
    tagged = [code for language, code in blocks if language in ("lean", "lean4")]
    if tagged:
        return tagged[-1].strip()
    return (blocks[-1][1] if blocks else reply).strip()


CODE, COMMENT = "code", "comment"
"""The kinds of ``lean_tokens`` pieces that are not strings, character literals or ``«»`` names."""


def lean_tokens(source: str) -> Iterator[tuple[str, str]]:
    """``source`` cut into pieces ``(kind, text)`` that join back to it: ``CODE``, ``COMMENT`` (nested block
    comments included), or the first character of a string, character literal or ``«»`` name."""
    position = 0
    while (match := COMMENT_OR_STRING.search(source, position)) is not None:
        yield CODE, source[position : match.start()]
        position = match.end()
        if match.group() == "/-":
            depth = 1
            while depth and position < len(source):
                if source.startswith("/-", position):
                    depth, position = depth + 1, position + 2
                elif source.startswith("-/", position):
                    depth, position = depth - 1, position + 2
                else:
                    position += 1
        text = source[match.start() : position]
        yield (COMMENT if text[0] in "-/" else text[0]), text
    yield CODE, source[position:]


def without_comments(source: str, keep_strings: bool = True) -> str:
    """``source`` with each Lean comment, nested block comments included, replaced by one space. Strings,
    character literals and ``«»`` names are kept, or emptied as ``EMPTIED`` says unless ``keep_strings``."""
    return "".join(
        text if kind == CODE or (kind != COMMENT and keep_strings) else EMPTIED.get(kind, " ")
        for kind, text in lean_tokens(source)
    )


def blank_comments(source: str) -> str:
    """``source`` with a space for each character of its comments other than line breaks, so that every position
    in the result is the same position in ``source``."""
    return "".join(NOT_LINE_BREAK.sub(" ", text) if kind == COMMENT else text for kind, text in lean_tokens(source))


SIMPLE_GUILLEMET_NAME = re.compile(rf"«([A-Za-z_][{LEAN_ID_REST}]*+)»")
"""A ``«»`` name that is also a plain identifier, which Lean reads as that identifier. ``«theorem»`` and ``«lemma»``
are names, not keywords, so ``declares_target`` keeps them in ``«»``."""
DECLARATION_KEYWORDS = frozenset({"theorem", "lemma"})


def declares_target(block: str, target: str) -> bool:
    """Whether the reply restates the target theorem, outside comments and strings, rather than giving only its
    proof: a ``theorem`` or ``lemma`` named ``target``, ``_root_.target`` or any dotted suffix of ``target``,
    with any of its components written in ``«»`` and universe parameters (``.{u}``) after it. The reply's
    namespaces are not read; which constant it declares is for kernel replay to check, and this test only chooses
    how the candidate file is put together."""
    parts = target.split(".")
    suffixes = "|".join(re.escape(".".join(parts[start:])) for start in range(len(parts)))
    declaration = rf"(?<![\w'.!?])(?:theorem|lemma)\s+(?:_root_\.{re.escape(target)}|{suffixes})(?![\w'!?]|\.(?!\{{))"
    unwrapped = SIMPLE_GUILLEMET_NAME.sub(
        lambda match: match[0] if match[1] in DECLARATION_KEYWORDS else match[1], block
    )
    text = without_comments(unwrapped, keep_strings=False)
    return re.search(declaration, text) is not None


def reference_source(contract: Contract) -> str:
    """The statement proved by ``sorry``, followed by the reference check."""
    statement = f"{contract.prefix.rstrip()}\n\n{contract.statement.rstrip()} by\n  sorry\n"
    return statement + REFERENCE_CHECK.format(target=contract.target)


def candidate_source(contract: Contract, block: str) -> str:
    """The statement followed by the proof term in parentheses, or, when the reply restates the target, the
    prefix's imports followed by the reply's own file as written from the line its first command starts on. What
    precedes that command on its line (comments or header words) becomes spaces, so the file keeps its columns."""
    if declares_target(block, contract.target):
        imports = "\n".join(f"import {name}" for name in file_header(contract.prefix).imports)
        end = file_header(block).end
        line = block.rfind("\n", 0, end) + 1
        return f"{imports}\n\n{NOT_LINE_BREAK.sub(' ', block[line:end])}{block[end:].rstrip()}\n"
    body = "\n".join(f"    {line}" if line.strip() else "" for line in block.splitlines())
    return f"{contract.prefix.rstrip()}\n\n{contract.statement.rstrip()}\n  (\n{body}\n  )\n"


DECLARATION_FIELDS: dict[str, tuple[str, ...]] = {
    "def": ("type", "value", "safety"),
    "theorem": ("type",),
    "opaque": ("type", "value", "unsafe"),
    "axiom": ("type", "unsafe"),
    "inductive": ("type", "numParams", "numIndices", "all", "ctors", "recursive", "unsafe"),
    "constructor": ("type", "induct", "index", "numParams", "numFields", "unsafe"),
    "recursor": ("type", "all", "numParams", "numIndices", "numMotives", "numMinors", "rules", "k", "unsafe"),
}
"""The exported fields of each kind of declaration that the submission must repeat, as ``lean-verify`` compares a
target's dependencies: a theorem's proof may differ, since the reference only fixes its statement, and the
auxiliary declarations Lean made for one are compared through the declarations that use them."""
EXPRESSION_FIELDS = frozenset({"type", "value"})
"""The fields of an exported declaration that hold a reference to its module's expression table."""
AUXILIARY = re.compile(r"(?:_proof_[0-9]+|_example(?:_[0-9]+)?|_?match_[0-9]+)")
"""The names Lean gives a declaration it made for another declaration or command: the ``_proof_1`` a shared proof
term becomes, the ``_example`` an ``example`` leaves, and the ``match_1`` a ``match`` or a pattern binder becomes,
numbered by the position that made it first. Two modules may number them differently, so they are compared
through the declarations that use them."""
SHOWN = 200
"""Characters of a malformed row a diagnostic quotes; proof data is untrusted input that may be arbitrarily
long."""


def declaration_name(entry: dict) -> tuple:
    """An exported declaration's name, as its components."""
    name = entry.get("name")
    if not isinstance(name, list) or not name:
        raise ValueError(f"malformed declaration name: {name!r}"[:SHOWN])
    if not all(isinstance(part, (str, int)) and not isinstance(part, bool) for part in name):
        raise ValueError(f"malformed declaration name: {name!r}"[:SHOWN])
    return tuple(name)


def is_auxiliary(name: tuple) -> bool:
    """Whether ``name`` is one Lean writes for another declaration or command, as ``AUXILIARY`` describes. A
    reply does not write those names itself, so the submission need not repeat them, and they are compared
    through the declarations that use them; a reply that writes one by hand is indistinguishable from Lean's,
    which costs it nothing unless a declaration that uses it changed."""
    last = name[-1]
    return isinstance(last, str) and AUXILIARY.fullmatch(last) is not None


def is_auxiliary_proof(entry: dict) -> bool:
    """Whether ``entry`` is a proof term Lean shared between declarations, which proof irrelevance makes
    interchangeable with any other proof of the same statement."""
    return entry.get("kind") == "theorem" and is_auxiliary(declaration_name(entry))


@dataclass(frozen=True)
class Change:
    """A declaration of the frozen prefix that the submission changed, and how."""

    name: str
    """The declaration, as its dotted name."""
    field: str
    """What differs: ``omitted``, ``kind``, ``params``, or one of the exported fields such as ``type`` or
    ``value``."""

    def reason(self) -> str:
        """The change in one sentence."""
        if self.field == "omitted":
            return f"the submission omits the prefix declaration {self.name}"
        return f"the submission redefines {self.name} with a different {self.field}"


@dataclass(frozen=True)
class ExportedModule:
    """One module's proof data, as ``lean-export`` writes it: its declarations by name, and the two tables that
    its declarations refer to by position."""

    constants: dict[tuple, dict]
    expressions: list
    levels: list

    @classmethod
    def from_data(cls, data: object, *, validate: bool = False) -> "ExportedModule":
        """The module ``data`` describes; ``ValueError`` when ``data`` is not a proof-data object or one of its
        declarations is not one ``lean-export`` writes. The tables' rows are checked as a comparison reads them,
        or all at once with ``validate``, which a reference's own data can afford."""
        if not isinstance(data, dict):
            raise ValueError("proof data is not a JSON object")
        constants: dict[tuple, dict] = {}
        for entry in table(data, "constants"):
            if not isinstance(entry, dict) or not isinstance(entry.get("kind"), str):
                raise ValueError(f"proof data holds a declaration of no known kind: {entry!r}"[:SHOWN])
            kind = entry["kind"]
            if kind not in DECLARATION_FIELDS:
                raise ValueError(f"proof data holds a declaration of no known kind: {entry!r}"[:SHOWN])
            missing = [field for field in DECLARATION_FIELDS[kind] if field not in entry]
            if missing or not isinstance(entry.get("params"), list) or not isinstance(entry.get("type"), int):
                raise ValueError(f"proof data holds a malformed declaration: {entry!r}"[:SHOWN])
            name = declaration_name(entry)
            if name in constants:
                raise ValueError(f"proof data declares {'.'.join(map(str, name))} twice")
            constants[name] = entry
        module = cls(constants, table(data, "exprs"), table(data, "levels"))
        if validate:
            for table_, arities in ((module.expressions, EXPRESSION_ARITY), (module.levels, LEVEL_ARITY)):
                for index in range(len(table_)):
                    row(table_, index, arities)
        return module


def table(data: dict, key: str) -> list:
    """The list ``data`` holds at ``key``; ``ValueError`` unless it is a list."""
    value = data.get(key)
    if not isinstance(value, list):
        raise ValueError(f"proof data holds no {key} table")
    return value


def row(table_: list, index: object, arities: dict[str, int]) -> list:
    """The row of ``table_`` that ``index`` names: an array whose first item is a tag of ``arities``, with the
    number of items that tag has."""
    if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(table_):
        raise ValueError(f"proof data names no expression or level at {index!r}"[:SHOWN])
    value = table_[index]
    if not isinstance(value, list) or not value or arities.get(str(value[0])) != len(value):
        raise ValueError(f"proof data holds a malformed expression or level: {value!r}"[:SHOWN])
    return value


class PrefixComparison:
    """Whether a submission keeps the frozen prefix's declarations, compared through the kernel terms each module
    exported rather than through the text the reply was written in.

    Declarations are matched by name, so reordering them costs nothing; their types and values are compared as
    elaborated expressions, so formatting, comments and attributes cost nothing; declarations the submission adds
    are not compared. A declaration the frozen prefix has and the submission does not is a change: the prompt asks
    a reply that restates the theorem to keep everything above it, so the grader fails closed on an omission.
    """

    def __init__(self, frozen: ExportedModule, submitted: ExportedModule) -> None:
        self.frozen = frozen
        self.submitted = submitted
        self.expressions: dict[tuple[int, int], bool] = {}
        self.levels: dict[tuple[int, int], bool] = {}

    def mismatch(self, target: str) -> Change | None:
        """The first declaration of the frozen prefix the submission does not keep, or ``None`` when it keeps
        every one of them; ``target`` is the theorem the reply proves, whose own proof may differ."""
        target_name = tuple(target.split("."))
        for name in sorted(self.frozen.constants, key=str):
            if name == target_name or is_auxiliary(name):
                continue
            submission = self.submitted.constants.get(name)
            if submission is None:
                return Change(".".join(map(str, name)), "omitted")
            change = self.declaration(name, self.frozen.constants[name], submission)
            if change is not None:
                return change
        return None

    def declaration(self, name: tuple, frozen: dict, submitted: dict) -> Change | None:
        """The way ``submitted`` does not redeclare ``frozen``, the same declaration of the reference, or
        ``None``."""
        change = Change(".".join(map(str, name)), "kind")
        kind = frozen.get("kind")
        if submitted.get("kind") != kind:
            return change
        if frozen.get("params") != submitted.get("params"):
            return Change(change.name, "params")
        for field in DECLARATION_FIELDS[str(kind)]:
            expected, actual = frozen.get(field), submitted.get(field)
            if field in EXPRESSION_FIELDS:
                same = self.same_expression(expected, actual)
            elif field == "rules":
                same = self.same_rules(expected, actual)
            else:
                same = expected == actual
            if not same:
                return Change(change.name, field)
        return None

    def same_rules(self, expected: object, actual: object) -> bool:
        """Whether two recursors' rules prove the same equations."""
        if not isinstance(expected, list) or not isinstance(actual, list) or len(expected) != len(actual):
            return False
        for rule, other in zip(expected, actual, strict=True):
            if not isinstance(rule, dict) or not isinstance(other, dict):
                return False
            if any(rule.get(field) != other.get(field) for field in ("ctor", "numFields")):
                return False
            if not self.same_expression(rule.get("rhs"), other.get("rhs")):
                return False
        return True

    def same_expression(self, expected: object, actual: object) -> bool:
        """Whether two exported expressions are the same elaborated term."""
        if not isinstance(expected, int) or not isinstance(actual, int):
            return False
        pair = (expected, actual)
        if pair not in self.expressions:
            self.expressions[pair] = self.expression_rows(
                row(self.frozen.expressions, expected, EXPRESSION_ARITY),
                row(self.submitted.expressions, actual, EXPRESSION_ARITY),
            )
        return self.expressions[pair]

    def expression_rows(self, expected: list, actual: list) -> bool:
        """Whether two rows of the expression tables are the same expression."""
        if len(expected) != len(actual) or expected[0] != actual[0]:
            return False
        if expected[0] == "const":
            return self.same_constant(expected, actual)
        if expected[0] in ("lam", "forall"):
            return (
                expected[1] == actual[1]
                and expected[4] == actual[4]
                and self.same_expression(expected[2], actual[2])
                and self.same_expression(expected[3], actual[3])
            )
        if expected[0] == "let":
            return (
                expected[1] == actual[1]
                and expected[5] == actual[5]
                and all(self.same_expression(expected[index], actual[index]) for index in (2, 3, 4))
            )
        if expected[0] == "sort":
            return self.same_level(expected[1], actual[1])
        if expected[0] == "app":
            return self.same_expression(expected[1], actual[1]) and self.same_expression(expected[2], actual[2])
        if expected[0] == "proj":
            return expected[1] == actual[1] and expected[2] == actual[2] and self.same_expression(expected[3], actual[3])
        return expected[1:] == actual[1:]

    def same_constant(self, expected: list, actual: list) -> bool:
        """Whether two constant occurrences are the same: the same name at the same universe levels, or, for an
        auxiliary proof term or a matcher without universe arguments, the same declaration under the different
        name Lean gave it."""
        name, other = tuple(expected[1]), tuple(actual[1])
        if name == other:
            return self.same_levels(expected[2], actual[2])
        frozen, submitted = self.frozen.constants.get(name), self.submitted.constants.get(other)
        if frozen is None or submitted is None or not isinstance(expected[2], list):
            return False
        if not isinstance(actual[2], list) or len(expected[2]) != len(actual[2]):
            return False
        if is_auxiliary_proof(frozen) and is_auxiliary_proof(submitted):
            return self.same_expression(frozen.get("type"), submitted.get("type"))
        if not expected[2] and not actual[2] and is_auxiliary(name) and is_auxiliary(other):
            return self.declaration(name, frozen, submitted) is None
        return False

    def same_levels(self, expected: object, actual: object) -> bool:
        """Whether two lists of universe levels are the same."""
        if not isinstance(expected, list) or not isinstance(actual, list) or len(expected) != len(actual):
            return False
        return all(self.same_level(one, other) for one, other in zip(expected, actual, strict=True))

    def same_level(self, expected: object, actual: object) -> bool:
        """Whether two exported universe levels are the same."""
        if not isinstance(expected, int) or not isinstance(actual, int):
            return False
        pair = (expected, actual)
        if pair not in self.levels:
            left = row(self.frozen.levels, expected, LEVEL_ARITY)
            right = row(self.submitted.levels, actual, LEVEL_ARITY)
            if len(left) != len(right) or left[0] != right[0]:
                self.levels[pair] = False
            elif left[0] == "param":
                self.levels[pair] = left[1] == right[1]
            elif left[0] == "succ":
                self.levels[pair] = self.same_level(left[1], right[1])
            elif left[0] in ("max", "imax"):
                self.levels[pair] = self.same_level(left[1], right[1]) and self.same_level(left[2], right[2])
            else:
                self.levels[pair] = True
        return self.levels[pair]


EXPRESSION_ARITY = {
    "sort": 2,
    "const": 3,
    "app": 3,
    "lam": 5,
    "forall": 5,
    "let": 6,
    "proj": 4,
    "bvar": 2,
    "nat": 2,
    "str": 2,
}
"""The expression tags ``lean-export`` writes, and how many items each tag's row holds."""
LEVEL_ARITY = {"zero": 1, "succ": 2, "max": 3, "imax": 3, "param": 2}
"""The universe-level tags ``lean-export`` writes, and how many items each tag's row holds."""


def prefix_mismatch(reference: ExportedModule, submission: object, target: str) -> Change | None:
    """The declaration of the frozen prefix that ``submission`` changes or drops, or ``None`` when it keeps every
    one of them; ``ValueError`` when ``submission`` is not proof data."""
    return PrefixComparison(reference, ExportedModule.from_data(submission)).mismatch(target)


def changed_declaration(reference: object, submission: object, target: str) -> Change | None:
    """The declaration of the frozen prefix that ``submission`` changes or drops, compared with ``reference``,
    both as ``lean-export`` wrote them; ``None`` when it keeps every one of them and ``ValueError`` when either
    is not proof data."""
    return prefix_mismatch(ExportedModule.from_data(reference), submission, target)


def make_step_dir(name: str, uid: int = 0) -> Path:
    """A fresh directory that only ``uid`` can write."""
    path = WORK / name
    path.mkdir(mode=0o700)
    os.chown(path, uid, uid)
    path.chmod(0o700)
    return path


def close_grader_files() -> None:
    """Make ``/tests`` root-only: the candidate's compile runs in this sandbox, next to the task's evidence."""
    os.chown(TESTS, 0, 0)
    TESTS.chmod(0o700)
    if TESTS.stat().st_mode & 0o077:
        raise GraderFailure(f"{TESTS} is still open to other users")


def close_shared_directories() -> None:
    """Make the machine's world-writable directories writable by root only, so the candidate writes only its own."""
    for directory in SHARED_DIRECTORIES:
        path = Path(directory)
        if not path.is_dir():
            continue
        path.chmod(0o1755)
        if path.stat().st_mode & stat.S_IWOTH:
            raise GraderFailure(f"{directory} is still world-writable")


# TODO: the candidate's own uid is what separates its compile and export from verification inside one
# sandbox. Running those steps in their own environment, once task curation can run a post-response step
# there, would isolate the two halves of grading properly and replace the uid switch.
def apply_candidate_limits() -> None:
    """In each of the candidate's steps, still as root: cap files and processes; die first on OOM."""
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_FILE, MAX_FILE))
    resource.setrlimit(resource.RLIMIT_NPROC, (MAX_PROCESSES, MAX_PROCESSES))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    Path("/proc/self/oom_score_adj").write_text("1000")


def as_user(uid: int) -> list[str]:
    """``setpriv`` options that run the rest of its command as ``uid``, with no groups and no new privileges."""
    return [str(SETPRIV), f"--reuid={uid}", f"--regid={uid}", "--clear-groups", "--no-new-privs"]


def has_lean_error(log: Path) -> bool:
    """Whether a compile log reports a Lean error in ``Task.lean``, read in full rather than from its tail."""
    with log.open("rb") as reader:
        carry = b""
        while chunk := reader.read(1 << 20):
            if LEAN_ERROR.search(carry + chunk):
                return True
            carry = chunk[-256:]
    return False


def step_limit(step: str, available: float) -> tuple[float, Stop]:
    """How long ``step`` may run with ``available`` seconds left before the deadline, and why it is stopped if it
    runs that long: its own allowance, while the deadline leaves ``STEP_MARGIN_SECONDS`` more, else the deadline."""
    if STEP_SECONDS[step] + STEP_MARGIN_SECONDS < available:
        return STEP_SECONDS[step], Stop.TIMEOUT
    return available, Stop.DEADLINE


class GraderSteps:
    """Runs the grader's steps against one overall deadline. Every step's log is made before the first step runs,
    so a step after the candidate's only reopens existing files: the candidate may have used up the sandbox's
    free inodes by then, and a file it then failed to create would end the grade as the grader's failure."""

    def __init__(self, start: float, lean: str, lean_path: str, uid: int) -> None:
        self.start = start
        self.lean = lean
        self.uid = uid
        """The candidate's uid."""
        self.environment = {"PATH": f"{Path(lean).parent}:/usr/bin:/bin", "LEAN_PATH": lean_path}
        """``lean-verify`` runs ``lean`` itself, to find the toolchain's library, so the toolchain is on ``PATH``."""
        self.logs = WORK / "logs"
        self.logs.mkdir(mode=0o700)
        for step in STEP_SECONDS:
            (self.logs / f"{step}.log").touch(mode=0o600)
            (self.logs / f"{step}.out").touch(mode=0o600)
        self.timings: dict[str, float] = {}

    def compile_argv(self) -> list[str]:
        """The command that compiles ``Task.lean`` in the current directory to ``Task.olean``."""
        return [self.lean, LEAN_THREADS, "-o", OBJECT_FILE, MODULE_FILE]

    def export_argv(self) -> list[str]:
        """The command that exports ``Task.olean`` in the current directory to ``proof.json``."""
        return [str(EXPORT_BIN), OBJECT_FILE, PROOF_DATA]

    def remaining(self) -> float:
        """Seconds left before the overall deadline."""
        return DEADLINE_SECONDS - (time.monotonic() - self.start)

    def run(
        self, step: str, argv: list[str], cwd: Path, *, candidate: bool = False, capture: bool = False
    ) -> StepResult:
        """Run ``argv`` in ``cwd``, as the candidate's uid within its limits or as root; stop it at its
        allowance or the overall deadline."""
        available = self.remaining()
        if available <= 1:
            raise GraderFailure(f"the {DEADLINE_SECONDS:g} s grading deadline left no time for the {step} step")
        limit, bound = step_limit(step, available)
        log = self.logs / f"{step}.log"
        stdout = self.logs / f"{step}.out" if capture else None
        started = time.monotonic()
        stopped: Stop | None = None
        with log.open("wb") as err, stdout.open("wb") if stdout else err as out:
            try:
                process = subprocess.Popen(
                    [*as_user(self.uid), *argv] if candidate else argv,
                    cwd=cwd,
                    env={**self.environment, "HOME": str(cwd)},
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    start_new_session=True,
                    preexec_fn=apply_candidate_limits if candidate else None,
                )
            except OSError as error:
                raise GraderFailure(f"cannot start the {step} step: {error}") from error
            while process.poll() is None:
                if time.monotonic() - started > limit:
                    stopped = bound
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    break
                time.sleep(0.2)
        self.timings[step] = round(time.monotonic() - started, 2)
        return StepResult(None if stopped else process.returncode, stopped, log, stdout)


def stop_candidate(uid: int) -> None:
    """Kill every process of ``uid`` with one ``kill(-1)`` sent as that uid, which reaches all of them at once."""
    child = os.fork()
    if child == 0:
        status = 1
        try:
            os.setgid(uid)
            os.setuid(uid)
            os.kill(-1, signal.SIGKILL)
            status = 0
        except ProcessLookupError:
            status = 0  # no process of the uid was left
        finally:
            os._exit(status)
    _, status = os.waitpid(child, 0)
    if status != 0:
        raise GraderFailure(f"cannot stop the processes of uid {uid}")


def copy_untrusted(source: Path, destination: Path, limit: int) -> bool:
    """Copy a regular file the candidate wrote, without following links; ``False`` if it is absent, not regular,
    too big, or cannot be read or written, which only the candidate's steps can cause."""
    try:
        fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as reader:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
                return False
            data = reader.read(limit + 1)
        if len(data) > limit:
            return False
        destination.write_bytes(data)
    except OSError:
        return False
    return True


def check_candidate_uid(steps: GraderSteps) -> None:
    """Fail as the grader, not as the proof, when the candidate's uid cannot run the toolchain."""
    result = subprocess.run(
        [*as_user(steps.uid), steps.lean, "--version"],
        capture_output=True,
        text=True,
        check=False,
        cwd="/",
        env=steps.environment,
        timeout=30,
    )
    if result.returncode != 0 or LEAN_VERSION not in result.stdout:
        raise GraderFailure(f"uid {steps.uid} cannot run {steps.lean}: {(result.stdout + result.stderr).strip()[:500]}")


def accepted(verdict: object, target: str) -> bool:
    """Whether ``lean-verify``'s verdict accepts ``target`` as proved with only the standard axioms.

    The verdict must have the shape ``lean-verify`` prints; anything else is the grader's failure, not a
    rejection of the proof.
    """
    if not isinstance(verdict, dict) or not isinstance(verdict.get("ok"), bool):
        raise GraderFailure(f"malformed lean-verify verdict: {verdict!r}"[:2000])
    if verdict.get("reference_error"):
        raise GraderFailure(f"lean-verify rejected the reference: {verdict.get('error')}")
    targets = verdict.get("targets")
    if not isinstance(targets, list) or not all(isinstance(entry, dict) for entry in targets):
        raise GraderFailure(f"malformed lean-verify targets: {targets!r}"[:2000])
    entry = next((entry for entry in targets if entry.get("name") == target), None)
    if entry is None or entry.get("reason") == MISSING_TARGET:
        raise GraderFailure(f"lean-verify found no target {target} in the reference: {verdict.get('error')}")
    axioms, mode = entry.get("axioms"), entry.get("mode")
    if (
        not isinstance(entry.get("ok"), bool)
        or not isinstance(mode, str)
        or not isinstance(axioms, list)
        or not all(isinstance(axiom, str) for axiom in axioms)
    ):
        raise GraderFailure(f"malformed lean-verify verdict for {target}: {entry!r}"[:2000])
    return verdict["ok"] and entry["ok"] and mode == "prove" and set(axioms) <= ALLOWED_AXIOMS


class Rejected(Exception):
    """The proof, not the grader, failed a step: it scores 0, with ``details`` saying why."""

    def __init__(self, **details: object) -> None:
        super().__init__(details.get("status"))
        self.details = details


def compile_reference(contract: Contract, steps: GraderSteps) -> tuple[Path, Path]:
    """Compile and check the reference as root, then export its proof data: its object file and the export, which
    the candidate's declarations are compared against. Fails as the grader."""
    reference = make_step_dir("reference")
    (reference / MODULE_FILE).write_text(reference_source(contract))
    result = steps.run("reference", steps.compile_argv(), reference)
    if result.exit_code != 0 or not (reference / OBJECT_FILE).is_file():
        raise GraderFailure(f"the reference does not validate ({result.stopped or result.exit_code}): {result.tail()}")
    exported = steps.run("reference_export", steps.export_argv(), reference)
    if exported.exit_code != 0 or not (reference / PROOF_DATA).is_file():
        raise GraderFailure(
            f"the reference does not export ({exported.stopped or exported.exit_code}): {exported.tail()}"
        )
    return reference / OBJECT_FILE, reference / PROOF_DATA


def read_export(path: Path, limit: int) -> object:
    """The JSON document ``path`` holds, at most ``limit`` bytes; ``ValueError`` when it holds none, or one that
    is too large to compare."""
    if path.stat().st_size > limit:
        raise ValueError("proof data is too large to compare with the reference")
    return json.loads(path.read_text(errors="replace"))


def graded_block(reply: bytes) -> str:
    """The part of the reply that is graded, within the size limits."""
    if len(reply) > MAX_REPLY:
        raise Rejected(status="reply_too_long")
    block = proof_block(reply.decode("utf-8", "replace"))
    if not block:
        raise Rejected(status="empty_proof")
    if len(block.encode()) > MAX_PROOF:
        raise Rejected(status="proof_too_long")
    return block


def remove_candidate(candidate: Path, steps: GraderSteps) -> None:
    """Remove the candidate's directory as root within the cleanup's allowance; files that take longer to remove
    than that are the reply's doing, so the grade scores 0."""
    removed = steps.run("cleanup", [str(RM), "-rf", "--", str(candidate)], WORK)
    if removed.stopped == Stop.DEADLINE:
        raise GraderFailure("the grading deadline passed while the candidate's files were removed")
    if removed.stopped:
        raise Rejected(status="cleanup_timeout")
    if removed.exit_code != 0:
        raise GraderFailure(f"cannot remove the candidate's files ({removed.exit_code}): {removed.tail()}")


def build_candidate(contract: Contract, block: str, steps: GraderSteps) -> Path:
    """Compile the candidate and export its proof data as the candidate's uid; the data, copied where only
    root can write. The verify directory and the file the data is copied to are made before the candidate runs, so
    that copying needs no new inode."""
    verify = make_step_dir("verify")
    (verify / PROOF_DATA).touch(mode=0o600)
    candidate = make_step_dir("candidate", steps.uid)
    (candidate / MODULE_FILE).write_text(candidate_source(contract, block))
    (candidate / MODULE_FILE).chmod(0o644)
    compiled = steps.run("candidate", steps.compile_argv(), candidate, candidate=True)
    if compiled.stopped == Stop.DEADLINE:
        raise GraderFailure("the grading deadline passed while the candidate compiled")
    if compiled.stopped:
        raise Rejected(status=f"compile_{compiled.stopped}", output=compiled.tail())
    if compiled.exit_code != 0:
        failed = compiled.exit_code == 1 and has_lean_error(compiled.log)
        status = "compile_failed" if failed else "compile_crashed"
        raise Rejected(status=status, exit_code=compiled.exit_code, output=compiled.tail())
    exported = steps.run("export", steps.export_argv(), candidate, candidate=True)
    if exported.stopped == Stop.DEADLINE:
        raise GraderFailure("the grading deadline passed while the candidate was exported")
    if exported.stopped:
        raise Rejected(status=f"export_{exported.stopped}")
    if exported.exit_code != 0:
        output = exported.tail()
        rejected = exported.exit_code == 1 and any(message in output for message in EXPORT_REJECTIONS)
        status = "export_rejected" if rejected else "export_crashed"
        raise Rejected(status=status, exit_code=exported.exit_code, output=output)
    stop_candidate(steps.uid)
    copied = copy_untrusted(candidate / PROOF_DATA, verify / PROOF_DATA, MAX_PROOF_DATA)
    remove_candidate(candidate, steps)
    if not copied:
        raise Rejected(status="proof_data_missing_or_unreadable")
    return verify / PROOF_DATA


def verdict_line(output: str) -> str | None:
    """The last line of ``lean-verify``'s output that starts a JSON object. Lines end only at ``\\n``, since a
    name in the verdict may hold another line separator."""
    lines = [line for line in output.split("\n") if line.startswith("{")]
    return lines[-1] if lines else None


def verify_candidate(contract: Contract, reference: Path, proof_data: Path, steps: GraderSteps) -> tuple[float, dict]:
    """Replay the proof data against the reference as root; the reward and ``lean-verify``'s verdict, or, when
    the replay runs out of its allowance, no verdict but the end of its output, to tell a slow proof from a slow
    machine or a broken tool."""
    argv = [str(VERIFY_BIN), str(reference), str(proof_data), "--target", contract.target]
    result = steps.run("verify", argv, proof_data.parent, capture=True)
    if result.stopped == Stop.TIMEOUT:
        return 0.0, {"status": "verify_timeout", "output": result.tail()}
    assert result.stdout is not None
    line = verdict_line(result.stdout.read_text(errors="replace"))
    if result.exit_code != 0 or line is None:
        raise GraderFailure(f"lean-verify failed ({result.stopped or result.exit_code}): {result.tail()}")
    try:
        verdict = json.loads(line)
    except json.JSONDecodeError as error:
        raise GraderFailure(f"lean-verify printed no JSON verdict: {line[:500]}") from error
    ok = accepted(verdict, contract.target)
    return (1.0 if ok else 0.0), {"status": "accepted" if ok else "rejected", "verdict": verdict}


def grade(contract: Contract, reply: bytes, steps: GraderSteps) -> tuple[float, dict]:
    """The reward and its details: the reference is checked first, so a broken one never yields a score, and the
    reply's declarations are compared with it before the replay, so a changed prefix declaration costs the same
    whichever step would have noticed it."""
    reference, reference_export = compile_reference(contract, steps)
    try:
        frozen = ExportedModule.from_data(read_export(reference_export, MAX_PROOF_DATA), validate=True)
    except (OSError, ValueError) as error:
        raise GraderFailure(f"cannot read the reference's proof data: {error}") from error
    try:
        proof_data = build_candidate(contract, graded_block(reply), steps)
    except Rejected as rejection:
        return 0.0, rejection.details
    except OSError as error:
        raise GraderFailure(f"cannot build the reply's proof data: {error}") from error
    try:
        submitted = read_export(proof_data, MAX_PROOF_DATA)
    except ValueError as error:
        return 0.0, {"status": "proof_data_unreadable", "error": str(error)[:SHOWN]}
    except OSError as error:
        raise GraderFailure(f"cannot read the reply's proof data: {error}") from error
    try:
        changed = prefix_mismatch(frozen, submitted, contract.target)
    except ValueError as error:
        return 0.0, {"status": "proof_data_unreadable", "error": str(error)[:SHOWN]}
    if changed is not None:
        return 0.0, {"status": "changed_declaration", "declaration": changed.name, "error": changed.reason()}
    return verify_candidate(contract, reference, proof_data, steps)


def main() -> None:
    start = time.monotonic()
    contract = Contract.from_config(json.loads(CONFIG.read_text()))
    with ANSWER.open("rb") as answer:
        reply = answer.read(MAX_REPLY + 1)
    try:
        lean = (LEAN_ROOT / "lean-bin").read_text().strip()
        lean_path = (LEAN_ROOT / "lean-path").read_text().strip()
    except OSError as error:
        raise GraderFailure(f"the Lean toolchain is not installed: {error}") from error
    for tool in (Path(lean), VERIFY_BIN, EXPORT_BIN, SETPRIV, RM):
        if not os.access(tool, os.X_OK):
            raise GraderFailure(f"missing grader tool {tool}")
    WORK.mkdir(mode=0o755)
    close_grader_files()
    close_shared_directories()
    steps = GraderSteps(start, lean, lean_path, CANDIDATE_UIDS[secrets.randbelow(len(CANDIDATE_UIDS))])
    check_candidate_uid(steps)
    reward, details = grade(contract, reply, steps)
    if steps.remaining() <= 0:
        raise GraderFailure(f"the {DEADLINE_SECONDS:g} s grading deadline passed before the verdict")
    print(json.dumps({**details, "seconds": steps.timings}, ensure_ascii=False, default=str), file=sys.stderr)
    print(reward)


if __name__ == "__main__":
    main()
