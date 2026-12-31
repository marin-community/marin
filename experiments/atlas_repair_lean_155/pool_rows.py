# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read the ``#155`` seed-pool Lean rows and recover the grader contract each one freezes.

The pool row ships the canonical ``TaskSpec`` document verbatim, so the grader
contract a reply must satisfy is recoverable without re-converting a source: the
contract is the ``config.json`` verifier resource that ``proofs.proof_task``
installs beside ``grade.py``.
"""

import base64
import json
import re
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
from shellbox.image import TaskResource
from taskcompendium.models import TaskSpec
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.lean.lean_grade import file_header
from experiments.post_training.task_curation.datasets.lean.proofs import header_defect

POOL_URI = (
    "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/" "seed_tasks.filtered.mode.graded.all.v7.parquet"
)
"""The agentic ``#155`` pool every live manifest row binds, as the Hublot retirement audit found it."""

LEAN_SOURCES = ("goedel v3", "proofnet-verified (fuzzed)")
"""``SOURCE`` values of the ``#155`` Lean cohorts, in the pool's own spelling."""

VERIFIER_RESOURCES_COLUMN = "VERIFIER_RESOURCES"
"""The legacy pool column holding a row's verifier files, for rows published before ``task_spec``."""

CONTRACT_RESOURCE = "config.json"
"""Where ``script_package`` installs the contract: ``/tests/config.json`` in the grader image."""
BATCH_ROWS = 64
"""Rows read at once: a pool row holds a whole ``TaskSpec``, and the pool holds tens of thousands."""

WORKSPACE_WRITE = re.compile(r"'([A-Za-z0-9+/=\s]{16,})'\s*\|\s*base64 -d > /work/Main\.lean")
"""A workspace row's own file write: a base64 payload piped into ``/work/Main.lean``."""
IMPORT = re.compile(r"^[ \t]*import\s+\S+", re.MULTILINE)
DECLARATION = re.compile(r"^[ \t]*(?:theorem|lemma|def|abbrev|instance|noncomputable\s+def)\b", re.MULTILINE)
FENCE = re.compile(r"```[a-zA-Z0-9]*")
SORRY = re.compile(r"\bsorry\b")
STATEMENT_MARKER = re.compile(r"theorem statement \(must not be weakened\):", re.IGNORECASE)
"""The legacy template's own line before the protected declaration's code block."""


@dataclass(frozen=True)
class PoolRow:
    """One ``#155`` pool row, reduced to the facts an audit of its references needs."""

    task_id: str
    pool_task_key: str
    source: str
    revision: str
    mode: str
    harness: str
    prompt_chars: int
    grader_kind: str
    contract: dict | None
    defects: tuple[str, ...]
    statement: str | None = None
    """The frozen statement file the row compiles, when the row states one to recover."""
    spec_error: str | None = None
    """Why the published ``TaskSpec`` could not be read, when it could not be."""

    @property
    def key(self) -> str:
        """The key the pool grades and regrades by: its ``TASK_ID``."""
        return self.task_id


def contract_of(task: TaskSpec) -> dict | None:
    """The frozen contract ``task`` ships, or ``None`` when its verifier carries no readable contract."""
    for resource in task.resources.verifier:
        if resource.path == CONTRACT_RESOURCE:
            return _contract(resource)
    return None


def _contract(resource: TaskResource) -> dict | None:
    try:
        document = json.loads(resource_bytes(resource))
    except (ValueError, json.JSONDecodeError):
        return None
    if not isinstance(document, dict) or set(document) != {"prefix", "statement", "target"}:
        return None
    if not all(isinstance(value, str) for value in document.values()):
        return None
    return document


def static_defects(prefix: str) -> tuple[str, ...]:
    """Why the frozen prefix cannot compile as a plain file, by the converter's own header rules.

    These are the defects Lean would report anyway; checking them first separates a
    header the converter should never have frozen from a statement Lean rejects.
    """
    header = file_header(prefix)
    defect = header_defect(prefix, header)
    return () if defect is None else (defect.reason,)


def pool_row(row: dict) -> PoolRow:
    """``row`` reduced to its audit facts. A row without a readable ``TaskSpec`` carries no contract."""
    task, error = _task(row.get("task_spec"))
    contract = contract_of(task) if task is not None else resources_contract(row)
    if contract is None and str(row.get(VERIFIER_RESOURCES_COLUMN) or "").strip() and error is None:
        error = "unreadable_verifier_resources"
    return PoolRow(
        task_id=str(row["TASK_ID"]),
        pool_task_key=str(row["POOL_TASK_KEY"]),
        source=str(row["SOURCE"]),
        revision=str(row.get("REVISION") or ""),
        mode=str(row.get("MODE") or ""),
        harness=str(row.get("HARNESS") or ""),
        prompt_chars=len(row.get("TASK") or ""),
        grader_kind=grader_kind(row.get("GRADER")),
        contract=contract,
        defects=() if contract is None else static_defects(contract["prefix"]),
        statement=statement_text(str(row.get("TASK") or ""), str(row.get("ENVIRONMENT") or "")),
        spec_error=error,
    )


def _task(document: object) -> tuple[TaskSpec | None, str | None]:
    """The published ``TaskSpec``, and why it could not be read when it could not be: the pool stores it
    as a JSON string, and a reader that decodes it as a struct hands back a mapping."""
    if isinstance(document, str) and document.strip():
        try:
            return TaskSpec.model_validate_json(document), None
        except ValueError as failure:
            return None, str(failure)[:500]
    if isinstance(document, dict) and document:
        try:
            return TaskSpec.model_validate(document), None
        except ValueError as failure:
            return None, str(failure)[:500]
    return None, None


def resources_contract(row: dict) -> dict | None:
    """The contract a pool row ships in ``VERIFIER_RESOURCES``, when it ships one there.

    Pool rows published before the canonical ``TaskSpec`` column carry the grader's
    files as a JSON list of resources instead, and the contract is the one file of
    that list named ``config.json``.
    """
    raw = row.get(VERIFIER_RESOURCES_COLUMN)
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        resources = [TaskResource.model_validate(item) for item in json.loads(raw)]
    except (ValueError, TypeError):
        return None
    return next(
        (
            contract
            for resource in resources
            if resource.path == CONTRACT_RESOURCE and (contract := _contract(resource)) is not None
        ),
        None,
    )


def grader_kind(value: object) -> str:
    """The ``kind`` a pool row records for its grader: ``none`` means the row cannot be graded at all."""
    try:
        document = json.loads(value) if isinstance(value, str) else value
    except json.JSONDecodeError:
        return "unreadable"
    return str(document.get("kind")) if isinstance(document, dict) else "unreadable"


def statement_text(prompt: str, environment: str) -> str | None:
    """The statement file a pool row freezes, from its environment's write or its prompt's code block."""
    written = written_statement(environment)
    return written if written is not None else prompted_statement(prompt)


def written_statement(environment: str) -> str | None:
    """The statement a workspace row writes into ``/work/Main.lean`` before the agent starts."""
    try:
        document = json.loads(environment)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(document, dict):
        return None
    for command in document.get("setup_commands") or ():
        if not isinstance(command, str) or (match := WORKSPACE_WRITE.search(command)) is None:
            continue
        try:
            return base64.b64decode("".join(match[1].split())).decode()
        except (ValueError, UnicodeDecodeError):
            return None
    return None


def prompted_statement(prompt: str) -> str | None:
    """The statement a legacy row states in its prompt, from its declaration through its ``sorry``.

    The legacy template states the imports in a block of their own and the theorem in the
    next one, so the imports are read from the whole prompt and the declaration from the
    last declaration that a ``sorry`` follows.
    """
    imports = list(dict.fromkeys(line.strip() for line in prompt.splitlines() if IMPORT.match(line)))
    marker = STATEMENT_MARKER.search(prompt)
    body = FENCE.sub("", prompt[marker.end() :] if marker else prompt)
    declarations = [match.start() for match in DECLARATION.finditer(body)]
    if not declarations:
        return None
    start = declarations[-1]
    if (sorry := SORRY.search(body, start)) is None:
        return None
    statement = body[start : sorry.end()].strip()
    return f"{'\n'.join(imports)}\n\n{statement}".strip() if imports else statement


def is_lean_source(source: str, sources: Sequence[str] = LEAN_SOURCES) -> bool:
    """Whether ``source`` names one of the ``#155`` Lean cohorts, case- and spacing-insensitively."""
    normalized = " ".join(source.lower().split())
    return any(name in normalized for name in sources)


NEEDLES = ("goedel", "proofnet", "lean", "numina")
"""What marks a pool ``SOURCE`` as a Lean candidate, including the cohorts this audit does not select."""


def read_pool(
    uri: str,
    sources: Sequence[str] = LEAN_SOURCES,
    observed: Counter | None = None,
) -> Iterator[PoolRow]:
    """Every pool row of ``sources``, in file order, one batch at a time.

    ``observed``, when given, counts every row whose ``SOURCE`` mentions Lean at all,
    so a report distinguishes "this cohort is healthy" from "this audit selected nothing
    because the spelling moved".
    """
    local = Path(uri)
    if not local.is_file():
        raise ValueError(f"the pool is not a local file: {uri}")
    parquet = pq.ParquetFile(local)
    for batch in parquet.iter_batches(batch_size=BATCH_ROWS):
        for row in batch.to_pylist():
            source = str(row["SOURCE"])
            if observed is not None and is_lean_source(source, NEEDLES):
                observed[source] += 1
            if is_lean_source(source, sources):
                yield pool_row(row)
