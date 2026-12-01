# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Renaissance Labs' synthetic Lean proving tasks, graded by kernel replay (``lean_grade.py``).

RenaissanceLabsEU/math (Renaissance Labs, MIT) is a Lean 4 proving arena: eight environments of
synthetic theorem-proving tasks, each stated with Mathlib and shipped with a human proof, a
reference verifier and a Docker environment. This source keeps the ``train`` split's 672 ``prove``
tasks (84 per environment; the ``definitions`` environment's ``define`` tasks are not proving
tasks), read from the per-environment ``data/<environment>/train.jsonl`` files the repository
publishes beside the per-task trees. Each row's ``start_file`` states its theorem with a single
trailing ``sorry`` — the shape the grader freezes — and its ``instruction`` is the informal
problem. The solver sees exactly the ``start_file``, and the grader replays the proof in the
kernel against the reference.

The tasks are graded at the toolchain the source declares, not the catalog's current one: the
repository's ``lean/lean-toolchain`` pins ``leanprover/lean4:v4.29.1`` and its ``lakefile.toml``
requires Mathlib ``v4.29.1`` (lake-manifest rev ``5e932f97dd25535344f80f9dd8da3aab83df0fe6``),
so the family's grader environment is ``LEAN_V4291_GRADER_PACKAGES`` and every task's contract
seals ``lean_version="4.29.1"``. A task's spec environment is part of the data: grading at a
newer Lean would score version drift as task failure.

The population is smaller than the split: 109 of the 672 rows state two theorems, each ending in
``sorry`` (the upstream instruction asks the solver to prove both), which the single-target
kernel-replay contract cannot honestly represent, so they are excluded as ``unproved_helper``
with that shape as the typed evidence; the 563 single-theorem rows are the population. The
measured exclusions — tasks a fixed reply proves (``trivial_tactic``) and tasks whose human proof
does not compile with the grader's toolchain (``proof_does_not_compile``) — bind at conversion
through two documents the in-region measurement writes the way ``check_statements.py`` writes
its numina documents (curation never runs Lean): ``lean/renaissance_proofs.json``, the passing
human proofs keyed by task id, and ``lean/renaissance_replies.json``, the fixed replies'
outcomes. The upstream repository's own automation baseline is an 8-per-cell sample with a
different tactic list, not a census; the replies document is the authoritative census. A task
whose statement uses the ``∑ x in s`` syntax Mathlib replaced, or runs code while it elaborates,
is left out as a source defect. No ``train`` row shares an id with the ``eval`` split.
"""

import hashlib
from collections.abc import Mapping
from typing import Any

from taskcompendium.convert.answers import source_defect, unsupported
from taskcompendium.pipeline.models import ImportRejection

from experiments.post_training.task_curation.datasets.lean.lean_grade import Contract, without_comments
from experiments.post_training.task_curation.datasets.lean.numina import (
    OLD_BIG_OPERATOR,
    UNUSABLE_STATEMENT,
    numina_contract,
)
from experiments.post_training.task_curation.environment import Environment

RENAISSANCE_REPOSITORY = "RenaissanceLabsEU/math"
"""The pinned dataset repository: the config's upstream and the census's solutions share it."""

RENAISSANCE_REVISION = "7931c0ca2cafcbf4b4faf03e551327d47bdef767"
"""The repository revision this source pins (2026-11-25, at the intake assignment)."""

LEAN_V4291_GRADER_IMAGE = Environment(
    image="envreg.208261-marin-gpu.coreweave.app/marin-community/rollout-images@sha256:"
    "4c7bceb7a1902722a2ac9e05f8d36a819a19e2f7b506a690ac7e215e5d7dc66c"
)
"""The family's Lean v4.29.1 kernel grader image: ``LEAN_V4291_GRADER_PACKAGES``'s own build
context (the source's declared toolchain — Lean and Mathlib v4.29.1 with the checker
backported to the v4.29.1 kernel API), built in-region through the maintained Iris image
builder and pushed to the region registry; the digest pin is the environment's identity,
resolved as-is by the conversion. The build is fail-closed-proven in the built image
(job /benfeuer/atlas-lean-v4291-fail-closed, all four grader-matrix cases: a known-good
``simp`` proof accepted; ``sorry``, a statement-mismatched proof and a ``skipKernelTC``
declaration the elaborator accepted each rejected by the checker's own reasons), with the
receipt archived at
``s3://marin-us-east-02a/marin/rl-data/atlas/full-qc/lean-v4291-fail-closed/2026.12.01.1/
fail-closed-receipt.json`` (SHA-256 0e3142563c92e8cd5f9fe57bbfd2cf07d9bba78d0f6eb18a40edf3fa69e7187e)."""

RENAISSANCE_VERSION = "4.29.1"
"""The Lean release the repository declares: ``lean/lean-toolchain`` pins
``leanprover/lean4:v4.29.1`` and its ``lakefile.toml`` requires Mathlib ``v4.29.1``
(lake-manifest rev ``5e932f97dd25535344f80f9dd8da3aab83df0fe6``)."""

RENAISSANCE_ENVIRONMENTS = (
    "combinatorial-identities",
    "finite-sums",
    "group-theory",
    "inequalities",
    "linear-algebra",
    "logic-and-sets",
    "modular-arithmetic",
    "real-analysis",
)
"""The eight proving environments' ``train`` splits; ``definitions`` (``define`` tasks) is out."""

RENAISSANCE_FILES = tuple(f"data/{environment}/train.jsonl" for environment in RENAISSANCE_ENVIRONMENTS)
"""The per-environment ``train`` splits this source reads, in a fixed order for stable digests."""


def proof_key(data: Mapping[str, Any]) -> str:
    """The row's task id and a digest of its statement: ids are unique, the digest pins content."""
    digest = hashlib.sha256(f"{data['id']}\0{data['start_file']}".encode()).hexdigest()
    return f"{data['id']}:{digest[:12]}"


def renaissance_contract(start_file: str) -> Contract | ImportRejection:
    """The frozen contract of one ``start_file``: its last theorem, at the declared toolchain.

    A ``start_file`` that states several theorems — the upstream shape asks the solver to prove
    each — is a single-target contract's ``unproved_helper`` defect: the earlier theorems keep
    their ``sorry``, which the solver would see and must not change."""
    return numina_contract(start_file, RENAISSANCE_VERSION)


def row_contract(data: Mapping[str, Any]) -> Contract | ImportRejection:
    """The frozen contract of one ``train`` row, or why the row is left out.

    Only the shape binds here: the measured exclusions — tasks a fixed reply proves, and tasks
    whose human proof does not compile — bind at conversion through the measurement's documents,
    which do not exist while the measurement writes them."""
    task_id, start_file, instruction = (data.get(key) for key in ("id", "start_file", "instruction"))
    if not all(isinstance(value, str) and value.strip() for value in (task_id, start_file, instruction)):
        return source_defect("missing_input", "id, start_file and instruction are required")
    if data.get("kind") != "prove":
        return unsupported("not_a_proving_task", "The definitions environment's define tasks are not proving tasks")
    if OLD_BIG_OPERATOR.search(without_comments(start_file)):
        return source_defect("old_big_operator_syntax", "The statement uses `∑ x in s`, which Mathlib replaced")
    if UNUSABLE_STATEMENT.search(without_comments(start_file)):
        return unsupported("unusable_statement", "The statement runs code, which the reference would run as root")
    return renaissance_contract(start_file)
