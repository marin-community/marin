# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The NuminaMath-LEAN intake binding for the maintained ingest flow.

The recipe's population select runs on the staged rows; the converter replays the
campaign's own contract and conversion, staging the pinned side inputs (Prime
Intellect's two lists and the published reply outcomes) beside the flow's staged
upstream. Every contract exclusion re-classes as the flow's census ``source_defect``
kind with its verbatim typed reason — a held-out split, an eval overlap or an
unusable proof is a typed population exclusion, not a converter failure — so the
drop manifest carries the full exclusion record the ruling requires.
"""

import hashlib
import tempfile
import urllib.request
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Any

from finestore.rl.curation import TaskFormat
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.lean import numina
from experiments.post_training.task_curation.environment import Environment
from experiments.post_training.task_curation.ingest_stages.converter_binding import RowConverterBinding

SIDE_INPUT_REPLIES = "replies"
"""The recipe's staged-input key holding the published reply outcomes."""

LEAN_KERNEL_GRADER_IMAGE = Environment(
    image="envreg.208261-marin-gpu.coreweave.app/marin-community/rollout-images@sha256:"
    "5fc97b3c7ff2419d7d88fe90eb4f5d88476a8b5d4c9b6961e271f5ccf39eae73"
)
"""The campaigns' Lean kernel grader image: LEAN_KERNEL_GRADER_PACKAGES' own build context
(the pinned Lean, Mathlib and Prime Intellect toolchain with the compiled grader-package
lock), built and pushed to the region's image registry with the maintained publisher
credential. The conversion resolves it as-is; an Iris worker cannot run a docker build,
and the digest pin is the environment's identity."""


def _pinned_bytes(url: str, sha256: str, name: str) -> bytes:
    with urllib.request.urlopen(url) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{name} side input differs from its pinned SHA-256")
    return data


@cache
def staged_side_inputs() -> dict[str, StoragePath]:
    """The recipe's pinned side inputs, downloaded and SHA-verified into one staging directory."""
    root = Path(tempfile.mkdtemp(prefix="numina-ingest-inputs-"))
    staged: dict[str, StoragePath] = {}
    for name, source in ((listed, numina.prime_list_source(listed)) for listed in numina.PRIME_LISTS):
        directory = root / name
        directory.mkdir()
        (directory / source.filename).write_bytes(_pinned_bytes(source.url, source.sha256, name))
        staged[name] = StoragePath(str(directory))
    replies = numina.replies_source()
    replies_directory = root / SIDE_INPUT_REPLIES
    replies_directory.mkdir()
    (replies_directory / replies.filename).write_bytes(_pinned_bytes(replies.url, replies.sha256, SIDE_INPUT_REPLIES))
    staged[SIDE_INPUT_REPLIES] = StoragePath(str(replies_directory))
    return staged


def side_input_context(context: ConversionContext) -> ConversionContext:
    """The conversion context with the pinned side inputs beside the flow's staged upstream."""
    return ConversionContext({**context.inputs, **staged_side_inputs()}, context.grader_environment)


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask | ImportRejection:
    """One staged row through the campaign's own contract and conversion."""
    inner = side_input_context(context)
    contract = numina.row_contract(row.data, lambda uuid: numina.excluded_by_prime(uuid, inner))
    if isinstance(contract, ImportRejection):
        return ImportRejection(kind=ImportFailureKind.SOURCE_DEFECT, reason=contract.reason, detail=contract.detail)
    return numina.convert_numina(row, inner)


def _select(row: Mapping[str, Any], _context: ConversionContext) -> bool:
    return numina.is_human_proof_row(dict(row), None)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=LEAN_KERNEL_GRADER_IMAGE,
    controls=numina.NUMINA_CONTROLS,
    select=_select,
)
