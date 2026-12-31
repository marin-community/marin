# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Declare the long-context ordinality training and held-out evaluation sources.

The release is first-party and cleared under ``openmdw-1.1``. Its two parquet files are separate
populations: the training split can enter RL training, and the held-out evaluation split must never
do so. They are declared as two sources with distinct ``IntendedUse`` and distinct pinned files.
"""

from dataclasses import dataclass

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from rigging.filesystem.storage_path import prefix_join
from taskcompendium.pipeline.inputs import SourceFormat
from taskcompendium.pipeline.models import Converter, IntendedUse

from experiments.post_training.task_curation.datasets.lc_ordinality import tasks
from experiments.post_training.task_curation.pipeline import CurationRecipe, UrlSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = tasks.DATASET
RELEASE = tasks.RELEASE
ROOT = tasks.ROOT
VERSION = tasks.VERSION
BUILDER = tasks.BUILDER
BUILDER_COMMIT = tasks.BUILDER_COMMIT
ISSUE_URL = tasks.ISSUE_URL
LICENSE_ID = "openmdw-1.1"
LICENSE_TAG = f"license:{LICENSE_ID}"
LICENSE_CARD_SHA256 = "9dcef573afa013870cda390c33233e1383c44f658873ed9796c96ceeecd66c55"
FAMILY = "long-context-ordinality"
REGIMES = "inserted/mined"
FORMATS = "document/chat/agent_trace"
TASK_TYPES = "count/kth/kth_from_last/relative/ordered_list"
DOMAINS = "prose/code/crossrepo"


@dataclass(frozen=True)
class ReleaseSplit:
    """One population of the release: its pinned file, row count, use and converter."""

    split: str
    filename: str
    sha256: str
    rows: int
    use: IntendedUse
    convert: Converter


RELEASE_SPLITS = (
    ReleaseSplit(
        tasks.TRAIN_SPLIT,
        "train.parquet",
        "2c637e49ef658d37ed5211af8cd575987e439b24e415b33ed8f3a249809c5808",
        8_000,
        IntendedUse.TRAIN,
        tasks.convert_train,
    ),
    ReleaseSplit(
        tasks.EVAL_SPLIT,
        "eval.parquet",
        "1446c5c38bb16ae745ea1623cb71be73bd1510e86ede348dd58c547513adb3d8",
        600,
        IntendedUse.EVAL,
        tasks.convert_eval,
    ),
)
"""The release's two pinned populations; the held-out split is the only evaluation one."""


def source_file_url(entry: ReleaseSplit) -> str:
    """The pinned object URL of one split file."""
    return prefix_join(ROOT, entry.filename)


def _license_receipt(entry: ReleaseSplit) -> LicenseReceipt:
    """The release's openmdw-1.1 metadata for one pinned split file."""
    return LicenseReceipt(
        source_id=source_identifier(SourceOrigin.MARIN, DATASET, entry.split, None),
        dataset_id=entry.filename,
        revision=entry.sha256,
        resolved_at="2026-12-28T16:00:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=prefix_join(ROOT, tasks.LICENSE_CARD),
                kind="release_card",
                sha256=LICENSE_CARD_SHA256,
                license_ids=[LICENSE_ID],
                quoted_lines=[f'"license": "{LICENSE_ID}"', f'"builder": "{BUILDER}"'],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=True,
    )


def _notes(entry: ReleaseSplit) -> str:
    held_out = entry.split == tasks.EVAL_SPLIT
    role = "held-out evaluation" if held_out else "training"
    disposition = (
        "The split is held out: it is declared for evaluation only and its rows never enter training."
        if held_out
        else "The training split; the separate eval declaration carries the held-out rows."
    )
    return (
        f"{entry.rows:,} {role} rows of the cleared {RELEASE} long-context ordinality release, built by "
        f"{BUILDER} at {BUILDER_COMMIT} over decontaminated #162 documents. Each row is one generated "
        f"document ({REGIMES} regimes, {FORMATS} formats, {TASK_TYPES} task types, {DOMAINS} domains) asked "
        "for one ordinal position or counted item list; the row's own accepted answers, case policy and "
        "empty-output policy are bound as a verifyit ExactSpec, so the golden reply scores one and an empty "
        f"reply scores zero. {disposition}"
    )


def _source(entry: ReleaseSplit) -> RlDataSource[CurationRecipe]:
    tags = [*tasks.TASK_TAGS, LICENSE_TAG]
    if entry.split == tasks.EVAL_SPLIT:
        tags = [tasks.EVAL_SPLIT, "benchmark", "held-out", *tags]
    return RlDataSource(
        pipeline=process_rows,
        info=SourceInfo(
            origin=SourceOrigin.MARIN,
            upstream_dataset=DATASET,
            upstream_name="Long-context ordinal binding",
            subset=entry.split,
            build_path=f"{BUILDER} long-context ordinality builder",
            data_restriction=DataRestriction.OPEN,
            family=FAMILY,
            tags=tuple(tags),
            task_format=TaskFormat.TASKCOMPENDIUM,
            upstream_url=ISSUE_URL,
            license_receipt=_license_receipt(entry),
            notes=_notes(entry),
        ),
        config=CurationRecipe(
            name=f"{DATASET}-{entry.split}",
            version=VERSION,
            source=UrlSource(source_file_url(entry), entry.sha256, entry.filename, SourceFormat.PARQUET),
            convert=entry.convert,
            intended_use=entry.use,
            controls=tasks.CONTROLS,
        ),
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    """The training and held-out evaluation populations of the pinned release."""
    return [_source(entry) for entry in RELEASE_SPLITS]
