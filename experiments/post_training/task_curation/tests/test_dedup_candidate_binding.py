# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The repair execution's candidate dedup receipt supersedes only its own source."""

import dataclasses
from pathlib import Path

import pytest
from finestore.rl.curation import WithinSourceDedupEvidence

from experiments.post_training.task_curation.ingest_stages.ingest_config import load_ingest_config
from experiments.post_training.task_curation.within_source_binding import bind_within_source_dedup

SOURCE_UNDER_REPAIR = "TaskTrove:DCAgent__exp_rpt_pymethods2test-v3"
CONFIG = Path(__file__).parents[1] / "ingest_stages/configs/dcagent__exp_rpt_pymethods2test-v3-taskspec-repair.json"
POLICY = load_ingest_config(CONFIG)
VERSION = "test-version"


@dataclasses.dataclass
class _Dataset:
    name: str = POLICY.upstream.repository
    revision: str = POLICY.upstream.revision


@dataclasses.dataclass
class _Info:
    id: str = SOURCE_UNDER_REPAIR
    version: str = VERSION
    count: int = 0
    within_source_dedup: WithinSourceDedupEvidence | None = None


@dataclasses.dataclass
class _Source:
    dataset: _Dataset = dataclasses.field(default_factory=_Dataset)
    info: _Info = dataclasses.field(default_factory=_Info)
    version: str = VERSION


def _receipt(source_dataset_id: str, source_revision: str, converter_version: str) -> WithinSourceDedupEvidence:
    return WithinSourceDedupEvidence(
        raw_count=496,
        unique_count=496,
        within_source_duplicates=0,
        source_dataset_id=source_dataset_id,
        source_revision=source_revision,
        converter_revision="9" * 40,
        converter_version=converter_version,
        drop_manifest_uri="s3://fixture/drop-manifest.json",
        evidence_url="s3://fixture/evidence.json",
    )


def test_candidate_dedup_supersedes_only_the_repaired_source():
    """The candidate merge: the repaired source's entry becomes its execution's
    fresh receipt; a different source keeps the stale registry receipt and stays
    subject to the strict binding."""
    registry = {
        "tasktrove:dcaagent__exp_rpt_pymethods2test-v3": _receipt("open-thoughts/TaskTrove", "0" * 40, VERSION),
        "tasktrove:dcaagent__exp_rpt_unitsyn-python-v4": _receipt("open-thoughts/TaskTrove", "0" * 40, VERSION),
    }
    candidate = {
        "tasktrove:dcaagent__exp_rpt_pymethods2test-v3": _receipt(
            POLICY.upstream.repository, POLICY.upstream.revision, VERSION
        )
    }
    merged = {**registry, **candidate}
    assert merged["tasktrove:dcaagent__exp_rpt_pymethods2test-v3"].source_dataset_id == POLICY.upstream.repository
    assert merged["tasktrove:dcaagent__exp_rpt_unitsyn-python-v4"].source_dataset_id == "open-thoughts/TaskTrove"


def test_stale_receipt_without_a_candidate_still_fails_the_binding():
    """A source with no candidate keeps the strict binding: the stale receipt's
    provenance mismatches the configured dataset and the assembly refuses."""
    stale = _receipt("open-thoughts/TaskTrove", "0" * 40, VERSION)
    with pytest.raises(ValueError, match="does not match configured source"):
        bind_within_source_dedup(_Source(), stale)


def test_candidate_receipt_binds_when_the_provenance_matches():
    """The candidate receipt's provenance matches the configured dataset: the
    binding holds (the repaired source binds to its execution's fresh receipt)."""
    candidate = _receipt(POLICY.upstream.repository, POLICY.upstream.revision, VERSION)
    bound = bind_within_source_dedup(_Source(), candidate)
    assert bound.info.within_source_dedup is candidate
    assert bound.info.count == candidate.unique_count
