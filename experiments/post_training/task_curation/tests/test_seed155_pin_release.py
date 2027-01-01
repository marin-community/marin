# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.datasets.seed155_pin_release import (
    ReductionReason,
    release,
    validate_population,
)
from experiments.post_training.task_curation.source import SourceOrigin


def _release(**overrides):
    values = dict(
        source_id="Example:source",
        origin=SourceOrigin.NVIDIA,
        upstream_dataset="source",
        subset=None,
        variant=None,
        upstream_name="example/source",
        family="test",
        tags=("agentic",),
        notes="Full source release.",
        repo="open-athena/example",
        revision="a" * 40,
        rows=100,
        readme_sha256="b" * 64,
        license_ids=["apache-2.0"],
        license_line="license: apache-2.0",
        upstream_rows=100,
        release_version="2026.12.25.1",
        resolved_at="2026-12-25T00:00:00+00:00",
        build_path="test",
    )
    values.update(overrides)
    return release(**values)


def test_release_cohort_declares_its_intended_use():
    assert _release().config.intended_use is IntendedUse.TRAIN
    assert _release(intended_use=IntendedUse.EVAL).config.intended_use is IntendedUse.EVAL


def test_full_population_declaration_keeps_manifest_subset_as_provenance_only():
    source = _release(rows=100, upstream_rows=100, manifest_subset_rows=20)
    assert source.config.expected_rows == 100
    assert "manifest subset provenance: 20 distinct rollout keys" in source.info.notes
    assert "provenance only; not the source population cap" in source.info.notes


def test_manifest_subset_cannot_be_declared_as_the_population_cap():
    with pytest.raises(ValueError, match="below the full upstream population"):
        _release(rows=20, upstream_rows=100, manifest_subset_rows=20)


def test_a_typed_non_sampling_reduction_reason_documents_a_smaller_release():
    source = _release(rows=80, upstream_rows=100, filter_reason=ReductionReason.FAILED_REPAIR)
    assert source.config.expected_rows == 80
    source = _release(rows=80, upstream_rows=100, filter_reason=ReductionReason.QC_REJECTED_ROWS)
    assert source.config.expected_rows == 80


@pytest.mark.parametrize(
    "reason",
    [
        "155_manifest_cap",
        "sampled_20000",
        "20k_rollout_cap",
    ],
)
def test_sampling_strings_are_not_accepted_as_reduction_reasons(reason):
    with pytest.raises(ValueError, match="must be a ReductionReason"):
        validate_population("Example:source", rows=20, upstream_rows=100, filter_reason=reason)


def test_declaring_more_than_upstream_fails_fast():
    with pytest.raises(ValueError, match="exceeds full upstream population"):
        validate_population("Example:source", rows=101, upstream_rows=100)


def test_zero_upstream_rows_fails_fast():
    with pytest.raises(ValueError, match="upstream_rows must be positive"):
        validate_population("Example:source", rows=1, upstream_rows=0)
