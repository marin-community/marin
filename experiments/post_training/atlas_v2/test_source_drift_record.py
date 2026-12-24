# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A drift record decodes from either the entry-stage payload or the revoked-stages payload."""

import pytest

from experiments.post_training.atlas_v2.models import SourceDrift, StageName


def test_a_record_that_names_only_revoked_stages_enters_at_the_earliest_one() -> None:
    drift = SourceDrift.from_dict(
        {
            "components": ["env"],
            "detected_at": "2026-12-22T13:28:12.807235+00:00",
            "revoked_stages": ["build_env", "runtime_check", "qc_review", "decontaminate", "commit_db"],
            "spec_commit_sha": "d7b66dfed6f3f706c2bed9dd11d329dbaecc5ad6",
        }
    )

    assert drift.entry_stage is StageName.BUILD_ENV
    assert [component.value for component in drift.changed_components] == ["env"]


def test_a_record_that_names_its_entry_stage_wins_over_the_revoked_list() -> None:
    drift = SourceDrift.from_dict(
        {
            "entry_stage": "convert",
            "changed_components": ["converter"],
            "revoked_stages": ["build_env", "runtime_check"],
            "detected_at": "2026-12-22T13:28:12.807235+00:00",
        }
    )

    assert drift.entry_stage is StageName.CONVERT


def test_a_record_with_no_stage_information_is_rejected() -> None:
    with pytest.raises(ValueError, match="neither an entry stage nor revoked stages"):
        SourceDrift.from_dict({"components": ["env"], "detected_at": "2026-12-22T13:28:12.807235+00:00"})
