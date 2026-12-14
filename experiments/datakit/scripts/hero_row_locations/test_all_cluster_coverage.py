# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for coverage reconciliation across audited provider receipts."""

import pytest

from experiments.datakit.scripts.hero_row_locations.all_cluster_coverage import LOCATOR_SCHEMA, coverage


def test_coverage_uses_non_additive_receipts_with_cluster_specific_thresholds():
    selection = {"uri": "frozen", "sha256": "a" * 64}
    index = {"path": "source-index", "sha256": "b" * 64}
    quality = {"6": {"1": 200}, "22": {"4": 199}}
    summary = {
        "selected_occurrences": 399,
        "quality_counts_by_cluster": quality,
        "sources": {"a": {"index": index, "selected_occurrences": 399, "quality_counts_by_cluster": quality}},
    }

    def receipt(c6: int, c22: int) -> dict:
        return {
            "schema": LOCATOR_SCHEMA,
            "binding": {"selection_seal": selection, "source_index": index, "source": "a"},
            "complete_audit": True,
            "complete_source_locators": False,
            "quality_counts_by_cluster": quality,
            "selected_occurrences": 399,
            "matched_quality_counts_by_cluster": {"6": {"1": c6}, "22": {"4": c22}},
            "unmatched_quality_counts_by_cluster": {"6": {"1": 200 - c6}, "22": {"4": 199 - c22}},
            "matched_occurrences": c6 + c22,
            "unmatched_occurrences": 399 - c6 - c22,
        }

    first, second = receipt(198, 198), receipt(199, 197)
    observed = coverage(selection, summary, [({"uri": "first"}, first), ({"uri": "second"}, second)], [])
    assert observed["clusters"]["6"]["target_reached"]
    assert observed["clusters"]["22"]["additional_needed"] == 1
    assert observed["clusters"]["22"]["remaining_by_source"] == {"a": 1}
    assert observed["verified_occurrences"] == 397
    assert not observed["all_clusters_reached"]
    with pytest.raises(ValueError, match="do not close"):
        coverage(selection, summary, [({"uri": "bad"}, {**first, "matched_occurrences": 399})], [])
