# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Atlas v2 bridge QC receipt projection (inline sample_rows and panel_uri summary scalars)."""

from rl_data_catalog.server.atlas_v2_bridge import _canonical_qc_verdict_and_rate


def test_canonical_qc_verdict_falls_back_to_receipt_scalars_without_sample_rows() -> None:
    qc_ref = {
        "qc_result": "SOME_ISSUES",
        "issue_rate": 0.216495,
        "panel_uri": "s3://marin-us-east-02a/marin/rl-data/atlas/qc/taco/sample/panel.parquet",
        "panel_size": 100,
        "reviewed": 97,
        "defect_counts": {"some_issues": 12, "bad": 9},
    }
    verdict, rate, counts = _canonical_qc_verdict_and_rate(qc_ref)
    assert verdict == "SOME_ISSUES"
    assert rate == 0.216495
    assert counts == {"good": 76, "some_issues": 12, "bad": 9, "unknown": 0}


def test_canonical_qc_verdict_reads_verdict_key_when_qc_result_absent() -> None:
    qc_ref = {
        "verdict": "GOOD",
        "issue_rate": 0.01,
        "panel_uri": "s3://marin-us-east-02a/marin/rl-data/atlas/qc/graphwalks/sample/panel.parquet",
        "sample_rows": [],
        "verdict_counts": {"good": 99, "bad": 1},
    }
    verdict, rate, counts = _canonical_qc_verdict_and_rate(qc_ref)
    assert verdict == "GOOD"
    assert rate == 0.01
    assert counts["good"] == 99
    assert counts["bad"] == 1
