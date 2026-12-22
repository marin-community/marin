# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the §3 band weights and parity accounting."""

import pytest
from levanter.data.text.length_bucket import BucketLengthStats, DocumentLengthStats

from experiments.lce_mix_natural.mix import (
    BAND_LOWER_BOUNDS,
    BAND_TARGETS_TOKENS,
    STAGE_TARGET_TOKENS,
    Cut,
    parity_rows,
    stage_weights,
)


def _row(total: int, above: dict[int, int]) -> DocumentLengthStats:
    return DocumentLengthStats(
        num_documents=1,
        total_tokens=total,
        tokens_above=above,
        chunk_total_tokens=[total],
        chunk_tokens_above={threshold: [count] for threshold, count in above.items()},
    )


def _stats(rows: dict[str, DocumentLengthStats]) -> BucketLengthStats:
    return BucketLengthStats(chunk_rows=1, buckets=rows)


def _measured_cut(key: str, component: str, stage: int) -> Cut:
    lower = BAND_LOWER_BOUNDS[stage]
    upper = BAND_LOWER_BOUNDS[stage + 1] if stage + 1 < len(BAND_LOWER_BOUNDS) else None
    return Cut(key, "s3://cache", component, (stage,), lower, upper)


def test_every_stage_weight_vector_sums_to_one():
    row = _row(1000, {32768: 800, 65536: 600, 131072: 400, 262144: 200})
    rows = {}
    cuts = []
    for stage in range(4):
        for component in BAND_TARGETS_TOKENS:
            key = f"{component}_{stage}"
            rows[key] = row
            cuts.append(_measured_cut(key, component, stage))
    weights = stage_weights(_stats(rows), cuts)
    for index, (stage, vector) in enumerate(weights):
        assert stage == index
        assert sum(vector.values()) == pytest.approx(1.0)
    for stage, vector in weights:
        assert len(vector) == len(BAND_TARGETS_TOKENS)
        for component, targets in BAND_TARGETS_TOKENS.items():
            assert vector[f"{component}_{stage}"] == pytest.approx(targets[stage] / STAGE_TARGET_TOKENS[stage])


def test_component_target_splits_across_cuts_by_supply():
    # Longmino supplies four times the prose tokens in the 128k band (300 vs 1200), so it
    # takes four fifths of component A's target there and both are read the same number of times.
    prose = _row(1000, {32768: 1000, 65536: 700, 131072: 500, 262144: 200})
    longmino = _row(1200, {32768: 1200, 65536: 1200, 131072: 1200, 262144: 0})
    rows = {}
    cuts = []
    for stage in range(4):
        for component in BAND_TARGETS_TOKENS:
            key = f"{component}__{stage}"
            rows[key] = prose
            cuts.append(_measured_cut(key, component, stage))
    rows["longmino__2"] = longmino
    cuts.append(_measured_cut("longmino__2", "A", 2))
    _, vector = stage_weights(_stats(rows), cuts)[2]
    prose_share = vector["A__2"] / (vector["A__2"] + vector["longmino__2"])
    assert prose_share == pytest.approx(0.2)
    rows_with_parity = parity_rows(_stats(rows), cuts)
    prose_row = next(row for row in rows_with_parity if row["cache"] == "A__2" and row["stage"] == "128k")
    assert prose_row["planned_tokens"] == pytest.approx(BAND_TARGETS_TOKENS["A"][2] * 0.2)
    assert prose_row["passes"] == pytest.approx(prose_row["planned_tokens"] / prose_row["supply_tokens"])


def test_replay_cut_is_weighted_in_every_stage():
    row = _row(1000, {32768: 500, 65536: 400, 131072: 300, 262144: 200})
    rows = {"replay": row}
    cuts = [Cut("replay", "s3://cache", "D", (0, 1, 2, 3), -1, 32_768)]
    for component in ("A", "B1", "B2", "C"):
        for stage in range(4):
            key = f"{component}_{stage}"
            rows[key] = row
            cuts.append(_measured_cut(key, component, stage))
    weights = stage_weights(_stats(rows), cuts)
    for stage, vector in weights:
        assert vector["replay"] == pytest.approx(BAND_TARGETS_TOKENS["D"][stage] / STAGE_TARGET_TOKENS[stage])


def test_missing_band_supply_raises():
    with pytest.raises(ValueError, match="has no cut in stage"):
        stage_weights(_stats({}), [])
