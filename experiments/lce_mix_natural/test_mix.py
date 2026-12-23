# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the §3 band weights and parity accounting."""

import itertools
import math
from collections import defaultdict

import numpy as np
import pytest
from levanter.data.text.length_bucket import BucketLengthStats, DocumentLengthStats

from experiments.lce_mix_natural import mix
from experiments.lce_mix_natural.build_band_cache import documents_from_rows, plan_component
from experiments.lce_mix_natural.build_caches import render_messages
from experiments.lce_mix_natural.mix import (
    BAND_LOWER_BOUNDS,
    BAND_NAMES,
    BAND_TARGETS_TOKENS,
    CODE_SOURCES,
    PROSE_SOURCES,
    STAGE_TARGET_TOKENS,
    Cut,
    _manifest_paths,
    collapsed_stage_weights,
    cuts,
    parity_rows,
    stage_weights,
)


def _fixture_paths() -> dict[str, str]:
    return {f"tokenize.marin/{source}": f"s3://hero/{source}" for source in PROSE_SOURCES + CODE_SOURCES}


def _fixture_estimates() -> dict[str, dict[int, float]]:
    per_source = {band: 50_000_000_000.0 for band in (0, 1, 2, 3)}
    per_source[-1] = 10_000_000_000.0
    return {source: dict(per_source) for source in PROSE_SOURCES + CODE_SOURCES}


def _fixture_cuts() -> tuple[Cut, ...]:
    return cuts(_fixture_paths(), estimates=_fixture_estimates())


def _row(total: int, above: dict[int, int]) -> DocumentLengthStats:
    return DocumentLengthStats(
        num_documents=1,
        total_tokens=total,
        tokens_above=above,
        chunk_total_tokens=[total],
        chunk_tokens_above={threshold: [count] for threshold, count in above.items()},
    )


def _bands(short: int, s0: int, s1: int, s2: int, s3: int) -> DocumentLengthStats:
    """Length statistics with an exact token count in each of the four bands."""
    total = short + s0 + s1 + s2 + s3
    return _row(total, {32768: s0 + s1 + s2 + s3, 65536: s1 + s2 + s3, 131072: s2 + s3, 262144: s3})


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


def test_every_stage_covers_exactly_its_own_cuts():
    row = _row(1_000_000_000, {32768: 900_000_000, 65536: 800_000_000, 131072: 600_000_000, 262144: 300_000_000})
    cut_list = _fixture_cuts()
    stats = _stats({cut.key: row for cut in cut_list})
    weights = stage_weights(stats, cut_list)
    for stage, vector in weights:
        expected = {cut.key for cut in cut_list if stage in cut.stages}
        assert set(vector) == expected
        assert sum(vector.values()) == pytest.approx(1.0)


def test_band_cuts_of_one_source_tile_the_long_range():
    by_source: dict[str, list[Cut]] = {}
    # B2 reuses its 128k-256k population in the 256k stage on purpose, so only B1 tiles.
    for cut in _fixture_cuts():
        if cut.component == "B1" and len(cut.stages) == 1:
            by_source.setdefault(cut.key.rsplit("__", 1)[0], []).append(cut)
    tiled = [source_cuts for source_cuts in by_source.values() if len(source_cuts) == 4]
    assert tiled
    for cache_cuts in tiled:
        ordered = sorted(cache_cuts, key=lambda cut: cut.lower)
        assert [cut.lower for cut in ordered] == list(BAND_LOWER_BOUNDS)
        for previous, current in itertools.pairwise(ordered[:4]):
            assert current.lower == previous.upper


def test_render_messages_keeps_every_turn():
    text = render_messages(
        [
            {"role": "user", "content": "where is item 3"},
            {"role": "assistant", "content": "in the fourth turn"},
        ]
    )
    assert text == "user: where is item 3\n\nassistant: in the fourth turn\n"
    with pytest.raises(ValueError, match="nonempty messages list"):
        render_messages([])


def test_band_builder_joins_chunk_rows_and_keeps_band_members():
    rows = [
        ("a", [1, 2]),
        ("a", [3]),
        ("b", [4]),
        ("c", [5, 6]),
    ]
    documents = documents_from_rows(rows)
    assert [document_id for document_id, _ in documents] == ["a", "b", "c"]
    np.testing.assert_array_equal(documents[0][1], np.array([1, 2, 3], dtype=np.int32))
    with pytest.raises(ValueError, match="not id-grouped"):
        documents_from_rows([("a", [1]), ("b", [2]), ("a", [3])])


def test_plan_skips_a_bands_the_longmino_buckets_already_cover():
    per_source = {band: 50_000_000_000.0 for band in (0, 1, 2, 3)}
    per_source[-1] = 10_000_000_000.0
    estimates = {source: dict(per_source) for source in PROSE_SOURCES}
    steps = plan_component("A", estimates, paths=_manifest_paths())
    # Longmino supplies more than the 64k/128k/256k targets, so only the 32k band needs a build.
    assert {step["band"] for step in steps} == {0}
    total_supply = 50_000_000_000.0 * len(PROSE_SOURCES)
    expected_modulus = math.ceil(total_supply / BAND_TARGETS_TOKENS["A"][0])
    assert {step["modulus"] for step in steps} == {expected_modulus}
    assert all(step["lower"] == BAND_LOWER_BOUNDS[0] and step["upper"] == BAND_LOWER_BOUNDS[1] for step in steps)


def test_band_topup_supplies_b2_in_the_bands_it_was_built_for():
    """The 2026-12-22 band top-up is fresh supply in (32k, 64k] and (128k, 256k] only.

    Before it, B2's 32k stage re-read its 0.87B of short contexts 6.90 times; adding the top-up as
    extra cuts makes that band one pass or less without re-reading a context the first cache holds.
    """
    topup_cuts = [cut for cut in _fixture_cuts() if cut.key.startswith("crossrepo_band_topup__")]
    assert {cut.stages for cut in topup_cuts} == {(0,), (2,), (3,)}

    cut_list = _fixture_cuts()
    rows = {
        cut.key: _bands(10_000_000_000, 100_000_000_000, 100_000_000_000, 100_000_000_000, 100_000_000_000)
        for cut in cut_list
    }
    for cut in cut_list:
        if cut.key.startswith("crossrepo_prod_v1_topup__"):
            rows[cut.key] = _bands(0, 870_000_000, 16_510_000_000, 6_810_000_000, 50_000_000)
        elif cut.key.startswith("crossrepo_band_topup__"):
            rows[cut.key] = _bands(0, 7_190_000_000, 0, 3_500_000_000, 0)
        elif cut.key.startswith("crossrepo_band_topup_v5__"):
            rows[cut.key] = _bands(0, 0, 0, 1_156_000_000, 0)

    rows_by_stage = defaultdict(list)
    for row in parity_rows(_stats(rows), cut_list):
        if row["component"] == "B2" and row["stage"] in ("32k", "64k"):
            rows_by_stage[row["stage"]].append(row)
    for stage in ("32k", "64k"):
        measured = rows_by_stage[stage]
        target = BAND_TARGETS_TOKENS["B2"][BAND_NAMES.index(stage)]
        assert sum(row["planned_tokens"] for row in measured) == pytest.approx(target)
        assert all(row["passes"] <= 1.0 for row in measured), stage
    # Two caches hold (32k, 64k] contexts; only the first top-up reaches the 64k band.
    assert len(rows_by_stage["32k"]) == 2
    assert len(rows_by_stage["64k"]) == 1


def test_second_band_topup_closes_b2_128k_to_one_pass():
    """The v5 top-up measured 1.156B entirely inside (131,072, 262,144].

    r2 left the 128k stage at 1.07 passes: 9.33B of supply (6.81B prod_v1 + 2.52B first top-up)
    against a 10.0B target. v5 adds supply to that stage and to the 256k stage only, so the target
    splits three ways and no B2 cut is read more than once.
    """
    cut_list = _fixture_cuts()
    v5_cuts = [cut for cut in cut_list if cut.key.startswith("crossrepo_band_topup_v5__")]
    assert {cut.stages for cut in v5_cuts} == {(2,), (3,)}

    rows = {
        cut.key: _bands(10_000_000_000, 100_000_000_000, 100_000_000_000, 100_000_000_000, 100_000_000_000)
        for cut in cut_list
    }
    for cut in cut_list:
        if cut.key.startswith("crossrepo_prod_v1_topup__"):
            rows[cut.key] = _bands(0, 870_000_000, 16_510_000_000, 6_810_000_000, 0)
        elif cut.key.startswith("crossrepo_band_topup__"):
            rows[cut.key] = _bands(0, 7_190_000_000, 0, 2_520_000_000, 0)
        elif cut.key.startswith("crossrepo_band_topup_v5__"):
            rows[cut.key] = _bands(0, 0, 0, 1_156_000_000, 0)

    rows_by_stage = defaultdict(list)
    for row in parity_rows(_stats(rows), cut_list):
        if row["component"] == "B2" and row["stage"] in ("128k", "256k"):
            rows_by_stage[row["stage"]].append(row)
    for stage in ("128k", "256k"):
        measured = rows_by_stage[stage]
        target = BAND_TARGETS_TOKENS["B2"][BAND_NAMES.index(stage)]
        assert sum(row["planned_tokens"] for row in measured) == pytest.approx(target)
        assert len(measured) == 3
        assert all(row["passes"] <= 1.0 for row in measured), stage
    supply_128k = sum(row["supply_tokens"] for row in rows_by_stage["128k"])
    assert supply_128k / 1e9 == pytest.approx(10.486, abs=1e-3)
    assert max(row["passes"] for row in rows_by_stage["128k"]) == pytest.approx(10.0 / 10.486, abs=1e-3)


def test_collapsed_weights_average_the_curriculum(tmp_path):
    row = _row(1_000_000_000, {32768: 900_000_000, 65536: 800_000_000, 131072: 600_000_000, 262144: 300_000_000})
    cut_list = _fixture_cuts()
    stats = _stats({cut.key: row for cut in cut_list})
    collapsed = collapsed_stage_weights(stats, cut_list)
    assert sum(collapsed.values()) == pytest.approx(1.0)
    by_component: dict[str, float] = {}
    for cut in cut_list:
        by_component[cut.component] = by_component.get(cut.component, 0.0) + collapsed[cut.key]
    # A fixed-length run spends exactly the 200B budget: each component keeps its total share.
    for component, targets in BAND_TARGETS_TOKENS.items():
        assert by_component[component] == pytest.approx(sum(targets) / sum(STAGE_TARGET_TOKENS))


def test_data_config_encodes_four_stages_and_one_collapsed_vector(tmp_path, monkeypatch):
    """Every cut becomes a banded component and both manifests encode, which is what publication writes."""
    row = _row(1_000_000_000, {32768: 900_000_000, 65536: 800_000_000, 131072: 600_000_000, 262144: 300_000_000})
    cut_list = _fixture_cuts()
    stats = _stats({cut.key: row for cut in cut_list})
    stats_path = tmp_path / "stats"
    stats_path.mkdir()
    (stats_path / "length_stats.json").write_text(stats.model_dump_json())
    monkeypatch.setattr(mix, "cuts", lambda paths=None, **kwargs: cut_list)

    config = mix.data_config(str(stats_path), stage_steps=(0, 100, 200, 300))
    manifest = mix.manifest(str(stats_path), stage_steps=(0, 100, 200, 300))

    assert [step for step, _weights in config.train_weights] == [0, 100, 200, 300]
    assert set(config.components) == {cut.key for cut in cut_list}
    for weights in (weights for _step, weights in config.train_weights):
        assert sum(weights.values()) == pytest.approx(1.0)
    four_stage = manifest["data.json"]
    collapsed = manifest["data-262k.json"]
    assert len(four_stage["train_weights"]) == 4
    assert len(collapsed["train_weights"]) == 1
    assert sum(collapsed["train_weights"][0][1].values()) == pytest.approx(1.0)
