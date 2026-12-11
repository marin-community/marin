# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from scipy.optimize import brentq

from experiments.domain_phase_mix.release import paths
from experiments.domain_phase_mix.release.configs import large_scale

pytestmark = pytest.mark.skipif(
    not all(path.exists() for path in large_scale.required_sources()), reason="large-scale sources absent"
)


@pytest.fixture(scope="module")
def table():
    return large_scale.export()["large_scale"]


def _at(law: tuple[float, float, float], compute: float) -> float:
    floor, amplitude, exponent = law
    return floor + amplitude * compute**-exponent


def _fit(compute: np.ndarray, loss: np.ndarray, floor: float) -> tuple[float, float, float]:
    slope, intercept = np.polyfit(np.log(compute), np.log(loss - floor), 1)
    return floor, float(np.exp(intercept)), float(-slope)


def _through_three(compute: np.ndarray, loss: np.ndarray) -> float:
    """The floor of the law through all three points."""

    def slope_gap(floor: float) -> float:
        slopes = np.diff(np.log(loss - floor)) / np.diff(np.log(compute))
        return float(slopes[0] - slopes[1])

    return float(brentq(slope_gap, 0.0, loss.min() - 1e-6))


def test_rows_describe_the_three_anchors_and_the_67b_run(table):
    assert len(table) == 7 and not table.duplicated(["model", "arm"]).any()
    assert set(table.model[table.arm == "proportional"]) == {"anchor_d512", "anchor_d768", "anchor_d1024"}
    run = table[table.model == "run_67b"].iloc[0]
    assert run.arm == "optimized"
    assert np.allclose(table.target_bpb, (table.humaneval_10shot_bpb + table.gsm8k_5shot_bpb) / 2, rtol=0, atol=1e-15)
    # appendix.tex (app:large-scale): 0.7B, 2.0B and 4.8B parameters at about 5,000 tokens per active parameter; the
    # 67B run has 2B active parameters and 10T tokens.
    anchors = table[(table.arm == "optimized") & (table.model != "run_67b")].sort_values("compute_flops")
    assert [f"{n / 1e9:.1f}" for n in anchors.total_parameters] == ["0.7", "2.0", "4.8"]
    assert np.allclose(anchors.train_tokens / anchors.active_non_embedding_parameters, 5000, rtol=0.01)
    assert (f"{run.total_parameters / 1e9:.0f}", f"{run.active_non_embedding_parameters / 1e9:.0f}") == ("67", "2")
    assert f"{run.train_tokens / 1e12:.0f}" == "10"


def test_laws_reproduce_the_papers_large_scale_numbers(table):
    run = table[table.model == "run_67b"].iloc[0]
    anchors = {arm: rows.sort_values("compute_flops") for arm, rows in table[table.model != "run_67b"].groupby("arm")}
    compute = anchors["optimized"].compute_flops.to_numpy()
    laws = {arm: tuple(rows[["law_e", "law_a", "law_alpha"]].iloc[0]) for arm, rows in anchors.items()}
    # Each arm's law is the least-squares fit at the shared floor, and the optimized law passes through the 67B run.
    for arm, rows in anchors.items():
        assert np.allclose(laws[arm], _fit(compute, rows.target_bpb.to_numpy(), laws[arm][0]), rtol=1e-12, atol=0)
    assert abs(_at(laws["optimized"], run.compute_flops) - run.target_bpb) < 1e-12
    # results.tex and appendix.tex: the measured 0.252 BPB, E = 0.207, proportional mixing at 0.262 BPB at the 67B
    # run's compute, a 3.8% lower loss, 2.5 times the compute to match, 1.7 to 2.5 times at the anchors, an
    # extrapolation about 165 times beyond the largest anchor, and laws about 2.5% above the middle model's loss.
    proportional_at_run = _at(laws["proportional"], run.compute_flops)
    assert (f"{run.target_bpb:.3f}", f"{run.law_e:.3f}", f"{proportional_at_run:.3f}") == ("0.252", "0.207", "0.262")
    assert f"{100 * (1 - run.target_bpb / proportional_at_run):.1f}" == "3.8"
    assert f"{run.multiplier:.1f}" == "2.5"
    multiples = anchors["optimized"].multiplier
    assert (f"{multiples.min():.1f}", f"{multiples.max():.1f}") == ("1.7", "2.5")
    assert np.allclose(
        [_at(laws["proportional"], c) for c in anchors["optimized"].proportional_compute_to_match],
        anchors["optimized"].target_bpb,
        rtol=0,
        atol=1e-12,
    )
    assert f"{run.compute_flops / compute.max():.0f}" == "165"
    middle = {arm: _at(law, compute[1]) / anchors[arm].target_bpb.iloc[1] - 1 for arm, law in laws.items()}
    assert all(f"{100 * gap:.1f}" in ("2.4", "2.5", "2.6") for gap in middle.values())
    # Other floors: 4.7% with no floor, and 5.8% with each arm's floor through its own three anchors.
    for floor_of, printed in ((lambda loss: 0.0, "4.7"), (lambda loss: _through_three(compute, loss), "5.8")):
        at_run = {
            arm: _at(_fit(compute, rows.target_bpb.to_numpy(), floor_of(rows.target_bpb.to_numpy())), run.compute_flops)
            for arm, rows in anchors.items()
        }
        assert f"{100 * (1 - at_run['optimized'] / at_run['proportional']):.1f}" == printed


def test_no_internal_names(table):
    text = " ".join(map(str, [*table.columns, *table.select_dtypes("object").stack()]))
    assert not any(name in text.lower() for name in ("snowball", "mochi", "d2560"))


def test_required_sources_are_the_files_the_export_reads(monkeypatch):
    read = set()
    require = paths.require
    monkeypatch.setattr(paths, "require", lambda path: read.add(path) or require(path))
    large_scale.export()
    assert read == set(large_scale.required_sources())
