"""CE against the Belay baseline reproduces the published issue-11785 values (numpy only)."""

import json
from pathlib import Path

from experiments.belay_loop.opt_instrument.ce import baseline_compute, ce

REFS = json.loads((Path(__file__).parent / "ladder_refs.json").read_text())
B = REFS["belay_baseline"]
BASE = [(REFS["compute"][r], L) for r, L in B["paloma"].items()]
FIT = B["fit"]


def test_published_values():
    pub = {"X0250": {"d512": 1.14, "d768": 1.115, "d1024": 1.113, "d1280": 1.117},
           "X0281": {"d512": 1.137, "d768": 1.145, "d1024": 1.167, "d1280": 1.19, "d1536": 1.085},
           "X0287v2": {"d512": 1.207, "d768": 1.28, "d1024": 1.258, "d1280": 1.21, "d1536": 1.117}}
    for rec, d in pub.items():
        for rung, want in d.items():
            got = ce(REFS["paloma"][rec][rung], REFS["compute"][rung], BASE, FIT)
            assert abs(got - want) < 0.013, (rec, rung, got, want)


def test_baseline_points_have_ce_one_and_curve_is_continuous():
    for c, L in BASE:
        assert abs(ce(L, c, BASE, FIT) - 1.0) < 1e-9
    lo = min(L for _, L in BASE)
    assert abs(baseline_compute(lo - 1e-9, BASE, FIT) / baseline_compute(lo + 1e-9, BASE, FIT) - 1) < 1e-6
