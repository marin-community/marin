"""Compute efficiency (CE) against the Belay MuonH baseline ladder, as in issue 11785's ladder-ce figure.

CE(L, C) = C_base(L) / C, where C_base(L) is the compute at which the baseline reaches loss L:
  - between measured baseline rungs: linear interpolation of log C against log L;
  - a loss outside the measured range, at a rung the baseline has run: the baseline fit L = E + A C^-alpha anchored
    at the nearest measured point (C_base(L) = C_edge * finv(L) / finv(L_edge)), so the curve is continuous;
  - at a rung beyond the last measured baseline rung (d1536 until r14003 finishes): the plain fit, which stands in
    for the missing baseline run.
This reproduces the published CE (X0250, X0281, X0287v2, default v1) to about 0.007x.
"""

from __future__ import annotations

import numpy as np


def fit_inverse(L: float, fit: dict) -> float:
    return ((L - fit["E"]) / fit["A"]) ** (-1.0 / fit["alpha"])


def baseline_compute(L: float, base: list[tuple[float, float]], fit: dict) -> float:
    """base: [(compute, loss)] measured baseline points (any order)."""
    pts = sorted(base)
    cs = np.array([c for c, _ in pts]); ls = np.array([l for _, l in pts])
    if L <= ls[-1]:
        return float(cs[-1] * fit_inverse(L, fit) / fit_inverse(ls[-1], fit))
    if L >= ls[0]:
        return float(cs[0] * fit_inverse(L, fit) / fit_inverse(ls[0], fit))
    # losses decrease with compute: interpolate log C on log L (np.interp needs increasing x)
    return float(np.exp(np.interp(np.log(L), np.log(ls[::-1]), np.log(cs[::-1]))))


def ce(L: float, C: float, base: list[tuple[float, float]], fit: dict) -> float:
    if C > max(c for c, _ in base) * 1.01:
        return fit_inverse(L, fit) / C
    return baseline_compute(L, base, fit) / C
