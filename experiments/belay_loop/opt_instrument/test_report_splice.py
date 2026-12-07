"""The report reads an arm restarted from step 0 into its old W&B run from its finishing attempt only (2026-12-06)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "report"))

import wb  # noqa: E402


def test_spliced_control_filled_from_finishing_attempt(monkeypatch):
    # W&B: attempt 1 for steps 0-21 (loss 1.0), the rerun from step 22 on (loss 2.0); the rerun's own record has 10-step
    # means of 2.0 everywhere (it retrained every step from 0)
    train = [(s, float(s), 1.0 if s < 22 else 2.0) for s in range(40)]
    monkeypatch.setattr(wb, "finishing_every10", lambda rid: {k: 2.0 for k in range(0, 40, 10)})
    out = wb._finishing_train("rX", train, [(0, 22)])
    assert [s for s, _, _ in out] == list(range(40))
    assert all(l == 2.0 for _, _, l in out)  # no step of attempt 1 left
    # the block straddling the restart point (20-29) comes from the record entirely: its mean is exact
    assert all(w is None for s, w, _ in out if s < 30) and all(w is not None for s, w, _ in out if s >= 30)


def test_running_spliced_arm_drops_abandoned_steps(monkeypatch):
    train = [(s, float(s), 1.0) for s in range(40)]
    monkeypatch.setattr(wb, "finishing_every10", lambda rid: {})
    out = wb._finishing_train("rX", train, [(0, 22)])
    assert [s for s, _, _ in out] == list(range(22, 40))


def test_unspliced_arm_unchanged(monkeypatch):
    train = [(s, float(s), 1.0) for s in range(40)]
    monkeypatch.setattr(wb, "finishing_every10", lambda rid: (_ for _ in ()).throw(AssertionError("not read")))
    assert wb._finishing_train("rX", train, []) is train


def test_frac_gap_against_a_filled_arm_compares_whole_blocks():
    """r14063 vs r14007 (speedrun, equal steps): r14007's first 2252 steps are filled with 10-step means. Fraction bins
    of ~15 steps cut blocks, pairing a block mean with single steps (+-0.02 noise). frac_gap now differences whole
    10-step blocks first, so a constant per-step gap of 0.01 under heavy per-step noise reads as 0.01 in every bin."""
    import numpy as np

    import build

    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.1, 3030)  # the same batches on both sides: per-step noise shared
    ctl = [(s, None, 2.0 + noise[s]) for s in range(3030)]
    blocks = {k: float(np.mean([2.0 + noise[s] for s in range(k, min(k + 10, 3030))])) for k in range(0, 3030, 10)}
    # the report fills whole blocks that touch the dropped range [0, 2252) (wb._finishing_train), so through step 2259
    ctl_filled = [(s, None, blocks[(s // 10) * 10]) if s < 2260 else t for s, t in zip(range(3030), ctl)]
    cand = [(s, None, 2.01 + noise[s]) for s in range(3030)]
    a = dict(train=cand, steps=3030)
    b = dict(train=ctl_filled, steps=3030, filled=True)
    x, g = build.frac_gap(a, b)
    g = g[~np.isnan(g)]
    assert len(g) > 150 and np.allclose(g, 0.01, atol=1e-9)
