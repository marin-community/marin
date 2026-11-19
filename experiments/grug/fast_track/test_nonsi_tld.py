# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Node lna: nonsi with tl-d's schedule. The head s(t)^2 and the late matrix-angle anneal reach nonsi's AdamH head,
its frozen MuonH spheres, its radial spheres and its radial kda_beta; the group routing (which spheres learn a
radius and which are frozen) and the radius state are nonsi's at every step; power 1 is nonsi bit for bit."""

import pytest

_NONSI = dict(radial_muonh="nonsi")


def test_nonsi_tld_validation():
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    cfg = _optimizer(**_NONSI, head_anneal_power=2.0, matrix_anneal_power=2.0, matrix_anneal_start=8)
    assert cfg.anneal_on and cfg.radial_muonh == "nonsi" and cfg.radial_muonh_cap == 0.0
    assert not _optimizer(**_NONSI, head_anneal_power=1.0, matrix_anneal_power=1.0, matrix_anneal_start=8).anneal_on


@pytest.mark.timeout(1800)
def test_nonsi_tld_updates():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        "import test_tld_anneal as t; "
        "t.check_tld_updates({'radial_muonh': 'nonsi'}, 'nonsi-tld', "
        "('adamh', 'muonh', 'muonh_radial', 'kda_beta_radial'))",
        device_count=2,
    )


def check_bnt_updates() -> None:
    """Node bnt: nonsi + tl-d's two step sizes. ``radial_lr_mult`` m scales every Muon matrix's step (frozen MuonH
    spheres, radial spheres, radial kda_beta) and the log-radius rate, exactly as a peak MuonH LR of m x lr would,
    while the AdamH head and the Adam groups stay bit for bit at the recipe's. ``radial_rho_lr_mult`` r scales the
    log-radius rate alone: with fixed gradients the radius state is r x the default's at every step, and every
    group that learns no radius is bit for bit the default's. Explicit (1, 1) is the default bit for bit."""
    import dataclasses

    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import AxisType, Mesh

    from experiments.grug.fast_track.model import Transformer
    from experiments.grug.fast_track.test_radial_muonh import _config, _optimizer
    from experiments.grug.fast_track.test_tld_anneal import _START, _TOTAL, _WARMUP, _leaves, _radial_s

    mesh = Mesh(np.asarray(jax.devices()[:2]).reshape((1, 2, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    with jax.set_mesh(mesh):
        model = Transformer.init(_config(dense=True), key=jax.random.key(0))
    params = eqx.filter(model, eqx.is_array)
    base = dataclasses.replace(
        _optimizer(**_NONSI), warmup=_WARMUP, head_anneal_power=2.0, matrix_anneal_power=2.0,
        matrix_anneal_start=_START, matrix_anneal_continuous=True,
    )  # fmt: skip
    m = 2.0
    configs = {
        "base": base,
        "ones": dataclasses.replace(base, radial_lr_mult=1.0, radial_rho_lr_mult=1.0),
        "lr": dataclasses.replace(base, radial_lr_mult=m),
        # the same Muon-matrix and radius steps from a peak LR of m x lr (its head moves too: compared on matrices only)
        "peak": dataclasses.replace(base, learning_rate=base.learning_rate * m),
        "rho": dataclasses.replace(base, radial_rho_lr_mult=m),
    }
    labels = _leaves(base.create_mask(params))
    for cfg in configs.values():
        assert _leaves(cfg.create_mask(params)) == labels
    assert {"muonh", "muonh_radial", "kda_beta_radial", "adamh"} <= set(labels.values()), sorted(set(labels.values()))
    runs = {}
    with jax.set_mesh(mesh):
        grads = jax.jit(lambda ps: jax.tree.map(lambda p: 0.01 * jnp.sin(37.0 * p + 1.0), ps))(params)
        for name, cfg in configs.items():
            tx = cfg.build(_TOTAL)
            state = jax.jit(tx.init)(params)
            update = jax.jit(tx.update)
            steps = []
            for _ in range(_TOTAL):
                updates, state = update(grads, state, params)
                steps.append(({k: np.asarray(v) for k, v in _leaves(updates).items()}, _radial_s(state)))
            runs[name] = steps
    matrix = ("muonh", "muonh_radial", "kda_beta", "kda_beta_radial")
    radial = ("muonh_radial", "kda_beta_radial")
    moved = {}
    for t in range(_TOTAL):
        (u0, r0), (u1, r1) = runs["base"][t], runs["ones"][t]
        (ul, rl), (up, rp), (ur, rr) = runs["lr"][t], runs["peak"][t], runs["rho"][t]
        for k in u0:
            np.testing.assert_array_equal(u1[k], u0[k], err_msg=f"explicit (1, 1) differs at step {t}: {k}")
        for a, b in zip(r1, r0, strict=True):
            np.testing.assert_array_equal(a, b)
        for k, label in labels.items():
            if label in matrix:
                np.testing.assert_allclose(ul[k], up[k], rtol=1e-5, atol=1e-9, err_msg=f"lr x{m} vs peak, {t} {k}")
                if np.any(u0[k]) and not np.array_equal(ul[k], u0[k]):
                    moved.setdefault(label, set()).add(t)
            else:
                np.testing.assert_array_equal(ul[k], u0[k], err_msg=f"lr x{m} moved {label} at step {t}: {k}")
            if label in radial:
                if np.any(u0[k]) and not np.array_equal(ur[k], u0[k]):
                    moved.setdefault(f"rho:{label}", set()).add(t)
            else:
                np.testing.assert_array_equal(ur[k], u0[k], err_msg=f"rho x{m} moved {label} at step {t}: {k}")
        for a, b in zip(rl, rp, strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-12)
        for a, b in zip(rr, r0, strict=True):
            np.testing.assert_allclose(a, m * b, rtol=1e-5, atol=1e-12)
    print("bnt updates: groups moved by the step sizes (steps):", {k: len(v) for k, v in sorted(moved.items())})
    for label in ("muonh", "muonh_radial", "kda_beta_radial", "rho:muonh_radial", "rho:kda_beta_radial"):
        assert moved.get(label), (label, sorted(moved))


@pytest.mark.timeout(1800)
def test_bnt_step_sizes():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        "import test_nonsi_tld as t; t.check_bnt_updates()",
        device_count=2,
    )


def test_bnt_validation():
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    with pytest.raises(ValueError):
        _optimizer(radial_lr_mult=2.0)  # needs radial_muonh
    with pytest.raises(ValueError):
        _optimizer(muonw=True, radial_rho_lr_mult=0.5)
    with pytest.raises(ValueError):
        _optimizer(**_NONSI, radial_lr_mult=0.0)
    cfg = _optimizer(**_NONSI, radial_lr_mult=1.4142135623730951, radial_rho_lr_mult=0.5)
    assert cfg.radial_lr_mult > 1 and cfg.radial_rho_lr_mult == 0.5


def check_bnr_init() -> None:
    """Node bnr: nonsi's initial radius r0. Through train.py's ``initial_state`` (the path a training arm takes), the
    ``radial_r0_mult`` m config multiplies every learned-radius leaf (``muonh_radial``, ``kda_beta_radial``) by m and
    leaves every other leaf (the frozen MuonH spheres, the AdamH head, the Adam groups) bit for bit the default's;
    the routing is unchanged, and explicit m = 1 is the default bit for bit."""
    import dataclasses

    import equinox as eqx
    import jax
    import jmp
    import numpy as np
    from jax.sharding import AxisType, Mesh

    from experiments.grug.fast_track.test_radial_muonh import _config, _optimizer
    from experiments.grug.fast_track.test_tld_anneal import _leaves
    from experiments.grug.fast_track.train import initial_state

    mesh = Mesh(np.asarray(jax.devices()[:2]).reshape((1, 2, 1, 1)), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)  # fmt: skip
    cfg = _config(dense=True)
    mp = jmp.get_policy("params=float32,compute=float32,output=float32")
    base = dataclasses.replace(_optimizer(**_NONSI), head_anneal_power=2.0, matrix_anneal_power=2.0,
                               matrix_anneal_start=8, matrix_anneal_continuous=True)  # fmt: skip
    params = {}
    with jax.set_mesh(mesh):
        for m in (None, 1.0, 0.5, 2.0 ** -0.5, 2.0**0.5):
            opt = base if m is None else dataclasses.replace(base, radial_r0_mult=m)
            tx = opt.build(100)
            state = jax.jit(lambda key, tx=tx, opt=opt: initial_state(
                cfg, optimizer=tx, mp=mp, key=key, param_transform=opt.scale_initial_params))(jax.random.key(0))
            p = eqx.filter(state.params, eqx.is_array)
            if m is None:
                labels = _leaves(opt.create_mask(p))
            assert _leaves(opt.create_mask(p)) == labels, f"routing changed at r0 x{m}"
            params[m] = {k: np.asarray(v) for k, v in _leaves(p).items()}
    groups = set(labels.values())
    assert {"muonh", "muonh_radial", "kda_beta_radial", "adamh", "adam"} <= groups, sorted(groups)
    seen: dict = {}
    for m in (1.0, 0.5, 2.0 ** -0.5, 2.0**0.5):
        for k, label in labels.items():
            old, new = params[None][k], params[m][k]
            if m != 1.0 and label in ("muonh_radial", "kda_beta_radial"):
                np.testing.assert_allclose(new, old * np.float32(m), rtol=2e-7, atol=0, err_msg=f"r0 x{m}: {k}")
                ratio = float(np.linalg.norm(new.astype(np.float64)) / np.linalg.norm(old.astype(np.float64)))
                assert abs(ratio - m) < 1e-6, (k, ratio, m)
                seen.setdefault(f"scaled:{label}", set()).add(k)
            else:
                np.testing.assert_array_equal(new, old, err_msg=f"r0 x{m} changed {label} leaf {k}")
                seen.setdefault(f"kept:{label}", set()).add(k)
    print("bnr init: leaves per group (scaled / kept):", {k: len(v) for k, v in sorted(seen.items())})
    for label in ("scaled:muonh_radial", "scaled:kda_beta_radial", "kept:muonh", "kept:adamh", "kept:adam"):
        assert seen.get(label), (label, sorted(seen))


@pytest.mark.timeout(1800)
def test_bnr_initial_radius():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        "import test_nonsi_tld as t; t.check_bnr_init()",
        device_count=2,
    )


def test_bnr_validation():
    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    with pytest.raises(ValueError):
        _optimizer(radial_r0_mult=0.5)  # needs radial_muonh
    with pytest.raises(ValueError):
        _optimizer(**_NONSI, radial_r0_mult=0.0)
    cfg = _optimizer(**_NONSI)
    marker = object()
    assert cfg.scale_initial_params(marker) is marker  # identity at 1.0
