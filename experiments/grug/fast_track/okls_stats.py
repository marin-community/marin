# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""okls stage-1 step 2 (stability): logging-only diagnostics of the OKLS state (``okls.py``), read from the optimizer
state every few steps.

Per matrix (every 2-D slice of a MuonH leaf), from the stored factors S_a, S_b, roots P_a, P_b and momentum M (the
roots are the CANS roots of the stored factors, both from the last update):

- ``scale``: mean eigenvalue tr(S)/d of each factor (W&B: log10 of the geometric mean over matrices);
- ``floor``: the accumulated diagonal term eps/(1 - beta2) as a fraction of tr(S)/d. Near 1 or above, S is mostly
  eps*I: OKLS no longer whitens and its direction is the raw momentum's;
- ``top``: the max-eigenvalue bound CANS scales by, over tr(S)/d (a spread proxy; d at most);
- ``cond``: lambda_max(S) * lambda_max(P)^2 = lambda_max / lambda_min (power iterations; exact for an exact root), the
  spectrum the root iteration must cover (W&B: log10, median / p95 / max); ``over``: the CANS bound / lambda_max;
  ``floor_min``: eps/(1 - beta2) over lambda_min (above 1: eps sets the smallest eigenvalues);
- ``resid``: the CANS residual |P S P - I|_F / sqrt(d) (0 for an exact root);
- ``srank``: stable rank |D|_F^2 / (sigma_1(D)^2 min(m, n)) of D = P_a M P_b (1 for an orthogonal matrix such as
  Muon's direction), and ``srank_mom`` the same for M itself: the whitening OKLS adds is srank / srank_mom.

W&B gets ``okls/<stat>`` over every matrix and ``okls/fam/<family>/<stat>`` per family. Logging only: any error is
reported once and the hook stops; training is unaffected.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

from experiments.grug.fast_track.law_ball import family
from experiments.grug.fast_track.okls import OKLSFactors, OKLSState, _mm, _t
from experiments.grug.fast_track.okls_kernel.cans import lambda_max_bound

POWER_STEPS = 12
EARLY_STEPS, EARLY_EVERY = 300, 10


def _sigma1(d):
    """Largest singular value of each matrix of ``d`` (power iteration on D^T D, from a fixed vector)."""
    v = jnp.swapaxes(jnp.ones_like(d[..., :1, :]), -1, -2) / math.sqrt(d.shape[-1])  # (..., n, 1), d's sharding
    for _ in range(POWER_STEPS):
        v = _mm(_t(d), _mm(d, v))
        v = v / jnp.maximum(jnp.sqrt(jnp.sum(jnp.square(v), axis=(-2, -1), keepdims=True)), 1e-30)
    return jnp.sqrt(jnp.sum(jnp.square(_mm(d, v)), axis=(-2, -1)))


def _srank(d):
    m, n = d.shape[-2:]
    frob = jnp.sum(jnp.square(d), axis=(-2, -1))
    return frob / jnp.maximum(jnp.square(_sigma1(d)) * min(m, n), 1e-30)


def matrix_stats(f: OKLSFactors, eps: float, beta2: float) -> dict:
    """Per-matrix diagnostics of one leaf's factors (arrays over its batch dims)."""
    out = {}
    for side, s, p in (("a", f.s_a, f.p_a), ("b", f.s_b, f.p_b)):
        s, p = s.astype(jnp.float32), p.astype(jnp.float32)
        d = s.shape[-1]
        mean = jnp.trace(s, axis1=-2, axis2=-1) / d
        safe = jnp.maximum(mean, 1e-38)
        out[f"scale_{side}"] = mean
        out[f"floor_{side}"] = (eps / (1.0 - beta2)) / safe
        bound = lambda_max_bound(s)
        out[f"top_{side}"] = bound / safe
        lmax, pmax = _sigma1(s), _sigma1(p)  # lambda_max(S); lambda_max(P) = lambda_min(S)^-1/2 for an exact root
        out[f"cond_{side}"] = lmax * jnp.square(pmax)  # lambda_max / lambda_min: what the root iteration must cover
        out[f"over_{side}"] = bound / jnp.maximum(lmax, 1e-38)  # how far the CANS scale bound overshoots lambda_max
        out[f"floor_min_{side}"] = (eps / (1.0 - beta2)) * jnp.square(pmax)  # eps term / lambda_min
        r = _mm(_mm(p, s), p) - jnp.eye(d, dtype=jnp.float32)
        out[f"resid_{side}"] = jnp.sqrt(jnp.sum(jnp.square(r), axis=(-2, -1)) / d)
    mom = f.momentum.astype(jnp.float32)
    out["srank"] = _srank(_mm(_mm(f.p_a.astype(jnp.float32), mom), f.p_b.astype(jnp.float32)))
    out["srank_mom"] = _srank(mom)
    out["unset"] = (jnp.sum(jnp.square(f.s_a), axis=(-2, -1)) == 0).astype(jnp.float32)
    return out


def summarize(names: list[str], stats: list[dict]) -> dict:
    """The W&B row from per-leaf per-matrix stats (numpy only, shared with the tests). Unset matrices are skipped."""
    groups: dict[str, dict[str, list]] = {}
    for name, st in zip(names, stats, strict=True):
        st = {k: np.asarray(v, np.float64).reshape(-1) for k, v in st.items()}
        keep = st["unset"] == 0
        for g in ("all", family(name)):
            acc = groups.setdefault(g, {})
            acc.setdefault("unset", []).extend(st["unset"].tolist())
            for k, v in st.items():
                if k != "unset":
                    acc.setdefault(k, []).extend(v[keep].tolist())
    out = {}
    for g, acc in groups.items():
        prefix = "okls/" if g == "all" else f"okls/fam/{g}/"
        out[prefix + "unset_frac"] = float(np.mean(acc["unset"]))
        if not acc.get("srank"):
            continue
        for side in ("a", "b"):
            scale = np.asarray(acc[f"scale_{side}"])
            out[prefix + f"log10_scale_{side}"] = float(np.mean(np.log10(np.maximum(scale, 1e-38))))
            out[prefix + f"floor_{side}"] = float(np.mean(acc[f"floor_{side}"]))
            out[prefix + f"floor_{side}_max"] = float(np.max(acc[f"floor_{side}"]))
            out[prefix + f"top_{side}"] = float(np.median(acc[f"top_{side}"]))
            cond = np.log10(np.maximum(np.asarray(acc[f"cond_{side}"]), 1.0))
            out[prefix + f"log10_cond_{side}"] = float(np.median(cond))
            out[prefix + f"log10_cond_{side}_p95"] = float(np.percentile(cond, 95))
            out[prefix + f"log10_cond_{side}_max"] = float(np.max(cond))
            out[prefix + f"over_{side}"] = float(np.median(acc[f"over_{side}"]))
            out[prefix + f"floor_min_{side}"] = float(np.median(acc[f"floor_min_{side}"]))
            out[prefix + f"floor_min_{side}_max"] = float(np.max(acc[f"floor_min_{side}"]))
            out[prefix + f"resid_{side}"] = float(np.mean(acc[f"resid_{side}"]))
            out[prefix + f"resid_{side}_max"] = float(np.max(acc[f"resid_{side}"]))
        out[prefix + "srank"] = float(np.mean(acc["srank"]))
        out[prefix + "srank_mom"] = float(np.mean(acc["srank_mom"]))
        out[prefix + "srank_min"] = float(np.min(acc["srank"]))
    return out


def find_okls_factors(opt_state) -> list[tuple[str, OKLSFactors]]:
    """(path string, factors) of every matrix leaf inside every OKLSState of the optimizer state; for the kernel's
    state (``okls_kernel.OKLSKernelState``), one entry per shape bucket, named ``bucket_<m>x<n>_<i>``."""
    from experiments.grug.fast_track.okls_kernel import OKLSKernelState

    kinds = (OKLSState, OKLSKernelState)
    found = []
    states = [x for x in jax.tree_util.tree_leaves(opt_state, is_leaf=lambda x: isinstance(x, kinds))
              if isinstance(x, kinds)]  # fmt: skip
    for state in states:
        if isinstance(state, OKLSKernelState):
            for i, b in enumerate(state.buckets):
                m, n = b.momentum.shape[-2:]
                found.append((f"bucket_{m}x{n}_{i}", OKLSFactors(b.momentum, *b.factors)))
            continue
        flat = jax.tree_util.tree_flatten_with_path(state.factors, is_leaf=lambda x: isinstance(x, OKLSFactors))[0]
        found.extend((jax.tree_util.keystr(path), f) for path, f in flat if isinstance(f, OKLSFactors))
    return found


def path_name(path: str) -> str:
    """``['stacked_blocks'].stacked.attn['w_q']`` / ``.stacked_blocks.stacked[0].w_up`` -> dotted leaf name."""
    import re

    parts = re.findall(r"\['([^']+)'\]|\.([A-Za-z_][A-Za-z0-9_]*)|\[(\d+)\]", path)
    return ".".join(next(p for p in t if p) for t in parts) if parts else path


def _auto_mesh(mesh: Mesh) -> Mesh:
    return Mesh(mesh.devices, mesh.axis_names, axis_types=(AxisType.Auto,) * len(mesh.axis_names))


def make_okls_stats(eps: float, beta2: float):
    """``stats(factors)``: ``matrix_stats`` of every leaf, per-matrix arrays (sharded like the factors' batch dims).

    The factors are first relabelled onto the same devices with Auto mesh axes (same specs, no data movement), so
    that XLA's partitioner shards the batched GEMMs by itself. Under explicit sharding the stats' unsharded
    temporaries refused to mix with sharded factors (r14020), and a shard_map over each leaf's batch sharding then
    failed in XLA on the 8-GPU mesh (r14066: 'Invalid sharding for instruction ... bitcast'), though not on CPU."""
    fn = jax.jit(lambda factors: [matrix_stats(f, eps, beta2) for f in factors])

    def stats(factors):
        sharding = getattr(factors[0].s_a, "sharding", None) if factors else None
        if not isinstance(sharding, NamedSharding) or sharding.mesh.size == 1:
            return fn(factors)
        auto = _auto_mesh(sharding.mesh)
        moved = jax.tree.map(
            lambda x: jax.device_put(x, NamedSharding(auto, x.sharding.spec if isinstance(x.sharding, NamedSharding)
                                                      else PartitionSpec())), factors)
        with jax.set_mesh(auto):
            return fn(moved)

    return stats


def due(done: int, every: int) -> bool:
    return done >= 1 and (done % every == 0 or (done <= EARLY_STEPS and done % EARLY_EVERY == 0) or done in (1, 2, 5))


def make_okls_stats_hook(optimizer_config, every: int):
    """A StateCallbackRunner hook (add with ``every=1``): the OKLS diagnostics after updates 1, 2, 5, every 10 up to
    300, then every ``every``. Logging only; any error is reported once and the hook stops."""
    import levanter.tracker

    holder: dict = {}
    eps, beta2 = float(optimizer_config.okls_eps), float(optimizer_config.okls_beta2)

    def hook(step_info) -> None:
        if holder.get("dead"):
            return
        try:
            done = int(step_info.next_step)
            if not due(done, every):
                return
            found = find_okls_factors(step_info.state.opt_state)
            if not found:
                raise ValueError("no OKLSState in the optimizer state")
            if "fn" not in holder:
                holder["fn"] = make_okls_stats(eps, beta2)
            res = jax.device_get(holder["fn"]([f for _, f in found]))
            row = summarize([path_name(p) for p, _ in found], res)
            levanter.tracker.log(row, step=int(step_info.step))
        except Exception as exc:  # noqa: BLE001
            holder["dead"] = True
            print(f"[okls_stats] hook failed (logging only, training continues): {exc!r}", flush=True)

    return hook


__all__ = ["find_okls_factors", "make_okls_stats", "make_okls_stats_hook", "matrix_stats", "summarize"]
