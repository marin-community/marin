# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node clg: closed-loop ELR. The recipe's matrix angle path times one global, slow multiplier exp(z_t)
driven by the measured one-step hypergradient, never above the fixed peak.

Wraps the recipe's whole group transform (as ``angle_alloc``) and acts on the Muon matrices only (``CLG_LABELS``; the
head and the Adam groups pass through untouched). A "matrix" is one sphere slice (a 2-D leaf, or one layer of a
stacked leaf). At update k (1-based; ``params`` = W after k - 1 updates, ``grads`` = g at those params):

    h_i      = -<g_i, e_i,prev> / |g_i|        per slice, e_prev = unit direction of the slice's previous applied step
    H_k      = sum_i n_i v_i h_i / sum_i n_i v_i   (n_i = parameters of slice i, v_i = 1 if it has a previous step)

``geometry`` "tangent" (the WN carrier, nonsi-tld): g and e are the parts tangent to the slice's sphere at W
(g minus its radial part; e the unit tangent of the step), since the angle multiplier moves only the tangent part.
"full" (MuonC, the labelled side cell): the full gradient and the full step direction (an LR multiplier scales all
of MuonC's matrix update, decay term included). H_k is the cosine between the next gradient's descent direction and
the step just taken: up to a positive factor, -dL/d(log eta) of step k - 1 (H > 0: the step was too small).

Statistics (alpha = 1/200, bias-corrected EMA weights, so they are exact from the first measured step):

    mean_k = EMA_alpha(H),  sd_k = sqrt(EMA_alpha(H^2) - mean^2)
    s_k    = mean_k / sd_k                       (effect size: the controller's input)
    zse_k  = mean_k / (sd_k sqrt(sum w^2) / sum w)   (z-score of the EMA against 0: the gate's statistic)

Modes:
  ``log``    read-only. Every statistic above is computed and kept, the updates are the inner updates (the same
             objects, bitwise).
  ``clg``    z_k = clip(z_{k-1} + CLG_GAIN s_k, -ln 2, ln(peak / recipe_k)) once CLG_WARM steps are measured (z = 0
             before), and every Muon slice's step angle is multiplied by exp(z_k) (``rotate_step``: along its own
             great circle, the learned radius change kept; ``full``: the update times exp(z_k)).
             recipe_k / peak = ``frac``, the injected matrix-angle schedule over its peak, so the angle never exceeds
             the fixed peak; one global z keeps every matrix's recipe ratio.
  ``replay`` the information-free control: z_k = clip(table[k - 1], -ln 2, ln(peak / recipe_k)) from a different
             seed's ``clg`` history (same modulation, no information about this run).

Why the controller integrates the effect size s and not zse (derived): zse of pure noise is N(0, 1) with a ~400-step
integrated autocorrelation, so z += 0.01 zse would random-walk with SD ~ 0.01 sqrt(400 t), about 6 after 1000 steps,
i.e. bang-bang between the clip bounds on noise alone. s = zse sqrt(alpha / (2 - alpha)) ~ zse / 20 gives a noise
wander of ~0.02 per 1000 steps while a sustained zse of 1 moves z by ~0.5 per 1000 steps: the slow controller the
proposal (j12427) describes.

State: the previous step direction (one float32 copy of the Muon matrices), the EMA sums, z, and a per-update history
(H, zse, s, z, frac, measured) of length num_steps, so a resumed run keeps the whole path and a hook can write it.
"""

from __future__ import annotations

import json
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

CLG_MODES = ("log", "clg", "replay")
CLG_GEOMETRIES = ("tangent", "full")
CLG_LABELS = ("muonh", "muonh_radial", "kda_beta", "kda_beta_radial")
CLG_ALPHA = 1.0 / 200.0
CLG_GAIN = 0.01
CLG_WARM = 200
CLG_Z_MIN = -math.log(2.0)
CLG_Z_BIG = 50.0  # the upper clip where the schedule is 0 (no angle to scale)
STEP_PRESENT = 1e-6  # as angle_alloc: a step counts only if its (tangent) length exceeds this x |W|
HIST_FIELDS = ("h", "zse", "s", "z", "frac", "measured")
_TINY = 1e-30


class ClgState(NamedTuple):
    inner: object
    count: jax.Array
    e_prev: object  # per Muon leaf: unit direction of the previous applied step (float32, leaf shape); else ()
    valid_prev: object  # per Muon leaf, per slice: 1 if that previous step existed
    m1: jax.Array  # sum of w H
    m2: jax.Array  # sum of w H^2
    wsum: jax.Array  # sum of w
    w2sum: jax.Array  # sum of w^2
    n_meas: jax.Array
    z: jax.Array
    hist: jax.Array  # (len(HIST_FIELDS), num_steps) float32


def sphere_axes(x) -> tuple[int, ...]:
    return (0, 1) if x.ndim == 2 else tuple(range(1, x.ndim))


def slice_params(shape) -> int:
    return int(shape[0]) * int(shape[1]) if len(shape) == 2 else int(np.prod(shape[1:]))


def load_replay(url: str, num_steps: int) -> np.ndarray:
    """The z path (length ``num_steps``) of a ``clg`` run's history file (``write_history``'s JSON)."""
    if "://" in url:
        from rigging.filesystem.storage_path import StoragePath

        data = json.loads(StoragePath(url).read_bytes())
    else:
        with open(url) as f:
            data = json.load(f)
    if data.get("mode") != "clg":
        raise ValueError(f"replay source {url} is a {data.get('mode')!r} history, not a clg one")
    z = np.asarray([0.0 if v is None else float(v) for v in data["z"]], np.float32)
    if z.shape[0] != num_steps or int(data.get("count", 0)) < num_steps:
        raise ValueError(f"replay source {url}: {z.shape[0]} steps, {data.get('count')} done; this run has {num_steps}")
    return z


def elr_clg(
    inner: optax.GradientTransformation,
    label_fn,
    mode: str,
    geometry: str,
    num_steps: int,
    frac,
    replay: np.ndarray | None = None,
) -> optax.GradientTransformation:
    """``inner`` (the whole group transform) with the closed-loop global angle multiplier (``mode`` in CLG_MODES).
    ``frac``: this update's matrix-angle schedule over its peak (a traced scalar, the injected hyperparameter)."""
    if mode not in CLG_MODES or geometry not in CLG_GEOMETRIES:
        raise ValueError(f"elr_clg mode/geometry must be in {CLG_MODES}/{CLG_GEOMETRIES}, got {mode!r}/{geometry!r}")
    if (mode == "replay") != (replay is not None):
        raise ValueError("elr_clg: a replay table goes with mode 'replay' only, and that mode needs one")
    if num_steps < 1:
        raise ValueError("elr_clg needs the run's step count")
    table = None if replay is None else jnp.asarray(np.asarray(replay, np.float32))
    alpha, gain, warm = CLG_ALPHA, CLG_GAIN, CLG_WARM  # read at build time (tests may set the module constants)

    def is_muon(label) -> bool:
        return label in CLG_LABELS

    def init(params):
        labels = label_fn(params)

        def full(p, lab):
            return jnp.zeros_like(p, dtype=jnp.float32) if is_muon(lab) else jnp.zeros((), jnp.float32)

        def small(p, lab):
            if not is_muon(lab):
                return jnp.zeros((), jnp.float32)
            return jnp.zeros(jnp.sum(p, axis=sphere_axes(p), keepdims=True).shape, jnp.float32)

        zero = jnp.zeros([], jnp.float32)
        return ClgState(inner.init(params), jnp.zeros([], jnp.int32), jax.tree.map(full, params, labels),
                        jax.tree.map(small, params, labels), zero, zero, zero, zero, jnp.zeros([], jnp.int32), zero,
                        jnp.zeros((len(HIST_FIELDS), num_steps), jnp.float32))  # fmt: skip

    def update(grads, state, params=None):
        from experiments.grug.fast_track.angle_alloc import rotate_step, tangent_parts
        from experiments.grug.fast_track.optimizer import _pin_sharding

        if params is None:
            raise ValueError("elr_clg requires params")
        updates, inner_state = inner.update(grads, state.inner, params)
        labels = label_fn(params)
        count = optax.safe_increment(state.count)
        flat_p, treedef = jax.tree_util.tree_flatten(params)
        flat_g = treedef.flatten_up_to(grads)
        flat_u = treedef.flatten_up_to(updates)
        flat_l = treedef.flatten_up_to(labels)
        e_prev = treedef.flatten_up_to(state.e_prev)
        v_prev = treedef.flatten_up_to(state.valid_prev)
        idx = [i for i, lab in enumerate(flat_l) if is_muon(lab) and flat_u[i] is not None]
        if not idx:
            return updates, state._replace(inner=inner_state, count=count)

        num = jnp.zeros([], jnp.float32)
        den = jnp.zeros([], jnp.float32)
        e_new, v_new, parts = list(e_prev), list(v_prev), {}
        for i in idx:
            p, g, u = flat_p[i], flat_g[i], flat_u[i]
            axes = sphere_axes(p)
            n = float(slice_params(p.shape))
            if geometry == "tangent":
                qg = tangent_parts(p, g)
                h = -jnp.sum(qg["e"] * e_prev[i], axis=axes, keepdims=True)
                g_ok = (qg["y"] > 0).astype(jnp.float32)
                parts[i] = qu = tangent_parts(p, u)
                direction, present = qu["e"], qu["y"] > STEP_PRESENT * qu["r"]
            else:
                g32, u32, p32 = g.astype(jnp.float32), u.astype(jnp.float32), p.astype(jnp.float32)
                gn = jnp.sqrt(jnp.sum(jnp.square(g32), axis=axes, keepdims=True))
                h = -jnp.sum(g32 * e_prev[i], axis=axes, keepdims=True) / jnp.maximum(gn, _TINY)
                g_ok = (gn > 0).astype(jnp.float32)
                un = jnp.sqrt(jnp.sum(jnp.square(u32), axis=axes, keepdims=True))
                r = jnp.sqrt(jnp.sum(jnp.square(p32), axis=axes, keepdims=True))
                direction = _pin_sharding(u32 / jnp.maximum(un, _TINY), p)
                present = un > STEP_PRESENT * r
            weight = v_prev[i] * g_ok
            num = num + n * jnp.sum(weight * h)
            den = den + n * jnp.sum(weight)
            e_new[i] = _pin_sharding(jnp.where(present, direction, 0.0), p)
            v_new[i] = present.astype(jnp.float32)

        measured = den > 0
        big_h = jnp.where(measured, num / jnp.maximum(den, _TINY), 0.0)
        keep = 1.0 - alpha
        m1 = jnp.where(measured, keep * state.m1 + alpha * big_h, state.m1)
        m2 = jnp.where(measured, keep * state.m2 + alpha * big_h * big_h, state.m2)
        wsum = jnp.where(measured, keep * state.wsum + alpha, state.wsum)
        w2sum = jnp.where(measured, keep * keep * state.w2sum + alpha * alpha, state.w2sum)
        n_meas = state.n_meas + measured.astype(jnp.int32)
        mean = m1 / jnp.maximum(wsum, _TINY)
        sd = jnp.sqrt(jnp.maximum(m2 / jnp.maximum(wsum, _TINY) - mean * mean, 0.0))
        s = jnp.where(sd > 0, mean / jnp.maximum(sd, _TINY), 0.0)
        se = sd * jnp.sqrt(w2sum) / jnp.maximum(wsum, _TINY)
        zse = jnp.where(se > 0, mean / jnp.maximum(se, _TINY), 0.0)

        frac32 = jnp.asarray(frac, jnp.float32)
        hi = jnp.where(frac32 > 0, jnp.maximum(-jnp.log(jnp.maximum(frac32, _TINY)), 0.0), CLG_Z_BIG)
        if mode == "log":
            z = jnp.zeros([], jnp.float32)
        elif mode == "clg":
            step = jnp.where(n_meas >= warm, gain * s, 0.0)
            z = jnp.clip(state.z + step, CLG_Z_MIN, hi)
        else:
            z = jnp.clip(table[jnp.minimum(count - 1, num_steps - 1)], CLG_Z_MIN, hi)

        if mode == "log":
            out = updates  # read-only: the inner updates themselves
        else:
            w = jnp.exp(z)
            out_u = list(flat_u)
            for i in idx:
                p, u = flat_p[i], flat_u[i]
                if geometry == "tangent":
                    out_u[i] = rotate_step(p, u, w, parts[i])[0]
                else:
                    out_u[i] = jnp.where(w == 1.0, u, _pin_sharding((u.astype(jnp.float32) * w).astype(u.dtype), p))
            out = jax.tree_util.tree_unflatten(treedef, out_u)

        k = jnp.minimum(count - 1, num_steps - 1)
        row = jnp.stack([big_h, zse, s, z, frac32, measured.astype(jnp.float32)])
        hist = state.hist.at[:, k].set(row)
        unflat = lambda xs: jax.tree_util.tree_unflatten(treedef, xs)  # noqa: E731
        new_state = ClgState(inner_state, count, unflat(e_new), unflat(v_new), m1, m2, wsum, w2sum, n_meas, z, hist)
        return out, new_state

    return optax.GradientTransformation(init, update)


def find_clg_states(opt_state):
    leaves = jax.tree_util.tree_leaves(opt_state, is_leaf=lambda x: isinstance(x, ClgState))
    return [leaf for leaf in leaves if isinstance(leaf, ClgState)]


def history_dict(state: ClgState, mode: str, geometry: str) -> dict:
    """The run's per-update history as JSON-ready lists (None where an update is not done or not measured)."""
    got = jax.device_get((state.hist, state.count, state.z, state.n_meas))
    hist, count = np.asarray(got[0], np.float64), int(got[1])
    out: dict = {"mode": mode, "geometry": geometry, "count": count, "num_steps": int(hist.shape[1]),
                 "z_now": float(got[2]), "n_measured": int(got[3]), "alpha": CLG_ALPHA, "gain": CLG_GAIN,
                 "warm": CLG_WARM, "z_min": CLG_Z_MIN}  # fmt: skip
    done = np.arange(hist.shape[1]) < count
    measured = hist[HIST_FIELDS.index("measured")] > 0.5
    for j, name in enumerate(HIST_FIELDS):
        row = hist[j]
        keep = done & measured if name in ("h", "zse", "s") else done
        out[name] = [float(v) if ok and math.isfinite(v) else None for v, ok in zip(row, keep, strict=True)]
    return out


def write_history(urls: list[str], data: dict) -> None:
    payload = json.dumps(data).encode()
    for url in urls:
        if "://" in url:
            from rigging.filesystem.storage_path import StoragePath

            StoragePath(url).write_bytes(payload)
        else:
            with open(url, "wb") as f:
                f.write(payload)


def make_clg_hook(optimizer_config, url: str | None, total: int | None, every: int = 10, write_every: int = 100):
    """A StateCallbackRunner hook (add with ``every=1``): every ``every`` updates logs the controller's scalars
    (``elr_clg/*``) to the tracker; every ``write_every`` updates and at the stop step writes the whole history to
    each URL in ``url`` (comma-separated). Logging only; any error is reported once and the hook stops."""
    import levanter.tracker

    holder: dict = {}
    urls = [u for u in (url or "").split(",") if u]
    mode, geometry = optimizer_config.elr_clg, optimizer_config.elr_clg_geometry

    def hook(step_info) -> None:
        if holder.get("dead"):
            return
        try:
            done = int(step_info.next_step)
            last = total is not None and done >= total
            if done % every and not last and done % write_every:
                return
            states = find_clg_states(step_info.state.opt_state)
            if not states:
                return
            st = states[0]
            got = jax.device_get((st.hist, st.count, st.m1, st.wsum))
            hist, count = np.asarray(got[0]), int(got[1])
            if count < 1:
                return
            row = {name: float(hist[j, min(count, hist.shape[1]) - 1]) for j, name in enumerate(HIST_FIELDS)}
            metrics = {f"elr_clg/{k}": v for k, v in row.items()}
            metrics["elr_clg/h_ema"] = float(got[2]) / max(float(got[3]), _TINY)
            metrics["elr_clg/mult"] = math.exp(row["z"])
            metrics["elr_clg/angle_frac"] = row["frac"] * math.exp(row["z"])
            levanter.tracker.log(metrics, step=int(step_info.step))
            if urls and (last or done % write_every == 0) and holder.get("written") != done:
                holder["written"] = done
                write_history(urls, history_dict(st, mode, geometry))
        except Exception as exc:  # noqa: BLE001
            holder["dead"] = True
            print(f"[elr_clg] hook failed (logging only, training continues): {exc!r}", flush=True)

    return hook


__all__ = ["CLG_MODES", "CLG_GEOMETRIES", "ClgState", "elr_clg", "find_clg_states", "history_dict", "load_replay",
           "make_clg_hook", "write_history"]
