# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node lbt (t0065): the law-cap no-decay ball on the Belay recipe (port of KMA lcb, commit e00e49c93).

Every Muon matrix (the recipe's ``muonh`` and ``kda_beta`` groups) takes Muon's step with no weight decay and is
projected back onto a per-slice Frobenius ball only when a step leaves it:

    W' = W - eta_t U;   W_new = W' if |W'|_F <= cap_l else W' * cap_l / |W'|_F

U is Muon's direction (Nesterov momentum, Newton-Schulz, times sqrt(max(1, fan_out/fan_in)); the recipe's own
``_grug_scale_with_muon``), eta_t the matrix LR (``ball_lr_mult`` x the recipe's MuonH schedule, with tl-d's late
matrix anneal when on; x ``KDA_BETA_LR_MULT`` for ``kda_beta``). A slice is one 2-D leaf, or each layer of a stacked
leaf (for a 4-D [layer, expert, in, out] bank, that layer's whole bank).

The cap is closed form, shape only, with no data from any run:

    cap_l = kappa |U_l|_typ,   |U_l|_typ = sqrt(n k max(1, fan_out/fan_in))   (n matrices per slice, k = min(in, out))
    kappa = kappa_mult * kappa*,   kappa* = sqrt(tau e_max / (2 lambda))

kappa* is MuonC's norm-plateau law (theory L13/X6: MuonC's matrices settle at sqrt(tau e_max/(2 lambda)) |U_l|, tau =
39 the momentum-noise factor) evaluated with this run's own MuonC constants: e_max = ``ball_lr_mult`` x the recipe's
peak MuonH LR (MuonC's matrix peak LR at the same multiplier) and lambda = MuonC's matrix decay (0.1). At KMA d768
(e_max = 0.0136544) kappa* = 1.632 and kappa_mult 0.7071 gives 1.154 |U_l| (lcb's best cap).

No decay and no inward pull inside the ball: weight-normalized under the person's 11:40 ruling (2026-11-18).
"""

from __future__ import annotations

import math
import re
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.grug.fast_track.grugmuon_stacked import _grug_scale_with_muon

LAW_BALL_TAU = 39.0  # L13's MuonC/MuonW norm-law noise factor (lcb)
KMA_D768_MUONC_PEAK_LR = 0.009655147170538525 * math.sqrt(2.0)  # MuonC's tuned matrix peak LR at KMA d768 (lr 1.41x)


def law_kappa_star(lr_max: float, weight_decay: float, tau: float = LAW_BALL_TAU) -> float:
    """MuonC's plateau |W_l| / |U_l| = sqrt(tau e_max / (2 lambda))."""
    if lr_max <= 0 or weight_decay <= 0:
        raise ValueError(f"the law needs a positive peak LR and decay, got {lr_max}, {weight_decay}")
    return math.sqrt(tau * lr_max / (2.0 * weight_decay))


def slice_axes(x):
    return (0, 1) if x.ndim == 2 else tuple(range(1, x.ndim))


def muon_update_norm(shape) -> float:
    """|U|_F of an exactly orthogonalized Muon update for one slice of a leaf of this shape (KMA's, unchanged)."""
    fan_in, fan_out = int(shape[-2]), int(shape[-1])
    n = 1
    for d in shape[1:-2]:
        n *= int(d)
    return float((n * min(fan_in, fan_out) * max(1.0, fan_out / fan_in)) ** 0.5)


def _match_sharding(updates, params):
    from experiments.grug.fast_track.optimizer import _match_named_sharding_to_params

    return _match_named_sharding_to_params(updates, params)


class LawBallState(NamedTuple):
    base: object
    bound: object  # per-slice cap kappa * |U|_typ (keepdims shape over the slice axes), float32
    projected: object  # per-slice count of steps that left the ball and were projected back, float32


def law_ball_muon(
    *, learning_rate, kappa, momentum=0.95, nesterov=True, steps=5, muon_eps=1e-8, coefficient_type="quintic",
    pre_norm="none",
) -> optax.GradientTransformation:
    """KMA's ``wn_forms.law_ball_muon`` on the recipe's Muon direction. Returns updates (new - old)."""
    direction = _grug_scale_with_muon(
        momentum=momentum, nesterov=nesterov, steps=steps, muon_eps=muon_eps, coefficient_type=coefficient_type,
        pre_norm=pre_norm,
    )
    kappa = float(kappa)

    def init(params):
        def bound(p):
            # Built from the slice norm so it carries the params' sharding; the value is shape-only.
            r0 = jnp.sqrt(jnp.sum(jnp.square(p.astype(jnp.float32)), axis=slice_axes(p), keepdims=True))
            return r0 * 0.0 + jnp.float32(kappa * muon_update_norm(p.shape))

        def zero(p):
            return jnp.sum(jnp.square(p.astype(jnp.float32)), axis=slice_axes(p), keepdims=True) * 0.0

        return LawBallState(direction.init(params), jax.tree.map(bound, params), jax.tree.map(zero, params))

    def update(grads, state, params=None):
        if params is None:
            raise ValueError("law_ball_muon requires params")
        u, base_state = direction.update(grads, state.base, params)
        u = _match_sharding(u, params)

        def ball_step(upd, p, bound):
            step = -learning_rate * upd
            new = p.astype(jnp.float32) + step.astype(jnp.float32)
            norm = jnp.sqrt(jnp.sum(jnp.square(new), axis=slice_axes(p), keepdims=True))
            outside = norm > bound
            projected = (new * (bound / jnp.maximum(norm, 1e-30)) - p.astype(jnp.float32)).astype(step.dtype)
            return jnp.where(outside, projected, step), outside

        def leaf(upd, p, bound):
            return None if upd is None else ball_step(upd, p, bound)[0]

        def count(upd, p, bound, c):
            return c if upd is None else c + ball_step(upd, p, bound)[1].astype(jnp.float32)

        none = lambda x: x is None  # noqa: E731
        updates = jax.tree.map(leaf, u, params, state.bound, is_leaf=none)
        counts = jax.tree.map(count, u, params, state.bound, state.projected, is_leaf=none)
        return _match_sharding(updates, params), LawBallState(base_state, state.bound, counts)

    return optax.GradientTransformation(init, update)


# ---------------------------------------------------------------- logging only (nothing here writes training state)


def family(name: str) -> str:
    """A parameter family: the leaf name with layer indices folded (as speedrun_arm.family_radii)."""
    return re.sub(r"[./](\d+)(?=[./]|$)", "", str(name))


def find_law_ball_states(opt_state):
    leaves = jax.tree_util.tree_leaves(opt_state, is_leaf=lambda x: isinstance(x, LawBallState))
    return [leaf for leaf in leaves if isinstance(leaf, LawBallState)]


def _replicated(x):
    x = x.astype(jnp.float32)
    if jax.sharding.get_abstract_mesh().empty:
        return x
    return jax.sharding.reshard(x, jax.sharding.PartitionSpec(*([None] * x.ndim)))


@jax.jit
def _slice_norms(leaves):
    return [_replicated(jnp.sqrt(jnp.sum(jnp.square(p.astype(jnp.float32)), axis=slice_axes(p), keepdims=True)))
            for p in leaves]  # fmt: skip


@jax.jit
def _gather(leaves):
    return [_replicated(x) for x in leaves]


class HiddenNormLog:
    """Every ``every`` steps: the total Frobenius norm of the Muon-group matrices (``muonh`` / ``kda_beta`` labels and
    their radial variants), for any optimizer; with a law-cap ball also each slice's |W|/cap and cap occupancy (the
    fraction of the updates since the previous read that left the ball and were projected back), by family."""

    HIDDEN_LABELS = ("muonh", "kda_beta", "muonh_radial", "kda_beta_radial")

    def __init__(self, optimizer_config, params):
        from levanter.utils.jax_utils import leaf_key_paths

        names = jax.tree.leaves(leaf_key_paths(params))
        flat = jax.tree_util.tree_flatten_with_path(params)[0]
        if len(names) != len(flat):
            raise ValueError(f"param name/path counts differ: {len(names)} {len(flat)}")
        self.name_of = {jax.tree_util.keystr(path): str(name) for (path, _), name in zip(flat, names, strict=True)}
        labels = {jax.tree_util.keystr(p): lab for p, lab in jax.tree_util.tree_flatten_with_path(
            optimizer_config.create_mask(params))[0]}  # fmt: skip
        self.hidden_keys = [k for k, lab in labels.items() if lab in self.HIDDEN_LABELS]
        self.shape_of = {jax.tree_util.keystr(path): tuple(getattr(x, "shape", ())) for path, x in flat}
        self.label_of = labels
        self.previous: dict[str, np.ndarray] = {}
        self.previous_step: int | None = None
        self._acc: dict = {}

    def measure(self, opt_state, params, step: int) -> dict:
        current = {jax.tree_util.keystr(p): x for p, x in jax.tree_util.tree_flatten_with_path(params)[0]}
        keys = [k for k in self.hidden_keys if k in current]
        norms = jax.device_get(_slice_norms([current[k] for k in keys]))
        norm_of = {k: np.asarray(n, dtype=np.float64).reshape(-1) for k, n in zip(keys, norms, strict=True)}
        total_sq = sum(float(np.sum(n**2)) for n in norm_of.values())
        out = {"hidden/norm_total": math.sqrt(total_sq), "hidden/slices": float(sum(n.size for n in norm_of.values()))}
        fam_sq: dict[str, float] = {}
        for k, n in norm_of.items():
            fam_sq[family(self.name_of.get(k, k))] = fam_sq.get(family(self.name_of.get(k, k)), 0.0) + float(np.sum(n**2))
        for fam, sq in fam_sq.items():
            out[f"hidden/norm/{fam}"] = math.sqrt(sq)
        balls = find_law_ball_states(opt_state)
        if balls:
            bkeys, bounds, counts = [], [], []
            for ball in balls:
                flat_counts = {jax.tree_util.keystr(p): c for p, c in jax.tree_util.tree_flatten_with_path(ball.projected)[0]}
                for path, bound in jax.tree_util.tree_flatten_with_path(ball.bound)[0]:
                    key = jax.tree_util.keystr(path)
                    bkeys.append(key)
                    bounds.append(bound)
                    counts.append(flat_counts[key])
            bounds, counts = jax.device_get((_gather(bounds), _gather(counts)))
            ratios, occ, on_cap, cap_sq = [], [], 0, 0.0
            fam_r: dict[str, list] = {}
            fam_o: dict[str, list] = {}
            span = None if self.previous_step is None else step - self.previous_step
            for key, bound, cnt in zip(bkeys, bounds, counts, strict=True):
                name = self.name_of.get(key, key)
                bound = np.asarray(bound, dtype=np.float64).reshape(-1)
                cnt = np.asarray(cnt, dtype=np.float64).reshape(-1)
                norm = norm_of[key] if key in norm_of else np.asarray(
                    jax.device_get(_slice_norms([current[key]]))[0], dtype=np.float64).reshape(-1)  # fmt: skip
                ratio = norm / np.maximum(bound, 1e-30)
                prev = self.previous.get(key)
                window = (cnt - prev) / span if prev is not None and span else cnt / max(step, 1)
                self.previous[key] = cnt
                ratios.extend(ratio.tolist())
                occ.extend(window.tolist())
                on_cap += int(np.sum(ratio > 0.999))
                cap_sq += float(np.sum(bound**2))
                fam_r.setdefault(family(name), []).extend(ratio.tolist())
                fam_o.setdefault(family(name), []).extend(window.tolist())
                out[f"lawball/cap/{family(name)}"] = float(np.median(bound))
            out["lawball/w_over_cap_mean"] = float(np.mean(ratios))
            out["lawball/w_over_cap_min"] = float(np.min(ratios))
            out["lawball/w_over_cap_max"] = float(np.max(ratios))
            out["lawball/occupancy_mean"] = float(np.mean(occ))
            out["lawball/occupancy_min"] = float(np.min(occ))
            out["lawball/frac_slices_on_cap"] = on_cap / max(len(ratios), 1)
            out["lawball/cap_total"] = math.sqrt(cap_sq)
            for fam, values in fam_r.items():
                out[f"lawball/w_over_cap/{fam}"] = float(np.median(values))
            for fam, values in fam_o.items():
                out[f"lawball/occupancy/{fam}"] = float(np.mean(values))
        out.update(self.step_stats(opt_state))
        out.update(self.alloc_stats(opt_state, step))
        self.previous_step = step
        return out

    def alloc_stats(self, opt_state, step: int) -> dict:
        """Node elra: the angle allocation's per-matrix weight w (last step, and its mean over the window since the
        previous read), rho and signal fraction, per slice and by family (parameter-weighted), with the parameter-
        weighted mean of w (1 by construction) and its range. Empty without ``angle_alloc``."""
        from experiments.grug.fast_track.angle_alloc import find_alloc_states

        out: dict = {}
        for state in find_alloc_states(opt_state):
            fields = ("weight", "weight_sum", "rho", "signal")
            flat = {f: jax.tree_util.tree_flatten_with_path(getattr(state, f))[0] for f in fields}
            keys = [jax.tree_util.keystr(p) for p, x in flat["weight"] if getattr(x, "ndim", 0) > 0]
            if not keys:
                continue
            arrays = [x for f in fields for p, x in flat[f] if jax.tree_util.keystr(p) in keys]
            got = jax.device_get(_gather(arrays + [state.count]))
            n = len(keys)
            count = int(got[-1])
            prev = getattr(self, "_alloc_prev", None) or {}
            span = count - prev.get("count", 0)
            fam_w: dict = {}
            all_w, all_wavg, all_p, all_rho, all_s = [], [], [], [], []
            new_prev = {"count": count}
            for j, key in enumerate(keys):
                w, wsum, rho, sig = (np.asarray(got[f * n + j], np.float64).reshape(-1) for f in range(4))
                name = self.name_of.get(key, key)
                fam = family(name)
                wavg = (wsum - prev.get(key, 0.0)) / max(span, 1)
                new_prev[key] = wsum
                size = self._alloc_size(key)  # every slice of a leaf has the same parameter count
                for i in range(w.size):
                    suffix = name if w.size == 1 else f"{name}/{i}"
                    out[f"hidden/alloc_slice_w/{suffix}"] = float(w[i])
                    out[f"hidden/alloc_slice_wavg/{suffix}"] = float(wavg[i])
                    out[f"hidden/alloc_slice_rho/{suffix}"] = float(rho[i])
                fam_w.setdefault(fam, [0.0, 0.0, 0.0, 0.0])
                fam_w[fam][0] += size * float(np.sum(wavg))
                fam_w[fam][1] += size * w.size
                fam_w[fam][2] += size * float(np.sum(rho))
                fam_w[fam][3] += size * float(np.sum(w))
                all_w.extend(w.tolist())
                all_wavg.extend(wavg.tolist())
                all_rho.extend(rho.tolist())
                all_s.extend(sig.tolist())
                all_p.extend([size] * w.size)
            self._alloc_prev = new_prev
            p = np.asarray(all_p, np.float64) / max(float(np.sum(all_p)), 1.0)
            for fam, (wsum, psum, rsum, wlast) in fam_w.items():
                out[f"hidden/alloc_w/{fam}"] = wsum / psum
                out[f"hidden/alloc_wlast/{fam}"] = wlast / psum
                out[f"hidden/alloc_rho/{fam}"] = rsum / psum
            w_arr, wavg_arr = np.asarray(all_w), np.asarray(all_wavg)
            out["hidden/alloc_w_pmean"] = float(np.sum(p * w_arr))
            out["hidden/alloc_wavg_pmean"] = float(np.sum(p * wavg_arr))
            out["hidden/alloc_w_min"] = float(np.min(w_arr))
            out["hidden/alloc_w_max"] = float(np.max(w_arr))
            out["hidden/alloc_w_pstd"] = float(np.sqrt(np.sum(p * (w_arr - np.sum(p * w_arr)) ** 2)))
            out["hidden/alloc_wavg_pstd"] = float(np.sqrt(np.sum(p * (wavg_arr - np.sum(p * wavg_arr)) ** 2)))
            out["hidden/alloc_frac_at_min"] = float(np.mean(w_arr <= 0.2501))
            out["hidden/alloc_frac_at_max"] = float(np.mean(w_arr >= 3.999))
            out["hidden/alloc_rho_pmean"] = float(np.sum(p * np.asarray(all_rho)))
            out["hidden/alloc_rho_min"] = float(np.min(all_rho))
            out["hidden/alloc_rho_max"] = float(np.max(all_rho))
            out["hidden/alloc_signal_pmean"] = float(np.sum(p * np.asarray(all_s)))
            out["hidden/alloc_count"] = float(count)
        return out

    def _alloc_size(self, key: str) -> int:
        from experiments.grug.fast_track.angle_alloc import slice_sizes

        return slice_sizes(self.shape_of[key])[1]

    def step_stats(self, opt_state) -> dict:
        """Node uhs2: the last step's per-slice statistics of the MuonW/MuonC/UH matrix step (``MuonStepStats``), as
        medians by family and over all slices, and each group's matrix LR and decay coefficient. Empty without them."""
        from experiments.grug.fast_track.unnorm_hyperball import STAT_FIELDS, find_step_stats

        out: dict = {}
        for state in find_step_stats(opt_state):
            keys, trees = None, []
            for name in STAT_FIELDS:
                flat = jax.tree_util.tree_flatten_with_path(getattr(state, name))[0]
                if keys is None:
                    keys = [jax.tree_util.keystr(p) for p, _ in flat]
                trees.append([x for _, x in flat])
            if not keys:
                continue
            got = jax.device_get(_gather([x for tree in trees for x in tree] + [state.eta, state.decay]))
            eta, decay = float(got[-2]), float(got[-1])
            groups = {self.label_of.get(k, "?") for k in keys}
            group = "kda_beta" if groups == {"kda_beta"} else "muonh" if groups == {"muonh"} else "+".join(sorted(groups))
            out[f"muonstep/eta/{group}"] = eta
            out[f"muonstep/decay/{group}"] = decay
            n = len(keys)
            for j, name in enumerate(STAT_FIELDS):
                values = got[j * n:(j + 1) * n]
                for key, v in zip(keys, values, strict=True):
                    arr = np.asarray(v, dtype=np.float64).reshape(-1)
                    fam = family(self.name_of.get(key, key))
                    self._acc.setdefault(name, {}).setdefault(fam, []).extend(arr.tolist())
                    self._acc.setdefault(f"{name}@{group}", {}).setdefault("all", []).extend(arr.tolist())
                    if name == "dir_rel" and eta > 0:
                        dev = float(np.max(np.abs(arr / eta - 1.0)))
                        out[f"muonstep/dir_rel_over_eta_maxdev/{group}"] = max(
                            dev, out.get(f"muonstep/dir_rel_over_eta_maxdev/{group}", 0.0))
        for name, fams in self._acc.items():
            if "@" in name:
                field, group = name.split("@")
                out[f"muonstep/{field}_median/{group}"] = float(np.median(fams["all"]))
                continue
            every = [v for vals in fams.values() for v in vals]
            out[f"muonstep/{name}_median"] = float(np.median(every))
            out[f"muonstep/{name}_mean"] = float(np.mean(every))
            for fam, vals in fams.items():
                out[f"muonstep/{name}/{fam}"] = float(np.median(vals))
        self._acc = {}
        return out


def make_hidden_norm_hook(optimizer_config, every: int):
    """A StateCallbackRunner hook (train.py) logging ``HiddenNormLog`` rows to the tracker. Logging only: any error
    is reported once and the hook stops; training is unaffected."""
    import levanter.tracker

    holder: dict = {}

    def hook(step_info) -> None:
        if holder.get("dead"):
            return
        try:
            params = step_info.state.model
            if "log" not in holder:
                holder["log"] = HiddenNormLog(optimizer_config, params)
            # ``measure`` counts updates done (next_step); the row is logged at the completed step, as other hooks.
            metrics = holder["log"].measure(step_info.state.opt_state, params, int(step_info.next_step))
            levanter.tracker.log(metrics, step=int(step_info.step))
        except Exception as exc:  # noqa: BLE001
            holder["dead"] = True
            print(f"[law_ball] hidden-norm hook failed (logging only, training continues): {exc!r}", flush=True)

    return hook


__all__ = ["LawBallState", "law_ball_muon", "law_kappa_star", "muon_update_norm", "make_hidden_norm_hook"]
