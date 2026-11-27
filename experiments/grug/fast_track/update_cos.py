# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node sto (t0535): the alignment of consecutive updates, c-bar, measured from the real parameters.

Every ``every`` steps the hook keeps the Muon-group matrices (and the head) after update t (W_t), then after update
t+1 (W_{t+1}), and after update t+2 measures, per slice (one sphere: a 2-D matrix, or one layer / expert of a stacked
array, as ``law_ball.slice_axes``), the cosine between the two consecutive direction steps

    d_1 = W_{t+1}/|W_{t+1}| - W_t/|W_t|,    d_2 = W_{t+2}/|W_{t+2}| - W_{t+1}/|W_{t+1}|,    cos = <d_1, d_2> / (|d_1| |d_2|).

On the sphere these are the two consecutive Muon steps (their tangent parts; the radial part of a chord is a fraction
angle/2 ~ 1e-3 of it), and normalising first removes any change of the radius, so the same number is read for every
carrier. W&B gets ``cbar/hidden`` (mean over every Muon-group slice), ``cbar/hidden_median``, ``cbar/<family>``
(per-family mean), ``cbar/head`` (the head, label adamh, reported apart) and ``cbar/step_angle_hidden`` (mean angle of
d_1, for reference). Logging only: on any error it reports once and stops; training is unaffected.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from experiments.grug.fast_track.angle_log import ANGLE_LABELS, _copy
from experiments.grug.fast_track.law_ball import _replicated, family, slice_axes

HEAD_LABEL = "adamh"


@jax.jit
def _cosines(w0, w1, w2):
    """Per slice: (cos(d_1, d_2), |d_1|), float32, replicated."""
    out = []
    for a, b, c in zip(w0, w1, w2, strict=True):
        a32, b32, c32 = a.astype(jnp.float32), b.astype(jnp.float32), c.astype(jnp.float32)
        axes = slice_axes(a32)

        def unit(x):
            return x / jnp.maximum(jnp.sqrt(jnp.sum(jnp.square(x), axis=axes, keepdims=True)), 1e-30)

        ua, ub, uc = unit(a32), unit(b32), unit(c32)
        d1, d2 = ub - ua, uc - ub
        n1 = jnp.sqrt(jnp.sum(jnp.square(d1), axis=axes, keepdims=True))
        n2 = jnp.sqrt(jnp.sum(jnp.square(d2), axis=axes, keepdims=True))
        cos = jnp.sum(d1 * d2, axis=axes, keepdims=True) / jnp.maximum(n1 * n2, 1e-30)
        out.append((_replicated(cos), _replicated(n1)))
    return out


def slice_cosines_numpy(w0: np.ndarray, w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    """Reference (float64) for the tests: per-slice cosine of the consecutive direction steps."""
    axes = (0, 1) if w0.ndim == 2 else tuple(range(1, w0.ndim))

    def unit(x):
        x = x.astype(np.float64)
        return x / np.sqrt(np.sum(x * x, axis=axes, keepdims=True))

    d1, d2 = unit(w1) - unit(w0), unit(w2) - unit(w1)
    dot = np.sum(d1 * d2, axis=axes)
    return (dot / np.sqrt(np.sum(d1 * d1, axis=axes) * np.sum(d2 * d2, axis=axes))).reshape(-1)


def summarize(names: list[str], labels: list[str], cosines: list, step_norms: list) -> dict:
    """The W&B row from per-leaf slice cosines (numpy-only, shared with the tests)."""
    out: dict = {}
    fam_vals: dict[str, list] = {}
    hidden, hidden_steps, head = [], [], []
    for name, label, cos, n1 in zip(names, labels, cosines, step_norms, strict=True):
        cos = np.asarray(cos, np.float64).reshape(-1)
        n1 = np.asarray(n1, np.float64).reshape(-1)
        if label == HEAD_LABEL:
            head.extend(cos.tolist())
            continue
        hidden.extend(cos.tolist())
        hidden_steps.extend((2.0 * np.arcsin(np.clip(n1 / 2.0, 0.0, 1.0))).tolist())
        fam_vals.setdefault(family(name), []).extend(cos.tolist())
    if hidden:
        out["cbar/hidden"] = float(np.mean(hidden))
        out["cbar/hidden_median"] = float(np.median(hidden))
        out["cbar/hidden_min"] = float(np.min(hidden))
        out["cbar/step_angle_hidden"] = float(np.mean(hidden_steps))
    if head:
        out["cbar/head"] = float(np.mean(head))
    for fam, vals in fam_vals.items():
        out[f"cbar/fam/{fam}"] = float(np.mean(vals))
    return out


class UpdateCos:
    def __init__(self, optimizer_config, params):
        from levanter.utils.jax_utils import leaf_key_paths

        names = jax.tree.leaves(leaf_key_paths(params))
        flat = jax.tree_util.tree_flatten_with_path(params)[0]
        if len(names) != len(flat):
            raise ValueError(f"param name/path counts differ: {len(names)} {len(flat)}")
        name_of = {jax.tree_util.keystr(path): str(name) for (path, _), name in zip(flat, names, strict=True)}
        labels = {jax.tree_util.keystr(p): lab for p, lab in jax.tree_util.tree_flatten_with_path(
            optimizer_config.create_mask(params))[0]}  # fmt: skip
        self.keys = [k for k, lab in labels.items() if lab in ANGLE_LABELS]
        if not any(labels[k] != HEAD_LABEL for k in self.keys):
            raise ValueError("update_cos: no Muon-group matrices found")
        self.names = [name_of.get(k, k) for k in self.keys]
        self.labels = [labels[k] for k in self.keys]
        self.kept: list = []  # [(step, leaves)]

    def leaves(self, params) -> list:
        current = {jax.tree_util.keystr(p): x for p, x in jax.tree_util.tree_flatten_with_path(params)[0]}
        return [current[k] for k in self.keys]

    def observe(self, params, done: int, every: int) -> dict | None:
        """``done`` = updates applied so far. Keeps W at multiples of ``every`` and the next step; measures at +2."""
        if done % every == 0:
            self.kept = [(done, _copy(self.leaves(params)))]
            return None
        if len(self.kept) == 1 and self.kept[0][0] == done - 1:
            self.kept.append((done, _copy(self.leaves(params))))
            return None
        if len(self.kept) == 2 and self.kept[1][0] == done - 1:
            res = jax.device_get(_cosines(self.kept[0][1], self.kept[1][1], self.leaves(params)))
            self.kept = []
            return summarize(self.names, self.labels, [r[0] for r in res], [r[1] for r in res])
        self.kept = []  # a gap (resume): start again at the next multiple of ``every``
        return None


def make_update_cos_hook(optimizer_config, every: int):
    """A StateCallbackRunner hook (add with ``every=1``): c-bar of updates (t+1, t+2) for t a multiple of ``every``,
    logged at the step of update t+2. Logging only; any error is reported once and the hook stops."""
    import levanter.tracker

    holder: dict = {}

    def hook(step_info) -> None:
        if holder.get("dead"):
            return
        try:
            params = step_info.state.model
            done = int(step_info.next_step)
            if "log" not in holder:
                holder["log"] = UpdateCos(optimizer_config, params)
            row = holder["log"].observe(params, done, every)
            if row is not None:
                levanter.tracker.log(row, step=int(step_info.step))
        except Exception as exc:  # noqa: BLE001
            holder["dead"] = True
            print(f"[update_cos] c-bar hook failed (logging only, training continues): {exc!r}", flush=True)

    return hook


__all__ = ["UpdateCos", "make_update_cos_hook", "slice_cosines_numpy", "summarize"]
