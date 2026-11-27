# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn q0277 (nodes elrs/elrw/elra): each Muon matrix's actual per-step angle and size, from the real parameters.

Every ``every`` steps the hook keeps a copy of the Muon-group matrices (labels ``muonh``, ``kda_beta`` and their radial
variants, for MuonH and MuonC/MuonW alike) and of the head (label ``adamh``, the output head in both optimizers). On
the next step it measures, per slice (one sphere: a 2-D matrix, or one layer / expert of a stacked array, reduced as
``law_ball.slice_axes``),

    angle_t = arccos(<W_t, W_{t+1}> / (|W_t| |W_{t+1}|)) = 2 arcsin(| W_{t+1}/|W_{t+1}| - W_t/|W_t| | / 2)

(the second form, computed here, is the same angle without float32 arccos's loss near 1) and |W_t|. W&B gets the
per-family median and mean angle, the per-family Frobenius norm, and every slice's angle and norm; a small .jsonl row
per measurement goes to ``url`` (``$LOOP_GCS_DIR/keep/angles-<tag>.jsonl``), rewritten every ``flush`` rows and kept
across a resume (rows from before the resume step are reloaded first). Logging only: on any error it reports once
and stops; training is unaffected.
"""

from __future__ import annotations

import json
import math

import jax
import jax.numpy as jnp
import numpy as np

from experiments.grug.fast_track.law_ball import _replicated, family, slice_axes

ANGLE_LABELS = ("muonh", "kda_beta", "muonh_radial", "kda_beta_radial", "adamh")
"""Muon-group matrices, plus the head (adamh: AdamH for MuonH, the AdamW head for MuonW/MuonC)."""


@jax.jit
def _copy(leaves):
    return [jnp.array(x, copy=True) for x in leaves]


@jax.jit
def _angles(before, after):
    """Per slice: (angle in radians, |W_t|), float32, replicated."""
    out = []
    for a, b in zip(before, after, strict=True):
        a32, b32 = a.astype(jnp.float32), b.astype(jnp.float32)
        axes = slice_axes(a32)
        na = jnp.sqrt(jnp.sum(jnp.square(a32), axis=axes, keepdims=True))
        nb = jnp.sqrt(jnp.sum(jnp.square(b32), axis=axes, keepdims=True))
        diff = b32 / jnp.maximum(nb, 1e-30) - a32 / jnp.maximum(na, 1e-30)
        chord = jnp.sqrt(jnp.sum(jnp.square(diff), axis=axes, keepdims=True))
        angle = 2.0 * jnp.arcsin(jnp.clip(chord / 2.0, 0.0, 1.0))
        out.append((_replicated(angle), _replicated(na)))
    return out


@jax.jit
def step_geometry(before, after):
    """Per-sphere parameter displacement and mean output-row norm before the step."""
    out = []
    for a, b in zip(before, after, strict=True):
        a32, b32 = a.astype(jnp.float32), b.astype(jnp.float32)
        axes = slice_axes(a32)
        norm = jnp.sqrt(jnp.sum(a32 * a32, axis=axes, keepdims=True))
        unit = a32 / jnp.maximum(norm, 1e-30)
        delta = b32 - a32
        radial = jnp.sum(delta * unit, axis=axes, keepdims=True)
        tangent = delta - radial * unit
        tangent_norm = jnp.sqrt(jnp.sum(tangent * tangent, axis=axes, keepdims=True))
        # Weight layout is [..., input, output]: reduce input to get output-row norms.
        row_norm = jnp.sqrt(jnp.sum(a32 * a32, axis=-2))
        row_axes = tuple(range(row_norm.ndim)) if a32.ndim == 2 else tuple(range(1, row_norm.ndim))
        mean_row_norm = jnp.mean(row_norm, axis=row_axes, keepdims=True)
        out.append(tuple(_replicated(x) for x in (mean_row_norm, tangent_norm, radial)))
    return out


def slice_angles_numpy(before: np.ndarray, after: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reference (float64 arccos form) for the tests."""
    axes = (0, 1) if before.ndim == 2 else tuple(range(1, before.ndim))
    a, b = before.astype(np.float64), after.astype(np.float64)
    na = np.sqrt(np.sum(a * a, axis=axes))
    nb = np.sqrt(np.sum(b * b, axis=axes))
    cos = np.sum(a * b, axis=axes) / (na * nb)
    return np.arccos(np.clip(cos, -1.0, 1.0)).reshape(-1), na.reshape(-1)


class AngleLog:
    def __init__(self, optimizer_config, params, url: str | None, flush: int = 10):
        from levanter.utils.jax_utils import leaf_key_paths

        names = jax.tree.leaves(leaf_key_paths(params))
        flat = jax.tree_util.tree_flatten_with_path(params)[0]
        if len(names) != len(flat):
            raise ValueError(f"param name/path counts differ: {len(names)} {len(flat)}")
        name_of = {jax.tree_util.keystr(path): str(name) for (path, _), name in zip(flat, names, strict=True)}
        labels = {jax.tree_util.keystr(p): lab for p, lab in jax.tree_util.tree_flatten_with_path(
            optimizer_config.create_mask(params))[0]}  # fmt: skip
        self.keys = [k for k, lab in labels.items() if lab in ANGLE_LABELS]
        self.name_of = {k: name_of.get(k, k) for k in self.keys}
        self.label_of = {k: labels[k] for k in self.keys}
        self.snapshot: list | None = None
        self.snapshot_step: int | None = None
        # ``url`` may name several copies, comma-separated (the run's own keep/ store and a mirror the read can reach)
        self.urls = [u for u in (url or "").split(",") if u]
        self.url, self.flush = (self.urls[0] if self.urls else None), max(int(flush), 1)
        self.rows: list[dict] = []
        self.loaded = False

    def _leaves(self, params) -> list:
        current = {jax.tree_util.keystr(p): x for p, x in jax.tree_util.tree_flatten_with_path(params)[0]}
        return [current[k] for k in self.keys]

    def take(self, params, step: int) -> None:
        """Keep W_step (the parameters after ``step`` updates)."""
        self.snapshot, self.snapshot_step = _copy(self._leaves(params)), step

    def measure(self, params, step: int) -> dict:
        """Angle between the kept W_{step-1} and W_step, per slice; returns the W&B row and keeps a .jsonl row."""
        current = self._leaves(params)
        pairs = jax.device_get(_angles(self.snapshot, current))
        geometry = jax.device_get(step_geometry(self.snapshot, current))
        self.snapshot = None
        out: dict = {}
        row: dict = {"step": step - 1, "slices": {}}
        fam_angles: dict[str, list] = {}
        geometry_families: dict[str, list] = {}
        fam_sq: dict[str, float] = {}
        for k, (angle, norm), geom in zip(self.keys, pairs, geometry, strict=True):
            name = self.name_of[k]
            angle, norm = np.asarray(angle, np.float64).reshape(-1), np.asarray(norm, np.float64).reshape(-1)
            fam = family(name)
            fam_angles.setdefault(fam, []).extend(angle.tolist())
            fam_sq[fam] = fam_sq.get(fam, 0.0) + float(np.sum(norm**2))
            row["slices"][name] = {"angle": [float(a) for a in angle], "norm": [float(n) for n in norm],
                                   "label": self.label_of[k]}  # fmt: skip
            for metric, values in zip(("weight_row_norm", "update_tangent_norm", "radial_update"), geom, strict=True):
                values = np.asarray(values, np.float64).reshape(-1).tolist()
                row["slices"][name][metric] = values
                geometry_families.setdefault(f"geometry/{metric}/{fam}", []).extend(values)
            for i, (a, n) in enumerate(zip(angle, norm, strict=True)):
                suffix = name if angle.size == 1 else f"{name}/{i}"
                out[f"angle/slice/{suffix}"] = float(a)
                out[f"wnorm/slice/{suffix}"] = float(n)
        out.update({key: float(np.mean(vals)) for key, vals in geometry_families.items()})
        for fam, vals in fam_angles.items():
            out[f"angle/{fam}_median"] = float(np.median(vals))
            out[f"angle/{fam}_mean"] = float(np.mean(vals))
            out[f"wnorm/{fam}"] = math.sqrt(fam_sq[fam])
        hidden = [a for k in self.keys if self.label_of[k] != "adamh" for a in row["slices"][self.name_of[k]]["angle"]]
        if hidden:
            out["angle/hidden_median"] = float(np.median(hidden))
        self.rows.append(row)
        if self.url and len(self.rows) % self.flush == 0:
            self.write()
        return out

    def load_previous(self, before_step: int) -> None:
        """After a resume: keep the stored rows measured before ``before_step``."""
        self.loaded = True
        if not self.url:
            return
        import fsspec

        for url in self.urls:
            try:
                with fsspec.open(url, "r") as f:
                    old = [json.loads(line) for line in f if line.strip()]
                self.rows = [r for r in old if r.get("step", 0) < before_step] + self.rows
                return
            except FileNotFoundError:
                continue
            except Exception as exc:  # noqa: BLE001
                print(f"[angle_log] could not reload {url}: {exc!r}", flush=True)

    def write(self) -> None:
        if not self.url or jax.process_index() != 0:
            return
        import fsspec

        text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in self.rows)
        for url in self.urls:
            try:
                with fsspec.open(url, "w") as f:
                    f.write(text)
            except Exception as exc:  # noqa: BLE001
                print(f"[angle_log] could not write {url}: {exc!r}", flush=True)


def make_angle_hook(optimizer_config, every: int, url: str | None, total: int | None = None, flush: int = 10):
    """A StateCallbackRunner hook (add with ``every=1``): keeps W at steps that are multiples of ``every`` and logs
    the angle to the next step; the .jsonl is rewritten every ``flush`` rows (100 steps) and after the run's last measurement
    (``total`` = the stop step). Logging only; any error is reported once and the hook stops."""
    import levanter.tracker

    holder: dict = {}

    def hook(step_info) -> None:
        if holder.get("dead"):
            return
        try:
            params = step_info.state.model
            done = int(step_info.next_step)  # updates applied so far
            if "log" not in holder:
                holder["log"] = AngleLog(optimizer_config, params, url, flush)
            log = holder["log"]
            if not log.loaded:
                log.load_previous(done)
            if log.snapshot is not None and log.snapshot_step == done - 1:
                metrics = log.measure(params, done)
                levanter.tracker.log(metrics, step=int(step_info.step))
                if total is not None and done + every > total:
                    log.write()
            if done % every == 0:
                log.take(params, done)
        except Exception as exc:  # noqa: BLE001
            holder["dead"] = True
            print(f"[angle_log] angle hook failed (logging only, training continues): {exc!r}", flush=True)

    return hook


__all__ = ["AngleLog", "make_angle_hook", "slice_angles_numpy", "ANGLE_LABELS"]
