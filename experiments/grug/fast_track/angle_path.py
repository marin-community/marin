# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node htx (t0424, the HyperTransfer test): log the exact per-step, per-slice angle of one run and replay
it into another.

Wraps the recipe's whole group transform (as ``angle_alloc`` / ``elr_clg``) and acts on the Muon matrices only
(``PATH_LABELS``; head and Adam groups pass through untouched). A "slice" is one sphere: a 2-D leaf, or one layer /
expert of a stacked leaf (``angle_alloc.sphere_axes``). At update k (1-based; ``params`` = W after k - 1 updates) the
inner transform gives each slice's parameter delta u, with

    r = |W|,  phat = W / r,  a = <u, phat>,  u_t = u - a phat,  y = |u_t|,  e = u_t / y
    theta = atan2(y, r + a)          the exact geometric angle between W and W + u

(decay moves only a; it changes theta only through the denominator, as it does in the real update.)

Modes:
  ``log``     read-only (the inner updates are returned as the same objects, so training is bitwise the control's).
              theta of every slice is kept per update in the optimizer state, so a resumed run keeps the whole path
              exactly (a checkpoint restores it), and the hook writes it as an .npz the replay reads.
  ``replay``  the sphere carrier (MuonH / radial MuonH): every slice's step is rotated along its own great circle to
              the SOURCE run's logged theta for that slice and update, with the radius change of the inner step kept
              (radial MuonH's learned log-radius; zero on frozen-radius slices):

                  r' = |W + u| = sqrt((r + a)^2 + y^2),   W'' = r' (cos(phi) phat + sin(phi) e),   phi = theta_src[k, i]

              written without float32 cancellation (``angle_alloc.rotate_step``'s form). The step's direction in
              the tangent plane (e) is the run's own. A slice with no tangent step (y <= 1e-6 r: the lr = 0 first
              update) keeps its inner delta and is counted as ``nodir``.

History (float32, ``(len(FIELDS), num_steps, n_slices)``): ``angle`` = theta of the applied delta (log: the inner
one; replay: recomputed from the rotated delta, an independent check of the rotation), ``inner_angle`` = theta of the
inner (unreplayed) delta, ``radial`` = (|W + u_applied| - r) / r. Slices are ordered as the parameter tree flattens,
each leaf's slices in index order (``slice_layout``); the replay matches source and target slices by key path and
index, and refuses any mismatch.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.grug.fast_track.angle_path_io import FIELDS, PATH_LABELS, PATH_MODES, read_source, write_npz

NODIR = 1e-6
_TINY = 1e-30


class AnglePathState(NamedTuple):
    inner: object
    count: jax.Array
    nodir: jax.Array  # replay: updates x slices with no tangent direction (kept inner delta)
    hist: jax.Array  # (len(FIELDS), num_steps, n_slices) float32


def sphere_axes(x) -> tuple[int, ...]:
    return (0, 1) if x.ndim == 2 else tuple(range(1, x.ndim))


def n_slices(shape) -> int:
    return 1 if len(shape) == 2 else int(shape[0])


def slice_layout(params, labels) -> list[tuple[str, int]]:
    """[(key path string, slices)] of the Muon-labelled leaves, in tree-flatten order."""
    flat, treedef = jax.tree_util.tree_flatten_with_path(params)
    flat_l = treedef.flatten_up_to(labels)
    return [(jax.tree_util.keystr(path), n_slices(x.shape)) for (path, x), lab in zip(flat, flat_l, strict=True)
            if lab in PATH_LABELS]  # fmt: skip


def _theta(q) -> jax.Array:
    return jnp.arctan2(q["y"], q["r"] + q["a"])


def _radial_ratio(q) -> jax.Array:
    r, a, y = q["r"], q["a"], q["y"]
    r_new = jnp.sqrt(jnp.square(r + a) + y * y)
    return (2.0 * r * a + a * a + y * y) / jnp.maximum((r_new + r) * r, _TINY)


def rotate_to(p, u, phi, q):
    """``u`` at ``p`` rotated to angle ``phi`` per slice along its own great circle, radius change kept."""
    from experiments.grug.fast_track.optimizer import _pin_sharding

    r, a, phat, e, y = q["r"], q["a"], q["phat"], q["e"], q["y"]
    x = r + a
    r_new = jnp.sqrt(x * x + y * y)
    radial = (2.0 * r * a + a * a + y * y) / jnp.maximum(r_new + r, _TINY) - 2.0 * r_new * jnp.square(jnp.sin(0.5 * phi))
    tangent = r_new * jnp.sin(phi)
    return _pin_sharding((radial * phat + tangent * e).astype(u.dtype), p)


def angle_path(
    inner: optax.GradientTransformation, label_fn, mode: str, num_steps: int, source: dict | None = None
) -> optax.GradientTransformation:
    """``inner`` (the whole group transform) with the Muon slices' angles logged (``log``) or replayed from
    ``source`` (``replay``: ``angle_path_io.read_source``'s dict, key path -> (num_steps, slices) angles)."""
    if mode not in PATH_MODES:
        raise ValueError(f"angle_path mode must be one of {PATH_MODES}, got {mode!r}")
    if (mode == "replay") != (source is not None):
        raise ValueError("angle_path: a source table goes with mode 'replay' only, and that mode needs one")
    if num_steps < 1:
        raise ValueError("angle_path needs the run's step count")

    def init(params):
        n = sum(k for _, k in slice_layout(params, label_fn(params)))
        return AnglePathState(inner.init(params), jnp.zeros([], jnp.int32), jnp.zeros([], jnp.int32),
                              jnp.zeros((len(FIELDS), num_steps, n), jnp.float32))  # fmt: skip

    def update(grads, state, params=None):
        from experiments.grug.fast_track.angle_alloc import tangent_parts
        from experiments.grug.fast_track.law_ball import _replicated

        if params is None:
            raise ValueError("angle_path requires params")
        updates, inner_state = inner.update(grads, state.inner, params)
        labels = label_fn(params)
        count = optax.safe_increment(state.count)
        flat, treedef = jax.tree_util.tree_flatten_with_path(params)
        flat_p = [x for _, x in flat]
        keys = [jax.tree_util.keystr(path) for path, _ in flat]
        flat_u = treedef.flatten_up_to(updates)
        flat_l = treedef.flatten_up_to(labels)
        idx = [i for i, lab in enumerate(flat_l) if lab in PATH_LABELS]
        if any(flat_u[i] is None for i in idx):
            raise ValueError("angle_path: a Muon-labelled leaf has no update")
        if not idx:
            return updates, state._replace(inner=inner_state, count=count)
        k = jnp.minimum(count - 1, num_steps - 1)
        if source is not None:
            want = {key: n_slices(flat_p[i].shape) for key, i in ((keys[i], i) for i in idx)}
            have = {key: int(v.shape[1]) for key, v in source.items()}
            if want != have:
                missing = sorted(set(want) ^ set(have))[:6]
                raise ValueError(f"angle_path replay: source slices differ from this model's ({missing}; "
                                 f"{sum(want.values())} vs {sum(have.values())} slices)")  # fmt: skip
        out_u = list(flat_u)
        rows: dict[str, list] = {f: [] for f in FIELDS}
        nodir = jnp.zeros([], jnp.int32)
        for i in idx:
            p, u = flat_p[i], flat_u[i]
            q = tangent_parts(p, u)
            theta = _theta(q)
            if source is None:
                applied, radial = theta, _radial_ratio(q)
            else:
                target = jnp.asarray(source[keys[i]])[k].reshape(theta.shape)
                no = q["y"] <= NODIR * q["r"]
                phi = jnp.where(no, theta, target)
                out_u[i] = jnp.where(no, u, rotate_to(p, u, phi, q))
                q2 = tangent_parts(p, out_u[i])
                applied, radial = _theta(q2), _radial_ratio(q2)
                nodir = nodir + jnp.sum(no.astype(jnp.int32))
            rows["angle"].append(_replicated(applied).reshape(-1))
            rows["inner_angle"].append(_replicated(theta).reshape(-1))
            rows["radial"].append(_replicated(radial).reshape(-1))
        row = jnp.stack([jnp.concatenate(rows[f]) for f in FIELDS])
        hist = state.hist.at[:, k, :].set(row)
        out = updates if source is None else jax.tree_util.tree_unflatten(treedef, out_u)
        return out, AnglePathState(inner_state, count, state.nodir + nodir, hist)

    return optax.GradientTransformation(init, update)


def find_path_states(opt_state):
    leaves = jax.tree_util.tree_leaves(opt_state, is_leaf=lambda x: isinstance(x, AnglePathState))
    return [leaf for leaf in leaves if isinstance(leaf, AnglePathState)]


def history_arrays(state: AnglePathState, layout: list[tuple[str, int]], names: list[str], mode: str,
                   source_url: str | None, got=None) -> dict:
    """The run's history as the arrays ``angle_path_io.write_npz`` stores (rows past ``count`` are zero).
    ``got``: (hist, count, nodir) already on the host."""
    got = jax.device_get((state.hist, state.count, state.nodir)) if got is None else got
    hist, count = np.asarray(got[0], np.float32), int(got[1])
    if sum(n for _, n in layout) != hist.shape[2]:
        raise ValueError(f"angle_path: layout has {sum(n for _, n in layout)} slices, history {hist.shape[2]}")
    out = {f: hist[j] for j, f in enumerate(FIELDS)}
    out.update(mode=np.asarray(mode), count=np.asarray(count, np.int64), nodir=np.asarray(int(got[2]), np.int64),
               keys=np.asarray([k for k, _ in layout]), nslices=np.asarray([n for _, n in layout], np.int64),
               names=np.asarray(names), source=np.asarray(source_url or ""))  # fmt: skip
    return out


def make_path_hook(optimizer_config, url: str | None, total: int | None, every: int = 10, write_every: int = 300):
    """A StateCallbackRunner hook (add with ``every=1``): every ``every`` updates logs the last row's medians
    (``angle_path/*``) to the tracker; every ``write_every`` updates and at the stop step writes the whole history
    to each URL in ``url`` (comma-separated). Logging only; any error is reported once and the hook stops."""
    import levanter.tracker
    from levanter.utils.jax_utils import leaf_key_paths

    holder: dict = {}
    urls = [u for u in (url or "").split(",") if u]
    mode = optimizer_config.angle_path

    def hook(step_info) -> None:
        if holder.get("dead"):
            return
        try:
            done = int(step_info.next_step)
            last = total is not None and done >= total
            if done % every and not last and done % write_every:
                return
            states = find_path_states(step_info.state.opt_state)
            if not states:
                return
            st = states[0]
            if "layout" not in holder:
                model = step_info.state.model
                labels = optimizer_config.create_mask(model)
                holder["layout"] = slice_layout(model, labels)
                flat = jax.tree_util.tree_flatten_with_path(model)[0]
                names = jax.tree.leaves(leaf_key_paths(model))  # as angle_log: the same readable names
                if len(names) != len(flat):
                    raise ValueError(f"param name/path counts differ: {len(names)} {len(flat)}")
                name_of = {jax.tree_util.keystr(p): str(nm) for (p, _), nm in zip(flat, names, strict=True)}
                holder["names"] = [name_of[k] for k, _ in holder["layout"]]
            got = jax.device_get((st.hist, st.count, st.nodir))  # the whole history (a few MB), as clg's hook
            count = int(got[1])
            if count < 1:
                return
            if urls and (last or done % write_every == 0) and holder.get("written") != done:
                holder["written"] = done
                src = getattr(optimizer_config, "angle_path_source", None)
                write_npz(urls, history_arrays(st, holder["layout"], holder["names"], mode, src, got))
            if done % every == 0 or last:
                try:
                    row = np.asarray(got[0][:, min(count, got[0].shape[1]) - 1, :], np.float64)
                    metrics = {f"angle_path/{f}_median": float(np.median(row[j])) for j, f in enumerate(FIELDS)}
                    ratio = row[0] / np.maximum(row[1], _TINY)
                    metrics["angle_path/applied_over_inner_median"] = float(np.median(ratio))
                    metrics["angle_path/nodir"] = float(int(got[2]))
                    levanter.tracker.log(metrics, step=int(step_info.step))
                except Exception as exc:  # noqa: BLE001
                    print(f"[angle_path] tracker row failed (file writes continue): {exc!r}", flush=True)
        except Exception as exc:  # noqa: BLE001
            holder["dead"] = True
            print(f"[angle_path] hook failed (logging only, training continues): {exc!r}", flush=True)

    return hook


def load_source(url: str, num_steps: int) -> dict:
    """key path -> (num_steps, slices) float32 angles of a finished ``log`` run (``angle_path_io.read_source``)."""
    table = read_source(url, num_steps)
    for key, v in table.items():
        if not np.all(np.isfinite(v)) or np.any(v < 0) or np.any(v > math.pi):
            raise ValueError(f"angle_path source {url}: non-finite or out-of-range angles in {key}")
    return table


__all__ = ["AnglePathState", "angle_path", "find_path_states", "history_arrays", "load_source", "make_path_hook",
           "rotate_to", "slice_layout"]
