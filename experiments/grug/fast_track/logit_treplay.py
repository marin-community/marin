# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node tr0 (t0407): a prescribed logit-temperature path on the model's log-temperature leaf s
(``logit_log_temp``; logits z = exp(s) (h @ W_head)). The leaf is not learned: after the whole group transform this
wrapper replaces s's update so that s follows a per-step target read from a path file.

Modes (``GrugMoeMuonHConfig.logit_treplay``):
  open   s_t = path[t]: an open-loop multiplier m(t) = exp(path[t]) on the head output. tr0 sets
         path[t] = ln E_bar(t) - ln E_ctrl(t) from the same seed's logged effective logit scales.
  track  s_{t+1} = path[t+1] - ln |W_head,t+1|_F - ln |g_t+1|_2, with W_head,t+1 = W_head,t + u and g likewise from
         this same update, so the run's own effective logit scale E = exp(s) |W_head| |g| equals exp(path[t]) at every
         step whatever the head and the final-norm gain do (closed loop). tr0 sets path = ln E_bar(t).

The update at optimizer count c (0-based) produces the parameters of step c + 1, so it targets path[c + 1]. path[0]
is the leaf's initial value and must be 0 in ``open`` mode (s starts at 0: step 0 is the s-free model exactly). With
an all-zero path in ``open`` mode s stays exactly 0 and every other leaf's update is the inner one, bitwise.
"""

from __future__ import annotations

import json
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

TREPLAY_MODES = ("open", "track")


class LogitTreplayState(NamedTuple):
    count: jax.Array
    inner: optax.OptState


def load_path(url: str, num_steps: int, mode: str) -> np.ndarray:
    """The per-step target (length ``num_steps + 1``) of a tr0 path file (``tr0.build_path``'s JSON)."""
    if "://" in url:
        from rigging.filesystem.storage_path import StoragePath

        data = json.loads(StoragePath(url).read_bytes())
    else:
        with open(url) as f:
            data = json.load(f)
    if data.get("mode") != mode:
        raise ValueError(f"treplay path {url} is for mode {data.get('mode')!r}, this run is {mode!r}")
    path = np.asarray(data["ln_path"], np.float64)
    if path.shape != (num_steps + 1,) or not np.all(np.isfinite(path)):
        raise ValueError(f"treplay path {url}: shape {path.shape}, this run needs ({num_steps + 1},) finite values")
    if mode == "open" and path[0] != 0.0:
        raise ValueError(f"treplay path {url}: an open path must start at 0 (s starts at 0), got {path[0]}")
    return path.astype(np.float32)


def _norm(x: jax.Array) -> jax.Array:
    x = x.astype(jnp.float32)
    return jnp.sqrt(jnp.sum(x * x))


def logit_treplay(inner: optax.GradientTransformation, mode: str, path: np.ndarray) -> optax.GradientTransformation:
    if mode not in TREPLAY_MODES:
        raise ValueError(f"logit_treplay mode must be one of {TREPLAY_MODES}, got {mode!r}")
    last = int(path.shape[0]) - 1
    targets = np.asarray(path, np.float32)

    def init_fn(params):
        if getattr(params, "logit_log_temp", None) is None:
            raise ValueError("logit_treplay needs the model's logit_log_temp leaf (learned_logit_temp=true)")
        return LogitTreplayState(count=jnp.zeros((), jnp.int32), inner=inner.init(params))

    def update_fn(updates, state, params=None):
        if params is None:
            raise ValueError("logit_treplay needs params")
        new_updates, inner_state = inner.update(updates, state.inner, params)
        target = jnp.asarray(targets)[jnp.minimum(state.count + 1, last)]
        s = params.logit_log_temp
        if mode == "track":
            head = params.output_proj + new_updates.output_proj
            gain = params.final_norm.weight + new_updates.final_norm.weight
            target = target - jnp.log(_norm(head)) - jnp.log(_norm(gain))
        s_update = (target - s.astype(jnp.float32)).astype(s.dtype)
        new_updates = eqx.tree_at(lambda u: u.logit_log_temp, new_updates, s_update)
        return new_updates, LogitTreplayState(count=state.count + 1, inner=inner_state)

    return optax.GradientTransformation(init_fn, update_fn)
