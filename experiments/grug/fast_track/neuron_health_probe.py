# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Dead and always-on neurons of an mvb-d2048 (#13705) checkpoint's ReLU^2 experts.

Runs the checkpoint dropless over ``--sequences`` packed training sequences and accumulates, per MoE layer:

- routed experts ``[L, E, I]``: how many routed tokens give each hidden unit a positive pre-activation (``fire``),
  the sum of its ReLU^2 activation (``act``) and its largest pre-activation (``max_pre``), with each expert's routed
  token count (``tokens [L, E]``);
- shared experts ``[L, J]``: the same over every token.

Also each unit's weight norms in float32: its input column of ``w_up`` (``up_norm``) and its output row of ``w_down``
(``down_norm``), routed ``[L, E, I]`` and shared ``[L, J]``.

A unit is dead if its ``max_pre`` stays at or below zero on every token it saw (ReLU^2 gives it no gradient) or if
either weight norm is below ``ZERO_NORM`` of its layer's median (it reads or writes nothing). On the host it prints
per-layer counts of dead, rare (firing on under ``RARE`` of its tokens) and always-on (over ``ALWAYS``) units, and of
experts that received no tokens. Uploads the arrays as a W&B artifact.

    python -m experiments.grug.fast_track.neuron_health_probe --checkpoint <ckpt dir> --artifact <name>
"""

import argparse
import dataclasses
import logging
import os
import tempfile

import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
import numpy as np
import wandb
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import compact_grug_mesh
from rigging.secrets import require_secret

from experiments.grug.fast_track import model as grug_model
from experiments.grug.fast_track.activation_probe import BATCH_AXES, MP_POLICY, packed_sequences, restore
from experiments.grug.fast_track.attn_res_embed_probe import model_config
from experiments.grug.fast_track.model import (
    ROUTED_INPUT_KEY,
    ROUTING_SELECTED_KEY,
    SHARED_PRE_KEY,
    SharedExpertPlacement,
    Transformer,
)
from experiments.grug.fast_track.train import _cast_to_compute

logger = logging.getLogger(__name__)

RARE = 1e-3
ZERO_NORM = 0.01
ALWAYS = 0.999
MIN_TOKENS = 1000
CAPACITY_FACTOR = 8


def routed_sums(x: jax.Array, sel: jax.Array, w_up: jax.Array) -> dict[str, jax.Array]:
    """Per-unit sums for one layer: ``x [T, R]`` routed inputs, ``sel [T, K]`` experts (< 0: none) and
    ``w_up [E, R, I]``.

    Each expert's routed rows go into a fixed ``[E, C, R]`` buffer, ``C = CAPACITY_FACTOR x T K / E`` (a dense
    ``ragged_dot`` would expand to every expert); rows past an expert's capacity are skipped and counted
    (``overflow``), and ``tokens`` counts only the rows evaluated."""
    num_experts = w_up.shape[0]
    t, k = sel.shape
    capacity = max(1, CAPACITY_FACTOR * t * k // num_experts)
    flat = sel.reshape(-1)
    ids = jnp.where(flat < 0, num_experts, flat)
    order = jnp.argsort(ids)
    sorted_ids = ids[order]
    counts = jnp.bincount(ids, length=num_experts + 1)
    starts = jnp.cumsum(counts) - counts
    pos = jnp.arange(ids.shape[0]) - starts[sorted_ids]
    keep = (sorted_ids < num_experts) & (pos < capacity)
    row_e = jnp.where(keep, sorted_ids, num_experts)  # out of bounds: dropped
    buf = (
        jnp.zeros((num_experts, capacity, x.shape[-1]), x.dtype)
        .at[row_e, jnp.where(keep, pos, 0)]
        .set(x[order // k], mode="drop")
    )
    group_sizes = counts[:num_experts]
    evaluated = jnp.minimum(group_sizes, capacity)
    valid = (jnp.arange(capacity)[None, :] < evaluated[:, None])[..., None]  # [E, C, 1]
    pre = jnp.einsum("ecr,eri->eci", buf, w_up, preferred_element_type=jnp.float32)
    return {
        "fire": jnp.sum(((pre > 0) & valid).astype(jnp.float32), axis=1),
        "act": jnp.sum(jnp.where(valid, jnp.square(jax.nn.relu(pre)), 0.0), axis=1),
        "max_pre": jnp.max(jnp.where(valid, pre, -jnp.inf), axis=1),
        "tokens": evaluated.astype(jnp.float32),
        "overflow": jnp.sum(group_sizes - evaluated).astype(jnp.float32),
    }


def shared_sums(pre: jax.Array) -> dict[str, jax.Array]:
    pre = pre.astype(jnp.float32)
    return {
        "shared_fire": jnp.sum((pre > 0).astype(jnp.float32), axis=0),
        "shared_act": jnp.sum(jnp.square(jax.nn.relu(pre)), axis=0),
        "shared_max_pre": jnp.max(pre, axis=0),
        "shared_tokens": jnp.asarray(pre.shape[0], jnp.float32),
    }


MAX_KEYS = ("max_pre", "shared_max_pre")


def make_step(mesh, cfg):
    mp = jmp.get_policy(MP_POLICY)

    @eqx.filter_jit
    def step(model: Transformer, tokens: jax.Array, segments: jax.Array) -> dict:
        model = _cast_to_compute(mp, model)
        mask = AttentionMask.causal().with_segment_ids(segments)
        _, metrics = model(tokens, mask=mask, return_routing=True)
        spec = P(None, BATCH_AXES, None)
        selected = jax.sharding.reshard(metrics[ROUTING_SELECTED_KEY], spec)
        routed = jax.sharding.reshard(metrics[ROUTED_INPUT_KEY], spec)
        shared_pre = jax.sharding.reshard(metrics[SHARED_PRE_KEY], spec)
        ups = [jax.sharding.reshard(block.mlp.expert_mlp.w_up, P()) for block in model.layers()]

        def local(selected, routed, shared_pre, ups):
            layers = [routed_sums(routed[i], selected[i], w_up) for i, w_up in enumerate(ups)]
            out = {k: jnp.stack([layer[k] for layer in layers]) for k in layers[0]}
            out.update(jax.vmap(shared_sums)(shared_pre))
            return {k: (jax.lax.pmax if k in MAX_KEYS else jax.lax.psum)(v, BATCH_AXES) for k, v in out.items()}

        return jax.shard_map(local, mesh=mesh, in_specs=(spec, spec, spec, P()), out_specs=P())(
            selected, routed, shared_pre, ups
        )

    return step


@eqx.filter_jit
def weight_norms(model: Transformer) -> dict[str, jax.Array]:
    """Per-unit float32 norms of the routed and shared experts' input columns and output rows."""
    out: dict[str, list] = {k: [] for k in ("up_norm", "down_norm", "shared_up_norm", "shared_down_norm")}

    def norm(w, axis):
        w = jax.sharding.reshard(w.astype(jnp.float32), P(*([None] * w.ndim)))
        return jnp.sqrt(jnp.sum(jnp.square(w), axis=axis))

    for block in model.layers():
        mlp = block.mlp.expert_mlp
        out["up_norm"].append(norm(mlp.w_up, 1))  # [E, R, I] -> [E, I]
        out["down_norm"].append(norm(mlp.w_down, 2))  # [E, I, D] -> [E, I]
        out["shared_up_norm"].append(jnp.concatenate([norm(sh.w_up, 0) for sh in block.shared]))
        out["shared_down_norm"].append(jnp.concatenate([norm(sh.w_down, 1) for sh in block.shared]))
    return {k: jnp.stack(v) for k, v in out.items()}


@jax.jit
def accumulate(acc: dict, new: dict) -> dict:
    return {k: jnp.maximum(acc[k], new[k]) if k in MAX_KEYS else acc[k] + new[k] for k in acc}


def summarize(acc: dict) -> dict[str, np.ndarray]:
    out = {k: np.asarray(v) for k, v in acc.items()}
    tokens = out["tokens"][:, :, None]
    seen = np.broadcast_to(tokens >= MIN_TOKENS, out["fire"].shape)
    rate = out["fire"] / np.maximum(tokens, 1.0)
    dead = (out["max_pre"] <= 0) & seen
    rare = (rate < RARE) & seen & ~dead
    always = (rate > ALWAYS) & seen
    s_rate = out["shared_fire"] / out["shared_tokens"][:, None]

    def tiny(norms):
        return norms < ZERO_NORM * np.median(norms.reshape(norms.shape[0], -1), axis=1).reshape(
            -1, *[1] * (norms.ndim - 1)
        )

    zero_w = tiny(out["up_norm"]) | tiny(out["down_norm"])
    s_zero_w = tiny(out["shared_up_norm"]) | tiny(out["shared_down_norm"])
    dead_fire = dead
    dead = dead | zero_w
    s_dead = (out["shared_max_pre"] <= 0) | s_zero_w
    for name in ("up_norm", "down_norm", "shared_up_norm", "shared_down_norm"):
        n = out[name].reshape(out[name].shape[0], -1)
        med = np.median(n, axis=1, keepdims=True)
        print(
            f"{name}: min/median per layer {np.round((n.min(axis=1, keepdims=True) / med).ravel(), 3).tolist()}; "
            f"units under 0.1x median {int((n < 0.1 * med).sum())}, "
            f"under {ZERO_NORM}x {int((n < ZERO_NORM * med).sum())}",
            flush=True,
        )
    print(
        f"routed dead by firing {int(dead_fire.sum())}, by zero weight {int(zero_w.sum())}, "
        f"both {int((dead_fire & zero_w).sum())}; "
        f"shared zero weight {int(s_zero_w.sum())}",
        flush=True,
    )
    for layer in range(out["fire"].shape[0]):
        starved = int((out["tokens"][layer] == 0).sum())
        few = int((out["tokens"][layer] < MIN_TOKENS).sum())
        print(
            f"L{layer:02d} routed: dead {int(dead[layer].sum())} rare {int(rare[layer].sum())} "
            f"always-on {int(always[layer].sum())} of {int(seen[layer].sum())} seen units; "
            f"experts with 0 tokens {starved}, < {MIN_TOKENS} tokens {few}; median fire {np.median(rate[layer]):.3f} | "
            f"shared: dead {int(s_dead[layer].sum())} rare {int((s_rate[layer] < RARE).sum())} "
            f"always-on {int((s_rate[layer] > ALWAYS).sum())} of {s_rate.shape[1]}",
            flush=True,
        )
    print(f"routed rows skipped past expert capacity per layer: {out['overflow'].astype(int).tolist()}", flush=True)
    print(
        f"TOTAL routed dead {int(dead.sum())} rare {int(rare.sum())} always-on {int(always.sum())} of "
        f"{int(seen.sum())} seen ({out['fire'].size} units); shared dead {int(s_dead.sum())} "
        f"rare {int((s_rate < RARE).sum())} always-on {int((s_rate > ALWAYS).sum())} of {s_rate.size}",
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--sequences", type=int, default=256)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    cfg = dataclasses.replace(model_config(), moe_shared_placement=SharedExpertPlacement.FUSED)
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1, model_axis_size=1)
    tokens, segments = packed_sequences(args.sequences, cfg.max_seq_len)
    print(f"tokens {tokens.shape}", flush=True)
    grug_model.ACTIVATION_PROBE = True
    with jax.set_mesh(mesh):
        model = restore(args.checkpoint, cfg, mesh)
        print("restored", flush=True)
        step = make_step(mesh, cfg)
        sharding = NamedSharding(mesh, P(BATCH_AXES, None))
        acc = None
        for start in range(0, args.sequences, args.batch):
            batch = [jax.device_put(x[start : start + args.batch], sharding) for x in (tokens, segments)]
            stats = step(model, *batch)
            acc = stats if acc is None else accumulate(acc, stats)
            print(f"batch {start // args.batch + 1}/{-(-args.sequences // args.batch)}", flush=True)
        acc = {**acc, **weight_norms(model)}
        out = summarize(acc)
    with tempfile.TemporaryDirectory() as tmp:
        np.savez_compressed(os.path.join(tmp, "neuron_health.npz"), **out)
        wandb.login(key=require_secret("WANDB_API_KEY"))
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "marin_moe"), job_type="analysis", name=args.artifact)
        artifact = wandb.Artifact(args.artifact, type="analysis")
        artifact.add_dir(tmp)
        run.log_artifact(artifact)
        run.finish()
    print("DONE")


if __name__ == "__main__":
    main()
