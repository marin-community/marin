# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""What the KDA forget gates (alpha) do in an mvb-d2048-3-belayarch (#13705) checkpoint.

KDA's per-channel log-decay is ``g = -5 sigmoid(exp(A_log) (x W_a_down W_a_up + dt_bias))`` (alpha = exp(g)), read
from each KDA layer's normed input ``x``. The probe runs the checkpoint dropless over ``--sequences`` packed training
sequences and accumulates, per KDA layer and channel ``[N heads, H]``:

- ``s1``/``s2``: sums of ``g`` and ``g^2`` over tokens (mean decay, token-to-token variance);
- ``b1``/``bn``: the sum of ``g`` and the count on each document's first ``BOUNDARY_TOKENS`` tokens;
- ``m1``/``m2``: per head, sums of the channel-mean ``g`` and its square (how much of the variance one per-head scalar
  gate, as in Gated DeltaNet, would carry);
- ``hist``: a histogram of ``log10 |g|`` (``HIST_EDGES``), the per-token decay strength.

On the host it adds the zero-input decay ``g0 = -5 sigmoid(exp(A_log) dt_bias)`` and prints per-layer summaries.
Uploads the arrays as a W&B artifact.

    python -m experiments.grug.fast_track.kda_gate_probe --checkpoint <ckpt dir> --artifact <name>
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
    ACT_ATTN_IN,
    KDA_MIN_LOG_DECAY,
    SharedExpertPlacement,
    Transformer,
    _stack_layer_indices,
)
from experiments.grug.fast_track.train import _cast_to_compute

logger = logging.getLogger(__name__)

BOUNDARY_TOKENS = 4
HIST_EDGES = np.linspace(-6.0, np.log10(KDA_MIN_LOG_DECAY), 61)


def gate_log_decay(x: jax.Array, w_a_down: jax.Array, w_a_up: jax.Array, a_log: jax.Array, dt_bias: jax.Array):
    """``g [T, N, H]`` from ``x [T, D]`` as ``KimiDeltaAttention`` forms it."""
    a = jnp.einsum("td,dr->tr", x, w_a_down.astype(x.dtype))
    a = jnp.einsum("tr,re->te", a, w_a_up.astype(x.dtype)).astype(jnp.float32)
    a = a.reshape(a.shape[0], *dt_bias.shape)
    scale = jnp.exp(a_log.astype(jnp.float32))[:, None]
    return -KDA_MIN_LOG_DECAY * jax.nn.sigmoid(scale * (a + dt_bias.astype(jnp.float32)))


def layer_sums(g: jax.Array, boundary: jax.Array) -> dict[str, jax.Array]:
    """Sums over local tokens of ``g [T, N, H]``; ``boundary [T]`` marks each document's first tokens."""
    m = jnp.mean(g, axis=-1)
    logs = jnp.log10(jnp.maximum(-g, 1e-12)).reshape(-1)
    hist = jnp.histogram(logs, bins=jnp.asarray(HIST_EDGES, jnp.float32))[0].astype(jnp.float32)
    w = boundary.astype(jnp.float32)
    return {
        "n": jnp.asarray(g.shape[0], jnp.float32),
        "s1": jnp.sum(g, axis=0),
        "s2": jnp.sum(g * g, axis=0),
        "b1": jnp.einsum("t,tnh->nh", w, g),
        "bn": jnp.sum(w),
        "m1": jnp.sum(m, axis=0),
        "m2": jnp.sum(m * m, axis=0),
        "hist": hist,
    }


def make_step(mesh, cfg):
    mp = jmp.get_policy(MP_POLICY)
    _, kda_layers = _stack_layer_indices(cfg)

    @eqx.filter_jit
    def step(model: Transformer, tokens: jax.Array, segments: jax.Array) -> dict:
        model = _cast_to_compute(mp, model)
        mask = AttentionMask.causal().with_segment_ids(segments)
        _, metrics = model(tokens, mask=mask, return_routing=True)
        # A document's first tokens: position 0 of each new segment id, and the next BOUNDARY_TOKENS - 1.
        starts = jnp.concatenate(
            [jnp.ones_like(segments[:, :1], bool), segments[:, 1:] != segments[:, :-1]], axis=1
        ).astype(jnp.int32)
        near = jnp.zeros_like(starts)
        for k in range(BOUNDARY_TOKENS):
            near = near | jnp.pad(starts, ((0, 0), (k, 0)))[:, : starts.shape[1]]
        flat = P(BATCH_AXES, None)
        attn = model.kda_blocks.stacked.attn
        xs = jnp.stack(
            [jax.sharding.reshard(metrics[f"{ACT_ATTN_IN}_L{i}"].reshape(-1, cfg.hidden_dim), flat) for i in kda_layers]
        )
        boundary = jax.sharding.reshard(near.reshape(-1), P(BATCH_AXES))
        params = (attn.w_a_down, attn.w_a_up, attn.a_log, attn.dt_bias)

        def local(xs, boundary, params):
            def one(x, w_a_down, w_a_up, a_log, dt_bias):
                return layer_sums(gate_log_decay(x, w_a_down, w_a_up, a_log, dt_bias), boundary)

            out = jax.vmap(one)(xs, *params)
            return {k: jax.lax.psum(v, BATCH_AXES) for k, v in out.items()}

        return jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P(None, BATCH_AXES, None), P(BATCH_AXES), P()),
            out_specs=P(),
        )(xs, boundary, jax.tree.map(lambda a: jax.sharding.reshard(a, P()), params))

    return step


@jax.jit
def accumulate(acc: dict, new: dict) -> dict:
    return {k: acc[k] + new[k] for k in acc}


def summarize(acc: dict, model: Transformer, cfg) -> dict[str, np.ndarray]:
    out = {k: np.asarray(v) for k, v in acc.items()}
    attn = model.kda_blocks.stacked.attn
    a_log = np.asarray(attn.a_log, np.float32)
    dt_bias = np.asarray(attn.dt_bias, np.float32)
    out["g0"] = -KDA_MIN_LOG_DECAY / (1 + np.exp(-np.exp(a_log)[:, :, None] * dt_bias))
    out["a_log"], out["dt_bias"] = a_log, dt_bias
    out["layers"] = np.asarray(_stack_layer_indices(cfg)[1])
    n = out["n"][:, None, None]
    mean = out["s1"] / n
    var = out["s2"] / n - mean**2
    head_mean = out["m1"] / out["n"][:, None]
    head_var = out["m2"] / out["n"][:, None] - head_mean**2
    for row, layer in enumerate(out["layers"]):
        tau = 1 / np.maximum(-mean[row], 1e-12)
        token_var = var[row].mean()
        channel_var = mean[row].var()
        shared = (head_var[row] / np.maximum(var[row].mean(axis=-1), 1e-12)).mean()
        start = out["b1"][row] / out["bn"][row]
        drift = np.abs(mean[row] - out["g0"][row]).mean()
        print(
            f"L{layer:02d} timescale tokens p10/p50/p90 {np.percentile(tau, 10):.1f}/{np.median(tau):.1f}/"
            f"{np.percentile(tau, 90):.1f}  >4096 {np.mean(tau > 4096):.3f}  <2 {np.mean(tau < 2):.3f}  "
            f"token-var/(token+channel) {token_var / (token_var + channel_var):.3f}  "
            f"per-head-scalar share {shared:.3f}  "
            f"doc-start mean g {start.mean():.3f} vs all {mean[row].mean():.3f}  |g-g0| {drift:.3f}",
            flush=True,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--sequences", type=int, default=128)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    cfg = dataclasses.replace(model_config(), moe_shared_placement=SharedExpertPlacement.FUSED)
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1, model_axis_size=1)
    tokens, segments = packed_sequences(args.sequences, cfg.max_seq_len)
    print(f"tokens {tokens.shape}, documents per sequence {np.mean(segments.max(axis=1) + 1):.1f}", flush=True)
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
        out = summarize(acc, model, cfg)
    with tempfile.TemporaryDirectory() as tmp:
        np.savez_compressed(os.path.join(tmp, "kda_gates.npz"), **out)
        wandb.login(key=require_secret("WANDB_API_KEY"))
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "marin_moe"), job_type="analysis", name=args.artifact)
        artifact = wandb.Artifact(args.artifact, type="analysis")
        artifact.add_dir(tmp)
        run.log_artifact(artifact)
        run.finish()
    print("DONE")


if __name__ == "__main__":
    main()
