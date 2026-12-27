# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Activation statistics of an mvb-d2048-3-belayarch (#13705) checkpoint: are hidden dims and subspaces used?

Runs the checkpoint dropless on one node over ``--sequences`` packed sequences of the main-phase training mixture and
accumulates, per layer, for the AttnRes mix before each sublayer (``attn_pre`` / ``mlp_pre``) and after its input
norm (``attn_in`` / ``mlp_in``, what the projections read): per-dim moments and the full ``D x D`` second moment.
Also the shared experts' ReLU^2 activations (firing rate, moments, second moment), the routed experts' latent input,
and the final hidden state. On the host it reports each covariance's eigenvalues (and those of the correlation
matrix, which removes per-dim scale), the top eigenvectors, and how each reader's weight energy spreads over the
activation eigenbasis (``reader_energy``: does a reader concentrate on the directions the activations occupy?).
Uploads the arrays as a W&B artifact.

    python -m experiments.grug.fast_track.activation_probe --checkpoint <ckpt dir> --artifact <name>
"""

import argparse
import asyncio
import dataclasses
import json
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
from levanter.checkpoint import load_checkpoint
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import compact_grug_mesh
from levanter.tensorstore_serialization import _list_ocdbt_keys
from rigging.secrets import require_secret

from experiments.grug.fast_track import model as grug_model
from experiments.grug.fast_track.attn_res_embed_probe import model_config, read_array
from experiments.grug.fast_track.launch import dropless_moe_implementation
from experiments.grug.fast_track.model import (
    ACT_ATTN_IN,
    ACT_ATTN_PRE,
    ACT_MLP_IN,
    ACT_MLP_PRE,
    ROUTED_INPUT_KEY,
    SHARED_PRE_KEY,
    SharedExpertPlacement,
    Transformer,
    _stack_layer_indices,
)
from experiments.grug.fast_track.token_context_stats import MAIN_PHASE, MIX_SPEC, cell_tokens
from experiments.grug.fast_track.train import _apply_qb_betas, _cast_to_compute, _to_dropless_local
from experiments.grug.moe_hero_ep.harrier_mix_2026_08_18 import HARRIER_2026_08_16_STORE_US_EAST_06A

logger = logging.getLogger(__name__)

MP_POLICY = "params=float32,compute=bfloat16,output=bfloat16"
SITES = (ACT_ATTN_PRE, ACT_ATTN_IN, ACT_MLP_PRE, ACT_MLP_IN)
SITE_NAMES = ("attn_pre", "attn_in", "mlp_pre", "mlp_in")
TOP_EIGVECS = 64
SEED = 1
BATCH_AXES = ("replica_dcn", "data", "expert")


def packed_sequences(num_sequences: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """``num_sequences`` sequences of whole training-mixture documents packed back to back (the last one cut), with
    per-sequence document ``segment_ids``."""
    weights = dict(json.loads(MIX_SPEC.read_text())["phases"][MAIN_PHASE]["weights"])
    total = num_sequences * seq_len
    rng = np.random.default_rng(SEED)
    docs: list[np.ndarray] = []
    for cell, weight in sorted(weights.items()):
        quota = int(total * weight * 1.05)
        if quota >= seq_len // 4:
            docs += cell_tokens(HARRIER_2026_08_16_STORE_US_EAST_06A.adopt_source, cell, quota, rng)
    order = rng.permutation(len(docs))
    ids = np.concatenate([docs[i] for i in order])
    seg = np.concatenate([np.full(len(docs[i]), n, np.int32) for n, i in enumerate(order)])
    assert len(ids) >= total, (len(ids), total)
    tokens = ids[:total].reshape(num_sequences, seq_len).astype(np.int32)
    segments = seg[:total].reshape(num_sequences, seq_len)
    return tokens, segments - segments[:, :1]


def site_moments(x: jax.Array) -> dict[str, jax.Array]:
    """Sums over the local tokens of ``x`` ``[T, D]``: count, the first four raw moments, max |x|, and ``x^T x``."""
    x = x.astype(jnp.bfloat16)
    f = x.astype(jnp.float32)
    return {
        "n": jnp.asarray(x.shape[0], jnp.float32),
        "s1": jnp.sum(f, axis=0),
        "s2": jnp.sum(f * f, axis=0),
        "s3": jnp.sum(f * f * f, axis=0),
        "s4": jnp.sum(jnp.square(f * f), axis=0),
        "mx": jnp.max(jnp.abs(f), axis=0),
        "gram": jnp.einsum("td,te->de", x, x, preferred_element_type=jnp.float32),
    }


def reduce_moments(m: dict[str, jax.Array]) -> dict[str, jax.Array]:
    return {k: jax.lax.pmax(v, BATCH_AXES) if k == "mx" else jax.lax.psum(v, BATCH_AXES) for k, v in m.items()}


def add_moments(acc: dict, new: dict) -> dict:
    return {k: jnp.maximum(acc[k], new[k]) if k == "mx" else acc[k] + new[k] for k in acc}


@jax.jit
def accumulate(acc: dict, new: dict) -> dict:
    return {k: add_moments(acc[k], new[k]) if isinstance(acc[k], dict) else acc[k] + new[k] for k in acc}


def batch_stats(mesh, cfg, metrics: dict, hidden: jax.Array) -> dict:
    """Per site and layer, the batch's moments; ``[L, T, *]`` stacks for the shared and routed inputs."""
    num_layers = cfg.num_layers
    flat = P(BATCH_AXES, None)
    stacked = {
        name: jnp.stack(
            [jax.sharding.reshard(metrics[f"{key}_L{i}"].reshape(-1, cfg.hidden_dim), flat) for i in range(num_layers)]
        )
        for name, key in zip(SITE_NAMES, SITES, strict=True)
    }
    stacked["final"] = jax.sharding.reshard(hidden.reshape(-1, cfg.hidden_dim), flat)[None]
    shared_pre = jax.sharding.reshard(metrics[SHARED_PRE_KEY], P(None, BATCH_AXES, None))
    routed = jax.sharding.reshard(metrics[ROUTED_INPUT_KEY], P(None, BATCH_AXES, None))
    specs = {name: P(None, BATCH_AXES, None) for name in stacked}

    def local(stacked, shared_pre, routed):
        out = {name: reduce_moments(jax.vmap(site_moments)(x)) for name, x in stacked.items()}
        act = jnp.square(jax.nn.relu(shared_pre.astype(jnp.float32)))
        out["shared_act"] = reduce_moments(jax.vmap(site_moments)(act))
        out["shared_fire"] = jax.lax.psum(jnp.sum((shared_pre > 0).astype(jnp.float32), axis=1), BATCH_AXES)
        out["routed_in"] = reduce_moments(jax.vmap(site_moments)(routed))
        return out

    return jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(specs, P(None, BATCH_AXES, None), P(None, BATCH_AXES, None)),
        out_specs=P(),
    )(stacked, shared_pre, routed)


def make_step(mesh, cfg):
    mp = jmp.get_policy(MP_POLICY)

    @eqx.filter_jit
    def step(model: Transformer, tokens: jax.Array, segments: jax.Array) -> dict:
        model = _cast_to_compute(mp, model)
        mask = AttentionMask.causal().with_segment_ids(segments)
        hidden, metrics = model(tokens, mask=mask, return_routing=True)
        return batch_stats(mesh, cfg, metrics, hidden)

    return step


def restore(checkpoint: str, cfg, mesh) -> Transformer:
    template = eqx.filter_eval_shape(Transformer.init, cfg, key=jax.random.PRNGKey(0))
    state = load_checkpoint(
        {
            "params": template,
            "pending_qb_betas": jax.ShapeDtypeStruct((cfg.num_layers, cfg.qb_num_experts), jnp.float32),
        },
        checkpoint,
        mesh=mesh,
        allow_partial=False,
    )
    model = _apply_qb_betas(state["params"], state["pending_qb_betas"])
    return _to_dropless_local(model, implementation=dropless_moe_implementation(cfg))


def spectrum(gram: np.ndarray, s1: np.ndarray, s2: np.ndarray, n: float):
    """Eigenvalues (descending) and eigenvectors of the covariance, and eigenvalues of the correlation matrix."""
    mean = s1 / n
    cov = gram / n - np.outer(mean, mean)
    cov = (cov + cov.T) / 2
    values, vectors = np.linalg.eigh(cov.astype(np.float64))
    values, vectors = values[::-1], vectors[:, ::-1]
    std = np.sqrt(np.maximum(s2 / n - mean**2, 1e-30))
    corr = cov / np.outer(std, std)
    corr_values = np.linalg.eigvalsh(((corr + corr.T) / 2).astype(np.float64))[::-1]
    return values, vectors, corr_values


def erank(values: np.ndarray) -> float:
    p = np.maximum(values, 0) / np.maximum(values, 0).sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def readers(checkpoint: str, cfg) -> dict[str, list]:
    """Per layer, the raw input weights ``[D, N]`` reading ``mlp_in`` (shared, router, latent) and ``attn_in``."""
    keys = {
        k[: -len("/zarr.json")]
        for k in asyncio.run(_list_ocdbt_keys(checkpoint))
        if k.endswith("/zarr.json") and k.startswith("params/")
    }
    out: dict[str, list] = {name: [None] * cfg.num_layers for name in ("shared", "router", "latent", "attn")}
    for stack, layers in zip(("stacked_blocks", "kda_blocks"), _stack_layer_indices(cfg), strict=True):
        if not layers:
            continue
        p = f"params/{stack}/stacked"
        ups = [read_array(checkpoint, f"{p}/shared/{i}/w_up") for i in range(cfg.num_shared_experts)]
        router = read_array(checkpoint, f"{p}/mlp/router")
        latent = read_array(checkpoint, f"{p}/mlp/w_latent_down")
        attn_keys = sorted(
            k
            for k in keys
            if k.startswith(f"{p}/attn/") and k.rsplit("/", 1)[1] in ("w_q", "w_k", "w_v", "w_dkv", "w_dq", "w_q_down")
        )
        attn = [read_array(checkpoint, k) for k in attn_keys]
        shapes = [(k, w.shape) for k, w in zip(attn_keys, attn, strict=True)]
        assert all(w.shape[1] == cfg.hidden_dim for w in attn), shapes
        for row, layer in enumerate(layers):
            out["shared"][layer] = np.concatenate([u[row] for u in ups], axis=1)
            out["router"][layer] = router[row]
            out["latent"][layer] = latent[row]
            out["attn"][layer] = np.concatenate([a[row].reshape(cfg.hidden_dim, -1) for a in attn], axis=1)
    return out


def reader_energy(weight: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """The share of ``weight``'s ``[D, N]`` energy along each activation eigenvector (sums to 1)."""
    w = weight.astype(np.float64)
    projected = np.sum(np.square(vectors.T @ w), axis=1)
    return projected / np.sum(w * w)


def summarize(acc: dict, cfg, checkpoint: str) -> dict[str, np.ndarray]:
    acc = jax.tree.map(np.asarray, acc)
    num_layers = cfg.num_layers
    out: dict[str, np.ndarray] = {}
    weights = readers(checkpoint, cfg)
    site_readers = {"mlp_in": ("shared", "router", "latent"), "attn_in": ("attn",)}
    for name in (*SITE_NAMES, "final", "routed_in", "shared_act"):
        m = acc[name]
        count = m["n"][0]
        layers = m["gram"].shape[0]
        width = m["gram"].shape[-1]
        mean = m["s1"] / count
        var = m["s2"] / count - mean**2
        out[f"{name}/mean"] = mean
        out[f"{name}/var"] = var
        m2, m3, m4 = m["s2"] / count, m["s3"] / count, m["s4"] / count
        central4 = m4 - 4 * mean * m3 + 6 * mean**2 * m2 - 3 * mean**4
        out[f"{name}/kurtosis"] = central4 / np.maximum(var**2, 1e-30)
        out[f"{name}/max_abs"] = m["mx"]
        eig = np.zeros((layers, width))
        corr_eig = np.zeros((layers, width))
        top = np.zeros((layers, width, TOP_EIGVECS), np.float16)
        energy = {r: np.zeros((layers, width)) for r in site_readers.get(name, ())}
        for layer in range(layers):
            values, vectors, corr_values = spectrum(m["gram"][layer], m["s1"][layer], m["s2"][layer], count)
            eig[layer], corr_eig[layer] = values, corr_values
            top[layer] = vectors[:, :TOP_EIGVECS]
            for r in energy:
                energy[r][layer] = reader_energy(weights[r][layer], vectors)
            print(
                f"{name} L{layer:02d} erank={erank(values):.0f}/{width} corr_erank={erank(corr_values):.0f} "
                f"PR={values.sum() ** 2 / np.square(values).sum():.0f} "
                f"mean_energy={np.sum(mean[layer] ** 2) / np.sum(m['s2'][layer] / count):.3f} "
                f"dead={(var[layer] < 1e-3 * np.median(var[layer])).sum()}"
                + "".join(f" {r}_top64={energy[r][layer][:64].sum():.3f}" for r in energy),
                flush=True,
            )
        out[f"{name}/eig"] = eig
        out[f"{name}/corr_eig"] = corr_eig
        out[f"{name}/top_vectors"] = top
        for r, e in energy.items():
            out[f"{name}/reader_energy_{r}"] = e
        assert layers in (1, num_layers), (name, layers)
    fire = acc["shared_fire"] / acc["shared_act"]["n"][0]
    out["shared_act/fire_rate"] = fire
    print(f"shared neurons never firing: {(fire == 0).sum()}, firing <0.1%: {(fire < 1e-3).sum()} of {fire.size}")
    out["tokens"] = np.asarray(acc[SITE_NAMES[0]]["n"][0])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--sequences", type=int, default=256)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    # Run 3 pins the shared experts under the EP dispatch (``overlap``), which does not report their
    # pre-activations; every placement computes the same function.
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
    out = summarize(acc, cfg, args.checkpoint)
    with tempfile.TemporaryDirectory() as tmp:
        np.savez_compressed(os.path.join(tmp, "activations.npz"), **out)
        wandb.login(key=require_secret("WANDB_API_KEY"))
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "marin_moe"), job_type="analysis", name=args.artifact)
        artifact = wandb.Artifact(args.artifact, type="analysis")
        artifact.add_dir(tmp)
        run.log_artifact(artifact)
        run.finish()
    print("DONE")


if __name__ == "__main__":
    main()
