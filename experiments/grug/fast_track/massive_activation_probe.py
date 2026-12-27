# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""What the always-on shared-expert neurons of mvb-d2048-3-belayarch (#13705) layers 27-30 do.

``activation_probe`` found that at these layers one direction holds most of the shared experts' activation variance,
carried by a few neurons that fire on nearly every token with large values. This probe takes, per layer, the
neurons holding 90% of that top direction (from the ``--activations`` artifact) and:

- statically: their write vector through ``w_down`` (mean activation and top-direction weighted), its logit-lens
  read through the final norm and output head, its overlap with the final hidden state's mean and top directions,
  and every AttnRes query's logit on it;
- per token, on ``--sequences`` packed training-mixture sequences: the neurons' amplitude, the norm of what they
  write against the whole MLP output, the next-token loss, entropy and top probability, and the final AttnRes
  readout's weights, source norms and source components along the write directions;
- the same losses with the neurons held at their mean activation (one layer at a time and all together) and at
  zero, to measure what their per-token variation and their constant part carry.

Uploads the arrays as a W&B artifact.

    python -m experiments.grug.fast_track.massive_activation_probe --checkpoint <ckpt> --activations <artifact> \
        --artifact <name>
"""

import argparse
import asyncio
import contextlib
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
from jax.sharding import NamedSharding, reshard
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import compact_grug_mesh
from levanter.tensorstore_serialization import _list_ocdbt_keys
from rigging.secrets import require_secret

from experiments.grug.fast_track import model as grug_model
from experiments.grug.fast_track import trace_capture
from experiments.grug.fast_track.activation_probe import BATCH_AXES, MP_POLICY, packed_sequences, restore
from experiments.grug.fast_track.attn_res_embed_probe import gate_queries, model_config, read_array
from experiments.grug.fast_track.model import (
    _LAYER_KNOB_PREFIX,
    PROBE_STAT,
    SHARED_PRE_KEY,
    SharedExpertPlacement,
    Transformer,
    _logit_cap,
    _stack_layer_indices,
)
from experiments.grug.fast_track.train import _cast_to_compute

logger = logging.getLogger(__name__)

LAYERS = (27, 28, 29, 30)
TOP_DIRECTION_MASS = 0.9
LOGIT_CHUNK = 512
LENS_TOKENS = 40
VARIANTS = ("base", "mean_L27", "mean_L28", "mean_L29", "mean_L30", "mean_all", "zero_all", "zero_L28")


@dataclasses.dataclass(frozen=True)
class NeuronSet:
    layer: int
    ids: np.ndarray
    loading: np.ndarray
    """The top direction's loadings on ``ids``."""
    mean: np.ndarray
    """Mean activation of all ``2I`` shared neurons of the layer."""


def neuron_sets(activations: dict[str, np.ndarray]) -> list[NeuronSet]:
    top = activations["shared_act/top_vectors"]
    sets = []
    for layer in LAYERS:
        u = top[layer][:, 0].astype(np.float32)
        order = np.argsort(-(u**2))
        k = int(np.searchsorted(np.cumsum(u[order] ** 2), TOP_DIRECTION_MASS) + 1)
        ids = np.sort(order[:k])
        loading = u[ids] * np.sign(u[ids].sum())
        sets.append(NeuronSet(layer, ids, loading, activations["shared_act/mean"][layer]))
        logger.info("L%d: %d neurons %s", layer, k, ids.tolist())
    return sets


def ablation(sets: list[NeuronSet], variant: str, num_layers: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    mask = np.zeros((num_layers, width), np.float32)
    value = np.zeros((num_layers, width), np.float32)
    kind, which = variant.split("_")
    for s in sets:
        if which in ("all", f"L{s.layer}"):
            mask[s.layer, s.ids] = 1
            value[s.layer, s.ids] = s.mean[s.ids] if kind == "mean" else 0.0
    return mask, value


def head_terms(model: Transformer, hidden: jax.Array, tokens: jax.Array) -> dict[str, jax.Array]:
    """Per position: loss of the next token, entropy and top probability of the head's distribution."""
    cap = _logit_cap(model.config)
    head = model.output_proj
    labels = jnp.concatenate([tokens[:, 1:], tokens[:, -1:]], axis=1)
    b, s, _ = hidden.shape
    spec = P(BATCH_AXES, None, None)

    def chunk(i):
        h = jax.lax.dynamic_slice_in_dim(hidden, i * LOGIT_CHUNK, LOGIT_CHUNK, axis=1)
        y = jax.lax.dynamic_slice_in_dim(labels, i * LOGIT_CHUNK, LOGIT_CHUNK, axis=1)
        logits = jnp.einsum("bsh,hv->bsv", h, head.astype(h.dtype), out_sharding=spec).astype(jnp.float32)
        if cap is not None:
            logits = cap * jnp.tanh(logits / cap)
        lse = jax.nn.logsumexp(logits, axis=-1)
        p = jnp.exp(logits - lse[..., None])
        picked = jnp.take_along_axis(logits, y[..., None], axis=-1)[..., 0]
        return lse - picked, -jnp.sum(p * (logits - lse[..., None]), axis=-1), jnp.max(p, axis=-1)

    loss, entropy, top = jax.lax.map(chunk, jnp.arange(s // LOGIT_CHUNK))
    fold = lambda x: jnp.moveaxis(x, 0, 1).reshape(b, s)  # noqa: E731
    return {"loss": fold(loss), "entropy": fold(entropy), "top_p": fold(top)}


def make_step(sets: list[NeuronSet], directions: np.ndarray, w_sel: list[np.ndarray], trace: bool):
    """``(model, tokens, segments) -> per-token arrays``; ``directions`` ``[K, D]`` unit write directions."""
    mp = jmp.get_policy(MP_POLICY)
    ids = [jnp.asarray(s.ids) for s in sets]
    loads = [jnp.asarray(s.loading) for s in sets]
    unit = jnp.asarray(directions)

    @eqx.filter_jit
    def step(model: Transformer, tokens: jax.Array, segments: jax.Array) -> dict[str, jax.Array]:
        model = _cast_to_compute(mp, model)
        mask = AttentionMask.causal().with_segment_ids(segments)
        hidden, metrics = model(tokens, mask=mask, return_routing=True)
        out = head_terms(model, hidden, tokens)
        if not trace:
            return out
        b, s = tokens.shape
        pre = reshard(metrics[SHARED_PRE_KEY], P(None, BATCH_AXES, None))
        for s_, i, u, w in zip(sets, ids, loads, w_sel, strict=True):
            act = jnp.square(jax.nn.relu(pre[s_.layer][:, i].astype(jnp.float32)))  # [T, k]
            out[f"amp_L{s_.layer}"] = (act @ u).reshape(b, s)
            out[f"sum_L{s_.layer}"] = jnp.sum(act, axis=-1).reshape(b, s)
            written = act @ jnp.asarray(w)  # [T, D]
            out[f"write_norm_L{s_.layer}"] = jnp.linalg.norm(written, axis=-1).reshape(b, s)
            mlp_out = metrics[f"{_LAYER_KNOB_PREFIX}trace_mlp_out_L{s_.layer}"].astype(jnp.float32)
            out[f"mlp_norm_L{s_.layer}"] = jnp.linalg.norm(mlp_out, axis=-1)
        sources = metrics[f"{PROBE_STAT}trace_final_sources"].astype(jnp.float32)  # [N, B, S, D]
        out["final_weights"] = metrics[f"{PROBE_STAT}trace_final_weights"].astype(jnp.float32)
        out["source_rms"] = jnp.sqrt(jnp.mean(jnp.square(sources), axis=-1))
        out["source_proj"] = jnp.einsum("nbsd,kd->knbs", sources, unit)
        mixed = metrics[f"{PROBE_STAT}trace_final_mixed"].astype(jnp.float32)
        out["mixed_rms"] = jnp.sqrt(jnp.mean(jnp.square(mixed), axis=-1))
        out["mixed_proj"] = jnp.einsum("bsd,kd->kbs", mixed, unit)
        return out

    return step


def static_analysis(
    checkpoint: str, cfg, sets: list[NeuronSet], activations: dict
) -> tuple[dict[str, np.ndarray], np.ndarray, list[np.ndarray]]:
    softmax_layers, kda_layers = _stack_layer_indices(cfg)
    out: dict[str, np.ndarray] = {}
    mean_writes, top_writes, w_sel = [], [], []
    for s in sets:
        stack, layers = ("stacked_blocks", softmax_layers) if s.layer in softmax_layers else ("kda_blocks", kda_layers)
        row = layers.index(s.layer)
        downs = [
            read_array(checkpoint, f"params/{stack}/stacked/shared/{i}/w_down")[row].astype(np.float32)
            for i in range(cfg.num_shared_experts)
        ]
        w_down = np.concatenate(downs, axis=0)  # [2I, D]
        w = w_down[s.ids]
        w_sel.append(w)
        mean_writes.append(s.mean[s.ids] @ w)
        top_writes.append(s.loading @ w)
    mean_writes = np.stack(mean_writes)
    top_writes = np.stack(top_writes)
    out["mean_write"] = mean_writes
    out["top_write"] = top_writes
    units = top_writes / np.linalg.norm(top_writes, axis=1, keepdims=True)
    head = read_array(checkpoint, "params/output_proj").astype(np.float32)
    if head.shape[0] != cfg.hidden_dim:
        head = head.T
    gain = read_array(checkpoint, "params/final_norm/weight").astype(np.float32)
    lens = (units * gain) @ head  # [K, V]
    rng = np.random.default_rng(0)
    rand = rng.standard_normal((64, cfg.hidden_dim)).astype(np.float32)
    rand /= np.linalg.norm(rand, axis=1, keepdims=True)
    out["lens"] = lens.astype(np.float16)
    out["lens_random_std"] = np.asarray(((rand * gain) @ head).std(axis=1).mean())
    out["lens_top"] = np.argsort(-lens, axis=1)[:, :LENS_TOKENS]
    out["lens_bottom"] = np.argsort(lens, axis=1)[:, :LENS_TOKENS]
    final_mean = activations["final/mean"][0]
    final_top = activations["final/top_vectors"][0].astype(np.float32)  # [D, 64]
    out["cos_writes"] = units @ units.T
    out["cos_final_mean"] = units @ (final_mean / np.linalg.norm(final_mean))
    out["final_top_overlap"] = (units @ final_top) ** 2  # [K, 64]
    mlp_in_mean = activations["mlp_in/mean"]
    out["cos_mlp_in_mean"] = units @ (mlp_in_mean / np.linalg.norm(mlp_in_mean, axis=1, keepdims=True)).T
    keys = sorted(k[: -len("/zarr.json")] for k in asyncio.run(_list_ocdbt_keys(checkpoint)) if k.endswith("/zarr.json"))
    queries, labels = gate_queries(checkpoint, cfg, keys)
    out["gate_query_dot"] = queries @ units.T  # [G, K]
    out["gate_query_norm"] = np.linalg.norm(queries, axis=1)
    out["gate_labels"] = np.array(labels)
    out["dims_top"] = np.argsort(-np.abs(units), axis=1)[:, :16]
    out["dims_top_share"] = np.sort(units**2, axis=1)[:, ::-1][:, :16]
    for n, s in enumerate(sets):
        print(
            f"L{s.layer}: |mean write|={np.linalg.norm(mean_writes[n]):.1f} lens std={lens[n].std():.3f} "
            f"(random {float(out['lens_random_std']):.3f}) cos(final mean)={out['cos_final_mean'][n]:+.3f} "
            f"final top-1/top-8 overlap={out['final_top_overlap'][n][0]:.3f}/"
            f"{out['final_top_overlap'][n][:8].sum():.3f} "
            f"dims={out['dims_top'][n][:6].tolist()}",
            flush=True,
        )
    print("cos between write directions\n", np.round(out["cos_writes"], 3))
    top_gates = np.argsort(-np.abs(out["gate_query_dot"]).max(axis=1))[:10]
    print(
        "gates with largest |q . write|",
        [(labels[g], np.round(out["gate_query_dot"][g], 2).tolist()) for g in top_gates],
    )
    return out, units, w_sel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--activations", required=True, help="W&B artifact of activation_probe.")
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--sequences", type=int, default=32)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    wandb.login(key=require_secret("WANDB_API_KEY"))
    with tempfile.TemporaryDirectory() as tmp:
        path = wandb.Api().artifact(args.activations).download(root=tmp)
        activations = dict(np.load(os.path.join(path, "activations.npz")))
    cfg = dataclasses.replace(model_config(), moe_shared_placement=SharedExpertPlacement.FUSED)
    sets = neuron_sets(activations)
    static, units, w_sel = static_analysis(args.checkpoint, cfg, sets, activations)
    width = cfg.num_shared_experts * cfg.shared_expert_intermediate_dim
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1, model_axis_size=1)
    tokens, segments = packed_sequences(args.sequences, cfg.max_seq_len)
    results: dict[str, list[np.ndarray]] = {}
    with jax.set_mesh(mesh):
        model = restore(args.checkpoint, cfg, mesh)
        sharding = NamedSharding(mesh, P(BATCH_AXES, None))
        batches = [
            [jax.device_put(x[i : i + args.batch], sharding) for x in (tokens, segments)]
            for i in range(0, args.sequences, args.batch)
        ]
        for variant in VARIANTS:
            trace = variant in ("base", "mean_all")
            grug_model.SHARED_NEURON_ABLATION = (
                None if variant == "base" else ablation(sets, variant, cfg.num_layers, width)
            )
            step = make_step(sets, units, w_sel, trace)
            context = trace_capture.trace_capture() if trace else contextlib.nullcontext()
            with context:
                for batch in batches:
                    for key, value in step(model, *batch).items():
                        results.setdefault(f"{variant}/{key}", []).append(np.asarray(value))
            loss = np.concatenate(results[f"{variant}/loss"], axis=0)[:, :-1]
            print(f"variant {variant}: mean loss {loss.mean():.4f}", flush=True)
    grug_model.SHARED_NEURON_ABLATION = None
    # Every per-token array ends in ``[B, S]``: batches stack along B.
    arrays = {k: np.concatenate(v, axis=-2) for k, v in results.items()}
    with tempfile.TemporaryDirectory() as tmp:
        np.savez_compressed(
            os.path.join(tmp, "massive.npz"),
            tokens=tokens,
            segments=segments,
            **{f"neurons_L{s.layer}": s.ids for s in sets},
            **{f"static/{k}": v for k, v in static.items()},
            **arrays,
        )
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "marin_moe"), job_type="analysis", name=args.artifact)
        artifact = wandb.Artifact(args.artifact, type="analysis")
        artifact.add_dir(tmp)
        run.log_artifact(artifact)
        run.finish()
    print("DONE")


if __name__ == "__main__":
    main()
