# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paloma at a longer context than training, with a global-layer query-scale sweep (#13705).

Scores one finished checkpoint dropless on every Paloma set, packed at each requested context length, once per
``qk_mult_long_scale`` (the extra query multiplier on the global, rope-free layers; the sliding-window layers keep
their training scale). Losses are split by each token's position in its document: below ``--split`` the token
has at most the training context, at or above it the token sees more context than training ever gave. The
model and data configs come from the run's W&B config, and only the weights and the pending router bias are
restored. Results go to ``<output>/results.json`` and the job log.

Launch as a coordinator job (it dispatches one GB200 node):

    iris --config lib/iris/config/marin.yaml job run --no-wait --enable-extra-resources \\
        --target-cluster cw-us-east-08a --priority interactive --cpu 2 --memory 8GB --disk 32GB \\
        --secret-behavior isolate --secret-ref secret/tasks/users/me/wandb --job-name ctx8k-mochi-coord \\
        -- python -m experiments.grug.moe_hero_ep.context_length_eval --wandb-run mvb-d2048-1-mochi \\
        --checkpoint s3://.../checkpoints/step-80680 --output s3://.../mvb-ctx8k-eval/mvb-d2048-1-mochi
"""

import argparse
import dataclasses
import json
import logging
import os
from dataclasses import dataclass

import draccus
import equinox as eqx
import fsspec
import jax
import jax.numpy as jnp
import jmp
import numpy as np
import wandb
from fray.cluster import ResourceConfig
from haliax.partitioning import set_mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.cutlass_kernel_cache import cutlass_kernel_cache, install
from levanter.data.text.datasets import LmDataConfig
from levanter.data.text.examples import LmExample, grug_lm_example_from_named
from levanter.distributed import DistributedConfig
from levanter.grug.sharding import compact_grug_mesh
from rigging.log_setup import configure_logging
from rigging.secrets import require_secret

from experiments.grug.dispatch import dispatch_grug_training_run
from experiments.grug.moe_hero_ep.hero_recipe import HERO_GPUS_PER_NODE, HERO_NODE_CPU, HERO_NODE_DISK, HERO_NODE_RAM
from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.grug.moe_hero_ep.train import (
    _BATCH_AXES,
    DEFAULT_DROPLESS_MOE_IMPLEMENTATION,
    HERO_EP_RUNTIME_ENV,
    GrugEvalConfig,
    _to_dropless_local,
    build_tagged_evaluator,
)
from experiments.grug.moe_hero_ep.weights import restore_weights

logger = logging.getLogger(__name__)

COMPUTE_POLICY = jmp.get_policy("params=float32,compute=bfloat16,output=bfloat16")
WANDB_PATH = "marin-community/marin_moe"
PALOMA_PREFIX = "paloma/"
# Sequences per device per eval batch at each length: the same tokens per device at every length.
TOKENS_PER_DEVICE = 16384


@dataclass(frozen=True)
class EvalPass:
    seq_len: int
    long_scale: float


@dataclass(frozen=True)
class ContextEvalConfig:
    model: GrugModelConfig
    data: LmDataConfig
    checkpoint: str
    passes: tuple[EvalPass, ...]
    split: int
    output: str


def _paloma_data_config(run_config: dict) -> LmDataConfig:
    """The run's data config reduced to its Paloma validation sets."""
    data = dict(run_config["data"])
    paloma = {name: c for name, c in data["components"].items() if name.startswith(PALOMA_PREFIX)}
    if not paloma:
        raise ValueError("The run's data config has no Paloma components")
    data.update(
        components=paloma,
        train_weights={name: 0.0 for name in paloma},
        experiment_budget=None,
        target_budget=None,
    )
    return draccus.decode(LmDataConfig, data)


def _doc_positions(segment_ids: jax.Array) -> jax.Array:
    """Each token's index in its document, ``[B, S]``, from contiguous segment ids."""
    seq = jnp.arange(segment_ids.shape[-1])
    start = jnp.concatenate([jnp.ones_like(segment_ids[:, :1], bool), segment_ids[:, 1:] != segment_ids[:, :-1]], 1)
    first = jax.lax.cummax(jnp.where(start, seq, 0), axis=1)
    return seq - first


def _bucket_sums_fn(mesh, split: int):
    per_pos = NamedSharding(mesh, P(_BATCH_AXES, None))
    replicated = NamedSharding(mesh, P(None, None))

    @eqx.filter_jit
    def run(model: Transformer, batch, tags: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Loss sums and token counts per (bucket, tag): ``[2, K]`` each; bucket 1 is document position >= split."""
        if isinstance(batch, LmExample):
            batch = grug_lm_example_from_named(batch)
        loss = model.next_token_loss(
            batch.tokens, loss_weight=None, mask=batch.attn_mask, reduction="none", logsumexp_weight=None
        )
        loss = jax.sharding.reshard(loss.astype(jnp.float32), per_pos)
        weight = jax.sharding.reshard(batch.loss_weight.astype(jnp.float32), per_pos)
        segments = batch.attn_mask.segment_ids
        if segments is None:
            positions = jnp.broadcast_to(jnp.arange(loss.shape[1]), loss.shape)
        else:
            positions = _doc_positions(jax.sharding.reshard(segments[0], per_pos))
        long = (positions >= split).astype(jnp.float32)
        buckets = jnp.stack([1.0 - long, long])  # [2, B, S]
        tags = jax.sharding.reshard(tags.astype(jnp.float32), NamedSharding(mesh, P(_BATCH_AXES, None)))
        loss_sum = jnp.einsum("nbt,bt,bk->nk", buckets, loss * weight, tags, out_sharding=replicated)
        tokens = jnp.einsum("nbt,bt,bk->nk", buckets, weight, tags, out_sharding=replicated)
        return loss_sum, tokens

    return run


def _with_config(model: Transformer, cfg: GrugModelConfig) -> Transformer:
    """``model``'s arrays under the static structure ``cfg`` builds (the same leaves; only static fields differ)."""
    template = eqx.filter_eval_shape(Transformer.init, cfg, key=jax.random.PRNGKey(0))
    leaves = jax.tree.leaves(model)
    if len(leaves) != len(jax.tree.leaves(template)):
        raise ValueError("The variant config changes the parameter structure")
    return jax.tree.unflatten(jax.tree.structure(template), leaves)


def _score(model: Transformer, config: ContextEvalConfig, mesh, eval_pass: EvalPass) -> dict:
    batch_size = mesh.size * max(1, TOKENS_PER_DEVICE // eval_pass.seq_len)
    evaluator = build_tagged_evaluator(
        data_config=config.data,
        max_seq_len=eval_pass.seq_len,
        mesh=mesh,
        eval_cfg=GrugEvalConfig(eval_batch_size=batch_size, compute_bpb=False),
        mp=COMPUTE_POLICY,
    )
    if evaluator is None:
        raise ValueError("No Paloma eval sets")
    run = _bucket_sums_fn(mesh, config.split)
    num_tags = evaluator.dataset.num_tags
    loss_sum = np.zeros((2, num_tags))
    tokens = np.zeros((2, num_tags))
    for batch, tags in evaluator.loader:
        batch_loss, batch_tokens = run(model, batch, tags)
        loss_sum += np.asarray(batch_loss, np.float64)
        tokens += np.asarray(batch_tokens, np.float64)
    names = {index: tag for tag, index in evaluator.dataset.tag_to_index.items() if tag.startswith(PALOMA_PREFIX)}
    sets = {}
    for index, tag in sorted(names.items(), key=lambda item: item[1]):
        total_tokens = tokens[:, index].sum()
        sets[tag.removeprefix(PALOMA_PREFIX)] = {
            "short_loss": loss_sum[0, index] / max(tokens[0, index], 1.0),
            "long_loss": loss_sum[1, index] / tokens[1, index] if tokens[1, index] else None,
            "all_loss": loss_sum[:, index].sum() / max(total_tokens, 1.0),
            "short_tokens": int(tokens[0, index]),
            "long_tokens": int(tokens[1, index]),
        }
    long_sets = [s["long_loss"] for s in sets.values() if s["long_loss"] is not None]
    return {
        "seq_len": eval_pass.seq_len,
        "long_scale": eval_pass.long_scale,
        "macro_all": float(np.mean([s["all_loss"] for s in sets.values()])),
        "macro_short": float(np.mean([s["short_loss"] for s in sets.values()])),
        "macro_long_over_sets_with_long": float(np.mean(long_sets)) if long_sets else None,
        "long_tokens": int(sum(s["long_tokens"] for s in sets.values())),
        "sets": sets,
    }


def run_eval(config: ContextEvalConfig) -> None:
    DistributedConfig().initialize()
    configure_logging(logging.INFO if jax.process_index() == 0 else logging.WARNING)
    install(cutlass_kernel_cache())
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    with fsspec.open(f"{config.checkpoint}/metadata.json") as f:
        metadata_digest = digest(json.load(f))
    results = []
    with set_mesh(mesh):
        model = restore_weights(config.checkpoint, metadata_digest, config.model, mesh)
        model = COMPUTE_POLICY.cast_to_compute(model)
        for eval_pass in config.passes:
            cfg = dataclasses.replace(
                config.model, max_seq_len=eval_pass.seq_len, qk_mult_long_scale=eval_pass.long_scale
            )
            variant = _with_config(model, cfg)
            variant = _to_dropless_local(variant, implementation=DEFAULT_DROPLESS_MOE_IMPLEMENTATION)
            result = _score(variant, config, mesh, eval_pass)
            results.append(result)
            logger.info(
                "CTXEVAL seq_len=%d long_scale=%.3f macro_all=%.4f macro_short=%.4f macro_long=%s long_tokens=%d",
                result["seq_len"],
                result["long_scale"],
                result["macro_all"],
                result["macro_short"],
                result["macro_long_over_sets_with_long"],
                result["long_tokens"],
            )
            logger.info("CTXEVAL_JSON %s", json.dumps(result))
    if jax.process_index() == 0:
        with fsspec.open(f"{config.output}/results.json", "w") as f:
            json.dump({"checkpoint": config.checkpoint, "split": config.split, "results": results}, f, indent=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--wandb-run", required=True, help="W&B display name of the run whose configs to use.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seq-len", type=int, default=8192)
    parser.add_argument("--scales", default="1.0,1.04,1.08,1.14,1.2")
    parser.add_argument("--sanity-seq-len", type=int, default=4096, help="One pass at scale 1; 0 skips it.")
    parser.add_argument("--nodes", type=int, default=1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    wandb.login(key=require_secret("WANDB_API_KEY"))
    runs = wandb.Api(timeout=120).runs(WANDB_PATH, filters={"display_name": args.wandb_run})
    if len(runs) != 1:
        raise ValueError(f"Expected one W&B run named {args.wandb_run}, found {len(runs)}")
    run_config = runs[0].config
    known = {f.name for f in dataclasses.fields(GrugModelConfig)}
    dropped = sorted(set(run_config["model"]) - known)
    if dropped:
        # Run 2's MXFP8 settings: this code scores in bf16.
        logger.warning("Model config keys this code does not have, dropped: %s", dropped)
    model = draccus.decode(GrugModelConfig, {k: v for k, v in run_config["model"].items() if k in known})
    train_seq_len = model.max_seq_len
    passes = [EvalPass(args.sanity_seq_len, 1.0)] if args.sanity_seq_len else []
    passes += [EvalPass(args.seq_len, float(scale)) for scale in args.scales.split(",")]
    config = ContextEvalConfig(
        model=model,
        data=_paloma_data_config(run_config),
        checkpoint=args.checkpoint.rstrip("/"),
        passes=tuple(passes),
        split=train_seq_len,
        output=args.output.rstrip("/"),
    )
    for name, value in HERO_EP_RUNTIME_ENV.items():
        os.environ.setdefault(name, value)
    dispatch_grug_training_run(
        run_id=f"ctxeval-{args.wandb_run}",
        config=config,
        local_entrypoint=run_eval,
        resources=ResourceConfig.with_gpu(
            "GB200",
            count=HERO_GPUS_PER_NODE,
            cpu=HERO_NODE_CPU,
            ram=HERO_NODE_RAM,
            disk=HERO_NODE_DISK,
            replicas=args.nodes,
        ),
        max_retries_failure=1,
        max_task_failures=2,
    )


if __name__ == "__main__":
    main()
