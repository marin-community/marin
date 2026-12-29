# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score a finished mvb-d2048 Belay run (#13705) past its 4K training context, sweeping the softmax-attention scale.

Loads only the params of one checkpoint and scores the run's own validation sets (as its in-run dropless eval) at
each ``--seq-lens`` context, with document masking. At every context past ``SPLIT`` it also sweeps ``qk_mult`` by
``--scales`` (``qk_mult`` scales the queries of the softmax-attention layers only, so in these runs only the global
layers; KDA and the Inkling bias are untouched). Each token's loss is bucketed by its position in its document:
before ``SPLIT`` (seen in training) or at/after it. Results go to ``<output>/ctx_eval.json`` and the job log.

The launcher builds the run's exact config through the recipe module (``--recipe-module``, e.g.
``experiments.grug.fast_track.mvb_d2048`` for run 3, ``mvb_d2048_run4`` / ``mvb_d2048_run5`` on their branches),
then dispatches this eval instead of training, on ``--nodes`` GB200 nodes:

    python -m experiments.grug.fast_track.ctx_eval --recipe-module experiments.grug.fast_track.mvb_d2048 \
        --checkpoint s3://.../checkpoints/step-80680 --run-id ctx8k-run3 --output-path s3://.../run3 --nodes 1
"""

import argparse
import concurrent.futures
import dataclasses
import functools
import importlib
import json
import logging
import os
import sys
import time

import equinox as eqx
import fsspec
import jax
import jax.numpy as jnp
import levanter.tracker
import numpy as np
from fray.cluster import ResourceConfig
from haliax import Axis
from haliax.partitioning import set_mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.checkpoint import load_checkpoint
from levanter.data.text.examples import grug_lm_example_from_named
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import compact_grug_mesh
from rigging.filesystem.storage_path import prefix_join

from experiments.grug.dispatch import dispatch_grug_training_run
from experiments.grug.fast_track import launch, train
from experiments.grug.fast_track.model import Transformer

logger = logging.getLogger(__name__)

SPLIT = 4096
"""The training context: losses at document positions >= SPLIT are past it."""
GPUS_PER_NODE = 4
TOKENS_PER_DEVICE = 32768
"""Eval tokens per GPU per step."""


@dataclasses.dataclass(frozen=True)
class EvalSpec:
    checkpoint: str
    output_path: str
    seq_lens: tuple[int, ...]
    scales: tuple[float, ...]
    nodes: int
    max_sequences: int | None


def _bucket_sums(model: Transformer, tokens, segment_ids, weight, *, split: int):
    """``[4]`` sums: loss and weight before ``split`` (document position), then at/after it."""
    model = train._cast_to_compute(model_mp(), model)
    mask = AttentionMask.causal().with_segment_ids(segment_ids)
    loss = model.next_token_loss(tokens, weight, mask=mask, reduction="none", logsumexp_weight=None)
    far = train._doc_positions(tokens, mask) >= split
    w = weight.astype(jnp.float32)
    loss = loss.astype(jnp.float32)
    near_w, far_w = jnp.where(far, 0.0, w), jnp.where(far, w, 0.0)
    return jnp.stack([jnp.sum(loss * near_w), jnp.sum(near_w), jnp.sum(loss * far_w), jnp.sum(far_w)])


_MP = None


def model_mp():
    assert _MP is not None
    return _MP


def _with_config(params: Transformer, cfg) -> Transformer:
    """``params`` with the static model config ``cfg`` (the leaves are unchanged; only static fields differ)."""
    template = jax.eval_shape(lambda: Transformer.init(cfg, key=jax.random.PRNGKey(0)))
    leaves = jax.tree.leaves(params)
    if len(leaves) != len(jax.tree.leaves(template)):
        raise ValueError("config change altered the parameter tree")
    return jax.tree.unflatten(jax.tree.structure(template), leaves)


def _example_arrays(dataset, indices: list[int], seq_len: int):
    examples = [grug_lm_example_from_named(ex) for ex in dataset.get_batch(indices)]
    tokens = np.stack([np.asarray(ex.tokens, np.int32) for ex in examples])
    weight = np.stack([np.asarray(ex.loss_weight, np.float32) for ex in examples])
    segments = np.stack(
        [
            np.zeros(seq_len, np.int32) if ex.attn_mask.segment_ids is None else np.asarray(ex.attn_mask.segment_ids[0])
            for ex in examples
        ]
    ).astype(np.int32)
    return tokens, segments, weight


def _score(config, params, mesh, cfg, *, seq_len: int, max_sequences: int | None) -> dict[str, list[float]]:
    """Per validation set: [near loss sum, near tokens, far loss sum, far tokens] at ``seq_len`` under ``cfg``."""
    # The dropless local MoE backend, as the in-run eval (``_with_config`` rebuilds the static fields from ``cfg``).
    model = train._to_dropless_local(_with_config(params, cfg), implementation=train.dropless_moe_implementation(cfg))
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    sets = pool.submit(
        lambda: {k: v.as_sync_dataset() for k, v in config.data.validation_sets(Axis("position", seq_len)).items()}
    ).result()
    batch = jax.device_count() * max(1, TOKENS_PER_DEVICE // seq_len)
    sharding = NamedSharding(mesh, P(train._BATCH_AXES, None))
    step = eqx.filter_jit(functools.partial(_bucket_sums, split=SPLIT))
    out: dict[str, list[float]] = {}
    for name in sorted(sets):
        dataset = sets[name]
        n = pool.submit(len, dataset).result()
        n = n if max_sequences is None else min(n, max_sequences)
        total = np.zeros(4, np.float64)
        starts = list(range(0, n, batch))
        # The dataset's per-example jit pins its output to a CPU device and the mesh context is thread-local, so
        # fetch on the worker thread (as ``train.write_token_dump`` does), one batch ahead of the device.

        def fetch(start, dataset=dataset, n=n):
            return pool.submit(_example_arrays, dataset, list(range(start, min(start + batch, n))), seq_len)

        pending = fetch(starts[0]) if starts else None
        for i, start in enumerate(starts):
            tokens, segments, weight = pending.result()
            pending = fetch(starts[i + 1]) if i + 1 < len(starts) else None
            pad = batch - tokens.shape[0]
            if pad:
                tokens = np.concatenate([tokens, np.zeros((pad, seq_len), np.int32)])
                segments = np.concatenate([segments, np.zeros((pad, seq_len), np.int32)])
                weight = np.concatenate([weight, np.zeros((pad, seq_len), np.float32)])
            arrays = [
                jax.make_array_from_callback(x.shape, sharding, lambda index, x=x: x[index])
                for x in (tokens, segments, weight)
            ]
            # The sums are replicated, so every process holds them whole.
            total += np.asarray(step(model, *arrays).addressable_data(0), np.float64)
        out[name] = total.tolist()
        logger.info("seq %d qk_mult %.4f %s: %d sequences %s", seq_len, cfg.qk_mult, name, n, out[name])
    return out


def _summary(sums: dict[str, list[float]]) -> dict:
    def mean(a, b):
        return a / b if b else None

    per_set = {
        name: {
            "near": mean(s[0], s[1]),
            "far": mean(s[2], s[3]),
            "all": mean(s[0] + s[2], s[1] + s[3]),
            "near_tokens": s[1],
            "far_tokens": s[3],
        }
        for name, s in sums.items()
    }
    macro = {}
    for prefix in sorted({name.split("/")[0] for name in per_set}):
        group = [v for name, v in per_set.items() if name.split("/")[0] == prefix]
        for key in ("near", "far", "all"):
            vals = [v[key] for v in group if v[key] is not None]
            macro[f"{prefix}/{key}"] = float(np.mean(vals)) if vals else None
            macro[f"{prefix}/{key}_sets"] = len(vals)
    return {"per_set": per_set, "macro": macro}


def _eval_local(config, spec: EvalSpec) -> None:
    global _MP
    os.environ.setdefault(train._HOST_MEMORY_LIMIT_ENV, train.RUNTIME_ENV[train._HOST_MEMORY_LIMIT_ENV])
    trainer = config.trainer.trainer
    trainer.initialize()
    _MP = trainer.mp
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1, model_axis_size=1)
    base = config.model
    results: dict = {"checkpoint": spec.checkpoint, "base_qk_mult": base.qk_mult, "split": SPLIT, "runs": []}
    with set_mesh(mesh):
        abstract = jax.eval_shape(lambda: trainer.mp.cast_to_param(Transformer.init(base, key=jax.random.PRNGKey(0))))
        # eval_shape carries each leaf's PartitionSpec on the abstract mesh; bind it to the real one.
        template = jax.tree.map(
            lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=NamedSharding(mesh, leaf.sharding.spec)),
            abstract,
        )
        start = time.time()
        params = load_checkpoint(template, spec.checkpoint, subpath="params", mesh=mesh)
        logger.info("Loaded params from %s in %.0f s", spec.checkpoint, time.time() - start)
        for seq_len in spec.seq_lens:
            scales = spec.scales if seq_len > SPLIT else (1.0,)
            for scale in scales:
                cfg = dataclasses.replace(base, max_seq_len=seq_len, qk_mult=base.qk_mult * scale)
                start = time.time()
                sums = _score(config, params, mesh, cfg, seq_len=seq_len, max_sequences=spec.max_sequences)
                entry = {"seq_len": seq_len, "scale": scale, "qk_mult": cfg.qk_mult, **_summary(sums)}
                results["runs"].append(entry)
                logger.info(
                    "RESULT seq %d scale %.2f (%.0f s): %s",
                    seq_len,
                    scale,
                    time.time() - start,
                    json.dumps(entry["macro"]),
                )
                levanter.tracker.log(
                    {f"ctx_eval/seq{seq_len}/scale{scale:.2f}/{k}": v for k, v in entry["macro"].items() if v},
                    step=len(results["runs"]),
                )
                if jax.process_index() == 0:
                    with fsspec.open(prefix_join(spec.output_path, "ctx_eval.json"), "w") as f:
                        json.dump(results, f, indent=1)


def run_eval(config, spec: EvalSpec) -> None:
    """The launcher's ``run``: dispatch ``_eval_local`` on ``spec.nodes`` GB200 nodes instead of training."""
    train._apply_runtime_defaults(
        inline_watch_enabled=False,
        ragged_transport=None,
        collective_overlap_limit=None,
        processes_per_task=GPUS_PER_NODE,
    )
    resources = ResourceConfig.with_gpu(
        "GB200", count=GPUS_PER_NODE, cpu=120, ram="890g", disk="1t", replicas=spec.nodes
    )
    dispatch_grug_training_run(
        run_id=config.trainer.trainer.id,
        config=config,
        local_entrypoint=functools.partial(_eval_local, spec=spec),
        resources=resources,
        processes_per_task=GPUS_PER_NODE,
        max_retries_failure=1,
        max_task_failures=2,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--recipe-module", required=True, help="Module with recipe_args() for the run's config.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--seq-lens", default="4096,8192")
    parser.add_argument("--scales", default="1.0,1.04,1.08,1.14,1.2")
    parser.add_argument("--max-sequences", type=int, default=None, help="Cap per validation set (debugging).")
    args = parser.parse_args()
    spec = EvalSpec(
        checkpoint=args.checkpoint,
        output_path=args.output_path,
        seq_lens=tuple(int(x) for x in args.seq_lens.split(",")),
        scales=tuple(float(x) for x in args.scales.split(",")),
        nodes=args.nodes,
        max_sequences=args.max_sequences,
    )
    recipe = importlib.import_module(args.recipe_module)
    # The launcher's step runs ``launch.run_grug(config)``; this swaps in the eval.
    launch.run_grug = functools.partial(run_eval, spec=spec)
    argv = ["--run-id", args.run_id, "--output-path", args.output_path, "--xla-autotune", "off", "--run"]
    args = [*recipe.recipe_args(), *argv]
    sys.argv = [sys.argv[0], *args]
    launch.main.main(args=args)


if __name__ == "__main__":
    main()
