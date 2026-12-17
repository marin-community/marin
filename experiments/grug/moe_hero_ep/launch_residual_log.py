# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Record a hero checkpoint's residual stream over depth.

The residual is read at ``2 * num_layers + 1`` points: after the embedding norms, then after each layer's attention
and after its MLP. For every token of a few short prompts the job saves the full vector at each point. For a batch of
held-out text it saves quantiles of the residual, attention-output and MLP-output norms, and per-dimension moments.

The forward repeats ``Transformer.__call__`` with the layer body opened up, under the dropless eval backend. The job
logs (``FORWARDCHECK``) and saves how far its final hidden states and loss are from the model's own, beside the model's
own numerical noise.
"""

import asyncio
import dataclasses
import io
import json
import logging
from dataclasses import dataclass

import click
import fsspec
import jax
import jax.numpy as jnp
import levanter.tracker
import numpy as np
from fray.cluster import ResourceConfig
from haliax import Axis
from haliax.partitioning import set_mesh
from jax.sharding import PartitionSpec as P
from levanter.data.text.datasets import LmDataConfig
from levanter.data.text.examples import GrugLmExample, grug_lm_example_from_named
from levanter.grug.attention import AttentionMask, fa4_cute_segment_bounds
from levanter.grug.sharding import compact_grug_mesh
from levanter.models.lm_model import LmExample
from levanter.trainer import TrainerConfig
from levanter.utils.activation import ActivationFunctionEnum
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from rigging.filesystem.storage_path import prefix_join

from experiments.grug.dispatch import dispatch_grug_training_run
from experiments.grug.moe_hero_ep.hero_recipe import HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_neuron_ablation import (
    MERGED_65K_CHECKPOINT,
    build_neuron_ablation,
    load_checkpoint_params,
)
from experiments.grug.moe_hero_ep.model import (
    Block,
    GrugModelConfig,
    Transformer,
    _embedding_gather,
    _long_layer_schedule,
)
from experiments.grug.moe_hero_ep.train import (
    DEFAULT_DROPLESS_MOE_IMPLEMENTATION,
    _apply_hero_ep_runtime_defaults,
    _to_dropless_local,
)

logger = logging.getLogger(__name__)

BOS_ID = 128000
PROMPTS = (
    "The capital of France is Paris, and the capital of Japan is Tokyo.",
    "When the rain finally stopped, the children ran outside to look for a rainbow.",
    "In 1969, Neil Armstrong became the first person to walk on the Moon.",
    "def fibonacci(n):\n    return n if n < 2 else fibonacci(n - 1) + fibonacci(n - 2)",
)
QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
BATCH_SIZE = 64
SEQ_LEN = 4096
_BATCH_SPEC = P(("replica_dcn", "data", "expert"), None)


@dataclass(frozen=True)
class ResidualLogConfig:
    model: GrugModelConfig
    data: LmDataConfig
    trainer: TrainerConfig
    resources: ResourceConfig
    checkpoint: str
    prompts: tuple[str, ...]
    batch_size: int
    seq_len: int
    output_path: str
    dropless_moe_implementation: str = DEFAULT_DROPLESS_MOE_IMPLEMENTATION
    processes_per_task: int = 1


def block_outputs(block: Block, x, mask, is_global) -> tuple[jax.Array, jax.Array]:
    """The attention and MLP branch outputs that ``Block.__call__`` adds to ``x``, in order."""
    segment_ids = None if mask.segment_ids is None else mask.segment_ids[0]
    attn_out = block.attn(block.attn_gated_norm(block.rms_attn(x)), mask, disable_rope=is_global, is_global=is_global)
    if block.sconv_attn is not None:
        attn_out = block.sconv_attn(attn_out, segment_ids)
    x = x + attn_out
    mlp_in = block.mlp_gated_norm(block.rms_mlp(x))
    mlp_out, _ = block.mlp(mlp_in, jnp.ones(x.shape[:2], dtype=bool, out_sharding=_BATCH_SPEC))
    for shared_expert in block.shared or ():
        mlp_out = mlp_out + shared_expert(mlp_in, activation=ActivationFunctionEnum.silu)
    if block.sconv_mlp is not None:
        mlp_out = block.sconv_mlp(mlp_out, segment_ids)
    return attn_out, mlp_out


def scan_layers_open(
    model: Transformer, token_ids: jax.Array, segment_ids: jax.Array | None, layer, *per_layer: jax.Array
) -> tuple[jax.Array, jax.Array, dict]:
    """Run ``layer(x, block, mask, is_global, *slices) -> (x, reads)`` over depth.

    ``slices`` are this layer's entries of the ``per_layer`` arrays, which have a leading layer axis.

    ``segment_ids`` keeps attention and the short convs inside each document, as in training; None lets them cross.

    Returns the embedding output, the last layer's output and the reads stacked over layers.
    """
    cfg = model.config
    batch_size, seq_len = token_ids.shape
    start = model.embed_gated_norm(model.embed_norm(_embedding_gather(model.token_embed, token_ids)))
    if segment_ids is not None:
        segment_ids = jax.sharding.reshard(segment_ids, _BATCH_SPEC)
    segments = None if segment_ids is None else (segment_ids, segment_ids)
    short_mask = AttentionMask(is_causal=True, sliding_window=cfg.sliding_window, segment_ids=segments)
    long_mask = AttentionMask(is_causal=True, sliding_window=None, segment_ids=segments)
    long_bounds, valid = fa4_cute_segment_bounds(long_mask, batch_size=batch_size, seq_len=seq_len, sliding_window=None)
    short_bounds, _ = fa4_cute_segment_bounds(
        short_mask, batch_size=batch_size, seq_len=seq_len, sliding_window=cfg.sliding_window
    )
    long_bounds, short_bounds, valid = (jax.sharding.reshard(x, _BATCH_SPEC) for x in (long_bounds, short_bounds, valid))

    def body(x, inputs):
        block, is_global, slices = inputs
        mask = long_mask.with_fa4_bounds(jnp.where(is_global, long_bounds, short_bounds), valid)
        return layer(x, block, mask, is_global, *slices)

    blocks = model.stacked_blocks.stacked
    # ``blocks`` may hold only the first layers; each keeps its place in the whole model's schedule.
    schedule = _long_layer_schedule(cfg.num_layers, cfg.global_every)[: blocks.rms_attn.weight.shape[0]]
    end, reads = jax.lax.scan(body, start, xs=(blocks, schedule, per_layer))
    return start, end, reads


def residual_forward(model: Transformer, token_ids, segment_ids, rows, positions, weight):
    """Final hidden states and, per read point, the residual at (rows, positions), all norms, and weighted moments."""

    def norm(x):
        return jax.sharding.reshard(jnp.sqrt(jnp.sum(jnp.square(x.astype(jnp.float32)), axis=-1)), P())

    def read(x):
        x32 = x.astype(jnp.float32)
        return {
            "tokens": x32.at[rows, positions].get(out_sharding=P()),
            "norm": norm(x),
            "mean": jnp.einsum("bsd,bs->d", x32, weight, out_sharding=P()) / jnp.sum(weight),
            "mean_square": jnp.einsum("bsd,bs->d", jnp.square(x32), weight, out_sharding=P()) / jnp.sum(weight),
        }

    def layer(x, block, mask, is_global):
        attn_out, mlp_out = block_outputs(block, x, mask, is_global)
        after_attn = x + attn_out
        after_mlp = after_attn + mlp_out
        reads = {"after_attn": read(after_attn), "after_mlp": read(after_mlp)}
        return after_mlp, {**reads, "attn_out_norm": norm(attn_out), "mlp_out_norm": norm(mlp_out)}

    start, hidden, layers = scan_layers_open(model, token_ids, segment_ids, layer)
    return model.final_gated_norm(model.final_norm(hidden)), read(start), layers


def depth_ordered(start: dict, layers: dict) -> dict[str, np.ndarray]:
    """Interleave the reads as [embedding, layer 0 attention, layer 0 MLP, layer 1 attention, ...]."""
    out = {}
    for key, first in start.items():
        pairs = np.stack([np.asarray(layers["after_attn"][key]), np.asarray(layers["after_mlp"][key])], axis=1)
        out[key] = np.concatenate([np.asarray(first)[None], pairs.reshape(-1, *pairs.shape[2:])])
    return out


def example_segment_ids(example: GrugLmExample) -> np.ndarray:
    """Which document each token belongs to."""
    segment_ids = example.attn_mask.segment_ids
    if segment_ids is None:
        raise ValueError("The validation data does not mask attention across documents")
    return np.asarray(segment_ids[0]).reshape(-1)


def held_out_batch(data: LmDataConfig, batch_size: int, seq_len: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Leading windows of the validation sets, taken round-robin: tokens, document ids and each row's set."""
    sets = data.tagged_eval_sets(Axis("position", seq_len))
    rows, segments, names = [], [], []
    for i in range(batch_size):
        dataset, tags = sets[i % len(sets)]
        example = asyncio.run(dataset.get_batch([i // len(sets)]))[0]
        if isinstance(example, LmExample):
            example = grug_lm_example_from_named(example)
        rows.append(np.asarray(example.tokens).reshape(-1))
        segments.append(example_segment_ids(example))
        names.append(tags[-1])
    return np.stack(rows).astype(np.int32), np.stack(segments).astype(np.int32), names


def log_residuals(config: ResidualLogConfig) -> dict[str, np.ndarray]:
    tokenizer = config.data.the_tokenizer
    prompt_ids = [
        [BOS_ID % config.model.vocab_size, *tokenizer.encode(t, add_special_tokens=False)] for t in config.prompts
    ]
    prompt_batch = np.zeros((config.batch_size, config.seq_len), dtype=np.int32)
    for i, ids in enumerate(prompt_ids):
        prompt_batch[i, : len(ids)] = ids
    rows = np.concatenate([np.full(len(ids), i) for i, ids in enumerate(prompt_ids)]).astype(np.int32)
    positions = np.concatenate([np.arange(len(ids)) for ids in prompt_ids]).astype(np.int32)
    text_batch, text_segments, text_names = held_out_batch(config.data, config.batch_size, config.seq_len)

    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    batch_sharding = jax.sharding.NamedSharding(mesh, _BATCH_SPEC)

    def on_mesh(x):
        return jax.make_array_from_callback(x.shape, batch_sharding, lambda index: x[index])

    @jax.jit
    def run(params, ids, segment_ids, r, p, weight):
        model = _to_dropless_local(
            config.trainer.mp.cast_to_compute(params), implementation=config.dropless_moe_implementation
        )
        hidden, start, layers = residual_forward(model, ids, segment_ids, r, p, weight)
        logits = jnp.einsum("nd,dv->nv", hidden.at[r, p].get(out_sharding=P()), model.output_proj, out_sharding=P())
        logprobs, top = jax.lax.top_k(jax.nn.log_softmax(logits.astype(jnp.float32)), 5)
        return start, layers, hidden, logprobs, top

    @jax.jit
    def own_forward(params, ids, segment_ids):
        model = _to_dropless_local(
            config.trainer.mp.cast_to_compute(params), implementation=config.dropless_moe_implementation
        )
        return model(ids, AttentionMask.causal().with_segment_ids(segment_ids))[0]

    @jax.jit
    def token_losses(params, hidden, ids):
        """Per-position next-token loss; the last position is meaningless."""
        output_proj = config.trainer.mp.cast_to_compute(params.output_proj)
        logits = jnp.einsum("bsd,dv->bsv", hidden, output_proj, out_sharding=P(*_BATCH_SPEC, None))
        labels = jax.sharding.reshard(jnp.roll(ids, -1, axis=1), _BATCH_SPEC)
        logprobs = jax.nn.log_softmax(logits.astype(jnp.float32))
        picked = jnp.sum(logprobs * jax.nn.one_hot(labels, logits.shape[-1], dtype=jnp.float32), axis=-1)
        return jax.sharding.reshard(-picked, P())

    @jax.jit
    def token_errors(hidden, expected):
        hidden, expected = hidden.astype(jnp.float32), expected.astype(jnp.float32)
        error = jnp.linalg.norm(hidden - expected, axis=-1) / jnp.linalg.norm(expected, axis=-1)
        return jax.sharding.reshard(error, P())

    @jax.jit
    def roll_rows(x):
        # A sharded axis cannot be rolled in place.
        return jax.sharding.reshard(jnp.roll(jax.sharding.reshard(x, P()), 1, axis=0), P(*_BATCH_SPEC, None))

    def forward_check(params, batch, segments, hidden, where, what):
        """Errors of the opened-up forward against the model's own, beside the model's own run-to-run noise.

        The noise is the model scored again with its rows moved one device over, which changes only rounding.
        """
        ids = on_mesh(batch)
        expected = own_forward(params, ids, on_mesh(segments))
        moved_back = roll_rows(own_forward(params, *(on_mesh(np.roll(x, -1, axis=0)) for x in (batch, segments))))
        check = {}
        for name, other in (("probe", hidden), ("noise", moved_back)):
            errors = np.asarray(token_errors(other, expected))[where]
            check[f"{name}_error_quantiles"] = np.quantile(errors, QUANTILES)
            check[f"{name}_loss"] = np.asarray(token_losses(params, other, ids))[:, :-1][where[:, :-1]].mean()
        check["model_loss"] = np.asarray(token_losses(params, expected, ids))[:, :-1][where[:, :-1]].mean()
        logger.info("FORWARDCHECK %s %s", what, {k: np.asarray(v).round(5).tolist() for k, v in check.items()})
        return check

    with set_mesh(mesh):
        params = load_checkpoint_params(config.model, config.checkpoint, mesh=mesh, mp=config.trainer.mp)
        ones = np.ones(prompt_batch.shape, dtype=np.float32)
        one_document = np.zeros_like(prompt_batch)
        start, layers, hidden, logprobs, top = run(
            params, on_mesh(prompt_batch), on_mesh(one_document), rows, positions, on_mesh(ones)
        )
        start, layers, logprobs, top = jax.device_get((start, layers, logprobs, top))
        is_prompt = np.zeros(prompt_batch.shape, dtype=bool)
        is_prompt[rows, positions] = True
        forward_check(params, prompt_batch, one_document, hidden, is_prompt, "prompts")
        prompt_reads = depth_ordered(start, layers)
        # A document's first token has no context and an outlying norm, so it is summarized apart.
        ordinary = text_batch != BOS_ID
        ordinary[:, 0] = False
        start, layers, hidden, _, _ = run(
            params,
            on_mesh(text_batch),
            on_mesh(text_segments),
            rows,
            positions,
            on_mesh(ordinary.astype(np.float32)),
        )
        start, layers = jax.device_get((start, layers))
        check = forward_check(params, text_batch, text_segments, hidden, ordinary, "held-out text")
        text_reads = depth_ordered(start, layers)

    def quantiles(norms, where):
        return np.stack([np.quantile(x[where], QUANTILES) for x in norms]).astype(np.float32)

    bos = text_batch == BOS_ID
    return {
        "prompt_tokens": np.concatenate(prompt_ids).astype(np.int32),
        "prompt_rows": rows,
        "prompt_residual": prompt_reads["tokens"],
        "prompt_top_ids": top,
        "prompt_top_logprobs": logprobs,
        "quantiles": np.asarray(QUANTILES),
        "text_norm_quantiles": quantiles(text_reads["norm"], ordinary),
        "text_bos_norm_quantiles": quantiles(text_reads["norm"], bos) if bos.any() else np.zeros(0),
        "text_attn_out_norm_quantiles": quantiles(np.asarray(layers["attn_out_norm"]), ordinary),
        "text_mlp_out_norm_quantiles": quantiles(np.asarray(layers["mlp_out_norm"]), ordinary),
        "text_mean": text_reads["mean"],
        "text_mean_square": text_reads["mean_square"],
        "text_tokens": np.asarray([ordinary.sum(), bos.sum()]),
        **{f"check_{name}": np.asarray(value) for name, value in check.items()},
        "text_sets": np.asarray(sorted(set(text_names))),
    }


def _log_local(config: ResidualLogConfig) -> None:
    config.trainer.initialize()
    arrays = log_residuals(config)
    if jax.process_index() == 0:
        buffer = io.BytesIO()
        np.savez_compressed(buffer, checkpoint=config.checkpoint, prompts=json.dumps(config.prompts), **arrays)
        path = prefix_join(config.output_path, "residuals.npz")
        with fsspec.open(path, "wb") as f:
            f.write(buffer.getvalue())
        logger.info("RESIDUALS %s %d bytes", path, buffer.tell())
    levanter.tracker.current_tracker().finish()


def run_residual_log(config: ResidualLogConfig) -> None:
    _apply_hero_ep_runtime_defaults(
        inline_watch_enabled=False,
        processes_per_task=config.processes_per_task,
        moe_implementation=config.model.moe_implementation,
        remat_mode=config.model.remat_mode,
    )
    assert config.trainer.id is not None
    dispatch_grug_training_run(
        run_id=config.trainer.id,
        config=config,
        local_entrypoint=_log_local,
        resources=config.resources,
        processes_per_task=config.processes_per_task,
    )


@click.command()
@click.option("--run-id", required=True, help="Run identifier for the artifact name.")
@click.option("--checkpoint", default=MERGED_65K_CHECKPOINT, show_default=True, help="Checkpoint directory (step-N).")
@build_options
def main(run_id: str, checkpoint: str) -> ArtifactStep[HeroThroughputResult]:
    # The same model, data, trainer and rack as the neuron ablation; only the work differs.
    step = build_neuron_ablation(run_id=run_id, checkpoint=checkpoint, arms=())

    def build_config(ctx: StepContext) -> ResidualLogConfig:
        base = step.build_config(ctx)
        return ResidualLogConfig(
            model=base.model,
            data=base.data,
            trainer=base.trainer,
            resources=base.resources,
            checkpoint=base.checkpoint,
            prompts=PROMPTS,
            batch_size=BATCH_SIZE,
            seq_len=SEQ_LEN,
            output_path=ctx.output_path,
            processes_per_task=base.processes_per_task,
        )

    return dataclasses.replace(step, run=run_residual_log, build_config=build_config)


if __name__ == "__main__":
    main()
