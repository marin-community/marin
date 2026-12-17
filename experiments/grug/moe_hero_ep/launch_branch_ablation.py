# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score a hero checkpoint with parts of its layers removed.

Each arm edits the forward: it scales a layer's attention, routed-expert or shared-expert output, replaces it with its
mean, moves or removes a direction of the residual stream, or lowers the number of routed experts per token. The edits
are arrays carried by the scanned block, so one compiled eval serves every arm with the same expert count.

Means are measured once, on the probe batch, separately for start-of-text tokens and all others.

Every arm is scored on the probe: one fixed batch of validation windows at 4096 tokens, so arms differ only by their
edit. Arms marked ``full`` also run the dropless 65K Paloma and Uncheatable evals. Results go to
``<output>/probe/<name>.json`` and ``<output>/arms/<name>.json``; a retried job skips finished ones.
"""

import asyncio
import dataclasses
import functools
import io
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

import click
import equinox as eqx
import fsspec
import jax
import jax.numpy as jnp
import levanter.tracker
import numpy as np
from haliax import Axis
from haliax.partitioning import set_mesh
from jax._src import config as jax_config
from jax.experimental import multihost_utils
from jax.sharding import PartitionSpec as P
from levanter.data.text.datasets import LmDataConfig
from levanter.data.text.examples import grug_lm_example_from_named
from levanter.eval import eval_model
from levanter.grug.attention import AttentionMask, token_validity_from_attention_mask
from levanter.grug.sharding import compact_grug_mesh
from levanter.models.lm_model import LmExample
from levanter.store.jagged_array import set_jagged_array_read_cache_bytes
from levanter.utils.activation import ActivationFunctionEnum
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.grug.dispatch import dispatch_grug_training_run
from experiments.grug.moe_hero_ep.hero_recipe import HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_neuron_ablation import (
    EVAL_PREFIX,
    MAX_RETRIES,
    MERGED_65K_CHECKPOINT,
    NeuronAblationConfig,
    build_neuron_ablation,
    load_checkpoint_params,
)
from experiments.grug.moe_hero_ep.launch_residual_log import BOS_ID, scan_layers_open
from experiments.grug.moe_hero_ep.model import Block, Transformer
from experiments.grug.moe_hero_ep.train import (
    GrugEvalConfig,
    _apply_hero_ep_runtime_defaults,
    _to_dropless_local,
    build_tagged_evaluator,
)

logger = logging.getLogger(__name__)

PROBE_SEQ_LEN = 4096
_BATCH_SPEC = P(("replica_dcn", "data", "expert"), None)
BRANCHES = ("attn", "routed", "shared")


class LayerEdits(eqx.Module):
    """Edits to one layer, or to all of them when stacked. ``none`` changes nothing.

    ``*_fill`` holds a vector for ordinary tokens and one for start-of-text tokens. The other vectors act on ordinary
    tokens only.
    """

    attn_scale: jax.Array
    routed_scale: jax.Array
    shared_scale: jax.Array
    attn_fill: jax.Array  # [2, D], added after attn_scale
    routed_fill: jax.Array  # [2, D], added after routed_scale, before the MLP's short conv
    shared_fill: jax.Array
    attn_read_offset: jax.Array  # [D], added to what attention reads but not to the stream
    attn_drop: jax.Array  # [D], unit direction removed from attention's output; zero removes nothing
    mlp_drop: jax.Array
    mlp_offset: jax.Array  # [D], added to the whole MLP output
    stream_scale: jax.Array  # [D], applied with stream_fill to every token's stream after the layer
    stream_fill: jax.Array

    @staticmethod
    def none(num_layers: int, hidden_dim: int) -> "LayerEdits":
        """Host arrays stacked over layers, so an arm can edit them in place."""
        ones, vectors = np.ones(num_layers, np.float32), np.zeros((num_layers, hidden_dim), np.float32)
        fill = np.zeros((num_layers, 2, hidden_dim), np.float32)
        return LayerEdits(
            attn_scale=ones.copy(),
            routed_scale=ones.copy(),
            shared_scale=ones.copy(),
            attn_fill=fill.copy(),
            routed_fill=fill.copy(),
            shared_fill=fill.copy(),
            attn_read_offset=vectors.copy(),
            attn_drop=vectors.copy(),
            mlp_drop=vectors.copy(),
            mlp_offset=vectors.copy(),
            stream_scale=np.ones_like(vectors),
            stream_fill=vectors.copy(),
        )


def _filled(out: jax.Array, scale: jax.Array, fill: jax.Array, is_bos: jax.Array) -> jax.Array:
    fill = jnp.where(is_bos[..., None], fill[1], fill[0])
    return (out.astype(jnp.float32) * scale + fill).astype(out.dtype)


def _dropped(out: jax.Array, direction: jax.Array, is_bos: jax.Array) -> jax.Array:
    out32, direction = out.astype(jnp.float32), direction.astype(jnp.float32)
    along = jnp.where(is_bos, 0.0, jnp.einsum("bsd,d->bs", out32, direction))
    return (out32 - along[..., None] * direction).astype(out.dtype)


def edited_layer(
    block: Block, edits: LayerEdits, is_bos, x, mask, disable_rope, is_global, global_query_scale=None, replay=None
) -> tuple[jax.Array, dict, dict[str, jax.Array]]:
    """``Block.__call__`` with ``edits``: the new stream, the router stats, and the branch outputs before their edits."""
    segment_ids = mask.segment_ids[0] if mask.segment_ids is not None else None
    ordinary = jnp.where(is_bos, 0.0, 1.0)[..., None]

    attn_in = (x.astype(jnp.float32) + ordinary * edits.attn_read_offset).astype(x.dtype)
    attn_out = block.attn(
        block.attn_gated_norm(block.rms_attn(attn_in)),
        mask,
        disable_rope=disable_rope,
        is_global=is_global,
        global_query_scale=global_query_scale,
    )
    if block.sconv_attn is not None:
        attn_out = block.sconv_attn(attn_out, segment_ids)
    outputs = {"attn": attn_out}
    attn_out = _dropped(attn_out, edits.attn_drop, is_bos)
    x = x + _filled(attn_out, edits.attn_scale, edits.attn_fill, is_bos)

    mlp_in = block.mlp_gated_norm(block.rms_mlp(x))
    token_valid = token_validity_from_attention_mask(mask, batch_size=x.shape[0], sequence_length=x.shape[1])
    routed_out, router_stats = block.mlp(mlp_in, token_valid, replay)
    assert block.shared is not None
    shared_outs = [expert(mlp_in, activation=ActivationFunctionEnum.silu) for expert in block.shared]
    outputs |= {"routed": routed_out, "shared": functools.reduce(jnp.add, shared_outs)}
    # The model adds the shared experts one at a time; keep its order, so that no edit gives its exact rounding.
    mlp_out = _filled(routed_out, edits.routed_scale, edits.routed_fill, is_bos)
    for i, shared_out in enumerate(shared_outs):
        fill = edits.shared_fill if i == 0 else jnp.zeros_like(edits.shared_fill)
        mlp_out = mlp_out + _filled(shared_out, edits.shared_scale, fill, is_bos)
    if block.sconv_mlp is not None:
        mlp_out = block.sconv_mlp(mlp_out, segment_ids)
    outputs["mlp"] = mlp_out
    mlp_out = _dropped(mlp_out, edits.mlp_drop, is_bos)
    x = x + (mlp_out.astype(jnp.float32) + ordinary * edits.mlp_offset).astype(x.dtype)
    outputs["stream"] = x
    x = (x.astype(jnp.float32) * edits.stream_scale + edits.stream_fill).astype(x.dtype)
    return x, router_stats, outputs


class EditedBlock(Block):
    edits: LayerEdits
    is_bos: jax.Array | None  # [B, S]; EditedTransformer sets it per batch

    def __call__(self, x, mask, disable_rope=False, is_global=False, global_query_scale=None, replay=None):
        x, router_stats, _ = edited_layer(
            self, self.edits, self.is_bos, x, mask, disable_rope, is_global, global_query_scale, replay
        )
        return x, router_stats


class EditedTransformer(Transformer):
    def __call__(self, token_ids, mask=None, *, replay_experts=None):
        is_bos = jax.sharding.reshard(token_ids == BOS_ID, _BATCH_SPEC)
        per_layer = jnp.broadcast_to(is_bos, (self.config.num_layers, *is_bos.shape))
        model = eqx.tree_at(
            lambda m: m.stacked_blocks.stacked.is_bos, self, per_layer, is_leaf=lambda leaf: leaf is None
        )
        return Transformer.__call__(model, token_ids, mask, replay_experts=replay_experts)


def _fields(module: eqx.Module) -> dict:
    return {field.name: getattr(module, field.name) for field in dataclasses.fields(module)}


def edited_model(params: Transformer, edits: LayerEdits, experts_per_token: int) -> EditedTransformer:
    stacked = params.stacked_blocks.stacked
    mlp_cfg = dataclasses.replace(stacked.mlp.cfg, num_experts_per_token=experts_per_token)
    stacked = dataclasses.replace(stacked, mlp=dataclasses.replace(stacked.mlp, cfg=mlp_cfg))
    block = EditedBlock(**_fields(stacked), edits=edits, is_bos=None)
    blocks = dataclasses.replace(params.stacked_blocks, stacked=block)
    return EditedTransformer(**{**_fields(params), "stacked_blocks": blocks})


@dataclass(frozen=True)
class BranchMeans:
    """Mean outputs over the probe batch, [layer, ordinary or start-of-text, D]; ``stream`` is after the layer."""

    attn: np.ndarray
    routed: np.ndarray
    shared: np.ndarray
    mlp: np.ndarray
    stream: np.ndarray


@dataclass(frozen=True)
class EditArm:
    name: str
    edit: Callable[[LayerEdits, BranchMeans], None]
    """Edits the stacked no-op ``LayerEdits`` in place."""
    full: bool = False
    experts_per_token: int | None = None
    """None keeps the checkpoint's count."""


def no_edit(edits: LayerEdits, means: BranchMeans) -> None:
    del edits, means


def without(*removals: tuple[str, tuple[int, ...]], mean: bool) -> Callable[[LayerEdits, BranchMeans], None]:
    """Remove each (branch, layers), leaving nothing or the branch's mean output in its place."""

    def edit(edits: LayerEdits, means: BranchMeans) -> None:
        for branch, layers in removals:
            index = list(layers)
            getattr(edits, f"{branch}_scale")[index] = 0.0
            if mean:
                getattr(edits, f"{branch}_fill")[index] = getattr(means, branch)[index]

    return edit


def spike_cancelled_first(layer: int) -> Callable[[LayerEdits, BranchMeans], None]:
    """Keep ``layer``'s mean MLP output out of the stream until the next attention has cancelled it.

    In exact arithmetic this changes nothing: attention still reads the mean. It only avoids rounding at that scale.
    """

    def edit(edits: LayerEdits, means: BranchMeans) -> None:
        offset = means.mlp[layer, 0]
        edits.mlp_offset[layer] = -offset
        edits.attn_read_offset[layer + 1] = offset
        edits.attn_fill[layer + 1, 0] = offset

    return edit


def spike_hidden(layer: int) -> Callable[[LayerEdits, BranchMeans], None]:
    """As ``spike_cancelled_first``, but the next attention no longer sees the mean either."""

    def edit(edits: LayerEdits, means: BranchMeans) -> None:
        spike_cancelled_first(layer)(edits, means)
        edits.attn_read_offset[layer + 1] = 0.0

    return edit


def spike_direction_dropped(layer: int) -> Callable[[LayerEdits, BranchMeans], None]:
    """Remove the mean's direction from ``layer``'s MLP output and from the next attention's output."""

    def edit(edits: LayerEdits, means: BranchMeans) -> None:
        offset = means.mlp[layer, 0]
        edits.mlp_drop[layer] = edits.attn_drop[layer + 1] = offset / np.linalg.norm(offset)

    return edit


def final_dimension_fixed(dimension: int, *, mean: bool) -> Callable[[LayerEdits, BranchMeans], None]:
    """Set one dimension of the last residual to zero or to its mean over ordinary tokens."""

    def edit(edits: LayerEdits, means: BranchMeans) -> None:
        edits.stream_scale[-1, dimension] = 0.0
        if mean:
            edits.stream_fill[-1, dimension] = means.stream[-1, 0, dimension]

    return edit


def build_arms(num_layers: int, spike_layer: int) -> tuple[EditArm, ...]:
    """Every arm, the most informative first. ``spike_layer``'s MLP writes what the next attention cancels."""
    every = tuple(range(num_layers))
    spike = (("routed", (spike_layer,)), ("shared", (spike_layer,)), ("attn", (spike_layer + 1,)))
    arms = [
        EditArm("baseline", no_edit, full=True),
        EditArm("spike-cancelled-first", spike_cancelled_first(spike_layer), full=True),
        EditArm("spike-hidden", spike_hidden(spike_layer), full=True),
        EditArm("spike-direction-dropped", spike_direction_dropped(spike_layer), full=True),
        EditArm("spike-writers-zero", without(*spike, mean=False), full=True),
        EditArm("spike-writers-mean", without(*spike, mean=True), full=True),
    ]
    for dimension in (1788, 3003):
        arms.append(EditArm(f"final-dim{dimension}-zero", final_dimension_fixed(dimension, mean=False), full=True))
        arms.append(EditArm(f"final-dim{dimension}-mean", final_dimension_fixed(dimension, mean=True), full=True))
    for mean, label in ((False, "zero"), (True, "mean")):
        for n in (*range(1, 13), 16, 20, 24, 32, 40, 48):
            full = n in ((1, 2, 3, 4, 6, 8, 12, 16, 24, 48) if not mean else (1, 2, 4, 8, 16))
            arms.append(EditArm(f"routed-first{n}-{label}", without(("routed", every[:n]), mean=mean), full=full))
        for n in (1, 2, 4, 8):
            arms.append(
                EditArm(f"routed-last{n}-{label}", without(("routed", every[-n:]), mean=mean), full=not mean and n < 8)
            )
    for k in (1, 2, 4, 6, 7):
        arms.append(EditArm(f"experts-per-token{k}", no_edit, full=True, experts_per_token=k))
    for mean, label in ((True, "mean"), (False, "zero")):
        for branch in BRANCHES:
            arms.extend(EditArm(f"{branch}-layer{i}-{label}", without((branch, (i,)), mean=mean)) for i in every)
    return tuple(arms)


@dataclass(frozen=True)
class BranchAblationConfig:
    base: NeuronAblationConfig
    spike_layer: int
    probe_rows: int
    output_path: str


def probe_batch(data: LmDataConfig, num_rows: int, seq_len: int) -> tuple[np.ndarray, list[str]]:
    """Leading windows of every validation set, taken evenly, and the set each row came from."""
    sets = data.tagged_eval_sets(Axis("position", seq_len))
    lengths = [asyncio.run(dataset.async_len()) for dataset, _ in sets]
    picks: list[tuple[int, int]] = []
    for window in range(max(lengths)):
        picks.extend((i, window) for i, length in enumerate(lengths) if window < length)
        if len(picks) >= num_rows:
            break
    if len(picks) < num_rows:
        raise ValueError(f"The validation sets hold only {len(picks)} windows of {seq_len} tokens")
    picks = sorted(picks[:num_rows])
    rows = []
    for i, (dataset, _) in enumerate(sets):
        for example in asyncio.run(dataset.get_batch([window for j, window in picks if j == i])):
            if isinstance(example, LmExample):
                example = grug_lm_example_from_named(example)
            rows.append(np.asarray(example.tokens).reshape(-1))
    return np.stack(rows).astype(np.int32), [sets[i][1][-1] for i, _ in picks]


def run_arms(config: BranchAblationConfig) -> None:
    base = config.base
    num_layers, hidden_dim = base.model.num_layers, base.model.hidden_dim
    tokens, row_sets = probe_batch(base.data, config.probe_rows, PROBE_SEQ_LEN)
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    to_dropless = functools.partial(_to_dropless_local, implementation=base.dropless_moe_implementation)
    cast = base.trainer.mp.cast_to_compute
    is_main = jax.process_index() == 0

    def is_done(path: StoragePath) -> bool:
        # Process 0 decides, so every rank skips the same work.
        return bool(multihost_utils.broadcast_one_to_all(np.int32(is_main and path.exists())))

    @jax.jit
    def branch_means(params, ids) -> dict[str, jax.Array]:
        is_bos = ids == BOS_ID
        weights = jnp.stack([~is_bos, is_bos]).astype(jnp.float32)
        nothing = jax.tree.map(lambda x: jnp.asarray(x[0]), LayerEdits.none(1, hidden_dim))

        def layer(x, block, mask, is_global):
            x, _, outputs = edited_layer(block, nothing, is_bos, x, mask, is_global, is_global)
            return x, {
                name: jnp.einsum("bsd,cbs->cd", out.astype(jnp.float32), weights, out_sharding=P())
                for name, out in outputs.items()
            }

        sums = scan_layers_open(to_dropless(cast(params)), ids, layer)[2]
        counts = jnp.maximum(jnp.sum(weights, axis=(1, 2)), 1.0)
        return {name: jax.sharding.reshard(total, P()) / counts[None, :, None] for name, total in sums.items()}

    @jax.jit
    def row_losses(model, ids) -> jax.Array:
        losses = to_dropless(cast(model)).next_token_loss(ids, None, mask=AttentionMask.causal(), reduction="none")
        return jax.sharding.reshard(jnp.mean(losses[:, :-1], axis=1), P())

    with set_mesh(mesh):
        evaluator = build_tagged_evaluator(
            data_config=base.data,
            max_seq_len=base.seq_len,
            mesh=mesh,
            eval_cfg=GrugEvalConfig(
                eval_batch_size=base.eval_tokens_per_batch // base.seq_len, compute_bpb=base.compute_bpb
            ),
            mp=base.trainer.mp,
            model_transform=to_dropless,
        )
        assert evaluator is not None
        params = load_checkpoint_params(base.model, base.checkpoint, mesh=mesh, mp=base.trainer.mp)
        sharding = jax.sharding.NamedSharding(mesh, _BATCH_SPEC)
        ids = jax.make_array_from_callback(tokens.shape, sharding, lambda index: tokens[index])
        means = BranchMeans(**{name: np.asarray(x) for name, x in branch_means(params, ids).items()})
        if is_main:
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **dataclasses.asdict(means), bos_tokens=(tokens == BOS_ID).sum())
            with fsspec.open(prefix_join(config.output_path, "means.npz"), "wb") as f:
                f.write(buffer.getvalue())

        def arm_model(arm: EditArm) -> EditedTransformer:
            edits = LayerEdits.none(num_layers, hidden_dim)
            arm.edit(edits, means)
            replicated = jax.sharding.NamedSharding(mesh, P())
            edits = jax.tree.map(
                lambda x: jax.make_array_from_callback(x.shape, replicated, lambda index: x[index]), edits
            )
            return edited_model(params, edits, arm.experts_per_token or base.model.num_experts_per_token)

        arms = build_arms(num_layers, config.spike_layer)
        plain = np.asarray(row_losses(params, ids))
        for arm in arms:
            path = StoragePath(prefix_join(config.output_path, f"probe/{arm.name}.json"))
            if is_done(path):
                continue
            began = time.monotonic()
            losses = np.asarray(row_losses(arm_model(arm), ids))
            if arm.name == "baseline":
                logger.info("UNEDITED worst row difference from the model %g", np.abs(losses - plain).max())
            if is_main:
                path.write_text(json.dumps({"losses": losses.tolist(), "sets": row_sets}))
                logger.info("PROBE %s %.5f in %.1fs", arm.name, losses.mean(), time.monotonic() - began)
        for arm in (arm for arm in arms if arm.full):
            path = StoragePath(prefix_join(config.output_path, f"arms/{arm.name}.json"))
            if is_done(path):
                continue
            with jax_config.enable_pgle(False):
                metrics = eval_model(evaluator, arm_model(arm), prefix=f"{EVAL_PREFIX}/seq_len_{base.seq_len}")
            if is_main:
                path.write_text(json.dumps({k: float(v) for k, v in metrics.items() if np.ndim(v) == 0}))
                logger.info("ARMRESULT %s", arm.name)


def _run_local(config: BranchAblationConfig) -> None:
    if config.base.tensorstore_cache_bytes is not None:
        set_jagged_array_read_cache_bytes(config.base.tensorstore_cache_bytes)
    config.base.trainer.initialize()
    run_arms(config)
    levanter.tracker.current_tracker().finish()


def run_branch_ablation(config: BranchAblationConfig) -> None:
    base = config.base
    _apply_hero_ep_runtime_defaults(
        inline_watch_enabled=False,
        processes_per_task=base.processes_per_task,
        moe_implementation=base.model.moe_implementation,
        remat_mode=base.model.remat_mode,
    )
    assert base.trainer.id is not None
    dispatch_grug_training_run(
        run_id=base.trainer.id,
        config=config,
        local_entrypoint=_run_local,
        resources=base.resources,
        processes_per_task=base.processes_per_task,
        max_retries_failure=MAX_RETRIES,
    )


@click.command()
@click.option("--run-id", required=True, help="Run identifier for the artifact name.")
@click.option("--checkpoint", default=MERGED_65K_CHECKPOINT, show_default=True, help="Checkpoint directory (step-N).")
@click.option("--spike-layer", default=46, show_default=True, help="Layer whose MLP output the next attention cancels.")
@build_options
def main(run_id: str, checkpoint: str, spike_layer: int) -> ArtifactStep[HeroThroughputResult]:
    # The same model, data, trainer and rack as the neuron ablation; only the work differs.
    step = build_neuron_ablation(run_id=run_id, checkpoint=checkpoint, arms=())

    def build_config(ctx: StepContext) -> BranchAblationConfig:
        base = step.build_config(ctx)
        return BranchAblationConfig(
            base=base,
            spike_layer=spike_layer,
            probe_rows=base.eval_tokens_per_batch // PROBE_SEQ_LEN,
            output_path=ctx.output_path,
        )

    return dataclasses.replace(step, run=run_branch_ablation, build_config=build_config)


if __name__ == "__main__":
    main()
