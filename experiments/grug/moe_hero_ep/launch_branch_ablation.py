# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score a hero checkpoint with parts of its layers removed.

Each arm edits the forward: it scales a layer's attention, routed-expert or shared-expert output, replaces it with its
mean, moves or removes a direction of the residual stream, or changes the number of routed experts per token. The edits
are arrays carried by the scanned block, so one compiled eval serves every arm with the same expert count.

Means are measured once, on the probe batch, separately for start-of-text tokens and all others.

Every arm is scored on the probe: one fixed batch of validation windows at 4096 tokens, so arms differ only by their
edit. It is also scored on random tokens that only copying predicts (``copy_rows``). Arms marked ``full`` also run the
dropless 65K Paloma and Uncheatable evals. Results go to ``<output>/probe/<name>.json`` and
``<output>/arms/<name>.json``; a retried job skips finished ones.
"""

import asyncio
import dataclasses
import functools
import io
import json
import logging
import operator
import re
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
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import compact_grug_mesh
from levanter.models.lm_model import LmExample
from levanter.store.jagged_array import set_jagged_array_read_cache_bytes
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.grug.dispatch import dispatch_grug_training_run
from experiments.grug.moe_hero_ep.copy_rows import COPY_KINDS, copy_rows, predicts
from experiments.grug.moe_hero_ep.edited_transformer import EditedTransformer, LayerEdits, edited_layer, edited_model
from experiments.grug.moe_hero_ep.hero_recipe import HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_neuron_ablation import (
    EVAL_PREFIX,
    MAX_RETRIES,
    MERGED_65K_CHECKPOINT,
    NeuronAblationConfig,
    build_neuron_ablation,
    load_checkpoint_params,
)
from experiments.grug.moe_hero_ep.launch_residual_log import BOS_ID, example_segment_ids, scan_layers_open
from experiments.grug.moe_hero_ep.model import Transformer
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
EARLY_LAYERS = 17
"""Every attention head below this layer writes less than 1% of the stream."""
CANCELLING_HEADS = (40, 1, 44, 2)
"""The heads of the hero's last layer that cancel its late spike, largest first."""
USEFUL_LAST_HEADS = ((40, 1), (40, 1, 43), (40, 1, 43, 44), (40, 1, 43, 44, 2, 39))
"""Sets of last-layer heads to keep, by how much removing each head alone costs. All others go together."""
COPY_ROWS_PER_KIND = 64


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
    mlp_convs_without_lookback: tuple[int, ...] = ()
    """Layers whose convolution after the MLP keeps only its current-token tap."""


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


def without_heads(layer: int, heads: tuple[int, ...]) -> Callable[[LayerEdits, BranchMeans], None]:
    """Zero some attention heads of one layer."""

    def edit(edits: LayerEdits, means: BranchMeans) -> None:
        del means
        edits.head_scale[layer, list(heads)] = 0.0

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


def without_mlp_conv_lookback(params: Transformer, layers: tuple[int, ...]) -> Transformer:
    if not layers:
        return params

    def kernel(model: Transformer) -> jax.Array:
        return model.stacked_blocks.stacked.sconv_mlp.weight  # [layer, tap, D], the current token first

    weight = kernel(params)
    keep = np.ones((*weight.shape[:2], 1), np.float32)
    keep[list(layers), 1:] = 0.0
    return eqx.tree_at(kernel, params, weight * jnp.asarray(keep, weight.dtype))


def build_arms(num_layers: int, num_heads: int, global_every: int, spike_layer: int) -> tuple[EditArm, ...]:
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
    for k in (1, 2, 4, 6, 7, 9, 10, 12, 16):
        arms.append(EditArm(f"experts-per-token{k}", no_edit, full=True, experts_per_token=k))
    for n in (1, 2, 4, 6, 8, 10, 12, 14, 16, 17, 18, 20, 24):
        arms.append(
            EditArm(f"attn-first{n}-zero", without(("attn", every[:n]), mean=False), full=n in (4, 8, 12, 17, 24))
        )
    early = every[:EARLY_LAYERS]
    for label, layers in (
        ("global", tuple(i for i in early if (i + 1) % global_every == 0)),
        ("local", tuple(i for i in early if (i + 1) % global_every != 0)),
    ):
        arms.append(EditArm(f"attn-first{EARLY_LAYERS}-{label}-zero", without(("attn", layers), mean=False)))
    for n in (4, 8, 17):
        arms.append(
            EditArm(f"attn-routed-first{n}-zero", without(("attn", every[:n]), ("routed", every[:n]), mean=False))
        )
    both = (("attn", every[:2]), ("routed", every[:2]))
    arms += [
        EditArm("early-attn2", without(("attn", every[:2]), mean=False), full=True),
        EditArm("early-attn2-routed2", without(*both, mean=False), full=True),
        EditArm("early-attn2-routed3", without(both[0], ("routed", every[:3]), mean=False), full=True),
        EditArm("early-attn2-routed2-layer1", without(*both, ("shared", (1,)), mean=False), full=True),
        # The stream after layer 0, or after layer 1, then depends on the token alone: a lookup table.
        EditArm(
            "early-table1",
            without(("attn", (0,)), ("routed", (0,)), mean=False),
            full=True,
            mlp_convs_without_lookback=(0,),
        ),
        EditArm("early-table2", without(*both, mean=False), full=True, mlp_convs_without_lookback=(0, 1)),
    ]
    for label, kept in (("largest", CANCELLING_HEADS[:1]), ("largest4", CANCELLING_HEADS)):
        others = tuple(h for h in range(num_heads) if h not in kept)
        arms.append(EditArm(f"spike-canceller-only-{label}", without_heads(spike_layer + 1, others), full=True))
    for kept in USEFUL_LAST_HEADS:
        others = tuple(h for h in range(num_heads) if h not in kept)
        label = "-".join(str(h) for h in kept)
        arms.append(EditArm(f"last-layer-heads-{label}", without_heads(spike_layer + 1, others), full=True))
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
    arm_pattern: str
    """Run the arms whose whole name matches this regular expression."""


@dataclass(frozen=True)
class ProbeBatch:
    tokens: np.ndarray
    segment_ids: np.ndarray
    """The document each token belongs to; attention stays inside one, as in training."""
    loss_weight: np.ndarray
    sets: list[str]
    """The validation set each row came from."""


def probe_batch(data: LmDataConfig, num_rows: int, seq_len: int) -> ProbeBatch:
    """Leading windows of every validation set, taken evenly."""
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
    rows, segments, weights = [], [], []
    for i, (dataset, _) in enumerate(sets):
        for example in asyncio.run(dataset.get_batch([window for j, window in picks if j == i])):
            if isinstance(example, LmExample):
                example = grug_lm_example_from_named(example)
            rows.append(np.asarray(example.tokens).reshape(-1))
            segments.append(example_segment_ids(example))
            weights.append(np.asarray(example.loss_weight).reshape(-1))
    return ProbeBatch(
        tokens=np.stack(rows).astype(np.int32),
        segment_ids=np.stack(segments).astype(np.int32),
        loss_weight=np.stack(weights).astype(np.float32),
        sets=[sets[i][1][-1] for i, _ in picks],
    )


def run_arms(config: BranchAblationConfig) -> None:
    base = config.base
    num_layers, hidden_dim, num_heads = base.model.num_layers, base.model.hidden_dim, base.model.num_heads
    probe = probe_batch(base.data, config.probe_rows, PROBE_SEQ_LEN)
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    to_dropless = functools.partial(_to_dropless_local, implementation=base.dropless_moe_implementation)
    cast = base.trainer.mp.cast_to_compute
    is_main = jax.process_index() == 0

    def is_done(path: StoragePath) -> bool:
        # Process 0 decides, so every rank skips the same work.
        return bool(multihost_utils.broadcast_one_to_all(np.int32(is_main and path.exists())))

    @jax.jit
    def branch_means(params, ids, segment_ids) -> dict[str, jax.Array]:
        is_bos = ids == BOS_ID
        weights = jnp.stack([~is_bos, is_bos]).astype(jnp.float32)
        nothing = jax.tree.map(lambda x: jnp.asarray(x[0]), LayerEdits.none(1, hidden_dim, num_heads))

        def layer(x, block, mask, is_global):
            x, _, outputs = edited_layer(block, nothing, is_bos, x, mask, is_global, is_global)
            return x, {
                name: jnp.einsum("bsd,cbs->cd", out.astype(jnp.float32), weights, out_sharding=P())
                for name, out in outputs.items()
            }

        sums = scan_layers_open(to_dropless(cast(params)), ids, segment_ids, layer)[2]
        counts = jnp.maximum(jnp.sum(weights, axis=(1, 2)), 1.0)
        return {name: jax.sharding.reshard(total, P()) / counts[None, :, None] for name, total in sums.items()}

    @jax.jit
    def row_losses(model, ids, segment_ids, loss_weight) -> jax.Array:
        mask = AttentionMask.causal().with_segment_ids(segment_ids)
        losses = to_dropless(cast(model)).next_token_loss(ids, None, mask=mask, reduction="none")
        row_means = jnp.sum(losses * loss_weight, axis=1) / jnp.sum(loss_weight, axis=1)
        return jax.sharding.reshard(row_means, P())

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

        def on_mesh(x: np.ndarray) -> jax.Array:
            return jax.make_array_from_callback(x.shape, sharding, functools.partial(operator.getitem, x))

        ids, segment_ids, loss_weight = (on_mesh(x) for x in (probe.tokens, probe.segment_ids, probe.loss_weight))
        copy_tokens, copied = copy_rows(np.random.default_rng(0), COPY_ROWS_PER_KIND, PROBE_SEQ_LEN)
        copy_arrays = tuple(on_mesh(x) for x in (copy_tokens, np.zeros_like(copy_tokens), predicts(copied)))
        means = BranchMeans(**{name: np.asarray(x) for name, x in branch_means(params, ids, segment_ids).items()})
        if is_main:
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **dataclasses.asdict(means), bos_tokens=(probe.tokens == BOS_ID).sum())
            with fsspec.open(prefix_join(config.output_path, "means.npz"), "wb") as f:
                f.write(buffer.getvalue())

        def arm_model(arm: EditArm) -> EditedTransformer:
            edits = LayerEdits.none(num_layers, hidden_dim, num_heads)
            arm.edit(edits, means)
            replicated = jax.sharding.NamedSharding(mesh, P())
            edits = jax.tree.map(
                lambda x: jax.make_array_from_callback(x.shape, replicated, lambda index: x[index]), edits
            )
            edited = without_mlp_conv_lookback(params, arm.mlp_convs_without_lookback)
            return edited_model(edited, edits, arm.experts_per_token or base.model.num_experts_per_token)

        arms = [
            a
            for a in build_arms(num_layers, num_heads, base.model.global_every, config.spike_layer)
            if re.fullmatch(config.arm_pattern, a.name)
        ]
        plain = np.asarray(row_losses(params, ids, segment_ids, loss_weight))
        for arm in arms:
            path = StoragePath(prefix_join(config.output_path, f"probe/{arm.name}.json"))
            if is_done(path):
                continue
            began = time.monotonic()
            model = arm_model(arm)
            losses = np.asarray(row_losses(model, ids, segment_ids, loss_weight))
            copy_losses = np.asarray(row_losses(model, *copy_arrays)).reshape(len(COPY_KINDS), -1)
            del model
            if arm.name == "baseline":
                logger.info("UNEDITED worst row difference from the model %g", np.abs(losses - plain).max())
            copy_by_kind = dict(zip(COPY_KINDS, copy_losses.tolist(), strict=True))
            if is_main:
                result = {"losses": losses.tolist(), "sets": probe.sets, "copy": copy_by_kind}
                path.write_text(json.dumps(result))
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
@click.option("--arms", default=".*", show_default=True, help="Regular expression an arm's whole name must match.")
@build_options
def main(run_id: str, checkpoint: str, spike_layer: int, arms: str) -> ArtifactStep[HeroThroughputResult]:
    # The same model, data, trainer and rack as the neuron ablation; only the work differs.
    step = build_neuron_ablation(run_id=run_id, checkpoint=checkpoint, arms=())

    def build_config(ctx: StepContext) -> BranchAblationConfig:
        base = step.build_config(ctx)
        return BranchAblationConfig(
            base=base,
            spike_layer=spike_layer,
            probe_rows=base.eval_tokens_per_batch // PROBE_SEQ_LEN,
            output_path=ctx.output_path,
            arm_pattern=arms,
        )

    return dataclasses.replace(step, run=run_branch_ablation, build_config=build_config)


if __name__ == "__main__":
    main()
