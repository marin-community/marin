# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One globally normalized Mochi optimizer update on packed Hero context shards."""

from dataclasses import dataclass
from enum import StrEnum
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
import numpy as np
import optax
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import AttentionMask
from levanter.grug.grug_moe import MOE_DROPPED_ASSIGNMENTS_METRIC

from experiments.grug.moe_hero_ep.hero_recipe import HERO_MASTER_PARAM_MODE, HERO_MIXED_PRECISION_BY_MASTER_PARAM_MODE
from experiments.grug.moe_hero_ep.model import Block, Transformer
from experiments.grug.moe_hero_ep.optimizer import GrugMoeMuonHConfig
from experiments.grug.moe_hero_ep.train import GrugTrainState, _router_bias, _tree_to_memory_kind
from experiments.post_training.mochi_levanter.objective import (
    HeadScores,
    PolicyConfig,
    policy_token_losses,
    projection_statistics,
)
from experiments.post_training.mochi_levanter.replay import PackedBatch

_BATCH_AXES = ("replica_dcn", "data", "expert")
_PRECISION = jmp.get_policy(HERO_MIXED_PRECISION_BY_MASTER_PARAM_MODE[HERO_MASTER_PARAM_MODE])


class Objective(StrEnum):
    NEXT_TOKEN = "next_token"
    PPO = "ppo"


@dataclass(frozen=True)
class LearnerConfig:
    objective: Objective
    policy: PolicyConfig
    optimizer: GrugMoeMuonHConfig
    total_steps: int
    offload_optimizer: bool
    packed_document_length: int | None = None


def put_batch(batch: PackedBatch, mesh: Mesh, *, microbatch_rows: int) -> PackedBatch:
    """Stage accumulation-major arrays. The leading axis stays local to each context and expert shard."""
    rows, width = batch.tokens.shape
    if rows % microbatch_rows or microbatch_rows % mesh.shape["expert"] or width % mesh.shape["context"]:
        raise ValueError("Packed rows must tile the learner's accumulation, expert and context axes")
    if not (np.isfinite(batch.loss_mask).all() and (batch.loss_mask >= 0).all() and batch.loss_mask.sum() > 0):
        raise ValueError("A training batch needs finite nonnegative weights and a positive denominator")
    if batch.advantages is not None:
        batch.require_replay_routes()

    def place(array):
        shape = (rows // microbatch_rows, microbatch_rows, *array.shape[1:])
        view = array.reshape(shape)
        # The next-token shift crosses context boundaries. Like Hero SFT, shift the
        # small integer token array before distributing labels to the projection.
        seq = None if array is batch.tokens else "context"
        sharding = NamedSharding(mesh, P(None, _BATCH_AXES, seq, *([None] * (array.ndim - 2))))
        return jax.make_array_from_callback(shape, sharding, lambda index: view[index])

    return jax.tree.map(place, batch)


def policy_scores(model: Transformer, batch: PackedBatch, config: LearnerConfig, *, monitor: bool):
    """Return temperature-adjusted scores, entropy and router diagnostics."""
    mask = AttentionMask.causal().with_segment_ids(batch.segment_ids)
    hidden, router = model(
        batch.tokens,
        mask=mask,
        replay_experts=batch.replay_experts,
        packed_document_length=config.packed_document_length,
    )
    labels = jnp.pad(batch.tokens[:, 1:], ((0, 0), (0, 1)))
    ids = jax.sharding.reshard(labels, P(_BATCH_AXES, "context"))[..., None]
    if batch.score_topk_indices is not None:
        candidates = jnp.where((batch.loss_mask > 0)[..., None], batch.score_topk_indices, 0)
        ids = jnp.concatenate((ids, candidates), axis=-1)
    scores, entropy = projection_statistics(
        hidden,
        model.output_proj,
        ids,
        loss_mask=batch.loss_mask,
        temperature=config.policy.temperature,
        report_entropy=monitor,
    )
    return scores, entropy, router


@jax.custom_jvp
def _layer_weight(master: jax.Array, target: jax.Array) -> jax.Array:
    # Preserve the BF16 rounding even when the layer immediately widens a norm or bias.
    return jax.lax.optimization_barrier(master.astype(target.dtype))


@_layer_weight.defjvp
def _layer_weight_jvp(primals, tangents):
    return _layer_weight(*primals), tangents[1]


def _run_layer(master: Block, target: Block, *args):
    layer = jax.tree.map(_layer_weight, master, target)
    return layer(*args)


def _compute_model(params: Transformer) -> Transformer:
    # The scan checkpoints this callable, so
    # the forward reads and casts just one layer of FP32 weights at a time.
    # The BF16 target receives the scan's gradients, exactly as for a whole-model
    # cast. Its primal values are unused and XLA can drop the full BF16 stack.
    compute = _PRECISION.cast_to_compute(params)
    master = jax.lax.stop_gradient(params.stacked_blocks.stacked)
    layers = jax.tree_util.Partial(_run_layer, master, compute.stacked_blocks.stacked)
    return eqx.tree_at(lambda model: model.stacked_blocks.stacked, compute, layers)


def _numerator(params: Transformer, batch: PackedBatch, config: LearnerConfig, *, monitor: bool):
    model = _compute_model(params)
    if config.objective is Objective.NEXT_TOKEN:
        loss, metrics = model.next_token_loss(
            batch.tokens,
            batch.loss_mask,
            mask=AttentionMask.causal().with_segment_ids(batch.segment_ids),
            packed_document_length=config.packed_document_length,
            reduction="sum",
            return_router_metrics=True,
        )
        return loss, (metrics[MOE_DROPPED_ASSIGNMENTS_METRIC], None)

    if batch.advantages is None or batch.rollout_logprobs is None or batch.replay_experts is None:
        raise ValueError("Mochi PPO requires finalized advantages, behavior logprobs and replay routes")
    scores, entropy, router = policy_scores(model, batch, config, monitor=monitor)
    head = None
    if batch.score_topk_indices is not None:
        if batch.score_behavior_logprobs is None:
            raise ValueError("Score centering requires behavior top-k probabilities")
        head = HeadScores(scores[..., 1:], batch.score_behavior_logprobs, batch.score_old_logprobs)
    losses = policy_token_losses(
        scores[..., 0],
        advantages=batch.advantages,
        loss_mask=batch.loss_mask,
        rollout_logprobs=batch.rollout_logprobs,
        old_logprobs=batch.old_logprobs,
        correction_weights=batch.correction_weights,
        config=config.policy,
        head=head,
    )
    statistics = None
    if entropy is not None:
        entropy_sum = jnp.sum(jnp.where(batch.loss_mask > 0, entropy * batch.loss_mask, 0.0))
        nonfinite_loss = (batch.loss_mask > 0) & ~jnp.isfinite(losses)
        statistics = (scores[..., 0], entropy_sum, router["replayed_tokens"], nonfinite_loss)
    return jnp.sum(losses), (router["capacity_overflow_per_layer"], statistics)


def initialize_learner(model: Transformer, config: LearnerConfig) -> GrugTrainState:
    """Start with a fresh optimizer on already restored, frozen-bias Mochi parameters."""
    optimizer = config.optimizer.build(config.total_steps)

    @jax.jit
    def init(params):
        state = optimizer.init(params)
        if config.offload_optimizer:
            state = _tree_to_memory_kind(state, "pinned_host")
        return GrugTrainState(
            step=jax.sharding.reshard(jnp.zeros((), jnp.int32), P()),
            params=params,
            master_params=None,
            opt_state=state,
            ema_params=None,
            pending_qb_betas=-_router_bias(params),
        )

    return init(model)


def _reload_after_backward(host_tree, grad_norm: jax.Array):
    # Make the copy depend on a scalar that reads the full
    # gradient. Otherwise XLA can keep the reload live throughout the layer scan.
    _, ready = jax.lax.optimization_barrier((grad_norm, host_tree))
    return _tree_to_memory_kind(ready, "device")


def loss_totals(mask: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return the normalization weight and exact count of scored actions."""
    # Fractional weights affect normalization. FP32 cannot represent every count above 2**24.
    return jnp.sum(mask, dtype=jnp.float32), jnp.count_nonzero(mask > 0)


def batch_gradients(weights: Transformer, batch: PackedBatch, config: LearnerConfig, *, monitor: bool = False):
    """Return token-mean gradients and named metrics for diagnostics and the donated update."""
    if not weights.config.report_capacity_overflow:
        raise ValueError("The Mochi learner requires report_capacity_overflow to detect dropped assignments")
    denominator, loss_tokens = loss_totals(batch.loss_mask)

    def gradients(microbatch):
        def loss(params):
            numerator, auxiliary = _numerator(params, microbatch, config, monitor=monitor)
            return numerator / denominator, auxiliary

        return jax.value_and_grad(loss, has_aux=True)(weights)

    if batch.tokens.shape[0] == 1:
        (loss, (drops, statistics)), grads = gradients(jax.tree.map(lambda x: x[0], batch))
        statistics = jax.tree.map(lambda x: x[None], statistics)
    elif config.offload_optimizer:
        # The FP32 sum is another 35 GiB per GPU on EP16 CP4. Keep it off
        # device across backward passes. The first pass initializes the sum.
        (loss, (drops, first_stats)), first = gradients(jax.tree.map(lambda x: x[0], batch))
        total = _tree_to_memory_kind(first, "pinned_host")

        def add_microbatch(previous, microbatch):
            metrics, grad = gradients(microbatch)
            reloaded = _reload_after_backward(previous, optax.global_norm(grad))
            return jax.tree.map(jnp.add, reloaded, grad), metrics

        if batch.tokens.shape[0] == 2:
            # With just one addition we can hand the sum directly to the optimizer.
            grads, (last_loss, (last_drops, last_stats)) = add_microbatch(total, jax.tree.map(lambda x: x[-1], batch))
            grads = jax.lax.optimization_barrier(grads)
            loss = loss + last_loss
            drops = drops + last_drops
            statistics = jax.tree.map(lambda a, b: jnp.stack((a, b)), first_stats, last_stats)
        else:
            # Include the last pass in the scan. A one-iteration middle scan
            # gets unrolled and overlaps two backward workspaces on three-pass batches.

            def accumulate_host(previous, microbatch):
                summed, metrics = add_microbatch(previous, microbatch)
                return _tree_to_memory_kind(summed, "pinned_host"), metrics

            remaining = jax.tree.map(lambda x: x[1:], batch)
            total, (values, (overflow, rest_stats)) = jax.lax.scan(accumulate_host, total, remaining)
            loss = loss + values.sum()
            drops = drops + overflow.sum(axis=0)
            statistics = jax.tree.map(lambda a, b: jnp.concatenate((a[None], b)), first_stats, rest_stats)
            grads = _tree_to_memory_kind(total, "device")
    else:

        def accumulate(total, microbatch):
            auxiliary, grad = gradients(microbatch)
            return jax.tree.map(jnp.add, total, grad), auxiliary

        grads, (values, (overflow, statistics)) = jax.lax.scan(accumulate, jax.tree.map(jnp.zeros_like, weights), batch)
        loss = values.sum()
        drops = overflow.sum(axis=0)

    grad_norm = optax.global_norm(grads)
    metrics = {"grad_norm": grad_norm, "loss": loss, "dropped": drops, "loss_tokens": loss_tokens}
    if statistics is not None:
        actions, entropy_sums, replayed, nonfinite_loss = statistics
        metrics["replayed_tokens"] = replayed.sum()
        metrics["action_log_probs"] = jax.sharding.reshard(actions, P(None, _BATCH_AXES, "context"))
        metrics["policy_entropy"] = entropy_sums.sum() / denominator
        metrics["nonfinite_loss"] = jax.sharding.reshard(nonfinite_loss, P(None, _BATCH_AXES, "context"))
        metrics["nonfinite_loss_tokens"] = jnp.count_nonzero(nonfinite_loss)
        # A finite norm proves every gradient element finite. Only a nonfinite norm rereads the gradient.
        # The float32 count is exact up to 2**24 elements; larger counts only need their magnitude.
        metrics["nonfinite_grad"] = jax.lax.cond(
            jnp.isfinite(grad_norm),
            lambda: jnp.float32(0),
            lambda: sum(jnp.sum(~jnp.isfinite(g), dtype=jnp.float32) for g in jax.tree.leaves(grads)),
        )
    return grads, metrics


def make_update(config: LearnerConfig, *, monitor: bool = False):
    """Compile one optimizer application regardless of how many microbatches tile the input."""
    optimizer = config.optimizer.build(config.total_steps)

    # Repeated token IDs accumulate into the same embedding row. Require ordered
    # reductions for XLA-generated operations as well as the attention kernel.
    @partial(jax.jit, donate_argnums=(0,), compiler_options={"xla_gpu_exclude_nondeterministic_ops": True})
    def update(state: GrugTrainState, batch: PackedBatch):
        grads, metrics = batch_gradients(state.params, batch, config, monitor=monitor)
        opt_state = (
            _reload_after_backward(state.opt_state, metrics["grad_norm"])
            if config.offload_optimizer
            else state.opt_state
        )
        updates, opt_state = optimizer.update(grads, opt_state, state.params)
        params = optax.apply_updates(state.params, updates)
        # Reapplying QB from the SFT betas would re-center a rounded BF16 export.
        params = eqx.tree_at(_router_bias, params, _router_bias(state.params))
        if config.offload_optimizer:
            opt_state = _tree_to_memory_kind(opt_state, "pinned_host")
        next_state = GrugTrainState(
            step=state.step + 1,
            params=params,
            master_params=None,
            opt_state=opt_state,
            ema_params=None,
            pending_qb_betas=state.pending_qb_betas,
        )
        return next_state, {**metrics, "step": next_state.step}

    return update
