# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Find what the hero's late residual spike is for.

Layer 46's MLP writes a large vector along one direction, sized by the token, and one head of layer 47 writes its
negative. Between the two, the spike can act only through what layer 47's attention reads. This job caches the stream
that layer 46's MLP reads, then reruns the rest of the network under variants that control which heads see the spike and
how large they see it, and that remove what the cancelling head writes. Per token it records the loss, the entropy of
the prediction, its divergence from the unedited prediction, and the size of the final stream.

The spike is taken out of the stream exactly after layer 47's attention in every variant that changes it, so a variant
differs only through what the heads read and write.

It also asks whether a simpler output layer could do the same job. With the spike and the cancelling head's output both
gone, it fits corrections to the logits on half of the rows (``FITS``) and scores them on the other half.
"""

import dataclasses
import functools
import io
import logging
import operator
from dataclasses import dataclass
from enum import StrEnum

import click
import equinox as eqx
import fsspec
import jax
import jax.numpy as jnp
import levanter.tracker
import numpy as np
import optax
from haliax.partitioning import set_mesh
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import AttentionMask, fa4_cute_segment_bounds
from levanter.grug.sharding import compact_grug_mesh
from levanter.store.jagged_array import set_jagged_array_read_cache_bytes
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from rigging.filesystem.storage_path import prefix_join

from experiments.grug.dispatch import dispatch_grug_training_run
from experiments.grug.moe_hero_ep.hero_recipe import HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_branch_ablation import PROBE_SEQ_LEN, probe_batch
from experiments.grug.moe_hero_ep.launch_neuron_ablation import (
    MERGED_65K_CHECKPOINT,
    NeuronAblationConfig,
    build_neuron_ablation,
    load_checkpoint_params,
)
from experiments.grug.moe_hero_ep.launch_residual_log import BOS_ID, block_outputs, scan_layers_open
from experiments.grug.moe_hero_ep.model import Block, Transformer
from experiments.grug.moe_hero_ep.train import _apply_hero_ep_runtime_defaults, _to_dropless_local

logger = logging.getLogger(__name__)

_BATCH_SPEC = P(("replica_dcn", "data", "expert"), None)
_STREAM_SPEC = P(*_BATCH_SPEC, None)
HIGH_SPIKE = 3000.0
LOW_SPIKE = 50.0


class Sees(StrEnum):
    """The spike a head finds in the stream it reads."""

    OWN = "own"
    LOW = "low"
    HIGH = "high"


class Writes(StrEnum):
    """What becomes of the cancelling head's output."""

    ALL = "all"
    ALONG = "along"
    """Only the part along the spike."""
    ACROSS = "across"
    """Only the part at right angles to the spike."""
    FIXED = "fixed"
    """Only the part along the head's own mean output across the spike: one vector times a scalar."""
    NOTHING = "nothing"


@dataclass(frozen=True)
class Variant:
    canceller_sees: Sees = Sees.OWN
    others_see: Sees = Sees.OWN
    canceller_writes: Writes = Writes.ALL
    others_write: bool = True
    remove_spike: bool = True
    """Take the spike's direction out of the stream after the attention. False leaves the model's own cancelling."""


WITHOUT_MECHANISM = "canceller writes nothing"
VARIANTS = {
    "unedited": Variant(remove_spike=False),
    "spike removed after": Variant(),
    "others see low": Variant(others_see=Sees.LOW),
    "others see high": Variant(others_see=Sees.HIGH),
    "canceller sees low": Variant(canceller_sees=Sees.LOW),
    "canceller sees high": Variant(canceller_sees=Sees.HIGH),
    "all see low": Variant(canceller_sees=Sees.LOW, others_see=Sees.LOW),
    "all see high": Variant(canceller_sees=Sees.HIGH, others_see=Sees.HIGH),
    "canceller writes one fixed vector": Variant(canceller_writes=Writes.FIXED),
    "canceller writes across the spike only": Variant(canceller_writes=Writes.ACROSS),
    WITHOUT_MECHANISM: Variant(canceller_writes=Writes.NOTHING),
    "canceller writes nothing, others see low": Variant(canceller_writes=Writes.NOTHING, others_see=Sees.LOW),
    "others write nothing": Variant(others_write=False),
    "no attention": Variant(canceller_writes=Writes.NOTHING, others_write=False),
}


@dataclass(frozen=True)
class Fit:
    """Which corrections to the logits are trained. ``s`` is the token's spike size over HIGH_SPIKE."""

    scaled_bias: bool = False
    """Add ``s`` times one vector, given as a hidden state that goes through the output projection."""
    scaled_temperature: bool = False
    """Multiply the logits by ``exp(t * s)``."""
    sees_spike: bool = True
    """False sets ``s`` to 1 for every token, which leaves a constant bias and temperature."""


FITS = {
    "scalar times bias": Fit(scaled_bias=True),
    "scalar temperature": Fit(scaled_temperature=True),
    "both": Fit(scaled_bias=True, scaled_temperature=True),
    "both, constant": Fit(scaled_bias=True, scaled_temperature=True, sees_spike=False),
}
FIT_STEPS = 400
FIT_LEARNING_RATE = 1e-2


@dataclass(frozen=True)
class SpikeProbeConfig:
    base: NeuronAblationConfig
    spike_layer: int
    canceller: int
    """The head of the next layer that cancels the spike."""
    means_path: str
    num_rows: int
    output_path: str


def _along(x: jax.Array, direction: jax.Array) -> jax.Array:
    return jnp.einsum("bsd,d->bs", x.astype(jnp.float32), direction)[..., None]


def heads_only(block: Block, keep: np.ndarray) -> Block:
    """``block`` whose attention writes only the heads in the boolean ``keep``."""
    scale = jnp.repeat(jnp.asarray(keep, block.attn.w_o.dtype), block.attn.cfg.inferred_head_dim)[:, None]
    return eqx.tree_at(lambda b: b.attn.w_o, block, block.attn.w_o * scale)


def document_mask(sliding_window: int, segment_ids: jax.Array, is_global: bool) -> AttentionMask:
    """The mask one hero layer uses when it runs outside the layer scan."""
    window = None if is_global else sliding_window
    mask = AttentionMask(is_causal=True, sliding_window=window, segment_ids=(segment_ids, segment_ids))
    batch, seq_len = segment_ids.shape
    bounds, valid = fa4_cute_segment_bounds(mask, batch_size=batch, seq_len=seq_len, sliding_window=window)
    whole = AttentionMask(is_causal=True, sliding_window=None, segment_ids=(segment_ids, segment_ids))
    return whole.with_fa4_bounds(*(jax.sharding.reshard(x, _BATCH_SPEC) for x in (bounds, valid)))


def stream_around_mlp(model: Transformer, at: int, ids, segment_ids) -> tuple[jax.Array, jax.Array]:
    """The stream that layer ``at``'s MLP reads, and what that MLP writes."""

    def layer(carry, block, mask, is_global):
        attn_out, mlp_out = block_outputs(block, carry, mask, is_global)
        after_attn = carry + attn_out
        return after_attn + mlp_out, None

    # The scan runs the layers below; layer ``at`` follows, opened up.
    below = eqx.tree_at(
        lambda m: m.stacked_blocks.stacked, model, jax.tree.map(lambda x: x[:at], model.stacked_blocks.stacked)
    )
    x = scan_layers_open(below, ids, segment_ids, layer)[1]
    block = jax.tree.map(lambda leaf: leaf[at], model.stacked_blocks.stacked)
    is_global = (at + 1) % model.config.global_every == 0
    mask = document_mask(model.config.sliding_window, segment_ids, is_global)
    attn_out, mlp_out = block_outputs(block, x, mask, is_global)
    return x + attn_out, mlp_out


def finish_last_block(model: Transformer, block: Block, x, ids, segment_ids) -> tuple[jax.Array, jax.Array, jax.Array]:
    """From the stream after the last attention: the final stream, the hidden state, and log probabilities."""
    mlp_in = block.mlp_gated_norm(block.rms_mlp(x))
    valid = jnp.ones(ids.shape, dtype=bool, out_sharding=_BATCH_SPEC)
    out = block.mlp(mlp_in, valid)[0]
    for shared in block.shared or ():
        out = out + shared(mlp_in)
    x = x + (block.sconv_mlp(out, segment_ids) if block.sconv_mlp is not None else out)
    hidden = model.final_gated_norm(model.final_norm(x))
    logits = jnp.einsum("bsd,dv->bsv", hidden, model.output_proj, out_sharding=_STREAM_SPEC).astype(jnp.float32)
    return x, hidden, jax.nn.log_softmax(logits)


def run_probe(config: SpikeProbeConfig) -> dict[str, np.ndarray]:
    base, spike = config.base, config.spike_layer
    if spike + 2 != base.model.num_layers:
        raise ValueError("The cancelling layer must be the last one")
    num_heads = base.model.num_heads
    with fsspec.open(config.means_path, "rb") as f:
        mean = np.load(io.BytesIO(f.read()))["mlp"][spike, 0]
    unit = np.asarray(mean / np.linalg.norm(mean), np.float32)
    probe = probe_batch(base.data, config.num_rows, PROBE_SEQ_LEN)
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    to_dropless = functools.partial(_to_dropless_local, implementation=base.dropless_moe_implementation)
    cast = base.trainer.mp.cast_to_compute

    def on_mesh(x):
        return jax.make_array_from_callback(
            x.shape, jax.sharding.NamedSharding(mesh, _BATCH_SPEC), functools.partial(operator.getitem, x)
        )

    last_layers_mask = functools.partial(document_mask, base.model.sliding_window)

    @jax.jit
    def stream_before_cancelling(params, ids, segment_ids):
        return stream_around_mlp(to_dropless(cast(params)), spike, ids, segment_ids)

    @functools.partial(jax.jit, static_argnames="variant")
    def finish(params, before, mlp_out, ids, segment_ids, fixed, reference, variant: Variant):
        model = to_dropless(cast(params))
        block = jax.tree.map(lambda leaf: leaf[spike + 1], model.stacked_blocks.stacked)
        mask = last_layers_mask(segment_ids, True)
        u = jnp.asarray(unit)
        ordinary = jnp.where(ids == BOS_ID, 0.0, 1.0)[..., None]
        size = _along(mlp_out, u)

        def seen(sees: Sees):
            if sees == Sees.OWN:
                return before + mlp_out
            target = LOW_SPIKE if sees == Sees.LOW else HIGH_SPIKE
            shifted = mlp_out.astype(jnp.float32) + ordinary * (target - size) * u
            return (before.astype(jnp.float32) + shifted).astype(before.dtype)

        def attention(heads: np.ndarray, sees: Sees):
            part = heads_only(block, heads)
            x = seen(sees)
            out = part.attn(
                part.attn_gated_norm(part.rms_attn(x)), mask, disable_rope=jnp.array(True), is_global=jnp.array(True)
            )
            return part.sconv_attn(out, segment_ids) if part.sconv_attn is not None else out

        is_canceller = np.arange(num_heads) == config.canceller
        x = before.astype(jnp.float32) + mlp_out.astype(jnp.float32)
        if variant.others_write:
            x = x + attention(~is_canceller, variant.others_see).astype(jnp.float32)
        if variant.canceller_writes != Writes.NOTHING:
            out = attention(is_canceller, variant.canceller_sees).astype(jnp.float32)
            along = _along(out, u) * u
            across = out - along
            x = (
                x
                + {
                    Writes.ALL: out,
                    Writes.ALONG: along,
                    Writes.ACROSS: across,
                    Writes.FIXED: along + _along(across, fixed) * fixed,
                }[variant.canceller_writes]
            )
        if variant.remove_spike:
            # Leave the small amount along the spike that the stream held before it.
            x = x - ordinary * (_along(x, u) - _along(before, u)) * u
        x = x.astype(before.dtype)
        x, hidden, logp = finish_last_block(model, block, x, ids, segment_ids)
        labels = jax.nn.one_hot(jnp.pad(ids[:, 1:], ((0, 0), (0, 1))), logp.shape[-1], dtype=jnp.float32)
        reads = {
            "loss": -jnp.sum(logp * labels, axis=-1),
            "entropy": -jnp.sum(jnp.exp(logp) * logp, axis=-1),
            "stream_norm": jnp.linalg.norm(x.astype(jnp.float32), axis=-1),
            "hidden_norm": jnp.linalg.norm(hidden.astype(jnp.float32), axis=-1),
        }
        if reference is not None:
            reads["kl"] = jnp.sum(jnp.exp(reference) * (reference - logp), axis=-1)
        return {name: jax.sharding.reshard(value, P()) for name, value in reads.items()}, logp, hidden

    @jax.jit
    def canceller_write(params, before, mlp_out, ids, segment_ids):
        """Mean output of the cancelling head at right angles to the spike, and its logit effect beside the spike's."""
        model = to_dropless(cast(params))
        block = heads_only(
            jax.tree.map(lambda leaf: leaf[spike + 1], model.stacked_blocks.stacked),
            np.arange(num_heads) == config.canceller,
        )
        x = before + mlp_out
        out = block.attn(
            block.attn_gated_norm(block.rms_attn(x)),
            last_layers_mask(segment_ids, True),
            disable_rope=jnp.array(True),
            is_global=jnp.array(True),
        ).astype(jnp.float32)
        u = jnp.asarray(unit)
        across = out - _along(out, u) * u
        big = jnp.where((ids != BOS_ID) & (_along(mlp_out, u)[..., 0] > HIGH_SPIKE / 2), 1.0, 0.0)
        mean = jnp.einsum("bsd,bs->d", across, big, out_sharding=P()) / jnp.sum(big)
        spread = jnp.sum(jnp.sum(jnp.square(across - mean), axis=-1) * big) / jnp.sum(big)
        directions = {"spike": u, "across": mean / jnp.linalg.norm(mean)}
        directions |= {f"dim{i}": jax.nn.one_hot(i, len(unit)) for i in (1788, 3003) if i < len(unit)}
        proj = jax.sharding.reshard(model.output_proj, P(None, _BATCH_SPEC[0])).astype(jnp.float32)
        weight = model.final_norm.weight
        stats = {"across_mean": mean, "across_spread": jnp.sqrt(spread)}
        stats["unembedding_gain"] = jnp.sqrt(jnp.sum(jnp.square(proj)) / len(unit))
        for name, vector in directions.items():
            logits = jnp.einsum("d,dv->v", vector * weight, proj)
            stats[f"logits_{name}"] = logits - jnp.mean(logits)
        return {name: jax.sharding.reshard(value, P()) for name, value in stats.items()}, {
            "canceller_along": jax.sharding.reshard(_along(out, u)[..., 0], P()),
            "canceller_across": jax.sharding.reshard(jnp.linalg.norm(across, axis=-1), P()),
            "spike_size": jax.sharding.reshard(_along(mlp_out, u)[..., 0], P()),
            "norm_before": jax.sharding.reshard(jnp.linalg.norm(before.astype(jnp.float32), axis=-1), P()),
        }

    def fit_logits(params, hidden, spike_size, ids, weight, fit: Fit):
        """Train one Fit; per-token losses and entropies of every row, and what it learned."""
        proj = jax.sharding.reshard(params.output_proj, P(None, None)).astype(jnp.float32)
        labels = jnp.pad(ids[:, 1:], ((0, 0), (0, 1)))
        scalar = spike_size if fit.sees_spike else jnp.ones_like(spike_size)
        learned = {"bias": jnp.zeros(proj.shape[0]), "temperature": jnp.zeros(())}
        trained = {"bias": float(fit.scaled_bias), "temperature": float(fit.scaled_temperature)}
        optimizer = optax.adam(optax.cosine_decay_schedule(FIT_LEARNING_RATE, FIT_STEPS))

        def log_probs(learned, proj, hidden, scalar):
            logits = jnp.einsum("bsd,dv->bsv", hidden.astype(jnp.float32), proj, out_sharding=_STREAM_SPEC)
            logits = logits * jnp.exp(learned["temperature"] * scalar)[..., None]
            return jax.nn.log_softmax(logits + scalar[..., None] * jnp.einsum("d,dv->v", learned["bias"], proj))

        def token_losses(logp, labels):
            return -jnp.sum(logp * jax.nn.one_hot(labels, logp.shape[-1], dtype=jnp.float32), axis=-1)

        @jax.jit
        def step(learned, state, proj, hidden, scalar, labels, weight):
            def objective(learned):
                return jnp.sum(token_losses(log_probs(learned, proj, hidden, scalar), labels) * weight) / jnp.sum(weight)

            grads = jax.grad(objective)(learned)
            grads = {name: jax.sharding.reshard(grad, P()) * trained[name] for name, grad in grads.items()}
            updates, state = optimizer.update(grads, state)
            return optax.apply_updates(learned, updates), state

        @jax.jit
        def score(learned, proj, hidden, scalar, labels):
            logp = log_probs(learned, proj, hidden, scalar)
            entropy = -jnp.sum(jnp.exp(logp) * logp, axis=-1)
            return jax.sharding.reshard(token_losses(logp, labels), P()), jax.sharding.reshard(entropy, P())

        state = optimizer.init(learned)
        for _ in range(FIT_STEPS):
            learned, state = step(learned, state, proj, hidden, scalar, labels, weight)
        losses, entropy = score(learned, proj, hidden, scalar, labels)
        return np.asarray(losses), np.asarray(entropy), {name: np.asarray(value) for name, value in learned.items()}

    with set_mesh(mesh):
        params = load_checkpoint_params(base.model, base.checkpoint, mesh=mesh, mp=base.trainer.mp)
        ids, segment_ids = on_mesh(probe.tokens), on_mesh(probe.segment_ids)
        before, mlp_out = stream_before_cancelling(params, ids, segment_ids)
        stats, per_token = canceller_write(params, before, mlp_out, ids, segment_ids)
        out = {"tokens": probe.tokens, "loss_weight": probe.loss_weight, "sets": np.asarray(probe.sets)}
        out |= {name: np.asarray(value) for name, value in (stats | per_token).items()}
        fixed = jnp.asarray(out["across_mean"] / np.linalg.norm(out["across_mean"]))
        spike_size = on_mesh(out["spike_size"] / HIGH_SPIKE)
        # Neighbouring rows come from the same validation set, so both halves cover every set.
        is_train = np.arange(len(probe.tokens)) % 2 == 0
        out["is_train"] = is_train
        reference = None
        for name, variant in VARIANTS.items():
            reads, logp, hidden = finish(params, before, mlp_out, ids, segment_ids, fixed, reference, variant)
            if reference is None:
                reference = logp
            del logp
            if name == WITHOUT_MECHANISM:
                hidden_without = hidden
            out |= {f"{key}/{name}": np.asarray(value) for key, value in reads.items()}
            loss = np.average(out[f"loss/{name}"], weights=probe.loss_weight)
            entropy = np.average(out[f"entropy/{name}"], weights=probe.loss_weight)
            logger.info("SPIKE %s loss %.4f entropy %.4f", name, loss, entropy)

        del reference
        train_weight = on_mesh(probe.loss_weight * is_train[:, None])
        for name, fit in FITS.items():
            losses, entropy, learned = fit_logits(params, hidden_without, spike_size, ids, train_weight, fit)
            out |= {f"loss/fit {name}": losses, f"entropy/fit {name}": entropy}
            out |= {f"fit {name}/{key}": value for key, value in learned.items()}
            test = probe.loss_weight * ~is_train[:, None]
            logger.info("SPIKE fit %s test loss %.4f", name, np.average(losses, weights=test))
        for name in ("unedited", WITHOUT_MECHANISM):
            logger.info("SPIKE %s test loss %.4f", name, np.average(out[f"loss/{name}"], weights=test))

        @jax.jit
        def own_losses(params, ids, segment_ids):
            mask = AttentionMask.causal().with_segment_ids(segment_ids)
            losses = to_dropless(cast(params)).next_token_loss(ids, None, mask=mask, reduction="none")
            return jax.sharding.reshard(losses, P())

        out["loss/model"] = np.asarray(own_losses(params, ids, segment_ids))
        logger.info("SPIKE model loss %.4f", np.average(out["loss/model"], weights=probe.loss_weight))
    return out


def _run_local(config: SpikeProbeConfig) -> None:
    if config.base.tensorstore_cache_bytes is not None:
        set_jagged_array_read_cache_bytes(config.base.tensorstore_cache_bytes)
    config.base.trainer.initialize()
    arrays = run_probe(config)
    if jax.process_index() == 0:
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        with fsspec.open(prefix_join(config.output_path, "spike.npz"), "wb") as f:
            f.write(buffer.getvalue())
    levanter.tracker.current_tracker().finish()


def run_spike_probe(config: SpikeProbeConfig) -> None:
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
    )


@click.command()
@click.option("--run-id", required=True, help="Run identifier for the artifact name.")
@click.option("--means", required=True, help="means.npz written by launch_branch_ablation.")
@click.option("--checkpoint", default=MERGED_65K_CHECKPOINT, show_default=True, help="Checkpoint directory (step-N).")
@build_options
def main(run_id: str, means: str, checkpoint: str) -> ArtifactStep[HeroThroughputResult]:
    step = build_neuron_ablation(run_id=run_id, checkpoint=checkpoint, arms=())

    def build_config(ctx: StepContext) -> SpikeProbeConfig:
        return SpikeProbeConfig(
            base=step.build_config(ctx),
            spike_layer=46,
            canceller=40,
            means_path=means,
            num_rows=128,
            output_path=ctx.output_path,
        )

    return dataclasses.replace(step, run=run_spike_probe, build_config=build_config)


if __name__ == "__main__":
    main()
