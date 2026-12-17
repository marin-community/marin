# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Find what the hero's last attention does to the prediction, and whether something simpler can do it.

On uncertain tokens layer 46's MLP writes a large vector (the spike). One head of layer 47, the canceller, removes it;
the others, mainly head 1, answer it by writing a fixed vector that makes the prediction more certain. This job asks:

- Route: the other heads' output can act through the last MLP, directly on the logits, through the size of the stream
  that the final norm divides by, or through the final gate. Every combination is scored (``Route``).
- Shape: per token, how much of the change in the prediction is one temperature, one fixed logit bias, or both. The
  best values for each token are solved for, so this bounds what any such mechanism could recover.
- Replacement: with those heads gone, or with the spike's neurons and all of layer 47's attention gone, small learned
  corrections (``CORRECTIONS``) are fitted on some windows and scored on others. They are fitted to the intact model
  too, since a correction may help by itself.
"""

import dataclasses
import functools
import io
import itertools
import logging
import operator
from dataclasses import dataclass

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
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import compact_grug_mesh
from levanter.store.jagged_array import set_jagged_array_read_cache_bytes
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from rigging.filesystem.storage_path import prefix_join

from experiments.grug.dispatch import dispatch_grug_training_run
from experiments.grug.moe_hero_ep.hero_recipe import HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_branch_ablation import PROBE_SEQ_LEN, probe_batch
from experiments.grug.moe_hero_ep.launch_gate_probe import _gate
from experiments.grug.moe_hero_ep.launch_neuron_ablation import (
    MERGED_65K_CHECKPOINT,
    NeuronAblationConfig,
    build_neuron_ablation,
    load_checkpoint_params,
)
from experiments.grug.moe_hero_ep.launch_residual_log import BOS_ID
from experiments.grug.moe_hero_ep.launch_spike_probe import (
    HIGH_SPIKE,
    _along,
    document_mask,
    heads_only,
    stream_around_mlp,
)
from experiments.grug.moe_hero_ep.model import Transformer
from experiments.grug.moe_hero_ep.train import _apply_hero_ep_runtime_defaults, _to_dropless_local

logger = logging.getLogger(__name__)

_BATCH_SPEC = P(("replica_dcn", "data", "expert"), None)
_STREAM_SPEC = P(*_BATCH_SPEC, None)
WITH_ABOVE = 5 / 6
SHARP_HEAD = 1
NEWTON_STEPS = 12
KNOTS = 8
FIT_STEPS = 400
FIT_LEARNING_RATE = 3e-3
SPIKE_NEURONS = (12, 64)
"""How many of the neurons that write most of the spike are removed."""


@dataclass(frozen=True)
class Route:
    """Which parts of the end of the network see the heads' output."""

    mlp: bool = True
    direct: bool = True
    norm: bool = True
    gate: bool = True


@dataclass(frozen=True)
class Correction:
    """``logits * exp(t) + g * (bias @ output_proj)``, with ``t`` and ``g`` one number per token."""

    temperature: str | None = None
    """What ``t`` is computed from: ``constant``, ``spike``, ``entropy`` (of the logits themselves) or ``stream``."""
    bias: str | None = None


CORRECTIONS = {
    "constant temperature": Correction(temperature="constant"),
    "constant temperature and bias": Correction(temperature="constant", bias="constant"),
    "temperature from spike": Correction(temperature="spike"),
    "temperature from entropy": Correction(temperature="entropy"),
    "temperature from stream": Correction(temperature="stream"),
    "bias from spike": Correction(bias="spike"),
    "bias from stream": Correction(bias="stream"),
    "temperature and bias from spike": Correction(temperature="spike", bias="spike"),
    "temperature and bias from stream": Correction(temperature="stream", bias="stream"),
}


@dataclass(frozen=True)
class SharpeningConfig:
    base: NeuronAblationConfig
    spike_layer: int
    canceller: int
    means_path: str
    origin_path: str
    """The npz of ``launch_spike_origin`` for this checkpoint, which ranks the neurons that write the spike."""
    batch_rows: int
    fit_batches: int
    output_path: str


def ramp(values: jax.Array, low: float, high: float) -> jax.Array:
    """Piecewise-linear features of a scalar: [..., KNOTS], summing to one."""
    place = jnp.clip((values - low) / (high - low), 0.0, 1.0) * (KNOTS - 1)
    return jnp.maximum(1.0 - jnp.abs(place[..., None] - jnp.arange(KNOTS)), 0.0)


def without_neurons(params: Transformer, layer: int, neurons: np.ndarray) -> Transformer:
    """Silence some of a layer's shared-expert neurons, numbered across the experts side by side."""
    shared = params.stacked_blocks.stacked.shared
    width = shared[0].w_down.shape[1]
    edited = []
    for i, expert in enumerate(shared):
        keep = np.ones((expert.w_down.shape[0], width, 1), np.float32)
        keep[layer, neurons[neurons // width == i] % width] = 0.0
        edited.append(dataclasses.replace(expert, w_down=expert.w_down * jnp.asarray(keep, expert.w_down.dtype)))
    return eqx.tree_at(lambda m: m.stacked_blocks.stacked.shared, params, type(shared)(edited))


def save(config: SharpeningConfig, arrays: dict[str, np.ndarray]) -> None:
    if jax.process_index() != 0:
        return
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    with fsspec.open(prefix_join(config.output_path, "sharpening.npz"), "wb") as f:
        f.write(buffer.getvalue())


def run_probe(config: SharpeningConfig) -> dict[str, np.ndarray]:
    base, spike = config.base, config.spike_layer
    num_heads, hidden_dim = base.model.num_heads, base.model.hidden_dim
    if spike + 2 != base.model.num_layers:
        raise ValueError("The cancelling layer must be the last one")
    with fsspec.open(config.means_path, "rb") as f:
        mean = np.load(io.BytesIO(f.read()))["mlp"][spike, 0]
    unit = np.asarray(mean / np.linalg.norm(mean), np.float32)
    with fsspec.open(config.origin_path, "rb") as f:
        contribution = np.load(io.BytesIO(f.read()))["neuron_contribution"]
    writers = np.argsort(contribution[1] - contribution[2])
    num_batches = config.fit_batches + 1
    probe = probe_batch(base.data, num_batches * config.batch_rows, PROBE_SEQ_LEN)
    # Neighbouring rows come from the same validation set, so every batch covers every set. Batch 0 is scored.
    batches = [np.arange(i, len(probe.tokens), num_batches) for i in range(num_batches)]
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    to_dropless = functools.partial(_to_dropless_local, implementation=base.dropless_moe_implementation)
    cast = base.trainer.mp.cast_to_compute
    is_canceller = np.arange(num_heads) == config.canceller
    is_sharp = np.arange(num_heads) == SHARP_HEAD

    def on_mesh(x):
        sharding = jax.sharding.NamedSharding(mesh, _BATCH_SPEC)
        return jax.make_array_from_callback(x.shape, sharding, functools.partial(operator.getitem, x))

    def replicated(tree):
        return jax.tree.map(lambda x: jax.sharding.reshard(x, P()), tree)

    def last_block(params):
        model = to_dropless(cast(params))
        return model, jax.tree.map(lambda leaf: leaf[spike + 1], model.stacked_blocks.stacked)

    @jax.jit
    def streams(params, ids, segment_ids):
        """The stream before the spike, after both writers, and what groups of the last attention's heads write."""
        model, block = last_block(params)
        before, mlp_out = stream_around_mlp(model, spike, ids, segment_ids)
        u = jnp.asarray(unit)
        mask = document_mask(base.model.sliding_window, segment_ids, True)
        x = before + mlp_out

        def attention(heads: np.ndarray):
            part = heads_only(block, heads)
            normed = part.attn_gated_norm(part.rms_attn(x))
            out = part.attn(normed, mask, disable_rope=jnp.array(True), is_global=jnp.array(True))
            return (part.sconv_attn(out, segment_ids) if part.sconv_attn is not None else out).astype(jnp.float32)

        cancelled = attention(is_canceller)
        others, sharp = attention(~is_canceller), attention(is_sharp)
        ordinary = (ids != BOS_ID)[..., None].astype(jnp.float32)

        def without_spike(stream):
            return stream - ordinary * (_along(stream, u) - _along(before, u)) * u

        after = x.astype(jnp.float32)
        off = without_spike(after + cancelled)
        others, sharp = (y - ordinary * _along(y, u) * u for y in (others, sharp))
        return {"off": off, "others": others, "sharp": sharp, "no_attention": after}, _along(mlp_out, u)[..., 0]

    def finish(model, block, off, added, segment_ids, route: Route):
        """Final hidden state from the stream ``off`` after the last attention plus ``added``, along some routes."""
        dtype = base.trainer.mp.compute_dtype
        on = off + added
        mlp_in = block.mlp_gated_norm(block.rms_mlp((on if route.mlp else off).astype(dtype)))
        valid = jnp.ones(off.shape[:2], dtype=bool, out_sharding=_BATCH_SPEC)
        out = block.mlp(mlp_in, valid)[0]
        for shared in block.shared or ():
            out = out + shared(mlp_in)
        out = block.sconv_mlp(out, segment_ids) if block.sconv_mlp is not None else out
        on, off = on + out.astype(jnp.float32), off + out.astype(jnp.float32)
        size = jnp.mean(jnp.square(on if route.norm else off), axis=-1, keepdims=True)
        normed = (on if route.direct else off) * jax.lax.rsqrt(size + model.final_norm.eps) * model.final_norm.weight
        gate_in = model.final_norm((on if route.gate else off).astype(dtype))
        return normed * _gate(model.final_gated_norm, gate_in)

    def logits_of(hidden, proj):
        return jnp.einsum("bsd,dv->bsv", hidden, proj, out_sharding=_STREAM_SPEC)

    def projection(params):
        return jax.sharding.reshard(params.output_proj, P(None, None)).astype(jnp.float32)

    def token_losses(logp, ids):
        labels = jax.nn.one_hot(jnp.pad(ids[:, 1:], ((0, 0), (0, 1))), logp.shape[-1], dtype=jnp.float32)
        return -jnp.sum(logp * labels, axis=-1)

    def entropies(logp):
        return -jnp.sum(jnp.exp(logp) * logp, axis=-1)

    @functools.partial(jax.jit, static_argnames="route")
    def final_hidden(params, off, added, segment_ids, route: Route):
        model, block = last_block(params)
        return finish(model, block, off, added, segment_ids, route)

    @jax.jit
    def score(params, hidden, ids):
        logp = jax.nn.log_softmax(logits_of(hidden, projection(params)))
        norm = jnp.linalg.norm(hidden, axis=-1)
        return replicated({"loss": token_losses(logp, ids), "entropy": entropies(logp), "hidden_norm": norm})

    @jax.jit
    def mean_bias(params, with_heads, without, weight):
        """Mean change in centred logits that the heads cause."""
        change = logits_of(with_heads - without, projection(params))
        bias = jnp.einsum("bsv,bs->v", change, weight, out_sharding=P()) / jnp.sum(weight)
        return bias - jnp.mean(bias)

    @jax.jit
    def best_shapes(params, with_heads, without, bias):
        """Per token, the temperature and bias size that bring ``without`` closest to ``with_heads``."""
        proj = projection(params)
        target = jax.nn.log_softmax(logits_of(with_heads, proj))
        logits = logits_of(without, proj)
        logits = logits - jax.lax.stop_gradient(jnp.max(logits, axis=-1, keepdims=True))
        p = jnp.exp(target)
        wanted = jnp.stack([jnp.sum(p * logits, axis=-1), jnp.einsum("bsv,v->bs", p, bias)], axis=-1)

        def log_q(theta):
            return jax.nn.log_softmax(theta[..., :1] * logits + theta[..., 1:] * bias)

        def divergence(theta):
            return jnp.sum(p * (target - log_q(theta)), axis=-1)

        out = {"kl_none": divergence(jnp.zeros((*logits.shape[:2], 2)).at[..., 0].set(1.0))}
        for name, free in (("temperature", (1.0, 0.0)), ("bias", (0.0, 1.0)), ("both", (1.0, 1.0))):
            free = jnp.asarray(free)

            def newton(theta, _, free=free):
                q = jnp.exp(log_q(theta))
                a, b = jnp.sum(q * logits, axis=-1), jnp.einsum("bsv,v->bs", q, bias)
                aa = jnp.sum(q * jnp.square(logits), axis=-1) - a * a
                bb = jnp.einsum("bsv,v->bs", q, jnp.square(bias)) - b * b
                ab = jnp.einsum("bsv,bsv,v->bs", q, logits, bias) - a * b
                grad = (jnp.stack([a, b], axis=-1) - wanted) * free
                aa, bb, ab = aa * free[0] + 1e-4, bb * free[1] + 1e-4, ab * free[0] * free[1]
                det = jnp.maximum(aa * bb - ab * ab, 1e-9)
                change = jnp.stack([bb * grad[..., 0] - ab * grad[..., 1], aa * grad[..., 1] - ab * grad[..., 0]], -1)
                return theta - jnp.clip(change / det[..., None], -0.5, 0.5) * free, None

            start = jnp.zeros((*logits.shape[:2], 2)).at[..., 0].set(1.0)
            start = jax.sharding.reshard(start, _STREAM_SPEC)
            theta = jax.lax.scan(newton, start, None, length=NEWTON_STEPS)[0]
            out |= {f"kl_{name}": divergence(theta), f"best_{name}": theta}
        return replicated(out)

    def corrected(learned, correction: Correction, proj, hidden, size):
        logits = logits_of(hidden, proj)
        scaled = hidden / jnp.sqrt(jnp.mean(jnp.square(hidden), axis=-1, keepdims=True) + 1e-6)

        def scalar(source: str | None, weights):
            if source is None:
                return jnp.zeros(hidden.shape[:2], out_sharding=_BATCH_SPEC)
            if source == "constant":
                return jnp.broadcast_to(weights["constant"], hidden.shape[:2])
            if source == "stream":
                return jnp.einsum("bsd,d->bs", scaled, weights["stream"]) + weights["constant"]
            values, high = (
                (size / HIGH_SPIKE, 1.0) if source == "spike" else (entropies(jax.nn.log_softmax(logits)), 8.0)
            )
            return jnp.einsum("bsk,k->bs", ramp(values, 0.0, high), weights["ramp"])

        # Left to itself, XLA may build the bias term whole on every device.
        temperature, gain = (
            jax.sharding.reshard(x, _BATCH_SPEC)
            for x in (scalar(correction.temperature, learned["temperature"]), scalar(correction.bias, learned["gain"]))
        )
        logits = logits * jnp.exp(temperature)[..., None]
        if correction.bias is not None:
            # The projection is split over tokens like the logits, so the bias term never exists whole.
            logits = logits + logits_of(gain[..., None] * learned["bias"], proj)
        return jax.nn.log_softmax(logits)

    optimizer = optax.adam(optax.cosine_decay_schedule(FIT_LEARNING_RATE, FIT_STEPS))

    @functools.partial(jax.jit, static_argnames="correction")
    def fit_step(learned, state, proj, hidden, size, ids, weight, correction: Correction):
        def objective(learned):
            logp = corrected(learned, correction, proj, hidden, size)
            return jnp.sum(token_losses(logp, ids) * weight) / jnp.sum(weight)

        updates, state = optimizer.update(replicated(jax.grad(objective)(learned)), state)
        return optax.apply_updates(learned, updates), state

    @functools.partial(jax.jit, static_argnames="correction")
    def fit_score(learned, proj, hidden, size, ids, correction: Correction):
        logp = corrected(learned, correction, proj, hidden, size)
        return replicated({"loss": token_losses(logp, ids), "entropy": entropies(logp)})

    def fit(proj, hiddens, sizes, ids, weights, correction: Correction):
        scalar = {"constant": jnp.zeros(()), "stream": jnp.zeros(hidden_dim), "ramp": jnp.zeros(KNOTS)}
        # A zero gain and a zero bias would each keep the other at zero.
        gain = scalar | {"constant": jnp.ones(()), "ramp": jnp.ones(KNOTS)}
        learned = {"temperature": scalar, "gain": gain, "bias": jnp.zeros(hidden_dim)}
        learned = jax.device_put(learned, jax.sharding.NamedSharding(mesh, P()))
        state = optimizer.init(learned)
        for step in range(FIT_STEPS):
            i = 1 + step % config.fit_batches
            learned, state = fit_step(learned, state, proj, hiddens[i], sizes[i], ids[i], weights[i], correction)
        return fit_score(learned, proj, hiddens[0], sizes[0], ids[0], correction), learned

    with set_mesh(mesh):
        params = load_checkpoint_params(base.model, base.checkpoint, mesh=mesh, mp=base.trainer.mp)
        proj = jax.jit(projection)(params)
        ids, segment_ids, weights = [], [], []
        for rows in batches:
            ids.append(on_mesh(probe.tokens[rows]))
            segment_ids.append(on_mesh(probe.segment_ids[rows]))
            weights.append(on_mesh((probe.loss_weight[rows] * (probe.tokens[rows] != BOS_ID)).astype(np.float32)))
        scored = batches[0]
        weight = np.asarray(jax.jit(replicated)(weights[0]))
        out = {"tokens": probe.tokens[scored], "segment_ids": probe.segment_ids[scored], "weight": weight}
        out |= {"sets": np.asarray(probe.sets)[scored], "writers": writers}

        def keep(name: str, reads: dict) -> None:
            out.update({f"{key}/{name}": np.asarray(value).astype(np.float32) for key, value in reads.items()})
            logger.info("SHARP %s loss %.4f", name, np.average(out[f"loss/{name}"], weights=weight))

        parts = [streams(params, x, s) for x, s in zip(ids, segment_ids, strict=True)]
        sizes = [size for _, size in parts]
        streams_of = [part for part, _ in parts]
        del parts
        size = np.asarray(jax.jit(replicated)(sizes[0]))
        out["spike_size"] = size
        zero = jax.jit(jnp.zeros_like)(streams_of[0]["off"])

        # Where the heads' output takes effect.
        first = streams_of[0]
        for choices in itertools.product((False, True), repeat=4):
            route = Route(*choices)
            names = [field.name for field in dataclasses.fields(Route) if getattr(route, field.name)]
            for heads in ("others", "sharp"):
                hidden = final_hidden(params, first["off"], first[heads], segment_ids[0], route)
                keep(f"{heads} through {'+'.join(names) or 'nothing'}", score(params, hidden, ids[0]))

        # What kind of change it is.
        intact = final_hidden(params, first["off"], first["others"], segment_ids[0], Route())
        bare = final_hidden(params, first["off"], zero, segment_ids[0], Route())
        carries = on_mesh((weight * (size > WITH_ABOVE * HIGH_SPIKE)).astype(np.float32))
        bias = mean_bias(params, intact, bare, carries)
        out["mean_bias"] = np.asarray(bias)
        out |= {name: np.asarray(value) for name, value in best_shapes(params, intact, bare, bias).items()}
        for name in ("none", "temperature", "bias", "both"):
            logger.info("SHARP best %s leaves KL %.4f", name, np.average(out[f"kl_{name}"], weights=weight))

        # One vector scaled by the spike's size, with no attention at all from those heads.
        average = jax.jit(lambda x, w: jnp.einsum("bsd,bs->d", x, w, out_sharding=P()) / jnp.sum(w))
        vector = average(first["others"], carries)
        out["mean_write"] = np.asarray(vector)
        scaled_vector = jax.jit(lambda s, v: jnp.clip(s / HIGH_SPIKE, 0.0, 1.0)[..., None] * v)(sizes[0], vector)
        keep(
            "vector times spike",
            score(params, final_hidden(params, first["off"], scaled_vector, segment_ids[0], Route()), ids[0]),
        )
        del intact, bare, scaled_vector, first
        save(config, out)

        def fit_all(system: str, hiddens) -> None:
            keep(system, score(params, hiddens[0], ids[0]))
            for name, correction in CORRECTIONS.items():
                reads, learned = fit(proj, hiddens, sizes, ids, weights, correction)
                keep(f"{system} + {name}", reads)
                for path, value in jax.tree_util.tree_leaves_with_path(learned):
                    out[f"learned/{system} + {name}{jax.tree_util.keystr(path)}"] = np.asarray(value)
            save(config, out)

        for system, heads in (("intact", "others"), ("other heads gone", None)):
            fit_all(
                system,
                [
                    final_hidden(params, part["off"], zero if heads is None else part[heads], s, Route())
                    for part, s in zip(streams_of, segment_ids, strict=True)
                ],
            )
        del streams_of
        for count in SPIKE_NEURONS:
            edited = without_neurons(params, spike, writers[:count])
            parts = [streams(edited, x, s) for x, s in zip(ids, segment_ids, strict=True)]
            out[f"spike_size/without {count} neurons"] = np.asarray(jax.jit(replicated)(parts[0][1]))
            whole = final_hidden(edited, parts[0][0]["off"], parts[0][0]["others"], segment_ids[0], Route())
            keep(f"{count} neurons gone", score(edited, whole, ids[0]))
            hiddens = [
                final_hidden(edited, part["no_attention"], zero, s, Route())
                for (part, _), s in zip(parts, segment_ids, strict=True)
            ]
            del parts, whole, edited
            fit_all(f"{count} neurons and last attention gone", hiddens)

        @jax.jit
        def own_losses(params, ids, segment_ids):
            mask = AttentionMask.causal().with_segment_ids(segment_ids)
            losses = to_dropless(cast(params)).next_token_loss(ids, None, mask=mask, reduction="none")
            return jax.sharding.reshard(losses, P())

        keep("model", {"loss": own_losses(params, ids[0], segment_ids[0])})
    return out


def _run_local(config: SharpeningConfig) -> None:
    if config.base.tensorstore_cache_bytes is not None:
        set_jagged_array_read_cache_bytes(config.base.tensorstore_cache_bytes)
    config.base.trainer.initialize()
    save(config, run_probe(config))
    levanter.tracker.current_tracker().finish()


def run_sharpening(config: SharpeningConfig) -> None:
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
@click.option("--checkpoint", default=MERGED_65K_CHECKPOINT, show_default=True, help="Checkpoint directory (step-N).")
@click.option("--means", required=True, help="means.npz of a branch ablation of this checkpoint.")
@click.option("--origin", required=True, help="Spike origin npz of this checkpoint.")
@build_options
def main(run_id: str, checkpoint: str, means: str, origin: str) -> ArtifactStep[HeroThroughputResult]:
    step = build_neuron_ablation(run_id=run_id, checkpoint=checkpoint, arms=())

    def build_config(ctx: StepContext) -> SharpeningConfig:
        return SharpeningConfig(
            base=step.build_config(ctx),
            spike_layer=46,
            canceller=40,
            means_path=means,
            origin_path=origin,
            batch_rows=128,
            fit_batches=4,
            output_path=ctx.output_path,
        )

    return dataclasses.replace(step, run=run_sharpening, build_config=build_config)


if __name__ == "__main__":
    main()
