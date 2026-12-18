# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import functools
from typing import Callable, Optional, ParamSpec, TypeVar, cast

import equinox as eqx
import haliax as hax
from levanter.gradients import CustomGradientAccumulation, accumulate_gradients
import jax
import jax.numpy as jnp
from haliax import Axis
from haliax.partitioning import ResourceAxis
from haliax.util import is_named_array
from jax.lax import with_sharding_constraint
from jax.sharding import PartitionSpec

from levanter.metrics import Metric, ReductionType
from levanter.metrics import fold as fold_metric
from levanter.pipeline import reshape_array_into_microbatches
from levanter.utils.jax_utils import zeros_like_tree
from levanter.utils.types import LossAux, LossValueAndGrad

Args = ParamSpec("Args")
R = TypeVar("R")


def _weighted_microbatch(result: LossValueAndGrad):
    (loss, aux), grads = result
    weight = jnp.asarray(aux.weight, dtype=jnp.result_type(aux.weight, jnp.float32))
    loss = _scale(loss, weight)
    grads = _map_ordinary_grads(lambda g: _scale(g, weight), grads)
    return (loss, LossAux(aux.metrics, weight)), grads


def _accumulate_microbatch(accumulator, result):
    (acc_loss, acc_aux), acc_gradients = accumulator
    (loss, aux), gradients = result
    metrics = jax.tree.map(fold_metric, acc_aux.metrics, aux.metrics, is_leaf=lambda leaf: isinstance(leaf, Metric))
    total = LossAux(metrics, acc_aux.weight + aux.weight)
    return (acc_loss + loss, total), accumulate_gradients(acc_gradients, gradients)


def _average_microbatches(total):
    (loss, aux), grads = total
    denominator = jnp.where(aux.weight > 0, aux.weight, 1.0)
    grads = _map_ordinary_grads(lambda g: _unscale(g, denominator), grads)
    return (_unscale(loss, denominator), aux), grads


def microbatched_arrays(fn: Callable[..., LossValueAndGrad], microbatch_size: int) -> Callable[..., LossValueAndGrad]:
    """Accumulate gradients of a raw-array batch without changing its placement.

    ``fn(batch, **kwargs)`` returns ``((loss, aux), gradients)``. Every
    nonscalar array in ``batch`` leads with the same example dimension; scalar
    and Python leaves, and keyword arguments other than ``key``, are shared.
    Losses and ordinary gradients are weighted by ``LossAux.weight``. Custom
    gradient state uses its own reduction without averaging. Metrics retain
    their own reductions. When a batch is split, each microbatch gets a distinct RNG key.
    """
    if microbatch_size <= 0:
        raise ValueError("microbatch_size must be positive")

    @functools.wraps(fn)
    def wrapped(batch, **kwargs):
        leaves = [leaf for leaf in jax.tree.leaves(batch) if eqx.is_array(leaf) and leaf.ndim > 0]
        if not leaves:
            raise ValueError("A raw-array batch must contain a nonscalar array")
        batch_size = leaves[0].shape[0]
        if any(leaf.shape[0] != batch_size for leaf in leaves):
            raise ValueError("Every nonscalar batch array must have the same leading example dimension")
        if microbatch_size >= batch_size:
            return fn(batch, **kwargs)
        if batch_size % microbatch_size:
            raise ValueError("Batch size must be divisible by microbatch_size")
        num_microbatches = batch_size // microbatch_size
        mapped, shared = eqx.partition(batch, lambda leaf: eqx.is_array(leaf) and leaf.ndim > 0)
        mapped = jax.tree.map(lambda leaf: reshape_array_into_microbatches(leaf, num_microbatches), mapped)
        keys = kwargs.get("key")
        shared_kwargs = {name: value for name, value in kwargs.items() if name != "key"}
        if keys is not None:
            keys = jax.random.split(keys, num_microbatches)

        def evaluate(microbatch, key):
            arguments = {**shared_kwargs, "key": key} if "key" in kwargs else shared_kwargs
            return _weighted_microbatch(fn(eqx.combine(microbatch, shared), **arguments))

        shape = cast(
            LossValueAndGrad,
            eqx.filter_eval_shape(
                evaluate, jax.tree.map(lambda leaf: leaf[0], mapped), None if keys is None else keys[0]
            ),
        )

        def zero(leaf):
            if isinstance(leaf, jax.ShapeDtypeStruct):
                return jnp.zeros(leaf.shape, leaf.dtype, out_sharding=leaf.sharding)
            return leaf

        def identity(metric):
            value = jnp.zeros_like(zero(metric._value))
            if metric.reduction is ReductionType.MAX:
                bound = (
                    False
                    if jnp.issubdtype(value.dtype, jnp.bool_)
                    else (-jnp.inf if jnp.issubdtype(value.dtype, jnp.inexact) else jnp.iinfo(value.dtype).min)
                )
                value = jnp.full_like(value, bound)
            elif metric.reduction is ReductionType.MIN:
                bound = (
                    True
                    if jnp.issubdtype(value.dtype, jnp.bool_)
                    else (jnp.inf if jnp.issubdtype(value.dtype, jnp.inexact) else jnp.iinfo(value.dtype).max)
                )
                value = jnp.full_like(value, bound)
            return Metric(value, jnp.zeros_like(zero(metric._count)), metric.reduction)

        (loss_shape, aux_shape), gradient_shapes = shape
        metrics = jax.tree.map(identity, aux_shape.metrics, is_leaf=lambda leaf: isinstance(leaf, Metric))
        initial = (
            (zero(loss_shape), LossAux(metrics, zero(aux_shape.weight))),
            jax.tree.map(zero, gradient_shapes),
        )

        def accumulate(accumulator, inputs):
            return _accumulate_microbatch(accumulator, evaluate(*inputs)), None

        total, _ = jax.lax.scan(accumulate, initial, (mapped, keys))
        return _average_microbatches(total)

    return wrapped


# TODO: should we use a custom_jvp on microbatched?


# cf https://github.com/google-research/t5x/blob/main/t5x/trainer.py#L617
def microbatched(
    fn: Callable[Args, R],
    Batch: Axis,
    microbatch_size: int,
    accum_axis_mapping,
    compute_axis_mapping,
    patch_in_rng_key: Optional[str] = "key",
    accum_dtype: Optional[jnp.dtype] = None,
) -> Callable[Args, R]:
    """
    Wraps a gradient-and-loss function so it runs over microbatches and accumulates the results.

    ``fn`` must return ``((loss, aux), grads)`` as produced by
    ``eqx.filter_value_and_grad(loss_fn, has_aux=True)``, with ``aux`` a ``LossAux``. Each microbatch
    reports its mean loss and the denominator used to compute it; a weight of one counts that mean
    equally with the others. The wrapper scales the loss and ordinary gradients by that weight and
    divides their sums by the total weight. Custom gradient state and metrics use their own
    reductions. Named arrays with ``Batch`` and plain arrays whose leading dimension is ``Batch.size``
    are split; other inputs are reused for every microbatch.

    Zero-weight microbatches must report finite loss and ordinary gradients, and a zero total weight
    yields zero loss and ordinary gradients.

    Args:
        fn: the value-and-grad function to wrap.
        Batch: the batch axis.
        microbatch_size: how many examples to process at once (must divide the batch size).
        accum_axis_mapping:  the axis mapping for the accumulator (typically this is the same as the params)
        compute_axis_mapping:  the axis mapping for the computation (typically this is the same as the inputs)
        patch_in_rng_key: if provided, this kwarg will be split, 1 for each accum step. It won't work if the
            PRNGKey is passed in as a positional argument.
        accum_dtype: the dtype of floating point values in the accumulator. If None, this will be inferred from the return type of `fn`.

    Returns:
        a function that splits the batch into microbatches, calls the function on each microbatch, and
        accumulates the results.
    """
    batch_size = Batch.size
    data_axis_size = hax.partitioning.physical_axis_size(Batch, compute_axis_mapping)
    if data_axis_size is None:
        raise ValueError(f"{Batch} axis must be sharded")
    physical_axis_name = hax.partitioning.physical_axis_name(Batch, compute_axis_mapping)
    assert physical_axis_name is not None

    if microbatch_size <= 0:
        raise ValueError(f"Bad value for {microbatch_size=}")

    if microbatch_size >= batch_size:
        return fn

    num_micro_steps = batch_size // microbatch_size

    if num_micro_steps <= 0:
        raise ValueError(
            f"microbatch_size ({microbatch_size}) must be less than batch size ({batch_size}) or divisible into it"
        )

    Microbatch = Batch.resize(microbatch_size)
    AccumStep = Axis("accum_step", num_micro_steps)
    if num_micro_steps * microbatch_size != batch_size:
        raise ValueError(
            "Batch size must be an integer multiple of microbatch_size. "
            f"Got batch size {batch_size} and microbatch_size {microbatch_size}."
        )

    def weighted_value_and_grad(*args, **kwargs):
        return _weighted_microbatch(cast(LossValueAndGrad, fn(*args, **kwargs)))

    @functools.wraps(fn)
    def wrapped_fn(*args, **kwargs):

        # first, determine the shape and make accumulator arrays
        r_shape = eqx.filter_eval_shape(weighted_value_and_grad, *args, **kwargs)
        acc = zeros_like_tree(r_shape, accum_axis_mapping, accum_dtype)

        # then, reshape the inputs from (Batch, ...) to (AccumStep, Microbatch, ...)

        # Special handling for PRNGKey: it comes in as a single key, but we need to split it for each microbatch
        key = kwargs.get(patch_in_rng_key, None)
        if key is not None:
            key = jax.random.split(key, num_micro_steps)
            kwargs = kwargs.copy()
            kwargs.pop(patch_in_rng_key)

        def is_batched(value):
            if isinstance(value, hax.NamedArray):
                return value.has_axis(Batch.name)
            return isinstance(value, jnp.ndarray) and value.ndim > 0 and value.shape[0] == Batch.size

        def is_input_leaf(value):
            return is_named_array(value) or isinstance(value, CustomGradientAccumulation)

        batched_inputs, unbatched_inputs = eqx.partition((args, kwargs), is_batched, is_leaf=is_input_leaf)
        batched_inputs = _reshape_for_microbatch(Batch, Microbatch, AccumStep, batched_inputs, compute_axis_mapping)

        def loop(acc, microbatch_and_key):
            microbatch_inputs, key = microbatch_and_key
            microbatch, microbatch_kwargs = eqx.combine(microbatch_inputs, unbatched_inputs, is_leaf=is_input_leaf)
            with jax.named_scope("compute"):
                microbatch_kwargs = microbatch_kwargs.copy()
                if key is not None:
                    microbatch_kwargs[patch_in_rng_key] = key
                result = weighted_value_and_grad(*microbatch, **microbatch_kwargs)

            with jax.named_scope("accum"):
                return hax.shard_with_axis_mapping(_accumulate_microbatch(acc, result), accum_axis_mapping)

        with jax.named_scope("microbatched"):
            total = hax.fold(loop, AccumStep)(acc, (batched_inputs, key))
            return cast(R, _average_microbatches(total))

    return wrapped_fn


def _scale(value, weight):
    """Multiply ``value`` by ``weight`` without promoting the value's dtype."""
    return value * weight.astype(value.dtype)


def _unscale(value, weight):
    """Divide ``value`` by ``weight`` without promoting the value's dtype."""
    return value / weight.astype(value.dtype)


def _map_ordinary_grads(fn, grads):
    """Apply ``fn`` to ordinary gradient leaves; custom gradient state keeps its own reduction."""
    return jax.tree_util.tree_map(
        lambda x: x if isinstance(x, CustomGradientAccumulation) else fn(x),
        grads,
        is_leaf=lambda x: isinstance(x, CustomGradientAccumulation),
    )


def _reshape_for_microbatch(Batch: Axis, Microbatch: Axis, AccumStep: Axis, inputs, axis_mapping):
    def _reshape(x):
        if isinstance(x, hax.NamedArray):
            if not x.has_axis(Batch.name):
                return x
            with hax.axis_mapping(axis_mapping):
                x = x.unflatten_axis(Batch, (AccumStep, Microbatch))
            return hax.shard(x, axis_mapping)
        elif isinstance(x, jnp.ndarray) and x.ndim > 0 and x.shape[0] == Batch.size:
            x = reshape_array_into_microbatches(x, AccumStep.size)
            return with_sharding_constraint(x, PartitionSpec(None, ResourceAxis.DATA, *(None,) * (len(x.shape) - 2)))
        else:
            # assert jnp.isscalar(x)
            return x

    return jax.tree_util.tree_map(_reshape, inputs, is_leaf=is_named_array)
