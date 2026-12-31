# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import functools
from typing import Callable, cast

import equinox as eqx
import jax
import jax.numpy as jnp

from levanter.gradients import CustomGradientAccumulation, accumulate_gradients
from levanter.metrics import Metric, ReductionType
from levanter.metrics import fold as fold_metric
from levanter.pipeline import reshape_array_into_microbatches
from levanter.utils.types import LossAux, LossValueAndGrad


def weighted_microbatch(result: LossValueAndGrad):
    """Weight mean loss and additive gradients by the microbatch denominator."""
    (loss, aux), grads = result
    weight = jnp.asarray(aux.weight, dtype=jnp.result_type(aux.weight, jnp.float32))
    loss = _scale(loss, weight)
    grads = _map_ordinary_grads(lambda g: _scale(g, weight), grads)
    return (loss, LossAux(aux.metrics, weight)), grads


def accumulate_microbatch(accumulator, result):
    """Combine two weighted results, respecting metric and gradient reductions."""
    (acc_loss, acc_aux), acc_gradients = accumulator
    (loss, aux), gradients = result
    metrics = jax.tree.map(fold_metric, acc_aux.metrics, aux.metrics, is_leaf=lambda leaf: isinstance(leaf, Metric))
    total = LossAux(metrics, acc_aux.weight + aux.weight)
    return (acc_loss + loss, total), accumulate_gradients(acc_gradients, gradients)


def average_microbatches(total):
    """Recover the mean loss and gradients over the full batch."""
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
            return weighted_microbatch(fn(eqx.combine(microbatch, shared), **arguments))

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
            return accumulate_microbatch(accumulator, evaluate(*inputs)), None

        total, _ = jax.lax.scan(accumulate, initial, (mapped, keys))
        return average_microbatches(total)

    return wrapped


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
