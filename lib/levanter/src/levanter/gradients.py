# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Gradient-carried state and additive parameter updates for Levanter."""

from typing import Self, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp

T = TypeVar("T")


def is_arrayish(value) -> bool:
    """Treat arrays, abstract arrays and named arrays as whole parameter leaves."""
    return hasattr(value, "dtype") and hasattr(value, "shape")


def is_inexact_arrayish(value) -> bool:
    """Check for trainable dtypes on concrete and abstract array leaves."""
    return is_arrayish(value) and jnp.issubdtype(value.dtype, jnp.inexact)


class CustomGradientAccumulation(eqx.Module):
    """State carried through gradients with a custom microbatch reduction.

    Subclasses must implement an associative
    [accumulate][levanter.gradients.CustomGradientAccumulation.accumulate] operation. These objects
    bypass the optimizer and overwrite the corresponding model state when passed through
    [levanter.gradients.apply_updates][]. The first call receives a zero-like ``self``, which the
    implementation must treat as an identity.
    """

    def accumulate(self, other: Self) -> Self:
        """Combines state produced by two gradient evaluations."""
        raise NotImplementedError

    def apply_overwrite(self, other: Self) -> Self:
        """Apply gradient-carried state to the persisted state."""
        return other


def partition_for_grad_overwrite(grad: T) -> tuple[T, T]:
    """Separate state replaced by gradients from parameters managed by the optimizer."""

    def is_custom_gradient_accumulation(v):
        return isinstance(v, CustomGradientAccumulation)

    def is_leaf(v):
        return isinstance(v, CustomGradientAccumulation) or is_arrayish(v)

    x, y = eqx.partition(grad, is_custom_gradient_accumulation, is_leaf=is_leaf)
    return x, y


def accumulate_gradients(accumulated: T, gradient: T) -> T:
    """Accumulates additive gradients and custom gradient-carried state."""

    def _accumulate(accumulated_leaf, gradient_leaf):
        if isinstance(accumulated_leaf, CustomGradientAccumulation):
            if not isinstance(gradient_leaf, CustomGradientAccumulation) or type(accumulated_leaf) is not type(
                gradient_leaf
            ):
                raise ValueError(
                    "Custom gradient accumulation requires matching types, got "
                    f"{type(accumulated_leaf).__name__} and {type(gradient_leaf).__name__}"
                )
            return accumulated_leaf.accumulate(gradient_leaf)
        if accumulated_leaf is None:
            return gradient_leaf
        if gradient_leaf is None:
            return accumulated_leaf
        return accumulated_leaf + gradient_leaf

    def is_leaf(value):
        return value is None or isinstance(value, CustomGradientAccumulation) or is_arrayish(value)

    return jax.tree_util.tree_map(_accumulate, accumulated, gradient, is_leaf=is_leaf)


def apply_updates(tree, updates, overwrites):
    """Replace gradient-carried state and add optimizer updates to the other leaves."""

    def _apply_update(tree, update, overwrite):
        if overwrite is not None:
            if isinstance(tree, CustomGradientAccumulation):
                return tree.apply_overwrite(overwrite)
            return overwrite
        if update is None:
            return tree
        return eqx.apply_updates(tree, update)

    def is_leaf(x):
        return x is None or isinstance(x, CustomGradientAccumulation) or is_arrayish(x)

    return jax.tree_util.tree_map(_apply_update, tree, updates, overwrites, is_leaf=is_leaf)
