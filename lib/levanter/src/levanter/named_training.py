# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Haliax-specific placement and batching for the trainer."""

from dataclasses import dataclass

import equinox as eqx
import haliax as hax
import jax
import jax.numpy as jnp
from haliax import Axis
from haliax.partitioning import ResourceMapping, named_jit
from jax.sharding import Mesh

from levanter.data.loader import DataLoader
from levanter.named_grad_accum import microbatched


@dataclass(frozen=True)
class NamedTrainingLayout:
    """Haliax parameter and computation mappings on a training mesh."""

    mesh: Mesh
    parameter_mapping: ResourceMapping
    compute_mapping: ResourceMapping

    def mesh_context(self):
        return jax.set_mesh(self.mesh)

    def parameter_context(self):
        return hax.axis_mapping(self.parameter_mapping)

    def compute_context(self):
        return hax.axis_mapping(self.compute_mapping)

    def jit_step(self, step):
        return named_jit(
            step,
            axis_resources=self.parameter_mapping,
            out_axis_resources=self.parameter_mapping,
            donate_args=(True,),
        )

    def place_step_result(self, result):
        return hax.shard_with_axis_mapping(result, self.parameter_mapping)

    def place_state(self, state):
        return hax.shard(state, self.parameter_mapping)

    def data_loader(self, dataset, batch_size, batch_name, allow_nondivisible, *, max_buffered_batches):
        return DataLoader(
            dataset,
            batch_size,
            batch_axis_name=batch_name,
            mesh=self.mesh,
            axis_resources=self.compute_mapping,
            max_buffered_batches=max_buffered_batches,
            allow_nondivisible_batch_size=allow_nondivisible,
        )

    def microbatch_size(self, config) -> int | None:
        return config.microbatch_size

    def accumulate(self, grad_fn, size, batch_name, batch, batch_kwargs):
        if size is None:
            return grad_fn
        axis = _resolve_batch_axis(batch, batch_kwargs, batch_name)
        return microbatched(grad_fn, axis, size, self.parameter_mapping, self.compute_mapping)


def named_loss_mean(loss):
    """Reduce a named model's loss to a scalar JAX array."""
    return loss.mean().scalar() if isinstance(loss, hax.NamedArray) else jnp.mean(loss)


def _resolve_batch_axis(batch, batch_kwargs, axis):
    """Prefer the named batch axis, then the leading dimension of raw batch arrays."""
    for leaf in hax.tree_util.tree_leaves((batch, batch_kwargs)):
        if isinstance(leaf, hax.NamedArray):
            try:
                return leaf.resolve_axis(axis)
            except ValueError:
                pass

    # Keyword arguments such as the RNG key are shared across examples.
    sizes = {leaf.shape[0] for leaf in hax.tree_util.tree_leaves(batch) if eqx.is_array(leaf) and leaf.ndim > 0}
    if len(sizes) != 1:
        raise ValueError(f"Expected one leading batch dimension for {axis}, got {sizes}")
    return Axis(axis, sizes.pop())
