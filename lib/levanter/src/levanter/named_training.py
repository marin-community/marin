# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Haliax-specific placement and batching for the trainer."""

from dataclasses import dataclass

import equinox as eqx
import haliax as hax
import jax.numpy as jnp
from haliax import Axis
from haliax.partitioning import ResourceMapping, named_jit
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from levanter.data.loader import DataLoader
from levanter.named_grad_accum import microbatched
from levanter.trainer import TrainerConfig
from levanter.utils.mesh import BATCH_MAPPING_KEY


@dataclass(frozen=True)
class NamedTrainingLayout:
    """Haliax parameter and computation mappings on a training mesh."""

    mesh: Mesh
    parameter_mapping: ResourceMapping
    compute_mapping: ResourceMapping
    data_axis_size: int

    @classmethod
    def from_config(cls, config: TrainerConfig) -> "NamedTrainingLayout":
        return cls(
            config.device_mesh, config.parameter_axis_mapping, config.compute_axis_mapping, config.data_axis_size
        )

    @property
    def batch_sharding(self) -> NamedSharding:
        return NamedSharding(self.mesh, PartitionSpec(self.compute_mapping[BATCH_MAPPING_KEY]))

    def reduce_loss(self, loss):
        return loss.mean().scalar() if isinstance(loss, hax.NamedArray) else jnp.mean(loss)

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

    def data_loader(self, dataset, batch_size, allow_nondivisible, *, max_buffered_batches):
        return DataLoader(
            dataset,
            batch_size,
            mesh=self.mesh,
            axis_resources=self.compute_mapping,
            max_buffered_batches=max_buffered_batches,
            allow_nondivisible_batch_size=allow_nondivisible,
        )

    def accumulate(self, grad_fn, size, batch, batch_kwargs):
        if size is None:
            return grad_fn
        axis = _resolve_batch_axis(batch, batch_kwargs, BATCH_MAPPING_KEY)
        return microbatched(grad_fn, axis, size, self.parameter_mapping, self.compute_mapping)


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
