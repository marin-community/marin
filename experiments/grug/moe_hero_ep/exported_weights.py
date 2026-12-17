# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Load a hero checkpoint's Hugging Face export back into native parameters.

The exports are the only copies left of the hero's earliest checkpoints. They hold bf16 weights, with the router bias
that the next step would have used, and no optimizer state.
"""

import functools
import json
import math
import struct
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import fsspec
import jax
import jax.numpy as jnp
import jmp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.utils.jax_utils import leaf_key_paths
from rigging.filesystem.storage_path import prefix_join

from experiments.grug.moe_hero_ep.model import (
    GrugModelConfig,
    InferenceWeightLayout,
    InferenceWeightSpec,
    Transformer,
    grugmoe_inference_weight_specs,
)
from experiments.grug.moe_hero_ep.train import restore_template_from

INDEX_FILENAME = "model.safetensors.index.json"
READ_ATTEMPTS = 6
READ_THREADS = 16
_EXPERT_BANK = ".mlp.experts."


class ExportedTensors:
    """Range reads of single tensors in a sharded safetensors export."""

    def __init__(self, path: str):
        self.fs, self.root = fsspec.core.url_to_fs(path)
        self.files: dict[str, str] = json.loads(self._read(INDEX_FILENAME, 0, None))["weight_map"]
        self.header = functools.lru_cache(maxsize=None)(self._header)

    def _read(self, filename: str, start: int, stop: int | None) -> bytes:
        for attempt in range(READ_ATTEMPTS):
            try:
                data = self.fs.cat_file(prefix_join(self.root, filename), start=start, end=stop)
            except OSError:
                if attempt == READ_ATTEMPTS - 1:
                    raise
            else:
                if stop is None or len(data) == stop - start:
                    return data
            time.sleep(2**attempt)
        raise OSError(f"Short reads of {filename} [{start}, {stop})")

    def _header(self, filename: str) -> tuple[int, dict]:
        (size,) = struct.unpack("<Q", self._read(filename, 0, 8))
        return 8 + size, json.loads(self._read(filename, 8, 8 + size))

    def rows(self, name: str, shape: tuple[int, ...], start: int, stop: int) -> np.ndarray:
        """Rows [start, stop) of the tensor's leading axis."""
        offset, entries = self.header(self.files[name])
        entry = entries[name]
        if tuple(entry["shape"]) != shape or entry["dtype"] != "BF16":
            raise ValueError(f"{name} is {entry['dtype']}{entry['shape']}, expected BF16{list(shape)}")
        row_bytes = 2 * math.prod(shape[1:])
        begin = offset + entry["data_offsets"][0]
        data = self._read(self.files[name], begin + start * row_bytes, begin + stop * row_bytes)
        return np.frombuffer(data, dtype=jnp.bfloat16).reshape(stop - start, *shape[1:])


def _load_leaf(
    tensors: ExportedTensors, specs: list[InferenceWeightSpec], template: jax.ShapeDtypeStruct, mesh: Mesh
) -> jax.Array:
    """Read one native leaf. Each device reads its own share of the exported layout, then the mesh rearranges it."""
    stacked = specs[0].layer_index is not None
    specs = sorted(specs, key=lambda spec: spec.layer_index or 0)
    if stacked and [spec.layer_index for spec in specs] != list(range(template.shape[0])):
        raise ValueError(f"{specs[0].path} does not have one tensor per layer")
    linear = specs[0].layout == InferenceWeightLayout.LINEAR
    tensor_shape = specs[0].output_shape(template.shape)
    is_bank = _EXPERT_BANK in specs[0].name
    split_size = tensor_shape[0]
    split_axis = int(stacked)
    devices = mesh.devices.size
    spec = P(*([None] * split_axis), mesh.axis_names) if split_size % devices == 0 else P()
    exported_shape = (len(specs), *tensor_shape) if stacked else tensor_shape

    def read(index: tuple[slice, ...]) -> np.ndarray:
        start, stop, _ = index[split_axis].indices(split_size)
        layers = specs[index[0]] if stacked else specs
        if is_bank:
            jobs = [
                (layer.name.replace(_EXPERT_BANK, f"{_EXPERT_BANK}{expert}."), tensor_shape[1:], 0, tensor_shape[1])
                for layer in layers
                for expert in range(start, stop)
            ]
        else:
            jobs = [(layer.name, tensor_shape, start, stop) for layer in layers]
        with ThreadPoolExecutor(READ_THREADS) as pool:
            parts = list(pool.map(lambda job: tensors.rows(*job), jobs))
        rows = np.stack(parts).reshape(len(layers), stop - start, *tensor_shape[1:])
        return rows if stacked else rows[0]

    exported = jax.make_array_from_callback(exported_shape, NamedSharding(mesh, spec), read)

    def to_native(x: jax.Array) -> jax.Array:
        return (jnp.swapaxes(x, -1, -2) if linear else x).astype(template.dtype)

    return jax.jit(to_native, out_shardings=template.sharding)(exported)


def load_exported_params(model_config: GrugModelConfig, path: str, *, mesh: Mesh, mp: jmp.Policy) -> Transformer:
    """Read an export's parameters onto ``mesh`` at the policy's parameter precision."""
    params = jax.jit(lambda key: mp.cast_to_param(Transformer.init(model_config, key=key)))(jax.random.PRNGKey(0))
    template = restore_template_from(params)
    del params
    specs = defaultdict(list)
    for spec in grugmoe_inference_weight_specs(model_config):
        specs[spec.path].append(spec)
    tensors = ExportedTensors(path)
    leaves, structure = jax.tree.flatten(template)
    names = [name.replace(".", "/") for name in jax.tree.leaves(leaf_key_paths(template))]
    if set(names) != set(specs):
        raise ValueError(f"The export mapping and the model differ in {set(names) ^ set(specs)}")
    loaded = [_load_leaf(tensors, specs[name], leaf, mesh) for name, leaf in zip(names, leaves, strict=True)]
    return jax.tree.unflatten(structure, loaded)
