# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Load a Grug MoE HF export (the `export_vllm` / `export_cpu` layout) into the Hero `Transformer`.

The mapping is Marin's own export mapping (`grugmoe_inference_weight_specs`) in reverse: every HF tensor is one
native leaf, or one layer or one expert of a stacked native leaf, transposed back when its layout is LINEAR. Routed
expert banks are split per expert in the export (`...mlp.experts.{e}.gate_proj.weight`).

The loader builds each native leaf one device shard at a time on the host, reading only the HF tensors that fall in
that shard with positional reads, so host memory peaks near two per-device shards of the largest leaf (a
routed-expert bank: 48 layers x 48 experts x 3072^2 bf16 = 43.5 GB per device at EP8). BF16 is handled as uint16
bits, so the reads and the transposing copies release the GIL and run in a thread pool.
"""

import concurrent.futures as cf
import json
import logging
import math
import os
import struct
import threading
import time
from collections import defaultdict
from pathlib import Path

import equinox as eqx
import jax
import ml_dtypes
import numpy as np
from jax.sharding import Mesh, NamedSharding
from levanter.utils.jax_utils import leaf_key_paths

from experiments.grug.moe_hero_ep.model import (
    GrugModelConfig,
    GrugMoeHfConfig,
    InferenceWeightLayout,
    InferenceWeightSpec,
    Transformer,
    grugmoe_inference_weight_specs,
)
from experiments.grug.moe_hero_ep.ops.export_metadata import EXPERT_BANK, INDEX_FILENAME

logger = logging.getLogger(__name__)

_ITEM_BYTES = {"BF16": 2, "F16": 2, "F32": 4}
_NUMPY_DTYPES = {"F16": np.float16, "F32": np.float32}


def export_config(checkpoint: str) -> GrugModelConfig:
    """The model config of an export (its config.json); runtime fields keep their defaults."""
    hf_config = json.loads((Path(checkpoint) / "config.json").read_text())
    return GrugModelConfig.from_hf_config(GrugMoeHfConfig(**hf_config))


class SafetensorsDir:
    """Every tensor of an export's *.safetensors files by name, read with positional reads.

    Only the headers are parsed up front. `os.preadv` releases the GIL and the tensors arrive as uint16 bits, so a
    thread pool reads and copies in parallel; the files stay open until `close` (or the end of a `with` block).
    """

    def __init__(self, root: str):
        self.root = Path(root)
        index = self.root / INDEX_FILENAME
        if index.exists():
            files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        else:
            files = sorted(p.name for p in self.root.glob("*.safetensors"))
        self.meta: dict[str, tuple[str, int, tuple[int, ...], str]] = {}
        for f in files:
            path = str(self.root / f)
            with open(path, "rb") as fh:
                (n,) = struct.unpack("<Q", fh.read(8))
                header = json.loads(fh.read(n))
            for name, m in header.items():
                if name == "__metadata__":
                    continue
                lo, hi = m["data_offsets"]
                shape = tuple(m["shape"])
                if hi - lo != math.prod(shape) * _ITEM_BYTES[m["dtype"]]:
                    raise ValueError(f"{path}: {name} has {hi - lo} bytes for {m['dtype']} {shape}")
                self.meta[name] = (path, 8 + n + lo, shape, m["dtype"])
        self._fds: dict[str, int] = {}
        self._lock = threading.Lock()

    def __enter__(self) -> "SafetensorsDir":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            for fd in self._fds.values():
                os.close(fd)
            self._fds.clear()

    def _fd(self, path: str) -> int:
        with self._lock:
            if path not in self._fds:
                self._fds[path] = os.open(path, os.O_RDONLY)
            return self._fds[path]

    def bf16_bits(self, name: str) -> np.ndarray:
        """The tensor as BF16 bits (uint16); F32 and F16 tensors are rounded to BF16."""
        path, offset, shape, dtype = self.meta[name]
        size = math.prod(shape) * _ITEM_BYTES[dtype]
        buf = bytearray(size)
        view, fd, got = memoryview(buf), self._fd(path), 0
        while got < size:
            n = os.preadv(fd, [view[got:]], offset + got)
            if n <= 0:
                raise OSError(f"short read of {name} in {path}: {got} of {size} bytes")
            got += n
        if dtype == "BF16":
            return np.frombuffer(buf, np.uint16).reshape(shape)
        x = np.frombuffer(buf, _NUMPY_DTYPES[dtype]).reshape(shape)
        return x.astype(np.float32).astype(ml_dtypes.bfloat16).view(np.uint16)


def template(cfg: GrugModelConfig, mesh: Mesh) -> tuple[Transformer, dict[str, jax.ShapeDtypeStruct]]:
    """The abstract Transformer for `cfg` on `mesh` and its leaves by native path ('stacked_blocks/stacked/...')."""
    with jax.set_mesh(mesh):
        t = eqx.filter_eval_shape(Transformer.init, cfg, key=jax.random.PRNGKey(0))
    paths = [p.replace(".", "/") for p in jax.tree.leaves(leaf_key_paths(t))]
    return t, dict(zip(paths, jax.tree.leaves(t), strict=True))


def _fill_shard(
    st: SafetensorsDir, specs: list[InferenceWeightSpec], shape, index, pool: cf.ThreadPoolExecutor
) -> np.ndarray:
    """Host BF16 bits of shard `index` (slices into the native `shape`) of one native leaf."""
    ranges = [range(*s.indices(n)) for s, n in zip(index, shape, strict=True)]
    out = np.empty(tuple(len(r) for r in ranges), np.uint16)
    linear = specs[0].layout == InferenceWeightLayout.LINEAR

    def read(name: str) -> np.ndarray:
        x = st.bf16_bits(name)
        return np.swapaxes(x, -1, -2) if linear else x

    if specs[0].layer_index is None:
        (spec,) = specs
        out[...] = read(spec.name)[index]
        return out
    by_layer = {s.layer_index: s for s in specs}
    expert = EXPERT_BANK.fullmatch(specs[0].name) is not None
    jobs = []
    for li, layer in enumerate(ranges[0]):
        name = by_layer[layer].name
        if not expert:
            jobs.append((li, None, name, tuple(index[1:])))
            continue
        bank = EXPERT_BANK.fullmatch(name)
        for ei, e in enumerate(ranges[1]):
            jobs.append((li, ei, f"{bank[1]}.{e}.{bank[2]}.weight", tuple(index[2:])))

    def fill(job):
        li, ei, name, sub = job
        if ei is None:
            out[li] = read(name)[sub]
        else:
            out[li, ei] = read(name)[sub]

    list(pool.map(fill, jobs))
    return out


def load_transformer(checkpoint: str, cfg: GrugModelConfig, mesh: Mesh, *, threads: int = 24) -> Transformer:
    """The Hero `Transformer` for `cfg` on `mesh`, with BF16 weights from the HF export in `checkpoint`."""
    t, leaves = template(cfg, mesh)
    specs = defaultdict(list)
    for s in grugmoe_inference_weight_specs(cfg):
        specs[s.path].append(s)
    missing = [p for p in leaves if p not in specs]
    if missing:
        raise ValueError(f"native leaves without an HF tensor: {missing}")
    t0 = time.time()
    built = []
    with SafetensorsDir(checkpoint) as st, cf.ThreadPoolExecutor(threads) as pool:
        for path, leaf in leaves.items():
            sharding = NamedSharding(mesh, leaf.sharding.spec)
            host_key, host = None, None
            arrays = []
            for device, index in sharding.addressable_devices_indices_map(leaf.shape).items():
                key = tuple((s.start, s.stop, s.step) for s in index)
                if key != host_key:  # replicated leaves reuse the previous device's shard
                    host_key, host = key, _fill_shard(st, specs[path], leaf.shape, index, pool)
                arrays.append(jax.device_put(host.view(ml_dtypes.bfloat16), device))
                jax.block_until_ready(arrays[-1])
            built.append(jax.make_array_from_single_device_arrays(leaf.shape, sharding, arrays))
            logger.info("loaded %s %s %s (%.0fs)", path, leaf.shape, sharding.spec, time.time() - t0)
    return jax.tree.unflatten(jax.tree.structure(t), built)
