# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exact, same-mesh continuation of the Mochi learner across process restarts."""

import asyncio
import hashlib
import json
import logging
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace

import draccus
import equinox as eqx
import jax
import numpy as np
import psutil
from jax.experimental.multihost_utils import process_allgather
from jax.sharding import Mesh, NamedSharding
from levanter.checkpoint import load_checkpoint, load_checkpoint_metadata, save_checkpoint
from levanter.tensorstore_serialization import (
    TensorStoreReadConfig,
    TensorStoreWriteConfig,
    _is_safe_to_slice,
    _transfer_shard_to_pageable_host,
)
from levanter.utils.jax_utils import barrier_sync
from rigging.filesystem.storage_path import StoragePath

from experiments.grug.checkpointing import RESTORE_BARRIER_TIMEOUT
from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.grug.moe_hero_ep.train import GrugTrainState
from experiments.post_training.mochi_levanter.initialization import MOCHI_MODEL
from experiments.post_training.mochi_levanter.learner import LearnerConfig, initialize_learner
from experiments.post_training.mochi_levanter.replay import PackedBatch
from vendor.skyrl.marinskyrl.checkpoint_paths import learner_checkpoint_path

_FORMAT = "mochi-learner-v1"
_STAGE_BYTES = 512 * 1024**2
# Four learners share a host with Ray. Each has a pinned optimizer and
# activation arena. Keep staging small even after a long series of updates.
_WRITE = TensorStoreWriteConfig(max_chunk_bytes=128 * 1024**2, max_staged_host_bytes=4 * 1024**3)
# A single 13.5 GiB expert shard can exceed the target, so also limit
# simultaneous requests and decompression buffers within a shard.
_READ = TensorStoreReadConfig(max_in_flight_bytes=4 * 1024**3, request_concurrency=4)
logger = logging.getLogger(__name__)


def _log_memory(phase: str, step: int) -> None:
    logger.info(
        "Learner checkpoint step=%d rank=%d phase=%s resident_gib=%.2f",
        step,
        jax.process_index(),
        phase,
        psutil.Process().memory_info().rss / 1024**3,
    )


def _staging_slices(data: jax.Array) -> Iterator[tuple[int, int, int] | None]:
    if data.nbytes <= _STAGE_BYTES or not _is_safe_to_slice(data.sharding, data.shape):
        yield None
        return
    rows = max(1, _STAGE_BYTES * data.shape[0] // data.nbytes)
    for start in range(0, data.shape[0], rows):
        yield 0, start, min(start + rows, data.shape[0])


async def _local_digest(state: GrugTrainState) -> bytes:
    result = hashlib.sha256()
    for path, leaf in jax.tree_util.tree_flatten_with_path(state)[0]:
        header = (jax.tree_util.keystr(path), leaf.shape, str(leaf.dtype), leaf.sharding.memory_kind)
        result.update(json.dumps(header).encode())
        for shard in sorted(leaf.addressable_shards, key=lambda s: repr(s.index)):
            result.update(repr(shard.index).encode())
            # Use the native checkpoint staging path. A NumPy view of a GPU leaf
            # would cache a second copy of the entire learner on the host.
            for part in _staging_slices(shard.data):
                snapshot = await _transfer_shard_to_pageable_host(shard, part)
                result.update(np.ascontiguousarray(snapshot).view(np.uint8))
                del snapshot
    return result.digest()


def state_digest(state: GrugTrainState) -> str:
    """Collectively fingerprint all learner shards, including offloaded optimizer slots."""
    local = np.frombuffer(asyncio.run(_local_digest(state)), dtype=np.uint8)
    return hashlib.sha256(process_allgather(local)).hexdigest()


def learner_model_identity(model: GrugModelConfig) -> dict[str, str]:
    return {"format": _FORMAT, "model": digest(draccus.encode(model))}


def _contract(model: GrugModelConfig, mesh: Mesh, provenance: Mapping[str, str]) -> dict:
    return {
        **learner_model_identity(model),
        "mesh": dict(mesh.shape),
        "processes": jax.process_count(),
        "provenance": dict(provenance),
    }


def save_learner(root: str, state: GrugTrainState, *, provenance: Mapping[str, str]) -> str:
    """Commit one learner version. Include input and training configuration identities in provenance."""
    step = int(state.step)
    path = StoragePath(learner_checkpoint_path(root, None, step))
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite learner checkpoint {path}")
    contract = _contract(state.params.config, state.params.output_proj.sharding.mesh, provenance)
    _log_memory("save_digest", step)
    metadata = {"learner": contract, "state_sha256": state_digest(state)}
    _log_memory("write", step)
    save_checkpoint(state, step, str(path), is_temporary=False, metadata=metadata, write_config=_WRITE)
    barrier_sync(timeout=RESTORE_BARRIER_TIMEOUT)
    _log_memory("committed", step)
    return str(path)


def _restore_template(model_config: GrugModelConfig, config: LearnerConfig, mesh: Mesh) -> GrugTrainState:
    # Build only the abstract state. An initialized copy would compete with the
    # loaded checkpoint for both GPU and pinned host memory.
    template = eqx.filter_eval_shape(
        lambda: initialize_learner(Transformer.init(model_config, key=jax.random.key(0)), config)
    )
    if not config.offload_optimizer:
        return template

    # eval_shape drops memory kinds, including for scalar optimizer metadata.
    def pin(leaf):
        sharding = NamedSharding(mesh, leaf.sharding.spec, memory_kind="pinned_host")
        return leaf.update(sharding=sharding)

    return replace(template, opt_state=jax.tree.map(pin, template.opt_state))


def restore_learner(
    path: str,
    mesh: Mesh,
    config: LearnerConfig,
    *,
    provenance: Mapping[str, str],
    model_config: GrugModelConfig = MOCHI_MODEL,
) -> GrugTrainState:
    """Load one concrete checkpoint and verify its version, provenance and every state shard."""
    metadata = load_checkpoint_metadata(path)
    step = metadata["step"]
    if StoragePath(path).name != StoragePath(learner_checkpoint_path("", None, step)).name or metadata[
        "learner"
    ] != _contract(model_config, mesh, provenance):
        raise ValueError(f"Checkpoint path or learner provenance mismatch at {path}")
    with jax.set_mesh(mesh):
        template = _restore_template(model_config, config, mesh)
        _log_memory("read", step)
        state = load_checkpoint(template, path, mesh=mesh, read_config=_READ)
        barrier_sync(timeout=RESTORE_BARRIER_TIMEOUT)
        _log_memory("restore_digest", step)
        if int(state.step) != step or state_digest(state) != metadata["state_sha256"]:
            raise ValueError(f"Restored learner state differs from committed step {step}")
        _log_memory("restored", step)
        return state


@dataclass(frozen=True)
class ContinuationCheck:
    """Verify a native checkpoint on the next admitted batch.

    Both executions use the same staged input. This checks the learner only.
    SkyRL can regenerate in-flight rollouts when restarting the driver.
    """

    path: str
    config: LearnerConfig
    provenance: Mapping[str, str]

    def verify(
        self,
        state: GrugTrainState,
        metrics: dict[str, jax.Array],
        *,
        batch: PackedBatch,
        update: Callable[[GrugTrainState, PackedBatch], tuple[GrugTrainState, dict[str, jax.Array]]],
    ) -> tuple[GrugTrainState, dict[str, jax.Array]]:
        """Consume the uninterrupted result and return its bitwise-verified replay."""
        mesh = state.params.output_proj.sharding.mesh
        model = state.params.config
        step = int(state.step)
        _log_memory("uninterrupted_digest", step)
        expected = state_digest(state)
        # Copy the small metrics before deleting potentially aliased state buffers.
        reference = {key: np.array(value, copy=True) for key, value in metrics.items()}
        for leaf in jax.tree.leaves(state):
            leaf.delete()
        restored = restore_learner(self.path, mesh, self.config, provenance=self.provenance, model_config=model)
        if int(restored.step) != step - 1:
            raise RuntimeError(f"Expected checkpoint for step {step - 1} at {self.path}")
        replay, observed = jax.block_until_ready(update(restored, batch))
        actual = state_digest(replay)
        differences = []
        for key, value in reference.items():
            result = np.asarray(observed[key])
            if result.shape != value.shape or result.dtype != value.dtype or result.tobytes() != value.tobytes():
                differences.append(key)
        if actual != expected or differences:
            raise RuntimeError(
                f"Continuation diverged at step {step}: uninterrupted={expected}, replay={actual}, metrics={differences}"
            )
        if jax.process_index() == 0:
            logger.info("Verified learner continuation at step %d, SHA-256 %s", step, actual)
        return replay, observed
