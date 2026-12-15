# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the Hero GPU kernels on a reduced model. No Mochi throughput claims."""

import json
import logging
import uuid
from dataclasses import dataclass, replace

import click
import draccus
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import multihost_utils
from jax.sharding import Mesh
from marin.execution.build_context import resolve_version
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from rigging.filesystem.storage_path import StoragePath

from experiments.grug.dispatch import dispatch_grug_training_run
from experiments.grug.moe_hero_ep.hero_recipe import HERO_GPUS_PER_NODE, HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_hero_sft import sft_resources
from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.grug.moe_hero_ep.optimizer import GrugMoeMuonHConfig
from experiments.grug.moe_hero_ep.train import GrugTrainState
from experiments.post_training.mochi_levanter.initialization import (
    MOCHI_MODEL,
    configure_hero_runtime,
    initialize_gpu_mesh,
)
from experiments.post_training.mochi_levanter.learner import (
    LearnerConfig,
    Objective,
    initialize_learner,
    make_update,
    put_batch,
)
from experiments.post_training.mochi_levanter.objective import PolicyConfig
from experiments.post_training.mochi_levanter.publication import publication_arrays, publication_plan
from experiments.post_training.mochi_levanter.recovery import restore_learner, save_learner, state_digest
from experiments.post_training.mochi_levanter.replay import ReplayRow, pack_replay

logger = logging.getLogger(__name__)
_NAME = "rl/mochi-levanter/debug-node"
_SEED = 400407
_EXPERT_DEGREE = 2
_MICROBATCHES = 2


@dataclass(frozen=True)
class Diagnostic:
    run_id: str
    output_path: str
    model: GrugModelConfig
    learner: LearnerConfig


def sample(config: GrugModelConfig):
    """Exercise both one-turn continuations and three actions separated by long observations."""
    rng = np.random.default_rng(_SEED)
    unit = config.max_seq_len // 32
    rows = []
    for index in range(_MICROBATCHES * _EXPERT_DEGREE):
        tokens = rng.integers(0, config.vocab_size, config.max_seq_len, dtype=np.int32)
        # At 262k, the three model turns use 8k, 8k and 16k tokens. Each tool returns 96k.
        spans = (1, 12, 1, 12, 2) if index >= _EXPERT_DEGREE else (2,)
        mask = np.repeat(np.arange(len(spans)) % 2 == 0, np.array(spans) * unit)
        routes = np.zeros((len(mask), config.num_layers, config.num_experts_per_token), dtype=np.uint16)
        offsets = rng.integers(0, config.num_experts, (mask.sum(), config.num_layers, 1))
        routes[mask] = (offsets + np.arange(config.num_experts_per_token)) % config.num_experts
        rows.append(
            ReplayRow(
                tokens,
                mask.astype(np.float32),
                advantages=mask * (1.0 if index % 2 else -1.0),
                rollout_logprobs=mask * -np.log(config.vocab_size),
                replay_experts=routes,
            )
        )
    return pack_replay(rows, model=config, sequence_length=config.max_seq_len, batch_multiple=_EXPERT_DEGREE)


@jax.jit
def _byte_sum(array: jax.Array) -> jax.Array:
    # Each reduced projection is at most 8 MiB on a single device.
    if array.nbytes * 255 > np.iinfo(np.uint32).max:
        raise ValueError("Projection too large for an exact uint32 byte sum")
    return jnp.sum(jax.lax.bitcast_convert_type(array, jnp.uint8), dtype=jnp.uint32)


def check_device_handoff(model: Transformer, mesh: Mesh, run_id: str) -> int:
    """Check each projected DLPack view against a separate NCCL reduction on four GPUs."""
    # GPU-only dependency, absent in the launcher.
    import torch  # noqa: PLC0415
    import torch.distributed as dist  # noqa: PLC0415

    (gpu,) = jax.local_devices()
    local_mesh = Mesh(np.asarray([gpu]), ("local",))
    device = torch.device("cuda", gpu.local_hardware_id)
    torch.cuda.set_device(device)
    # A failed attempt can leave a FileStore behind. Each group needs a fresh path.
    nonce = multihost_utils.broadcast_one_to_all(np.frombuffer(uuid.uuid4().bytes, dtype=np.uint8))
    dist.init_process_group(
        backend="nccl",
        init_method=f"file:///tmp/{run_id}-{nonce.tobytes().hex()}.store",
        rank=jax.process_index(),
        world_size=mesh.size,
        device_id=device,
    )
    try:
        projections = 0
        for projection, array in publication_arrays(model, mesh, publication_plan(model, mesh)):
            (shard,) = array.addressable_shards
            with jax.set_mesh(local_mesh):
                checksum = int(_byte_sum(shard.data))
            view = torch.from_dlpack(shard.data)
            if view.device != device or not view.is_contiguous():
                raise RuntimeError(f"Invalid Torch view for {projection.name}")
            local = view.reshape(-1).view(torch.uint8).sum()
            if int(local.item()) != checksum:
                raise RuntimeError(f"DLPack checksum mismatch on {projection.name}")
            gathered = multihost_utils.process_allgather(np.asarray(checksum, dtype=np.uint32))
            expected = int(gathered.sum(dtype=np.uint64))
            dist.all_reduce(local)
            if int(local.item()) != expected:
                raise RuntimeError(f"NCCL checksum mismatch on {projection.name}")
            projections += 1
        return projections
    finally:
        dist.destroy_process_group()


def copy_learner(state: GrugTrainState) -> GrugTrainState:
    """Keep an independent step-one input for a second donated update without any restore."""
    duplicate = jax.tree.map(lambda x: jax.device_put(x, x.sharding, may_alias=False), state)
    if state_digest(duplicate) != state_digest(state):
        raise RuntimeError("In-memory copy changed the step-one state")
    return duplicate


def report_differences(expected: GrugTrainState, actual: GrugTrainState, *, source: str) -> None:
    """Localize a failed global digest to individual local shards on this small model."""
    differences = {}
    for (path, reference), candidate in zip(
        jax.tree_util.tree_leaves_with_path(expected), jax.tree.leaves(actual), strict=True
    ):
        (left,) = reference.addressable_shards
        (right,) = candidate.addressable_shards
        if left.index != right.index or left.data.dtype != right.data.dtype:
            raise RuntimeError(f"Shard layout changed for {jax.tree_util.keystr(path)}")
        a, b = np.asarray(left.data), np.asarray(right.data)
        if a.tobytes() == b.tobytes():
            continue
        delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
        differences[jax.tree_util.keystr(path)] = (int(np.count_nonzero(delta)), float(delta.max()))
    logger.error(
        "%s rank %d differs in %d leaves (unequal elements, max absolute error): %s",
        source,
        jax.process_index(),
        len(differences),
        differences,
    )


def run_worker(config: Diagnostic) -> None:
    mesh = initialize_gpu_mesh(config.model, gpus=HERO_GPUS_PER_NODE, context=HERO_GPUS_PER_NODE // _EXPERT_DEGREE)
    if jax.local_device_count() != 1 or jax.process_count() != mesh.size:
        raise RuntimeError("The NCCL diagnostic requires one Iris process per GPU")
    output = StoragePath(config.output_path)
    provenance = {"learner": digest(draccus.encode(config.learner)), "seed": str(_SEED)}
    with jax.set_mesh(mesh):
        model = jax.jit(lambda key: Transformer.init(config.model, key=key))(jax.random.key(_SEED))
        state = initialize_learner(model, config.learner)
        del model
        batch = put_batch(sample(config.model), mesh, microbatch_rows=_EXPERT_DEGREE)
        update = make_update(config.learner).lower(state, batch).compile()
        logger.info("Reduced-model compiled memory %s", update.memory_analysis())

        def advance(current, source):
            updated, metrics = jax.block_until_ready(update(current, batch))
            loss, norm = float(metrics["loss"]), float(metrics["grad_norm"])
            if np.asarray(metrics["dropped"]).any() or not np.isfinite([loss, norm]).all() or norm <= 0:
                raise RuntimeError(f"Invalid reduced-model update: {metrics}")
            logger.info("%s step=%d loss=%.12g grad_norm=%.12g", source, int(updated.step), loss, norm)
            return updated, loss

        state, first_loss = advance(state, "initial")
        step = int(state.step)
        checkpoint = str(output / "checkpoints" / f"step-{step}")
        save_learner(checkpoint, state, step=step, provenance=provenance)
        duplicate = copy_learner(state)
        state, second_loss = advance(state, "uninterrupted")
        expected = state_digest(state)
        repeated, repeated_loss = advance(duplicate, "in-memory")
        repeated_digest = state_digest(repeated)
        if repeated_digest != expected:
            report_differences(state, repeated, source="in-memory")
        del repeated
        restored = restore_learner(checkpoint, mesh, config.learner, provenance=provenance, model_config=config.model)
        resumed, resumed_loss = advance(restored, "restored")
        resumed_digest = state_digest(resumed)
        if resumed_digest != expected:
            report_differences(state, resumed, source="restored")
        del state
        repeat_ok = repeated_loss == second_loss and repeated_digest == expected
        restore_ok = int(resumed.step) == 2 and resumed_loss == second_loss and resumed_digest == expected
        logger.info("Exact step two in-memory=%s restored=%s", repeat_ok, restore_ok)
        projections = check_device_handoff(resumed.params, mesh, config.run_id)
        logger.info("DLPack and NCCL checks passed for %d projections", projections)
        if not repeat_ok or not restore_ok:
            raise RuntimeError(f"Step two diverged: in-memory={repeat_ok}, restored={restore_ok}")
        if jax.process_index() == 0:
            result = dict(
                model="reduced",
                context=config.model.max_seq_len,
                step_2_sha256=expected,
                losses=[first_loss, second_loss],
                projections=projections,
            )
            (output / "diagnostic.json").write_text(json.dumps(result))
            logger.info("Reduced-model GPU diagnostic passed %s", result)
        multihost_utils.sync_global_devices("diagnostic-complete")


def dispatch(config: Diagnostic) -> None:
    configure_hero_runtime()
    dispatch_grug_training_run(
        run_id=config.run_id,
        config=config,
        local_entrypoint=run_worker,
        resources=replace(sft_resources(1), replicas=1),
        processes_per_task=HERO_GPUS_PER_NODE,
        max_retries_failure=0,
        max_retries_preemption=0,
        max_task_failures=0,
    )


@click.command()
@build_options
def main() -> ArtifactStep:
    version = resolve_version(_NAME, None)

    def build_config(ctx: StepContext) -> Diagnostic:
        return Diagnostic(
            run_id=f"mochi-debug-node-{version}",
            output_path=ctx.output_path,
            model=replace(
                MOCHI_MODEL,
                num_heads=8,
                # Grug aligns K/V to the stored head count. SM100 requires GQA >= 4.
                num_kv_heads=2,
                local_kv_heads=2,
                global_kv_heads=1,
                hidden_dim=1024,
                intermediate_dim=512,
                shared_expert_intermediate_dim=512,
                latent_dim=512,
                vocab_size=8192,
                num_layers=4,
                num_experts=32,
                capacity_factor=2.0,
                initializer_std=0.5 / 32,
            ),
            learner=LearnerConfig(
                Objective.PPO,
                PolicyConfig(temperature=0.7),
                GrugMoeMuonHConfig(
                    learning_rate=1e-5, adam_lr=2.307692307692308e-6, warmup=0, weight_decay=0.0, lr_schedule="constant"
                ),
                total_steps=2,
                offload_optimizer=True,
            ),
        )

    return ArtifactStep(
        name=_NAME, version=version, artifact_type=HeroThroughputResult, run=dispatch, build_config=build_config
    )


if __name__ == "__main__":
    main()
