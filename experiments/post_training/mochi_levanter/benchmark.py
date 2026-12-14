# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the frozen Mochi learner workloads on a single 64-GB200 NVLink domain."""

import asyncio
import hashlib
import json
import logging
import os
import re
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path

import click
import jax
import numpy as np
from jax.experimental import multihost_utils
from jax.sharding import Mesh
from levanter.callbacks.profiler import ProfileOptionsConfig
from levanter.grug.grug_moe import ShadowExperts
from marin.execution.build_context import resolve_version
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.grug.dispatch import dispatch_grug_training_run
from experiments.grug.moe_hero_ep.hero_recipe import (
    HERO_CONTEXT_AXIS_SIZE,
    HERO_PROCESSES_PER_TASK,
    HERO_RACK_GPUS,
    HeroThroughputResult,
    hero_expert_axis_size,
    hero_rack_batch_size,
)
from experiments.grug.moe_hero_ep.launch_hero_sft import sft_resources
from experiments.grug.moe_hero_ep.model import Transformer
from experiments.grug.moe_hero_ep.optimizer import GrugMoeMuonHConfig
from experiments.grug.moe_hero_ep.train import GrugTrainState, _tree_to_memory_kind
from experiments.post_training.mochi_assets import MOCHI_EXPORT_ID
from experiments.post_training.mochi_levanter.initialization import (
    MOCHI_MODEL,
    configure_hero_runtime,
    initialize_gpu_mesh,
    load_mochi,
)
from experiments.post_training.mochi_levanter.learner import (
    LearnerConfig,
    Objective,
    batch_gradients,
    initialize_learner,
    make_update,
    put_batch,
)
from experiments.post_training.mochi_levanter.objective import PolicyConfig
from experiments.post_training.mochi_levanter.recovery import state_digest
from experiments.post_training.mochi_levanter.replay import PackedBatch
from experiments.post_training.mochi_levanter.replay_bank import (
    CONTROL_STEPS,
    MANIFEST_SHA256,
    check_ppo_pins,
    load_control,
    load_ppo,
)
from experiments.post_training.mochi_levanter.replay_long import (
    load_long_documents,
    load_long_replay,
    pack_long_control,
    pack_long_ppo,
)
from experiments.post_training.mochi_levanter.replay_online import CONTEXT_LENGTH, RESPONSE_LENGTH, TRAINING_CONTEXT_SIZE

logger = logging.getLogger(__name__)
_EXPECTED_TOKENS = 15_663_207
_EXPECTED_TARGETS = 15_661_159
_FULL_BATCH_ROWS = hero_rack_batch_size(CONTEXT_LENGTH)
_HARRIER_BATCH_SHA256 = (
    "ab86cfb2183e5fe62aa08939164a34b0ec384b0aa0a5a7d3964f7d33dbcf89df",
    "1e6c484060cb259e50aef17aaf7acea74e4248766703c61779d6fc9a796dda84",
    "1d72663cced0cab786e4a54c2e75f9b2ad0eac03c141f1d001f345ab3986a9c7",
)


class Workload(StrEnum):
    REPLAY = "replay"
    HARRIER = "harrier"
    CAPTURE = "capture"


@dataclass(frozen=True)
class Update:
    step: int
    input_step: int
    token_sha256: str
    loss: float
    grad_norm: float
    dropped: int
    nonpadding: int
    targets: int
    longest_document: int
    packed_shape: tuple[int, ...]
    input_seconds: float
    compile_seconds: float
    update_seconds: float
    tokens_per_second: float
    peak_gib: float


@dataclass(frozen=True)
class Benchmark:
    run_id: str
    output_path: str
    learner: LearnerConfig
    export_id: str
    workload: Workload
    archive: str | None
    bank_root: str | None
    bank_sha256: str | None
    steps: tuple[int, ...]
    width: int
    context_parallel: int
    top_k: int
    shadow_experts: ShadowExperts | None
    pooled_transport_capacity_factor: float | None
    compare_attention: bool
    microbatch_rows: int
    profile_batch_memory: bool
    profile_last_update: bool
    warm_replay: bool
    paired_control: bool


def _inputs(config: Benchmark, step: int) -> PackedBatch:
    if config.workload is Workload.CAPTURE:
        assert config.archive is not None and config.bank_sha256 is not None
        replay = load_long_replay(config.archive, config.bank_sha256, export_id=config.export_id, top_k=config.top_k)
        if config.learner.objective is Objective.PPO:
            return pack_long_ppo(replay.rows, model=MOCHI_MODEL, batch_multiple=config.microbatch_rows)
        return pack_long_control(
            [row.tokens for row in replay.rows], model=MOCHI_MODEL, batch_multiple=config.microbatch_rows
        )
    if config.workload is Workload.HARRIER:
        count = _FULL_BATCH_ROWS
        if jax.process_index() == 0:
            docs = asyncio.run(load_long_documents(count=count, start=(step - 1) * count))
            tokens = np.stack([doc.tokens for doc in docs]).astype(np.int32)
            logger.info("Harrier step %s sources %s", step, [(doc.cell, doc.index) for doc in docs])
        else:
            tokens = np.empty((count, config.width), dtype=np.int32)
        tokens = multihost_utils.broadcast_one_to_all(tokens)
        return pack_long_control(list(tokens), model=MOCHI_MODEL, batch_multiple=count)
    assert config.bank_root is not None
    if config.learner.objective is Objective.NEXT_TOKEN:
        return load_control(
            step,
            root=config.bank_root,
            model=MOCHI_MODEL,
            sequence_length=config.width,
            batch_multiple=config.microbatch_rows,
        )
    return load_ppo(
        step,
        root=config.bank_root,
        model=MOCHI_MODEL,
        sequence_length=config.width,
        batch_multiple=config.microbatch_rows,
        route_cache=Path("/tmp") / config.run_id / "routes",
    )


def _rank_max(value: float) -> float:
    return float(np.max(multihost_utils.process_allgather(np.asarray(value, np.float32))))


def _profile_batch_memory(update, state, batch: PackedBatch, *, experts: int, output: StoragePath) -> None:
    """Compile all layouts that tile this exact batch, without allocating their activation buffers."""
    passes, rows, _ = batch.tokens.shape
    total = passes * rows
    estimates = {}
    for count in range(experts, total + 1, experts):
        if total % count:
            continue

        def abstract(array, count=count):
            shape = (total // count, count, *array.shape[2:])
            return jax.ShapeDtypeStruct(shape, array.dtype, sharding=array.sharding)

        candidate = jax.tree.map(abstract, batch)
        stats = update.lower(state, candidate).compile().memory_analysis()
        if jax.process_index() == 0:
            logger.info("Compiled %d rows/pass over %d passes: %s", count, total // count, stats)
            estimates[count] = {
                "passes": total // count,
                "device_bytes": (
                    stats.argument_size_in_bytes
                    + stats.output_size_in_bytes
                    - stats.alias_size_in_bytes
                    + stats.temp_size_in_bytes
                ),
                "host_bytes": (
                    stats.host_argument_size_in_bytes
                    + stats.host_output_size_in_bytes
                    - stats.host_alias_size_in_bytes
                    + stats.host_temp_size_in_bytes
                ),
            }
            (output / "compiled-memory.json").write_text(json.dumps(estimates))


def _full_attention_reference(params: Transformer, batch: PackedBatch, config: LearnerConfig) -> dict:
    """Score the same updated masters and input with the full K/V exchange, without donating either."""

    def reference(weights, data):
        # Transformer constructs the attention mask before the layer scan.
        # Change only the halo on that mask, preserving the exact parameter leaves.
        full = replace(config, packed_document_length=None)
        _, metrics = batch_gradients(weights, data, full)
        return metrics

    run = jax.jit(reference, compiler_options={"xla_gpu_exclude_nondeterministic_ops": True})
    metrics = jax.block_until_ready(run(params, batch))
    norm, loss = metrics["grad_norm"], metrics["loss"]
    dropped, count = metrics["dropped"], metrics["loss_tokens"]
    if np.asarray(dropped).any() or not np.isfinite([float(norm), float(loss)]).all() or float(norm) <= 0:
        raise RuntimeError("Invalid full-attention gradient on the candidate's policy")
    return {"grad_norm": float(norm), "loss": float(loss), "targets": int(count)}


@contextmanager
def _update_profile(output: StoragePath, *, step: int, enabled: bool) -> Iterator[None]:
    """Trace rank zero and keep trace setup and upload outside the synchronized update timer."""
    if not enabled or jax.process_index() != 0:
        yield
        return
    options = ProfileOptionsConfig(host_tracer_level=1, python_tracer_level=0, enable_hlo_proto=True)
    with tempfile.TemporaryDirectory() as directory:
        with jax.profiler.trace(directory, profiler_options=options.build_jax_profile_options()):
            with jax.profiler.StepTraceAnnotation("learner", step_num=step):
                yield
        destination = output / "profiler"
        (plane,) = Path(directory).rglob("*.xplane.pb")
        target = destination / plane.relative_to(directory).as_posix()
        target.parent.mkdirs()
        target.upload_from(str(plane))
        (destination / "xla_flags.txt").write_text(os.environ.get("XLA_FLAGS", ""))


@dataclass(frozen=True)
class ReplayStart:
    params: Transformer
    state_sha256: str

    def restore(self, learner: LearnerConfig) -> GrugTrainState:
        params = _move(self.params, "device")
        state = jax.block_until_ready(initialize_learner(params, learner))
        if state_digest(state) != self.state_sha256:
            raise RuntimeError("Restored learner differs from the initial replay state")
        return state


_move = jax.jit(_tree_to_memory_kind, static_argnums=(1,))


def _warm_and_reset(
    state: GrugTrainState, batch: PackedBatch, executable, learner: LearnerConfig, snapshot: ReplayStart | None
):
    """Discard one real update and verify the reset of all parameters and optimizer slots."""
    if int(state.step) != 0:
        raise ValueError("Warm-up requires a fresh learner")
    started = time.perf_counter()
    if snapshot is None:
        snapshot = ReplayStart(jax.block_until_ready(_move(state.params, "pinned_host")), state_digest(state))
    multihost_utils.sync_global_devices("warm-replay")
    before = time.perf_counter()
    warmed, metrics = jax.block_until_ready(executable(state, batch))
    seconds = _rank_max(time.perf_counter() - before)
    loss, norm = float(metrics["loss"]), float(metrics["grad_norm"])
    if int(warmed.step) != 1 or np.asarray(metrics["dropped"]).any() or not np.isfinite([loss, norm]).all() or norm <= 0:
        raise RuntimeError("Invalid replay warm-up")
    for leaf in jax.tree.leaves(warmed):
        leaf.delete()
    fresh = snapshot.restore(learner)
    return (
        fresh,
        snapshot,
        {
            "state_sha256": snapshot.state_sha256,
            "loss": loss,
            "grad_norm": norm,
            "update_seconds": seconds,
            "total_seconds": _rank_max(time.perf_counter() - started),
        },
    )


def run_worker(config: Benchmark) -> None:
    """Record the slowest rank's wall time including GPU synchronization for every optimizer step."""
    mesh = initialize_gpu_mesh(MOCHI_MODEL, gpus=HERO_RACK_GPUS, context=config.context_parallel)
    snapshot = _run_objective(config, mesh, None)
    if config.paired_control:
        assert snapshot is not None
        control = replace(
            config,
            learner=replace(config.learner, objective=Objective.NEXT_TOKEN),
            run_id=f"{config.run_id}-control",
            output_path=str(StoragePath(config.output_path) / "control"),
        )
        _run_objective(control, mesh, snapshot)


def _write_results(
    config: Benchmark, output: StoragePath, records: list[Update], warmup: dict | None, reference: dict | None
) -> None:
    """Reconcile the token ledger on all ranks before publishing results on rank zero."""
    tokens = sum(row.nonpadding for row in records)
    targets = sum(row.targets for row in records)
    if config.workload is Workload.REPLAY:
        if tokens != _EXPECTED_TOKENS or (
            config.learner.objective is Objective.NEXT_TOKEN and targets != _EXPECTED_TARGETS
        ):
            raise RuntimeError("The processed workload differs from the #13252 token ledger")
    else:
        rows = len(config.steps) * _FULL_BATCH_ROWS
        expected = rows * RESPONSE_LENGTH if config.learner.objective is Objective.PPO else tokens - rows
        if tokens != rows * CONTEXT_LENGTH or targets != expected:
            raise RuntimeError("Long inputs must yield only unpadded full-context rows")
    elapsed = sum(row.update_seconds for row in records)
    if jax.process_index() == 0:
        (output / "results.json").write_text(
            json.dumps(
                {
                    "run": config.run_id,
                    "objective": config.learner.objective,
                    "top_k": config.top_k,
                    "updates": [asdict(row) for row in records],
                    "workload": config.workload,
                    "archive": config.archive,
                    "export_id": config.export_id,
                    "bank_sha256": config.bank_sha256,
                    "tokens_per_second": tokens / elapsed,
                    "gpu_count": HERO_RACK_GPUS,
                    "gpu_variant": sft_resources(1).device.variant,
                    "context_parallel": config.context_parallel,
                    "profile_last_update": config.profile_last_update,
                    "warmup": warmup,
                    "microbatch_rows": config.microbatch_rows,
                    "shadow_experts": asdict(config.shadow_experts) if config.shadow_experts else None,
                    "pooled_transport_capacity_factor": config.pooled_transport_capacity_factor,
                    "packed_document_length": config.learner.packed_document_length,
                    "full_attention_reference": reference,
                }
            )
        )


def _starting_state(config: Benchmark, mesh: Mesh, snapshot: ReplayStart | None) -> GrugTrainState:
    if snapshot is not None:
        return snapshot.restore(config.learner)
    model = load_mochi(
        mesh,
        shadow_experts=config.shadow_experts,
        pooled_transport_capacity_factor=config.pooled_transport_capacity_factor,
    )
    return jax.block_until_ready(initialize_learner(model, config.learner))


@dataclass(frozen=True)
class BatchSummary:
    token_sha256: str
    nonpadding: int
    targets: int
    longest_document: int


def _check_inputs(config: Benchmark, step: int, batch: PackedBatch) -> BatchSummary:
    token_sha256 = hashlib.sha256(batch.tokens).hexdigest()
    if config.workload is Workload.HARRIER and token_sha256 != _HARRIER_BATCH_SHA256[step - 1]:
        raise ValueError(f"Harrier step {step} differs from the frozen full-context inputs")
    nonpadding = int(np.count_nonzero(batch.segment_ids >= 0))
    targets = int(batch.loss_mask.sum(dtype=np.float64))
    width = int(batch.position_ids.max()) + 1
    if (
        config.workload is Workload.REPLAY
        and config.learner.packed_document_length is not None
        and width > config.learner.packed_document_length
    ):
        raise ValueError(f"DA7 document length {width} exceeds the requested packed FA4 bound")
    return BatchSummary(token_sha256, nonpadding, targets, width)


def _check_update(record: Update, index: int, loss_tokens: int, warmup: dict | None) -> None:
    if (
        record.dropped
        or record.step != index
        or not np.isfinite([record.loss, record.grad_norm]).all()
        or record.grad_norm <= 0
    ):
        raise RuntimeError(f"Invalid update: {record}")
    if loss_tokens != record.targets:
        raise RuntimeError("Learner and input loss-token counts disagree")
    if index == 1 and warmup is not None and (record.loss, record.grad_norm) != (warmup["loss"], warmup["grad_norm"]):
        raise RuntimeError("First timed update differs from the discarded warm-up")


def _compare_attention(
    state: GrugTrainState, device_batch: PackedBatch, learner: LearnerConfig, step: int, targets: int
) -> dict:
    """Compare against full attention before starting the timed update."""
    started = time.perf_counter()
    reference = _full_attention_reference(state.params, device_batch, learner)
    reference["wall_seconds"] = _rank_max(time.perf_counter() - started)
    reference["input_step"] = step
    reference["policy_step"] = int(state.step)
    if reference["targets"] != targets:
        raise RuntimeError("Reference attention used a different loss denominator")
    if jax.process_index() == 0:
        logger.info("Full attention on the same policy and input: %s", reference)
    return reference


def _update_record(
    state: GrugTrainState,
    metrics: dict,
    summary: BatchSummary,
    *,
    input_step: int,
    packed_shape: tuple[int, ...],
    input_seconds: float,
    compile_seconds: float,
    update_seconds: float,
) -> Update:
    dropped = int(np.asarray(metrics["dropped"]).sum(dtype=np.int64))
    grad_norm = float(metrics["grad_norm"])
    loss = float(metrics["loss"])
    peak = _rank_max(jax.local_devices()[0].memory_stats()["peak_bytes_in_use"] / 1024**3)
    return Update(
        step=int(state.step),
        input_step=input_step,
        token_sha256=summary.token_sha256,
        loss=loss,
        grad_norm=grad_norm,
        dropped=dropped,
        nonpadding=summary.nonpadding,
        targets=summary.targets,
        longest_document=summary.longest_document,
        packed_shape=packed_shape,
        input_seconds=input_seconds,
        compile_seconds=compile_seconds,
        update_seconds=update_seconds,
        tokens_per_second=summary.nonpadding / update_seconds,
        peak_gib=peak,
    )


def _run_objective(config: Benchmark, mesh: Mesh, snapshot: ReplayStart | None) -> ReplayStart | None:
    output = StoragePath(config.output_path)
    with jax.set_mesh(mesh):
        state = _starting_state(config, mesh, snapshot)
        update = make_update(config.learner)
        records: list[Update] = []
        reference = None
        warmup = None
        for index, step in enumerate(config.steps, 1):
            started = time.perf_counter()
            batch = _inputs(config, step)
            summary = _check_inputs(config, step, batch)
            device_batch = jax.block_until_ready(put_batch(batch, mesh, microbatch_rows=config.microbatch_rows))
            del batch
            input_seconds = _rank_max(time.perf_counter() - started)
            if config.profile_batch_memory and index == 1:
                _profile_batch_memory(update, state, device_batch, experts=mesh.shape["expert"], output=output)
            if config.compare_attention and index == len(config.steps):
                reference = _compare_attention(state, device_batch, config.learner, step, summary.targets)
            started = time.perf_counter()
            executable = update.lower(state, device_batch).compile()
            compile_seconds = _rank_max(time.perf_counter() - started)
            if jax.process_index() == 0:
                logger.info("Compiled learner memory: %s", executable.memory_analysis())
            if config.warm_replay and index == 1:
                state, snapshot, warmup = _warm_and_reset(state, device_batch, executable, config.learner, snapshot)
                if not config.paired_control:
                    snapshot = None
                if jax.process_index() == 0:
                    logger.info("Verified warm replay reset: %s", warmup)
                    (output / "warmup.json").write_text(json.dumps(warmup, allow_nan=False))
            with _update_profile(output, step=index, enabled=config.profile_last_update and index == len(config.steps)):
                multihost_utils.sync_global_devices(f"ready-{step}")
                started = time.perf_counter()
                state, metrics = jax.block_until_ready(executable(state, device_batch))
                seconds = _rank_max(time.perf_counter() - started)
            record = _update_record(
                state,
                metrics,
                summary,
                input_step=step,
                packed_shape=device_batch.tokens.shape,
                input_seconds=input_seconds,
                compile_seconds=compile_seconds,
                update_seconds=seconds,
            )
            if jax.process_index() == 0:
                logger.info("Mochi learner result %s", record)
                (output / f"update-{index}.json").write_text(json.dumps(asdict(record), allow_nan=False))
            _check_update(record, index, int(metrics["loss_tokens"]), warmup)
            records.append(record)
            del device_batch
        _write_results(config, output, records, warmup, reference)
        multihost_utils.sync_global_devices("benchmark-complete")
        return snapshot


def _dispatch(config: Benchmark) -> None:
    configure_hero_runtime()
    dispatch_grug_training_run(
        run_id=config.run_id,
        config=config,
        local_entrypoint=run_worker,
        resources=sft_resources(1),
        processes_per_task=HERO_PROCESSES_PER_TASK,
        max_retries_failure=0,
        max_task_failures=0,
        max_retries_preemption=0,
    )


def _workload_steps(
    source: Workload,
    objective: Objective,
    *,
    replay_width: int | None,
    archive: str | None,
    sha256: str | None,
    capture_updates: int | None,
) -> tuple[int, ...]:
    if replay_width is not None and source is not Workload.REPLAY:
        raise click.UsageError("--replay-width applies only to the frozen replay workload")
    steps = CONTROL_STEPS if source is Workload.REPLAY else tuple(range(1, len(_HARRIER_BATCH_SHA256) + 1))
    if source is Workload.CAPTURE:
        if not archive or not re.fullmatch("[a-f0-9]{64}", sha256 or ""):
            raise click.UsageError("Pass --archive and its --sha256 from capture.json")
        steps = tuple(range(1, (capture_updates or 3) + 1))
    elif archive is not None or sha256 is not None or capture_updates is not None:
        raise click.UsageError("Only --workload capture accepts a replay archive or --capture-updates")
    elif objective is Objective.PPO:
        if source is Workload.HARRIER:
            raise click.UsageError("Harrier has no sampled continuations or behavior scores")
        check_ppo_pins(steps)
    return steps


@click.command()
@click.option("--objective", type=click.Choice([mode.value for mode in Objective]), required=True)
@click.option("--workload", type=click.Choice([mode.value for mode in Workload]), required=True)
@click.option(
    "--replay-width",
    type=click.Choice([CONTEXT_LENGTH // 2, CONTEXT_LENGTH]),
    help="Pack the frozen replay into shorter rows to reduce activation memory per pass.",
)
@click.option(
    "--context-parallel",
    type=click.Choice([HERO_CONTEXT_AXIS_SIZE, 8, TRAINING_CONTEXT_SIZE]),
    default=TRAINING_CONTEXT_SIZE,
    show_default=True,
    help="Partition each sequence across this many GPUs.",
)
@click.option("--microbatch-rows", type=click.IntRange(1), help="Rows per pass. Defaults to one per expert shard.")
@click.option("--profile-batch-memory", is_flag=True, help="Compile all exact divisors before the first timed update.")
@click.option("--profile-last-update", is_flag=True, help="Save a rank-zero XPlane trace of the last update.")
@click.option("--warm-replay", is_flag=True, help="Warm on DA7 window 2 and reset before measuring both windows.")
@click.option(
    "--paired-control", is_flag=True, help="Repeat warmed PPO inputs with next-token loss from the same state."
)
@click.option("--bank-root", help="Root of the pinned DA7 replay bank")
@click.option("--archive", help="Full-context replay.npz from one verified capture")
@click.option("--sha256", help="Archive digest from the same capture.json")
@click.option("--capture-updates", type=click.IntRange(1), help="Repeat one frozen full-context batch (default 3).")
@click.option("--top-k", type=click.IntRange(0, 128), default=0, help="Use captured scores to center the PPO gradient.")
@click.option(
    "--pooled-transport-capacity-factor",
    type=click.FloatRange(0, min_open=True),
    help="Bound each receiver buffer in multiples of local assignments. Repeat transfers until all rows arrive.",
)
@click.option(
    "--shadow-experts",
    type=(
        click.IntRange(1, MOCHI_MODEL.num_experts),
        click.FloatRange(0, MOCHI_MODEL.num_experts_per_token, min_open=True),
    ),
    help="Compute hot experts locally with COUNT and ROWS_PER_TOKEN. Spill excess to dropless dispatch.",
)
@click.option(
    "--packed-document-length",
    type=click.IntRange(1, CONTEXT_LENGTH),
    help="Enable FA4 K/V halos. Require all DA7 documents to fit. Full-length workloads retain global attention.",
)
@click.option(
    "--compare-attention", is_flag=True, help="Check final-batch gradients with the same weights and full K/V."
)
@build_options
def main(
    objective: str,
    workload: str,
    replay_width: int | None,
    context_parallel: int,
    microbatch_rows: int | None,
    profile_batch_memory: bool,
    profile_last_update: bool,
    warm_replay: bool,
    paired_control: bool,
    archive: str | None,
    bank_root: str | None,
    sha256: str | None,
    capture_updates: int | None,
    top_k: int,
    shadow_experts: tuple[int, float] | None,
    pooled_transport_capacity_factor: float | None,
    packed_document_length: int | None,
    compare_attention: bool,
) -> ArtifactStep:
    """Measure DA7 steps 2 and 3, three full Harrier batches or repeated updates on one frozen capture."""
    configure_coreweave_s3()
    source = Workload(workload)
    if bool(bank_root) != (source is Workload.REPLAY):
        raise click.UsageError("Specify --bank-root exactly for the frozen DA7 replay workload")
    if warm_replay and source is not Workload.REPLAY:
        raise click.UsageError("--warm-replay applies only to the frozen replay workload")
    if paired_control and (not warm_replay or Objective(objective) is not Objective.PPO):
        raise click.UsageError("--paired-control requires --warm-replay --objective ppo")
    experts = hero_expert_axis_size(context_parallel)
    rows = microbatch_rows if microbatch_rows is not None else experts
    if rows % experts or (source is not Workload.REPLAY and _FULL_BATCH_ROWS % rows):
        raise click.UsageError("Rows per pass must tile the expert axis and divide the full-context batch")
    if compare_attention and packed_document_length is None:
        raise click.UsageError("--compare-attention needs --packed-document-length")
    if top_k and (source is not Workload.CAPTURE or Objective(objective) is not Objective.PPO):
        raise click.UsageError("--top-k requires --workload capture --objective ppo")
    steps = _workload_steps(
        source,
        Objective(objective),
        replay_width=replay_width,
        archive=archive,
        sha256=sha256,
        capture_updates=capture_updates,
    )
    name = f"rl/mochi-levanter/{workload}/{objective}"
    if top_k:
        name += f"-centered-{top_k}"
    version = resolve_version(name, None)
    learner = LearnerConfig(
        objective=Objective(objective),
        policy=PolicyConfig(temperature=0.7),
        optimizer=GrugMoeMuonHConfig(
            learning_rate=1e-5, adam_lr=2.307692307692308e-6, weight_decay=0.0, warmup=0, lr_schedule="constant"
        ),
        total_steps=len(steps),
        offload_optimizer=True,
        packed_document_length=packed_document_length,
    )

    def build_config(ctx: StepContext) -> Benchmark:
        return Benchmark(
            run_id=f"mochi-levanter-{workload}-{objective}-{version}",
            output_path=ctx.output_path,
            learner=learner,
            export_id=MOCHI_EXPORT_ID,
            workload=source,
            archive=archive,
            bank_root=bank_root,
            bank_sha256=MANIFEST_SHA256 if source is Workload.REPLAY else sha256,
            steps=steps,
            width=replay_width if replay_width is not None else CONTEXT_LENGTH,
            context_parallel=context_parallel,
            microbatch_rows=rows,
            profile_batch_memory=profile_batch_memory,
            profile_last_update=profile_last_update,
            warm_replay=warm_replay,
            paired_control=paired_control,
            top_k=top_k,
            shadow_experts=ShadowExperts(*shadow_experts) if shadow_experts else None,
            pooled_transport_capacity_factor=pooled_transport_capacity_factor,
            compare_attention=compare_attention,
        )

    return ArtifactStep(
        name=name,
        version=version,
        artifact_type=HeroThroughputResult,
        run=_dispatch,
        build_config=build_config,
    )


if __name__ == "__main__":
    main()
