# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""H100 dense-vs-MoE scaling ladder for the 16k-vocab BPE tokenizer study.

Rungs d512 / d768 / d1024 / d1280 map the model, data, and optimizer onto Hopper nodes and train on
the in-region 16k BPE flat cache. Each variant (dense / MoE) has a baseline recipe; a run either
data-matches or compute-matches it (``--match``, default data), or sets ``--batch-size`` /
``--num-steps`` explicitly. See README.md for the results table and launch commands.
"""

import dataclasses
import json
import math
import os
import shlex
import sys
from collections.abc import Mapping
from datetime import timedelta
from enum import StrEnum

import click
import jmp
from fray.cluster import ResourceConfig
from iris.cli.tracking import tracking_options
from iris.cluster.types import JobCategory
from levanter.callbacks.profiler import ProfilerConfig
from levanter.callbacks.progress_watchdog import ProgressWatchdogConfig
from levanter.callbacks.watch import WatchConfig
from levanter.checkpoint import CheckpointerConfig
from levanter.data.text.datasets import ConcatDatasetComponent, DatasetComponent, LmDataConfig
from levanter.data.text.formats import TextLmDatasetFormat
from levanter.tracker.wandb import WandbConfig
from levanter.trainer import DEFAULT_JAX_CONFIG, TrainerConfig
from marin.execution.artifact import Artifact
from marin.execution.build_context import resolve_version
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from marin.experiment.namespacing import user_namespaced_name
from marin.training.training import checkpoint_resume_paths, temporary_checkpoint_base_path
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.secrets import require_secret

from experiments.datasets.eval_policy_answer_bpb import eval_policy_answer_bpb_datasets
from experiments.datasets.paloma import _PALOMA_DETOK_RAW, paloma_datasets
from experiments.datasets.uncheatable import uncheatable_datasets
from experiments.grug.checkpointing import RESTORE_BARRIER_TIMEOUT
from experiments.grug.fast_track.heuristic import MoeHeuristic
from experiments.grug.fast_track.model import GrugModelConfig
from experiments.grug.fast_track.train import (
    GrugEvalConfig,
    GrugRunConfig,
    GrugTrainerConfig,
    WatchMode,
    _compute_flops,
    run_grug,
)
from experiments.grug.moe.launch_datakit_moe_mix import _val_component

# Run defaults.
H100_LADDER_SIZES = ("d512", "d768", "d1024", "d1280")
DEFAULT_WANDB_PROJECT = "marin_moe"
# The coordinator job builds the run config and the data mix; the 1GB Iris default OOMs during that.
COORDINATOR_MEMORY = "4GB"
# Default tokens-per-active-param budgets defining each variant's baseline: dense compute-optimal, MoE 3x.
DENSE_TPP = 20
MOE_TPP = 60

# Fixed baseline active-param counts per (size, dense) for the recorded dense/MoE baseline runs.
# These pin the reference budget so a candidate architecture's own param count cannot move the
# baseline it is compared against (data-match holds these tokens; compute-match holds 6*N*tokens).
# They are NOT recomputed from the candidate model on purpose. Regenerate deliberately only when the
# baseline recipe itself changes, via `_active_params(h100_ladder_model(size, dense=dense, vocab_size=V16384_VOCAB))`.
_BASELINE_ACTIVE_PARAMS: dict[tuple[str, bool], int] = {
    ("d512", False): 20_840_448,
    ("d512", True): 18_087_936,
    ("d768", False): 60_555_264,
    ("d768", True): 53_477_376,
    ("d1024", False): 162_004_992,
    ("d1024", True): 144_703_488,
    ("d1280", False): 291_307_520,
    ("d1280", True): 261_488_640,
}

# Fixed baseline training FLOPs/example of the recorded dense/MoE baselines, from the trainer's own
# `_compute_flops` (which prices the lm_head and attention matmuls that `_active_params` omits). These
# pin the compute-match budget so it holds the baseline's *true* FLOPs, not an active-param proxy, and
# so a candidate architecture cannot move the budget it is compared against. NOT recomputed from the
# candidate. Regenerate deliberately only when the baseline recipe changes, via
# `_compute_flops(model_config=h100_ladder_model(size, dense=dense, vocab_size=V16384_VOCAB))[0]`.
_BASELINE_FLOPS_PER_EXAMPLE: dict[tuple[str, bool], int] = {
    ("d512", False): 1_133_066_059_776,
    ("d512", True): 1_065_420_324_864,
    ("d768", False): 2_575_067_774_976,
    ("d768", True): 2_401_121_599_488,
    ("d1024", False): 5_929_672_114_176,
    ("d1024", True): 5_504_470_351_872,
    ("d1280", False): 9_975_229_317_120,
    ("d1280", True): 9_242_400_522_240,
}


class MatchMode(StrEnum):
    """How to budget a run against its variant's baseline (dense@DENSE_TPP / MoE@MOE_TPP).

    DATA holds the baseline's total tokens; COMPUTE holds its total FLOPs. They coincide unless the
    run's active-param count differs from the baseline's. Both use the baseline batch unless
    ``--batch-size`` overrides it, rescaling the step count to hold the matched quantity.
    """

    DATA = "data"
    COMPUTE = "compute"


# Data. In-region 16k BPE-ladder cache (train split), document-shuffled so sequential reads interleave domains.
V16384_CACHE_DIR = "s3://marin-us-east-02a/marin/datakit/hero_tok/v16384_shuf/train"
V16384_TOKENIZER = "hero-bpe-v16384"
V16384_VOCAB = 16384
# Paloma caches rebuilt from the in-region detokenized raw (dodges the failed 2026.06.28 stubs).
PALOMA_DETOK_VERSION = "2026.09.17"
# In-process read cache for the tensorstore data loader. 1 GB is ample for the flat cache.
TENSORSTORE_CACHE_BYTES = 1_000_000_000
# Mixed precision of training; the eval and scoring code casts restored params the same way.
MP_POLICY = "params=float32,compute=bfloat16,output=bfloat16"

# Model geometry shared across rungs.
SEQ_LEN = 4096
# Sequences per block of the train mixture; a recipe's phases start on block boundaries.
MIXTURE_BLOCK_SIZE = 2048
SLIDING_WINDOW = 2048
GLOBAL_EVERY = 4
_EP_CAPACITY_FACTOR = 1.15  # receiver and sender EP capacity, kept paired.

# Fault tolerance / watchdog.
WATCH_INTERVAL = 10
RESUME_SAVE_INTERVAL = timedelta(hours=1)
STEP_TIMEOUT = timedelta(minutes=15)
PROCESS_STALL_TIMEOUT = timedelta(hours=1)
STARTUP_TIMEOUT = timedelta(seconds=2 * RESTORE_BARRIER_TIMEOUT)
MAX_RETRIES_FAILURE = 3
MAX_TASK_FAILURES = 3


class ThroughputResult(Artifact):
    """Metrics artifact for a fast_track ladder run."""


@dataclasses.dataclass(frozen=True)
class SmallShape:
    hidden_dim: int
    num_layers: int
    num_heads: int
    local_kv_heads: int
    global_kv_heads: int


@dataclasses.dataclass(frozen=True)
class H100LadderRung:
    shape: SmallShape
    baseline_batch: int  # baseline global batch for this rung (larger rungs run bigger batches)


def h100_ladder_rung(size: str) -> H100LadderRung:
    if size == "d512":
        return H100LadderRung(SmallShape(512, 6, 4, 1, 1), baseline_batch=128)
    if size == "d768":
        return H100LadderRung(SmallShape(768, 8, 6, 1, 1), baseline_batch=128)
    if size == "d1024":
        return H100LadderRung(SmallShape(1024, 12, 8, 2, 1), baseline_batch=256)
    if size == "d1280":
        return H100LadderRung(SmallShape(1280, 14, 10, 2, 1), baseline_batch=256)
    raise ValueError(f"size must be one of {list(H100_LADDER_SIZES)}, got {size!r}")


class Accelerator(StrEnum):
    """The GPU node that one run trains on. A run takes one whole node; the global batch and the step count do not
    depend on the accelerator, so runs on either node type train the same model on the same data."""

    H100 = "H100"
    GB200 = "GB200"


@dataclasses.dataclass(frozen=True)
class NodeShape:
    gpus: int
    cpu: int
    ram: str
    disk: str


# H100 nodes hold 8 GPUs (x86, cw-us-east-02a and cw-rno2a); GB200 trays hold 4 (aarch64 Grace, cw-us-east-08a).
NODE_SHAPES = {
    Accelerator.H100: NodeShape(gpus=8, cpu=32, ram="600g", disk="900g"),
    Accelerator.GB200: NodeShape(gpus=4, cpu=32, ram="600g", disk="900g"),
}


def h100_ladder_model(size: str, *, dense: bool, vocab_size: int) -> GrugModelConfig:
    """The model that ``build_h100_ladder_run`` trains at ``size``: MoE (384 experts, top-8, pooled-wave EP), or a
    dense baseline (``dense``) of one DenseMLP(hidden, 3*hidden) SwiGLU per block."""
    shape = h100_ladder_rung(size).shape
    hidden = shape.hidden_dim
    return GrugModelConfig(
        vocab_size=vocab_size,
        dense_mlp=dense,
        hidden_dim=hidden,
        intermediate_dim=3 * hidden if dense else hidden // 2,
        shared_expert_intermediate_dim=hidden // 2,
        num_shared_experts=2,
        num_experts=384,
        num_experts_per_token=8,
        num_layers=shape.num_layers + shape.num_layers % 2,
        num_heads=shape.num_heads,
        num_kv_heads=max(shape.local_kv_heads, shape.global_kv_heads),
        local_kv_heads=shape.local_kv_heads,
        global_kv_heads=shape.global_kv_heads,
        head_dim=128,
        max_seq_len=SEQ_LEN,
        sliding_window=SLIDING_WINDOW,
        global_every=GLOBAL_EVERY,
        capacity_factor=_EP_CAPACITY_FACTOR,
        initializer_std=0.5 / math.sqrt(hidden),
        qk_mult=1.3,
        sconv=True,
        pooled_transport_capacity_factor=_EP_CAPACITY_FACTOR,
        latent_dim=None if dense else hidden // 2,  # dense carries no LatentMoE
    )


def _active_params(cfg: GrugModelConfig) -> int:
    """Active (non-embedding) params per token, summed over layers: attention plus either the dense
    MLP or the router + top-k routed experts + LatentMoE projections + shared experts."""
    d = cfg.hidden_dim
    attn = 2 * d * cfg.num_heads * cfg.head_dim + 2 * d * cfg.num_kv_heads * cfg.head_dim
    if cfg.dense_mlp:
        return cfg.num_layers * (attn + 3 * d * cfg.intermediate_dim)
    expert_width = cfg.latent_dim if cfg.latent_dim is not None else d
    routed = cfg.num_experts_per_token * 3 * expert_width * cfg.intermediate_dim
    latent_proj = 0 if cfg.latent_dim is None else 2 * d * cfg.latent_dim
    shared = cfg.num_shared_experts * 3 * d * cfg.shared_expert_intermediate_dim
    router = d * cfg.num_experts
    return cfg.num_layers * (attn + router + routed + latent_proj + shared)


@dataclasses.dataclass(frozen=True)
class TrainMix:
    """A second flat train cache that gets ``share`` of the training tokens; the main cache gets the rest."""

    cache_dir: str
    share: float

    def __post_init__(self):
        if not 0.0 < self.share <= 1.0:
            raise ValueError(f"mix share must be in (0, 1], got {self.share}")


# The components of a run on the base mix, alone or with a mix cache; `report` reads a run by them.
RESERVED_COMPONENTS = frozenset({"train", "mix"})


@dataclasses.dataclass(frozen=True)
class RecipePhase:
    """The weight of each recipe component from ``start``, a fraction of the run's steps, until the next phase."""

    start: float
    weights: Mapping[str, float]


@dataclasses.dataclass(frozen=True)
class TrainRecipe:
    """Training data as named components, each one or more flat caches read as one, with a weight set per phase.

    A recipe replaces the main cache; a recipe that keeps the base mix names its cache as a component.
    """

    components: Mapping[str, tuple[str, ...]]
    phases: tuple[RecipePhase, ...]

    def __post_init__(self):
        if reserved := self.components.keys() & RESERVED_COMPONENTS:
            raise ValueError(f"{sorted(reserved)} name the base mix and its mix cache, which a recipe replaces")
        if not self.phases or self.phases[0].start != 0.0:
            raise ValueError("a recipe's first phase starts at 0")
        starts = [p.start for p in self.phases]
        if starts != sorted(set(starts)) or starts[-1] >= 1.0:
            raise ValueError(f"phase starts must increase and stay below 1, got {starts}")
        for phase in self.phases:
            if unknown := phase.weights.keys() - self.components.keys():
                raise ValueError(f"weights for unknown components: {sorted(unknown)}")
            if any(w < 0 for w in phase.weights.values()) or sum(phase.weights.values()) <= 0:
                raise ValueError(f"phase at {phase.start} needs nonnegative weights with a positive sum")

    @classmethod
    def read(cls, path: str) -> "TrainRecipe":
        """A recipe from JSON: ``{"components": {name: [cache_dir, ...]}, "phases": [{"start": 0.0, "weights":
        {name: weight}}, ...]}``."""
        raw = json.loads(StoragePath(path).read_text())
        return cls(
            {name: tuple(dirs) for name, dirs in raw["components"].items()},
            tuple(RecipePhase(float(p["start"]), {k: float(v) for k, v in p["weights"].items()}) for p in raw["phases"]),
        )


def _flat_component(cache_dir: str, tag: str) -> DatasetComponent:
    return DatasetComponent(source=None, cache_dir=cache_dir, format=TextLmDatasetFormat(), tags=[tag], flat_cache=True)


def _recipe_component(name: str, cache_dirs: tuple[str, ...]) -> DatasetComponent | ConcatDatasetComponent:
    if len(cache_dirs) == 1:
        return _flat_component(cache_dirs[0], name)
    children = {f"{name}/{i}": _flat_component(d, name) for i, d in enumerate(cache_dirs)}
    return ConcatDatasetComponent(children=children, tags=[name])


def block_step(fraction: float, num_steps: int, batch_size: int) -> int:
    """The step nearest ``fraction`` of the run on a mixture-block boundary, where a recipe phase can start."""
    step_multiple = MIXTURE_BLOCK_SIZE // math.gcd(MIXTURE_BLOCK_SIZE, batch_size)
    return round(fraction * num_steps / step_multiple) * step_multiple


def _recipe_train_weights(
    recipe: TrainRecipe, num_steps: int, batch_size: int
) -> dict[str, float] | list[tuple[int, dict[str, float]]]:
    """Normalized weights; one dict for a one-phase recipe, else ``(start step, weights)`` pairs on mixture-block
    boundaries."""
    phases = [{k: w / sum(p.weights.values()) for k, w in p.weights.items() if w > 0} for p in recipe.phases]
    if len(phases) == 1:
        return phases[0]
    starts = [block_step(p.start, num_steps, batch_size) for p in recipe.phases]
    if len(set(starts)) != len(starts) or starts[-1] >= num_steps:
        raise ValueError(f"phase starts {starts} of a {num_steps}-step run collide on mixture-block boundaries")
    return list(zip(starts, phases, strict=True))


def _flat_cache_data_config(
    *,
    ctx: StepContext,
    validation,
    tokenizer: str,
    train_cache_dir: str,
    mix: TrainMix | None = None,
    recipe: TrainRecipe | None = None,
    num_steps: int,
    batch_size: int,
) -> LmDataConfig:
    """Straight-through training on one pre-built flat cache, or two at constant shares (``mix``), or on a recipe's
    components instead (``recipe``).

    Mirrors the Harrier config's validation wiring, with no simulated epoching. ``mix`` adds a second flat cache at a
    constant share of the batches; it repeats from its start if it runs out. A recipe has constant weights, or phases
    of weights from mixture-block boundaries. ``validation`` sets are folded in as zero-weight components (built as
    executor deps, tokenized with the same ``tokenizer``).
    """
    if recipe is not None and mix is not None:
        raise ValueError("a recipe replaces the main cache and its mix; give one of them")
    if recipe is not None:
        components = {name: _recipe_component(name, dirs) for name, dirs in recipe.components.items()}
    else:
        components = {"train": _flat_component(train_cache_dir, "train")}
        if mix is not None:
            components["mix"] = _flat_component(mix.cache_dir, "mix")
    if ctx.is_fingerprint:
        val_components = {item.name: _val_component(ctx.artifact_path(item)) for item in validation}
    else:
        val_components = {item.name: ctx.resolved(item).as_component() for item in validation}
    collisions = components.keys() & val_components.keys()
    if collisions:
        raise ValueError(f"validation components collide with the training component: {sorted(collisions)}")
    val_zero = {name: 0.0 for name in val_components}
    if recipe is not None:
        recipe_weights = _recipe_train_weights(recipe, num_steps, batch_size)
        train_weights = (
            {**recipe_weights, **val_zero}
            if isinstance(recipe_weights, dict)
            else [(start, {**w, **val_zero}) for start, w in recipe_weights]
        )
    elif mix is not None:
        train_weights = {"train": 1.0 - mix.share, "mix": mix.share, **val_zero}
    else:
        train_weights = {"train": 1.0, **val_zero}
    return LmDataConfig(
        tokenizer=tokenizer,
        cache_dir=None,
        components={**components, **val_components},
        train_weights=train_weights,
        auto_build_caches=False,
        mixture_block_size=MIXTURE_BLOCK_SIZE,
    )


def baseline_steps(size: str, dense: bool) -> int:
    """Steps of the variant's recorded baseline at ``size``: its tokens-per-param budget at the rung's baseline batch."""
    if (size, dense) not in _BASELINE_ACTIVE_PARAMS:
        raise ValueError(f"No baseline budget recorded for (size={size!r}, dense={dense})")
    tpp = DENSE_TPP if dense else MOE_TPP
    tokens_per_step = h100_ladder_rung(size).baseline_batch * SEQ_LEN
    return max(1, round(tpp * _BASELINE_ACTIVE_PARAMS[(size, dense)] / tokens_per_step))


def build_h100_ladder_run(
    *,
    run_id: str,
    size: str,
    match: MatchMode = MatchMode.DATA,
    num_steps: int | None = None,
    batch_size: int | None = None,
    wandb_project: str = DEFAULT_WANDB_PROJECT,
    version: str | None = None,
    tokenizer: str = V16384_TOKENIZER,
    train_cache_dir: str = V16384_CACHE_DIR,
    vocab_size: int = V16384_VOCAB,
    no_eval: bool = False,
    dense: bool = False,
    save_checkpoints: bool = False,
    seed: int = 0,
    output_path: str | None = None,
    mix: TrainMix | None = None,
    recipe: TrainRecipe | None = None,
    eval_policy_answer_bpb: bool = False,
    accelerator: Accelerator = Accelerator.H100,
    stop_at: float | None = None,
    resume_from: str | None = None,
) -> ArtifactStep[ThroughputResult]:
    """Build one H100 scaling-ladder rung.

    Budget resolution (see ``MatchMode``): ``batch_size`` defaults to the rung's baseline batch;
    ``num_steps`` overrides the step count directly, else it is derived to data- or compute-match the
    variant's baseline at that batch. Evaluation runs at the midpoint and end. Permanent checkpoints
    default to the final step, with one rolling hourly checkpoint on region-local temporary storage.

    ``stop_at`` stops the run at that fraction of its schedule (on a mixture-block boundary, where a recipe phase can
    start) and saves a checkpoint there. ``resume_from`` is another run's output path: a run with no checkpoint of its
    own continues from the newest checkpoint of that run, with its step, optimizer state and schedule.
    """
    if not run_id.strip():
        raise ValueError("run_id must not be empty")
    if not wandb_project.strip():
        raise ValueError("wandb_project must not be empty")

    rung = h100_ladder_rung(size)
    node = NODE_SHAPES[accelerator]
    model = h100_ladder_model(size, dense=dense, vocab_size=vocab_size)
    expert_axis_size = 1 if dense else node.gpus
    replica_axis_size = 1
    if node.gpus % (expert_axis_size * replica_axis_size) != 0:
        raise ValueError(
            f"expert_axis ({expert_axis_size}) * replica_axis ({replica_axis_size}) must divide "
            f"the node's {node.gpus} GPUs"
        )

    # Baseline: the recorded dense/MoE baseline for this size (DENSE_TPP/MOE_TPP at the rung's baseline
    # batch). _BASELINE_ACTIVE_PARAMS is a FIXED reference (not the candidate's), so an architecture change moves
    # the candidate's FLOPs/token but never the budget it is compared against.
    steps_of_baseline = baseline_steps(size, dense)
    baseline_tokens = rung.baseline_batch * steps_of_baseline * SEQ_LEN
    # Baseline's true total training FLOPs (fixed): flops/example * examples, at the baseline batch.
    baseline_flops = _BASELINE_FLOPS_PER_EXAMPLE[(size, dense)] * steps_of_baseline * rung.baseline_batch

    batch_size = batch_size if batch_size is not None else rung.baseline_batch
    if batch_size <= 0 or batch_size % node.gpus != 0:
        raise ValueError(f"batch_size must be positive and divisible by {node.gpus}, got {batch_size}")
    if num_steps is None:
        if match is MatchMode.DATA:
            # DATA holds the baseline's token budget.
            num_steps = max(1, round(baseline_tokens / (batch_size * SEQ_LEN)))
        else:
            # COMPUTE holds the baseline's *true* training FLOPs, derived from the candidate's own
            # flops/example (the trainer's `_compute_flops`, which counts the lm_head and attention that
            # `_active_params` omits) -- so an architecture change never buys or loses compute.
            candidate_flops_per_example, _ = _compute_flops(model_config=model)
            num_steps = max(1, round(baseline_flops / (candidate_flops_per_example * batch_size)))
    elif num_steps <= 0:
        raise ValueError(f"--num-steps must be positive, got {num_steps}")
    stop_step = num_steps if stop_at is None else block_step(stop_at, num_steps, batch_size)
    if not 0 < stop_step <= num_steps:
        raise ValueError(f"--stop-at {stop_at} gives step {stop_step}, outside the run's {num_steps} steps")

    # Eval at the midpoint and end; no_eval disables it entirely below (the forced final callback would
    # otherwise still run a full eval, so pushing the interval past the end is not enough).
    steps_per_eval = max(1, num_steps // 2)
    optimizer = MoeHeuristic().build_optimizer_config(
        num_train_steps=num_steps,
        batch_size=batch_size,
        hidden_dim=model.hidden_dim,
        seq_len=SEQ_LEN,
    )
    grug_trainer = GrugTrainerConfig(
        data_seed=None,
        log_every=1,
        z_loss_weight=1e-4,
        watch_mode=WatchMode.INLINE,
        save_checkpoints=save_checkpoints,
        expert_axis_size=expert_axis_size,
        replica_axis_size=replica_axis_size,
    )
    train_resources = ResourceConfig.with_gpu(
        accelerator.value, count=node.gpus, cpu=node.cpu, ram=node.ram, disk=node.disk, replicas=1
    )
    name = f"grug/{run_id}"
    version = resolve_version(name, version)
    eval_tag = tokenizer.rsplit("/", 1)[-1]
    validation = [
        *uncheatable_datasets(tokenizer=tokenizer, tag=eval_tag).values(),
        *paloma_datasets(
            tokenizer=tokenizer, tag=eval_tag, raw_prefix=_PALOMA_DETOK_RAW, version=PALOMA_DETOK_VERSION
        ).values(),
    ]
    if eval_policy_answer_bpb:
        validation += eval_policy_answer_bpb_datasets(tokenizer=tokenizer, seq_len=SEQ_LEN).values()

    def build_config(ctx: StepContext) -> GrugRunConfig:
        permanent_checkpoint_path = prefix_join(ctx.output_path, "checkpoints")
        temporary_checkpoint_path = temporary_checkpoint_base_path(ctx.output_path)
        trainer = TrainerConfig(
            id=run_id,
            seed=seed,
            train_batch_size=batch_size,
            num_train_steps=num_steps,
            jax_config=dict(DEFAULT_JAX_CONFIG),
            profiler=ProfilerConfig(enabled=False),
            mp=jmp.get_policy(MP_POLICY),
            tracker=WandbConfig(
                entity="marin-community",
                project=wandb_project,
                tags=[accelerator.value.lower(), "fasttrack", "vocab-16k"],
                group="fasttrack-scaling-ladder",
                name=run_id,
                replicate_path=ctx.output_path,
            ),
            watch=WatchConfig(interval=WATCH_INTERVAL),
            progress_watchdog=ProgressWatchdogConfig(
                step_timeout=STEP_TIMEOUT,
                process_timeout=PROCESS_STALL_TIMEOUT,
                startup_timeout=STARTUP_TIMEOUT,
            ),
            use_explicit_mesh_axes=True,
            require_accelerator=True,
            allow_nondivisible_batch_size=False,
            load_checkpoint_path=[
                *checkpoint_resume_paths(ctx.output_path),
                *(checkpoint_resume_paths(resume_from) if resume_from else []),
            ],
            checkpointer=CheckpointerConfig(
                base_path=permanent_checkpoint_path,
                temporary_base_path=temporary_checkpoint_path,
                save_interval=RESUME_SAVE_INTERVAL,
                keep=None,
                append_run_id_to_base_path=False,
                delete_old_temp_checkpoints=True,
                keep_last_temporary_checkpoints=1,
            ),
        )
        data = _flat_cache_data_config(
            ctx=ctx,
            validation=validation,
            tokenizer=tokenizer,
            train_cache_dir=train_cache_dir,
            mix=mix,
            recipe=recipe,
            num_steps=num_steps,
            batch_size=batch_size,
        )
        return GrugRunConfig(
            model=model,
            data=data,
            resources=ctx.runtime_arg("train_resources"),
            tensorstore_cache_bytes=TENSORSTORE_CACHE_BYTES,
            optimizer=optimizer,
            trainer=dataclasses.replace(grug_trainer, trainer=trainer),
            eval=(
                None
                if no_eval
                else GrugEvalConfig(
                    steps_per_eval=steps_per_eval,
                    eval_batch_size=node.gpus,
                    compute_bpb=True,
                    dropless_eval=True,
                    dropless_eval_moe_implementation="sonic",
                )
            ),
            stop_after_steps=stop_step,
            processes_per_task=node.gpus,
            max_retries_failure=MAX_RETRIES_FAILURE,
            max_task_failures=MAX_TASK_FAILURES,
        )

    return ArtifactStep(
        name=user_namespaced_name(name, version),
        version=version,
        artifact_type=ThroughputResult,
        run=run_grug,
        build_config=build_config,
        deps=(*validation,),
        runtime_args={"train_resources": train_resources},
        override_path=output_path,
    )


def _submit_to_cluster(
    run_id: str,
    wandb_project: str,
    accelerator: Accelerator,
    target_cluster: str | None,
    priority: str,
    tracking_category: str,
    tracking_gh_issue: str | None,
) -> None:
    """Re-exec this launcher as an Iris job with ``--run`` in place of ``--submit``.

    Without ``target_cluster``, Iris places the job in a cluster that has ``accelerator``.

    The coordinator gets the tracking category and optional GitHub issue.
    Its training job inherits the issue.
    """
    launch_args = [a for a in sys.argv[1:] if a != "--submit"]
    if "--run" not in launch_args:
        launch_args.append("--run")
    require_secret("WANDB_API_KEY")
    placement_args = ["--target-cluster", target_cluster] if target_cluster else ["--reserve", accelerator.value]
    issue_args = ["--tracking-gh-issue", tracking_gh_issue] if tracking_gh_issue else []
    cmd = [
        "uv",
        "run",
        "iris",
        "--cluster",
        "marin",
        "job",
        "run",
        "--no-wait",
        "--enable-extra-resources",
        "--memory",
        COORDINATOR_MEMORY,
        *placement_args,
        "--priority",
        priority,
        "--job-name",
        f"{run_id}-coord",
        "--tracking-category",
        tracking_category,
        *issue_args,
        "-e",
        "WANDB_PROJECT",
        wandb_project,
        "--",
        "python",
        "-m",
        "experiments.grug.fast_track.launch",
        *launch_args,
    ]
    click.echo(f"submitting: {shlex.join(cmd)}", err=True)
    os.execvp(cmd[0], cmd)


@click.command()
@click.option("--run-id", required=True, help="Run identifier for artifact and W&B names.")
@click.option(
    "--wandb-project",
    default=DEFAULT_WANDB_PROJECT,
    show_default=True,
    help="W&B project of the run, in the marin-community entity.",
)
@click.option("--size", required=True, type=click.Choice(H100_LADDER_SIZES), help="H100 ladder rung width.")
@click.option(
    "--match",
    type=click.Choice([m.value for m in MatchMode]),
    default=MatchMode.DATA.value,
    show_default=True,
    help="Budget vs the variant's baseline: data-match tokens or compute-match FLOPs (ignored if --num-steps set).",
)
@click.option(
    "--batch-size",
    type=click.IntRange(min=1),
    default=None,
    help="Global sequence batch (default: the rung's baseline batch).",
)
@click.option(
    "--num-steps",
    type=click.IntRange(min=1),
    default=None,
    help="Override the step budget directly (else derived from --match).",
)
@click.option("--no-eval", is_flag=True, help="Disable in-run eval (clean MFU probes).")
@click.option(
    "--seed",
    type=int,
    default=0,
    show_default=True,
    help="Trainer seed (model init and data key); vary it to measure run-to-run noise.",
)
@click.option(
    "--output-path",
    default=None,
    help="Write the run under this path (relative to the cluster prefix) instead of grug/<run-id>/<version>.",
)
@click.option("--mix-cache", default=None, help="Second flat train cache that gets --mix-share of the training tokens.")
@click.option("--mix-share", type=float, default=None, help="Share of the training tokens from --mix-cache, in (0, 1].")
@click.option(
    "--recipe",
    default=None,
    help="JSON recipe (TrainRecipe.read) of weighted flat-cache components that replaces the main cache.",
)
@click.option(
    "--stop-at",
    type=click.FloatRange(0, 1, min_open=True),
    default=None,
    help="Stop at the mixture-block boundary nearest this fraction of the schedule, where a recipe phase that starts "
    "at the same fraction starts, and save a checkpoint there.",
)
@click.option(
    "--resume-from",
    default=None,
    help="Output path of another run; a run with no checkpoint of its own continues from that run's newest one.",
)
@click.option(
    "--eval-policy-answer-bpb",
    is_flag=True,
    help="Also score gold-answer BPB on the Eval Policy benchmarks (experiments.datasets.eval_policy_answer_bpb).",
)
@click.option(
    "--priority",
    type=click.Choice(["production", "interactive", "batch"]),
    default="interactive",
    show_default=True,
    help="Iris scheduling priority for --submit.",
)
@click.option(
    "--accelerator",
    type=click.Choice([a.value for a in Accelerator]),
    default=Accelerator.H100.value,
    show_default=True,
    help="GPU node of the run: 8 H100s or 4 GB200s. The global batch and the steps are the same on either.",
)
@click.option("--dense", is_flag=True, help="Dense baseline: 3x hidden SwiGLU per block, no MoE.")
@click.option(
    "--save-checkpoints",
    is_flag=True,
    default=False,
    help="Save a permanent final checkpoint to S3 (off by default; also enables recovery).",
)
@click.option(
    "--submit",
    is_flag=True,
    help="Submit as an Iris job on one --accelerator node (wraps this launcher in `iris job run`); without it the "
    "launcher builds/prints the plan locally.",
)
@click.option(
    "--target-cluster",
    default=None,
    help="Pin the submitted job to this Iris cluster. Omit to let Iris select a cluster that has the --accelerator.",
)
@tracking_options
@build_options
def main(
    run_id: str,
    wandb_project: str,
    size: str,
    match: str,
    batch_size: int | None,
    num_steps: int | None,
    no_eval: bool,
    seed: int,
    output_path: str | None,
    mix_cache: str | None,
    mix_share: float | None,
    recipe: str | None,
    stop_at: float | None,
    resume_from: str | None,
    eval_policy_answer_bpb: bool,
    priority: str,
    accelerator: str,
    dense: bool,
    save_checkpoints: bool,
    submit: bool,
    target_cluster: str | None,
    tracking_category: str | None,
    tracking_gh_issue: str | None,
) -> ArtifactStep[ThroughputResult]:
    if (mix_cache is None) != (mix_share is None):
        raise click.UsageError("--mix-cache and --mix-share go together")
    mix = TrainMix(mix_cache, mix_share) if mix_cache is not None and mix_share is not None else None
    if submit:
        _submit_to_cluster(
            run_id,
            wandb_project,
            Accelerator(accelerator),
            target_cluster,
            priority,
            tracking_category or JobCategory.PRE_TRAINING.value,
            tracking_gh_issue,
        )
    return build_h100_ladder_run(
        run_id=run_id,
        wandb_project=wandb_project,
        size=size,
        match=MatchMode(match),
        batch_size=batch_size,
        num_steps=num_steps,
        no_eval=no_eval,
        dense=dense,
        save_checkpoints=save_checkpoints,
        seed=seed,
        output_path=output_path,
        mix=mix,
        recipe=None if recipe is None else TrainRecipe.read(recipe),
        eval_policy_answer_bpb=eval_policy_answer_bpb,
        accelerator=Accelerator(accelerator),
        stop_at=stop_at,
        resume_from=resume_from,
    )


if __name__ == "__main__":
    main()
