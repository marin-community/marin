# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score a hero checkpoint with low-norm routed-expert neurons zeroed, at several norm thresholds.

A routed neuron's norm is ``sqrt(||gate column||^2 + ||up column||^2 + ||down row||^2)`` over its fp32 weights. Each
arm zeroes every routed neuron whose norm is below the arm's threshold, in layer 0 only or in every layer, and runs
the dropless Paloma and Uncheatable evals. The parameters load once and no arm's edit carries into the next.

An expert computes ``(silu(x @ w_gate) * (x @ w_up)) @ w_down``, so zeroing a neuron's ``w_down`` row removes exactly
what zeroing its gate, up and down weights would. Only ``w_down`` is therefore copied per arm.

Arm ``i`` logs to W&B at step ``i`` and writes ``<output>/arms/<name>.json``; a retried job skips finished arms.
"""

import dataclasses
import functools
import json
import logging
import math
import os
from dataclasses import dataclass
from enum import StrEnum

import click
import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
import levanter.tracker
import numpy as np
from fray.cluster import ResourceConfig
from haliax.partitioning import set_mesh
from jax._src import config as jax_config
from jax.experimental import multihost_utils
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
from levanter.callbacks.profiler import ProfilerConfig
from levanter.callbacks.watch import WatchConfig
from levanter.checkpoint import CheckpointerConfig, load_checkpoint
from levanter.data.text.datasets import LmDataConfig
from levanter.eval import eval_model
from levanter.grug.sharding import compact_grug_mesh
from levanter.store.jagged_array import set_jagged_array_read_cache_bytes
from levanter.tracker.wandb import WandbConfig
from levanter.trainer import TrainerConfig
from marin.execution.build_context import resolve_version
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from marin.experiment.namespacing import user_namespaced_name
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.datasets.uncheatable import uncheatable_datasets
from experiments.grug.dispatch import dispatch_grug_training_run
from experiments.grug.moe.launch_datakit_moe_mix import _val_component
from experiments.grug.moe_hero_ep.hero_recipe import (
    DEFAULT_WANDB_PROJECT,
    HERO_EP_NODES,
    HERO_GPUS_PER_NODE,
    HERO_MODEL_CONFIG,
    HERO_NODE_CPU,
    HERO_NODE_DISK,
    HERO_NODE_RAM,
    HERO_PROCESSES_PER_TASK,
    HERO_TENSORSTORE_CACHE_BYTES,
    HERO_TOKENS_PER_RACK,
    HeroThroughputResult,
    hero_trainer_config,
    validation_datasets,
    with_transport_remat_mode,
)
from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer
from experiments.grug.moe_hero_ep.train import (
    DEFAULT_DROPLESS_MOE_IMPLEMENTATION,
    GrugEvalConfig,
    _apply_hero_ep_runtime_defaults,
    _to_dropless_local,
    build_tagged_evaluator,
    restore_template_from,
)
from experiments.marin_tokenizer import marin_tokenizer

logger = logging.getLogger(__name__)

EVAL_PREFIX = "eval_dropless"
MERGED_65K_CHECKPOINT = "s3://marin-us-east-02a/marin/grug/hero-ctx65k-merge-hb-avg11/checkpoints/step-390251"
# The hero's model at its 65K phase, which the merged checkpoint comes from.
HERO_65K_MODEL_CONFIG = with_transport_remat_mode(
    dataclasses.replace(
        HERO_MODEL_CONFIG,
        max_seq_len=65536,
        qk_mult=1.66,
        qk_mult_long_scale=1.0,
        log_scaling_n_floor=None,
        log_scaling_alpha=None,
        log_scaling_power=None,
    )
)
EVAL_SEQ_LEN = 65536
MAX_RETRIES = 3


class AblationScope(StrEnum):
    LAYER_0 = "layer0"
    ALL_LAYERS = "all_layers"


@dataclass(frozen=True)
class Arm:
    scope: AblationScope
    threshold: float
    """Zero routed neurons with norm strictly below this: 0 leaves the model intact, inf zeroes the whole scope."""

    @property
    def name(self) -> str:
        return f"{self.scope.value}-{self.threshold:g}"


LAYER_0_THRESHOLDS = (1e-3, 1e-2, 0.1, 1.0, 3.0, 4.0, math.inf)
ALL_LAYER_THRESHOLDS = (1e-3, 1e-2, 0.1, 0.3, 0.5, 0.55, 0.6, 0.7)
ARMS = (
    Arm(AblationScope.ALL_LAYERS, 0.0),
    *(Arm(AblationScope.LAYER_0, t) for t in LAYER_0_THRESHOLDS),
    *(Arm(AblationScope.ALL_LAYERS, t) for t in ALL_LAYER_THRESHOLDS),
)


@dataclass(frozen=True)
class NeuronAblationConfig:
    model: GrugModelConfig
    data: LmDataConfig
    trainer: TrainerConfig
    resources: ResourceConfig
    checkpoint: str
    arms: tuple[Arm, ...]
    seq_len: int
    eval_tokens_per_batch: int
    results_path: str
    dropless_moe_implementation: str = DEFAULT_DROPLESS_MOE_IMPLEMENTATION
    compute_bpb: bool = True
    tensorstore_cache_bytes: int | None = None
    processes_per_task: int = 1


def load_checkpoint_params(model_config: GrugModelConfig, path: str, *, mesh: Mesh, mp: jmp.Policy) -> Transformer:
    """Read only the checkpoint's parameters onto ``mesh``."""
    params = jax.jit(lambda key: mp.cast_to_param(Transformer.init(model_config, key=key)))(jax.random.PRNGKey(0))
    exemplar = {"params": restore_template_from(params)}
    del params
    return load_checkpoint(exemplar, path, axis_mapping=None, mesh=mesh)["params"]


@jax.jit
def routed_neuron_norms(w_gate: jax.Array, w_up: jax.Array, w_down: jax.Array) -> jax.Array:
    """Fully replicated [layer, expert, neuron] norms; gate/up are [L, E, D, I] and down is [L, E, I, D]."""
    squares = (
        jnp.sum(jnp.square(w_gate.astype(jnp.float32)), axis=2)
        + jnp.sum(jnp.square(w_up.astype(jnp.float32)), axis=2)
        + jnp.sum(jnp.square(w_down.astype(jnp.float32)), axis=3)
    )
    return jax.sharding.reshard(jnp.sqrt(squares), P())


def zeroed_neurons(norms: np.ndarray, arm: Arm) -> np.ndarray:
    """Which [layer, expert, neuron] entries ``arm`` zeroes."""
    zeroed = norms < arm.threshold
    if arm.scope == AblationScope.LAYER_0:
        zeroed[1:] = False
    return zeroed


def ablated(params: Transformer, zeroed: np.ndarray) -> Transformer:
    """``params`` with the ``zeroed`` neurons' ``w_down`` rows set to zero."""

    def where(model: Transformer) -> jax.Array:
        return model.stacked_blocks.stacked.mlp.expert_mlp.w_down

    w_down = where(params)
    mask_sharding = jax.sharding.NamedSharding(w_down.sharding.mesh, P(*w_down.sharding.spec[:2]))
    keep = jax.make_array_from_callback(zeroed.shape, mask_sharding, lambda index: ~zeroed[index])
    masked = jax.jit(lambda w, k: jnp.where(k[..., None], w, jnp.zeros((), w.dtype)), out_shardings=w_down.sharding)
    return eqx.tree_at(where, params, masked(w_down, keep))


def evaluate_arms(config: NeuronAblationConfig) -> dict[str, dict]:
    """Each arm's zeroed-neuron counts and dropless eval metrics, by arm name."""
    # Fold `expert` into `data` as the training-time dropless eval does; the local backend needs expert=1.
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    results: dict[str, dict] = {}
    with set_mesh(mesh):
        evaluator = build_tagged_evaluator(
            data_config=config.data,
            max_seq_len=config.seq_len,
            mesh=mesh,
            eval_cfg=GrugEvalConfig(
                eval_batch_size=config.eval_tokens_per_batch // config.seq_len, compute_bpb=config.compute_bpb
            ),
            mp=config.trainer.mp,
            model_transform=functools.partial(_to_dropless_local, implementation=config.dropless_moe_implementation),
        )
        if evaluator is None:
            raise ValueError("The data config has no validation sets")
        params = load_checkpoint_params(config.model, config.checkpoint, mesh=mesh, mp=config.trainer.mp)
        expert_mlp = params.stacked_blocks.stacked.mlp.expert_mlp
        norms = np.array(routed_neuron_norms(expert_mlp.w_gate, expert_mlp.w_up, expert_mlp.w_down))
        logger.info("Norms of %d routed neurons, shape %s, median %g", norms.size, norms.shape, np.median(norms))
        for index, arm in enumerate(config.arms):
            path = StoragePath(prefix_join(config.results_path, f"{arm.name}.json"))
            # Process 0 decides, so every rank skips the same arms.
            if bool(multihost_utils.broadcast_one_to_all(np.int32(jax.process_index() == 0 and path.exists()))):
                logger.info("Arm %s is already done", arm.name)
                continue
            zeroed = zeroed_neurons(norms, arm)
            model = ablated(params, zeroed)
            with jax_config.enable_pgle(False):
                metrics = eval_model(evaluator, model, prefix=f"{EVAL_PREFIX}/seq_len_{config.seq_len}")
            del model
            result = {
                "scope": arm.scope.value,
                "threshold": str(arm.threshold),
                "zeroed": int(zeroed.sum()),
                "zeroed_by_layer": zeroed.sum(axis=(1, 2)).tolist(),
                "neurons_per_layer": int(zeroed[0].size),
                "metrics": {name: float(value) for name, value in metrics.items() if np.ndim(value) == 0},
            }
            results[arm.name] = result
            counts = {
                "ablation/zeroed": result["zeroed"],
                "ablation/zeroed_fraction": result["zeroed"] / norms.size,
                "ablation/all_layers": int(arm.scope == AblationScope.ALL_LAYERS),
                "ablation/threshold": min(arm.threshold, 1e9),
            }
            levanter.tracker.log({**counts, **metrics}, step=index)
            if jax.process_index() == 0:
                path.write_text(json.dumps(result))
                logger.info("ARMRESULT %s %s", arm.name, json.dumps(result))
    return results


def _evaluate_local(config: NeuronAblationConfig) -> None:
    if config.tensorstore_cache_bytes is not None:
        set_jagged_array_read_cache_bytes(config.tensorstore_cache_bytes)
    config.trainer.initialize()
    levanter.tracker.log_configuration(config)
    evaluate_arms(config)
    levanter.tracker.current_tracker().finish()


def run_neuron_ablation(config: NeuronAblationConfig) -> None:
    """Dispatch the sweep through Fray onto the configured GPU gang."""
    _apply_hero_ep_runtime_defaults(
        inline_watch_enabled=False,
        processes_per_task=config.processes_per_task,
        moe_implementation=config.model.moe_implementation,
        remat_mode=config.model.remat_mode,
    )
    run_id = config.trainer.id
    if run_id is None:
        raise ValueError("trainer.id must be set")
    dispatch_grug_training_run(
        run_id=run_id,
        config=config,
        local_entrypoint=_evaluate_local,
        resources=config.resources,
        processes_per_task=config.processes_per_task,
        max_retries_failure=MAX_RETRIES,
    )


def build_neuron_ablation(
    *, run_id: str, checkpoint: str, arms: tuple[Arm, ...], version: str | None = None
) -> ArtifactStep[HeroThroughputResult]:
    """One GB200 rack scoring every arm at 65K; an eval batch holds one hero rack's tokens."""
    resources = ResourceConfig.with_gpu(
        "GB200",
        count=HERO_GPUS_PER_NODE,
        cpu=HERO_NODE_CPU,
        ram=HERO_NODE_RAM,
        disk=HERO_NODE_DISK,
        replicas=HERO_EP_NODES,
    )
    name = f"grug/{run_id}"
    version = resolve_version(name, version)
    validation = [*validation_datasets(), *uncheatable_datasets(tokenizer=marin_tokenizer).values()]

    def build_config(ctx: StepContext) -> NeuronAblationConfig:
        trainer = hero_trainer_config(
            run_id=run_id,
            seed=0,
            train_batch_size=HERO_TOKENS_PER_RACK // EVAL_SEQ_LEN,
            num_train_steps=1,
            context_axis_size=1,
            profiler=ProfilerConfig(enabled=False),
            tracker=WandbConfig(
                save_code=False,
                entity="marin-community",
                project=os.environ.get("WANDB_PROJECT") or DEFAULT_WANDB_PROJECT,
                tags=["grug", "moe", "hero", "checkpoint-eval", "neuron-ablation", "gb200"],
                group="moe-hero-ep-checkpoint-eval",
                name=run_id,
                replicate_path=ctx.output_path,
            ),
            watch=WatchConfig(interval=0),
            # The eval never saves; the checkpointer only needs a path inside this run's own tree.
            checkpointer=CheckpointerConfig(base_path=prefix_join(ctx.output_path, "checkpoints")),
        )
        if ctx.is_fingerprint:
            components = {item.name: _val_component(ctx.artifact_path(item)) for item in validation}
        else:
            components = {item.name: ctx.resolved(item).as_component() for item in validation}
        return NeuronAblationConfig(
            model=HERO_65K_MODEL_CONFIG,
            data=LmDataConfig(
                tokenizer=marin_tokenizer,
                cache_dir=None,
                components=components,
                train_weights={component: 0.0 for component in components},
                auto_build_caches=False,
            ),
            trainer=trainer,
            resources=ctx.runtime_arg("resources"),
            checkpoint=checkpoint,
            arms=arms,
            seq_len=EVAL_SEQ_LEN,
            eval_tokens_per_batch=HERO_TOKENS_PER_RACK,
            results_path=prefix_join(ctx.output_path, "arms"),
            tensorstore_cache_bytes=HERO_TENSORSTORE_CACHE_BYTES,
            processes_per_task=HERO_PROCESSES_PER_TASK,
        )

    return ArtifactStep(
        name=user_namespaced_name(name, version),
        version=version,
        artifact_type=HeroThroughputResult,
        run=run_neuron_ablation,
        build_config=build_config,
        deps=tuple(validation),
        runtime_args={"resources": resources},
    )


@click.command()
@click.option("--run-id", required=True, help="Run identifier for the artifact and W&B names.")
@click.option("--checkpoint", default=MERGED_65K_CHECKPOINT, show_default=True, help="Checkpoint directory (step-N).")
@build_options
def main(run_id: str, checkpoint: str) -> ArtifactStep[HeroThroughputResult]:
    return build_neuron_ablation(run_id=run_id, checkpoint=checkpoint, arms=ARMS)


if __name__ == "__main__":
    main()
