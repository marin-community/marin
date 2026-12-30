# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import atexit
import copy
import functools
import logging as pylogging
import math
import os
import sys
import typing
import warnings
from contextlib import nullcontext
from dataclasses import dataclass
from functools import cached_property, partial
from pathlib import Path
from typing import (
    Any,
    Callable,
    ContextManager,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    TypeVar,
    Union,
)

import equinox as eqx
import haliax as hax
from rigging.filesystem.storage_path import StoragePath
import haliax.tree_util
import jax
import jax.numpy as jnp
import jmp
import numpy as np
from draccus import field
from haliax import Axis
from haliax.partitioning import ResourceMapping, named_jit
from jax.experimental import multihost_utils
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
from jax.tree_util import register_dataclass
from jaxtyping import PRNGKeyArray, PyTree
from optax import GradientTransformation

import levanter.callbacks
import levanter.callbacks._metrics
import levanter.tracker
import levanter.tracker.wandb
import levanter.utils.logging
from levanter.callbacks import (
    Callback,
    CBInfo,
    JitCallback,
    LambdaCallback,
    ProgressEvent,
    StepInfo,
    progress_event_scope,
)
from levanter.callbacks.profiler import ProfilerConfig, XlaDumpUploadConfig
from levanter.callbacks.progress_watchdog import ProgressWatchdogConfig
from levanter.callbacks.watch import WatchConfig
from levanter.checkpoint import (
    Checkpointer,
    CheckpointerConfig,
    CheckpointCandidate,
    CheckpointMetadataProvider,
    CheckpointRetention,
    discover_checkpoint_candidates,
    is_checkpoint_path,
    load_checkpoint_or_initialize,
)
from levanter.config import JsonAtom
from levanter.field_dtype_overrides import check_field_dtype_overrides, with_field_dtype_overrides
from levanter.cutlass_kernel_cache import cutlass_kernel_cache
from levanter.cutlass_kernel_cache import install as install_cutlass_kernel_cache
from levanter.data.dataset import AsyncDataset
from levanter.data.loader import DataLoader
from levanter.data.array_loader import ArrayDataLoader, _round_up_to_multiple
from levanter.distributed import DistributedConfig
from levanter.grad_accum import microbatched_arrays
from levanter.named_grad_accum import microbatched
from levanter.quantization import QuantizationConfig, quantize_linear_layers
from levanter.metrics import Metric, auto_metric_from_name, unwrap_metrics
from levanter.optim.model_averaging import ModelAveragingConfig
from levanter.schedule import BatchSchedule, IntSchedule, ScheduleStep, distinct_values, value_at_step
from levanter.tracker import TrackerConfig, capture_time
from levanter.tracker.telemetry import TelemetryConfig, capture_stall_diagnostics
from levanter.tracker.wandb import WandbConfig
from levanter.trainer_state import InsideJitInfo, TrainerState, saveable_training_mask
from levanter.utils import cloud_utils
from levanter.utils.hardware_topology import hardware_topology_summary
from levanter.utils.jax_utils import zeros_like_tree
from levanter.utils.mesh import MeshConfig, create_mesh_from_axis_specs
from levanter.utils.tree_utils import inference_mode
from levanter.utils.types import FilterSpec, LossAux, LossMetrics, Scalar, loss_aux

logger = pylogging.getLogger(__name__)

X = TypeVar("X")  # Input
M = TypeVar("M")  # Model
S = TypeVar("S", bound=TrainerState)  # State


class ComputeLossFunction[Model, Input](Protocol):
    """Loss function accepted by the Trainer for named and raw models."""

    def __call__(
        self,
        model: Model,
        *inputs: Input,
        reduction: hax.ReductionFunction | None = ...,
        reduction_axis: hax.AxisSelection | None = None,
        **kwargs,
    ) -> Scalar | hax.NamedArray | tuple[Scalar | hax.NamedArray, LossMetrics | LossAux[LossMetrics]]: ...


_TRAINER_MAX_BUFFERED_BATCHES = 128

DEFAULT_JAX_CONFIG: Dict[str, JsonAtom] = {
    "jax_threefry_partitionable": True,
    "jax_softmax_custom_jvp": True,
}


@dataclass(frozen=True)
class NamedTrainingLayout:
    """Haliax parameter and computation mappings on a training mesh."""

    mesh: Mesh
    parameter_mapping: ResourceMapping
    compute_mapping: ResourceMapping

    def mesh_context(self):
        return haliax.partitioning.set_mesh(self.mesh)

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

    def data_loader(self, dataset, batch_size, batch_name, allow_nondivisible):
        return DataLoader(
            dataset,
            batch_size,
            batch_axis_name=batch_name,
            mesh=self.mesh,
            axis_resources=self.compute_mapping,
            max_buffered_batches=_TRAINER_MAX_BUFFERED_BATCHES,
            allow_nondivisible_batch_size=allow_nondivisible,
        )

    def microbatch_size(self, config: "TrainerConfig") -> int | None:
        return config.microbatch_size

    def accumulate(self, grad_fn, size, batch_name, batch, batch_kwargs):
        axis = _resolve_axis_in_tree((batch, batch_kwargs), batch_name)
        return (
            grad_fn
            if size is None
            else microbatched(grad_fn, axis, size, self.parameter_mapping, self.compute_mapping)
        )


@dataclass(frozen=True)
class ExplicitTrainingLayout:
    """Placement for raw-array training; models own parameter and computation layouts.

    The first positional loss argument after the model is a batch pytree whose
    nonscalar arrays all lead with the example dimension. Other loss arguments
    are shared across microbatches except the split RNG key. The first entry of ``batch_spec`` controls
    example-axis placement in ``Trainer.data_loader`` and microbatch sizing.
    That loader requires all trailing entries to be ``None``; callers may pass
    manually feature-sharded batches directly to ``Trainer.train_step``.
    """

    mesh: Mesh
    batch_spec: PartitionSpec

    def __post_init__(self):
        if any(axis_type is not AxisType.Explicit for axis_type in self.mesh.axis_types):
            raise ValueError("Raw-array training requires explicit mesh axes")

    @property
    def batch_axes(self):
        return self.batch_spec[0] if self.batch_spec else None

    def mesh_context(self):
        return jax.set_mesh(self.mesh)

    def parameter_context(self):
        return nullcontext()

    def compute_context(self):
        return nullcontext()

    def jit_step(self, step):
        return jax.jit(step, donate_argnums=(0,))

    def place_step_result(self, result):
        return result

    def place_state(self, state):
        return state

    def data_loader(self, dataset, batch_size, _batch_name, allow_nondivisible):
        if any(axis is not None for axis in self.batch_spec[1:]):
            raise ValueError(
                "Explicit data loaders only shard the leading example dimension; "
                "provide feature-sharded batches directly to train_step"
            )
        return ArrayDataLoader(
            dataset,
            batch_size,
            batch_sharding=NamedSharding(self.mesh, PartitionSpec(self.batch_axes)),
            max_buffered_batches=_TRAINER_MAX_BUFFERED_BATCHES,
            allow_nondivisible_batch_size=allow_nondivisible,
        )

    def microbatch_size(self, config: "TrainerConfig") -> int | None:
        if config.per_device_parallelism < 0:
            return None
        return config.per_device_parallelism * self.data_axis_size

    @property
    def data_axis_size(self) -> int:
        entry = self.batch_axes
        axes = () if entry is None else (entry,) if isinstance(entry, str) else entry
        return math.prod(self.mesh.shape[axis] for axis in axes)

    def accumulate(self, grad_fn, size, _batch_name, batch, _batch_kwargs):
        if len(batch) != 1:
            raise ValueError("Explicit training accepts one positional batch pytree")
        return grad_fn if size is None else microbatched_arrays(grad_fn, size)


TrainingLayout = NamedTrainingLayout | ExplicitTrainingLayout


# A note on the semantics of "step" vs "next_step":
# The "step" of a TrainerState is the state after `step` steps have been taken.
# A "StepInfo"'s step is the step that was just completed. If you want the next step, use `next_step`.


@dataclass
class _Hook:
    fn: Callback
    every: int


@dataclass
class _JitHook:
    fn: JitCallback
    every: int


@dataclass
class TrainStepResult(typing.Generic[S]):
    """Result of a training step, returned from the JIT-compiled _train_step function."""

    loss: Scalar
    new_state: S
    loss_metrics: Dict[str, jax.Array]
    hook_infos: Optional[Sequence[CBInfo]]  # type: ignore


register_dataclass(TrainStepResult)


class TrainerHooks:
    hooks: List[_Hook]
    jit_hooks: List[_JitHook]

    def __init__(self):
        self.hooks = []
        self.jit_hooks = []

    def run_hooks(self, info: StepInfo, force: bool = False):
        for hook in self.hooks:
            if force or (info.next_step > 0 and info.next_step % hook.every == 0):
                hook.fn.on_step(info, force=force)

    def emit_event(self, event: ProgressEvent) -> None:
        for hook in self.hooks:
            hook.fn.on_event(event)

    def run_jit_hooks_outside_step(self, info: StepInfo, cb_infos: Sequence[PyTree], force: bool = False):
        for s_hook, cb_info in zip(self.jit_hooks, cb_infos):
            if force or (info.next_step > 0 and info.next_step % s_hook.every == 0):
                s_hook.fn.on_step(info, cb_info)

    def run_jit_hooks(self, state: TrainerState, jit_info: InsideJitInfo, force: bool = False) -> tuple[PyTree, ...]:
        hook: _JitHook
        hook_infos = []
        for hook in self.jit_hooks:
            hook_shape = eqx.filter_eval_shape(hook.fn.inside_step, state, jit_info)
            fires = (state.step + 1) % hook.every == 0
            new_s = jax.lax.cond(
                force or fires,
                lambda: hook.fn.inside_step(state, jit_info),
                lambda: zeros_like_tree(hook_shape),
            )
            hook_infos.append(new_s)

        return tuple(hook_infos)

    def add_hook(self, fn: Optional[Callable[[StepInfo], Any] | JitCallback | Callback] = None, *, every: int = 1):
        def decorator(fn):
            is_something = False

            if isinstance(fn, Callback):
                self.hooks.append(_Hook(fn, every))
                is_something = True

            if isinstance(fn, JitCallback):
                self.jit_hooks.append(_JitHook(fn, every))
                is_something = True

            if not is_something:
                if not callable(fn):
                    raise ValueError(f"fn must be callable, got {fn}")
                self.hooks.append(_Hook(LambdaCallback(fn), every))

        if fn is None:
            return decorator
        else:
            return decorator(fn)


def _unify_model_and_model_init(model: Optional[M], model_init: Optional[Callable[[], M]]) -> Callable[[], M]:
    if model is not None:
        if model_init is not None:
            raise ValueError("only one of model and model_init should be specified")

        # we can't just use `lambda: model` because JAX jit can't see captures, but it can see jax partials
        model_init = jax.tree_util.Partial(lambda m: m, model)
    elif model_init is None:
        raise ValueError("one of model and model_init must be specified")

    assert model_init is not None
    return model_init


class WrappedLossFunction:
    """
    Wrapper around a loss function that provides a uniform interface.

    Handles casting & executing in the proper axis mapping.

    Always returns (loss, wrapped_metrics_dict). The user loss function
    may return `Metric` objects or floats. Floats are automatically coerced to Metrics
    based on their name.
    """

    _raw_fn: ComputeLossFunction
    _mp: jmp.Policy
    _compute_axis_mapping: ResourceMapping | None

    def __init__(
        self,
        raw_fn: ComputeLossFunction,
        mp: jmp.Policy,
        compute_axis_mapping: ResourceMapping | None,
    ):
        """
        Args:
            raw_fn: The underlying loss function
            mp: Mixed precision policy for casting
            compute_axis_mapping: Axis mapping for compute
        """
        self._raw_fn = raw_fn
        self._mp = mp
        self._compute_axis_mapping = compute_axis_mapping

    def __call__(self, model, *batch, **batch_kwargs) -> Tuple[Scalar, Dict[str, Metric]]:
        """Return the scalar loss and wrapped metrics."""
        loss, aux = self.with_aux(model, *batch, **batch_kwargs)
        return loss, aux.metrics

    def with_aux(self, model, *batch, **batch_kwargs) -> tuple[Scalar, LossAux[dict[str, Metric]]]:
        """Return the loss, wrapped metrics, and the weight of the loss mean."""
        with nullcontext() if self._compute_axis_mapping is None else hax.axis_mapping(self._compute_axis_mapping):
            model = self._mp.cast_to_compute(model)
            result = self._raw_fn(model, *batch, **batch_kwargs)

        if isinstance(result, tuple) and len(result) == 2:
            loss, aux = result
        else:
            loss = result
            aux = {}

        aux = loss_aux(aux)
        if not isinstance(aux.metrics, Mapping):
            raise ValueError(f"Expected a metrics mapping, got {type(aux.metrics)}")

        # Auto-wrap plain values into Metric objects
        wrapped_metrics = {}
        for key, value in aux.metrics.items():
            if isinstance(value, Metric):
                wrapped_metrics[key] = value
            else:
                # Infer type from name and wrap
                wrapped_metrics[key] = auto_metric_from_name(key, value)

        mean_loss = loss.mean() if isinstance(loss, hax.NamedArray) else jnp.mean(loss)
        return _ensure_scalar(mean_loss), LossAux(wrapped_metrics, aux.weight)


class Trainer:
    config: "TrainerConfig"
    optimizer: GradientTransformation
    hooks: TrainerHooks
    tracker: levanter.tracker.Tracker
    is_trainable_param: PyTree[FilterSpec]
    _raw_loss_function: Callable
    _cmanagers: List[typing.ContextManager] = []

    def __init__(
        self,
        config: "TrainerConfig",
        optimizer: GradientTransformation,
        loss_fn: ComputeLossFunction,
        *,
        add_default_hooks: bool = True,
        layout: TrainingLayout | None = None,
    ):
        """
        Args:
            config:  the trainer config
            optimizer: the optimizer, e.g. `optax.adam(1e-3)` or produced by [levanter.optim.OptimizerConfig][]
            loss_fn: a JIT-compatible, side-effect-free function of the model and batch inputs that returns a scalar
                loss or ``(loss, aux)``. Use a metrics mapping for ``aux``, or a ``LossAux`` with the metrics and the
                denominator of a weighted mean loss. Metrics are logged with train and evaluation prefixes.
            layout: Placement for model state and batches. Defaults to the configured Haliax mappings.
        """
        self.hooks = TrainerHooks()
        self.config = config
        self.optimizer = optimizer
        self._layout = layout
        if isinstance(layout, ExplicitTrainingLayout):
            if config.quantization is not None:
                raise ValueError("Explicit raw-array training does not yet support quantization")
            shards = config.validated_data_axis_size
            if shards is not None and shards != layout.data_axis_size:
                raise ValueError(
                    f"TrainerConfig initialized batch sizes for {shards} data shards, "
                    f"but the explicit layout uses {layout.data_axis_size}"
                )
        self._raw_loss_function = loss_fn
        self._checkpointer: Optional[Checkpointer] = None
        self._xla_dump_upload: Callable[[StepInfo], None] | None = None

        # Use existing global tracker if available (e.g., from levanter.initialize()),
        # otherwise create a new one. This avoids calling wandb.init() twice.
        try:
            self.tracker = levanter.tracker.current_tracker()
        except RuntimeError:
            # No global tracker set, create one
            self.tracker = levanter.tracker.CompositeTracker(
                [c.init(self.run_id) for c in _compose_with_telemetry(config.tracker)]
            )

        if add_default_hooks:
            self._add_default_hooks()

        self._cmanagers = []
        self._logged_jaxprs: set[str] = set()

    @cached_property
    def layout(self) -> TrainingLayout:
        if self._layout is not None:
            return self._layout
        return NamedTrainingLayout(
            self.config.device_mesh, self.config.parameter_axis_mapping, self.config.compute_axis_mapping
        )

    @cached_property
    def loss_fn(self) -> WrappedLossFunction:
        """Wrap the loss to return (loss, metrics_dict), casting the model to compute precision.

        Set the compute axis mapping unless an explicit training layout is active.
        Explicit layouts preserve the caller's current axis-mapping context.
        """
        return WrappedLossFunction(
            self._raw_loss_function,
            self.mp,
            self.layout.compute_mapping if isinstance(self.layout, NamedTrainingLayout) else None,
        )

    @property
    def run_id(self) -> str:
        """Returns the run id"""
        assert self.config.id is not None
        return self.config.id

    @property
    def mp(self) -> jmp.Policy:
        """Returns the mixed precision policy, with ``field_dtype_overrides`` applied"""
        return self.config.precision_policy

    @property
    def num_train_steps(self) -> int:
        return self.config.num_train_steps

    @typing.overload
    def add_hook(self, fn: Callable[[StepInfo], Any], *, every: int = 1): ...

    @typing.overload
    def add_hook(self, fn: JitCallback, *, every: int = 1): ...

    @typing.overload
    def add_hook(self, fn: Callback, *, every: int = 1): ...

    @typing.overload
    def add_hook(self, *, every: int = 1): ...

    def add_hook(self, fn: Optional[Callable[[StepInfo], Any] | Callback | JitCallback] = None, *, every: int = 1):
        """Schedule a callback every ``every`` completed optimizer updates.

        ``every=2`` runs after updates 2, 4, and 6. Callback ``StepInfo.step``
        remains zero-based, so those updates have step indices 1, 3, and 5.
        """
        return self.hooks.add_hook(fn, every=every)

    def run_hooks(self, info: StepInfo, force: bool = False):
        self.hooks.run_hooks(info, force=force)
        if self._xla_dump_upload is not None:
            self._xla_dump_upload(info)

    def request_checkpoint(self, retention: CheckpointRetention) -> None:
        """Request a checkpoint after the current step with the given retention."""
        if self._checkpointer is None:
            raise RuntimeError("Checkpointing is not configured")
        self._checkpointer.request_checkpoint(retention)

    @property
    def parameter_axis_mapping(self) -> ResourceMapping:
        if isinstance(self.layout, ExplicitTrainingLayout):
            raise ValueError("Explicit training layouts have no Haliax parameter mapping")
        return self.layout.parameter_mapping

    @property
    def compute_axis_mapping(self) -> ResourceMapping:
        if isinstance(self.layout, ExplicitTrainingLayout):
            raise ValueError("Explicit training layouts have no Haliax compute mapping")
        return self.layout.compute_mapping

    @property
    def device_mesh(self) -> Mesh:
        return self.layout.mesh

    @property
    def microbatch_size(self) -> int | None:
        return self.layout.microbatch_size(self.config)

    @property
    def TrainBatch(self):
        return self.config.TrainBatch

    @property
    def EvalBatch(self):
        if isinstance(self.layout, ExplicitTrainingLayout):
            return Axis(
                self.config.batch_axis_name, self.config.per_device_eval_parallelism * self.layout.data_axis_size
            )
        return self.config.EvalBatch

    def __enter__(self):
        if len(self._cmanagers) > 0:
            raise RuntimeError("Trainer is already entered")

        self._cmanagers = [
            levanter.tracker.current_tracker(self.tracker),
            self.layout.mesh_context(),
            self.layout.parameter_context(),
        ]

        for cmanager in self._cmanagers:
            cmanager.__enter__()

        return self

    def __exit__(self, *args):
        problems = []

        # Block on any in-flight async checkpoint serialization before tearing down the tracker
        # and mesh. A run that has returned must have durably written its final checkpoint, and
        # letting the background commit thread finish here also avoids it logging into the
        # already-closed tracker/stdout during teardown.
        if self._checkpointer is not None:
            with progress_event_scope(
                self.hooks.emit_event,
                ProgressEvent.CHECKPOINT_STARTED,
                ProgressEvent.CHECKPOINT_FINISHED,
            ):
                try:
                    self._checkpointer.wait_until_finished()
                except Exception as e:
                    problems.append(e)

        for cmanager in reversed(self._cmanagers):
            try:
                cmanager.__exit__(*args)
            except Exception as e:
                problems.append(e)

        self._cmanagers = []
        self.hooks.emit_event(ProgressEvent.TRAINING_FINISHED)

        if len(problems) > 0:
            raise RuntimeError("Exception(s) occurred while exiting trainer", problems) from problems[0]

    def initial_state(
        self,
        training_key: PRNGKeyArray,
        model: Optional[M] = None,
        model_init: Optional[Callable[[], M]] = None,
        *,
        is_trainable: PyTree[FilterSpec] = True,
    ) -> TrainerState[M]:
        """
        Either loads a checkpoint or initializes a fresh trainer state. This is the recommended way to initialize
        a trainer state.

        This method is smart enough to handle subclasses of TrainerState. If you want to extend TrainerState, you
        can override _initialize_state_from_scratch

        Args
            is_trainable: optional filter spec for the trainable parameters. This is used to filter out non-trainable
                parameters for the optimizer state and for computing gradients. Non-trainable parameters are also
                not checkpointed. If you don't specify this, all parameters are assumed to be trainable.

        Returns:
            TrainerState: the initial state,
        """
        model_init = _unify_model_and_model_init(model, model_init)
        assert model_init is not None

        checkpoint = self.checkpoint_to_load
        explicit = isinstance(self.layout, ExplicitTrainingLayout)

        def init_state_and_model(model_init, training_key):
            model = model_init()
            check_field_dtype_overrides(model, self.config.field_dtype_overrides)
            # only force trainable params to param precision. Other params are cast to compute precision
            state = TrainerState.init(
                self.optimizer,
                model,
                key=training_key,
                is_trainable=is_trainable,
                mp=self.mp,
                quantize=(
                    partial(quantize_linear_layers, config=self.config.quantization)
                    if self.config.quantization is not None
                    else None
                ),
                model_averaging=self.config.model_averaging,
            )
            return state

        if (model is not None or explicit) and checkpoint is None:
            # Explicit model initialization already owns its placement. Avoid a second
            # compiled initialization/merge that would donate its buffers.
            return init_state_and_model(model_init, training_key)

        trainer_state_shape = eqx.filter_eval_shape(init_state_and_model, model_init, training_key)
        saveable_train_state = saveable_training_mask(trainer_state_shape, is_trainable)

        state = load_checkpoint_or_initialize(
            init_state_and_model,
            [checkpoint.path] if checkpoint is not None else self.checkpoint_search_paths,
            discover_latest=False,
            axis_mapping=self.parameter_axis_mapping if not explicit else None,
            mesh=self.device_mesh,
            donate_args=not explicit,
            is_checkpointed=saveable_train_state,
            do_load=checkpoint is not None,
            allow_partial=self.config.allow_partial_checkpoint,
        )(model_init, training_key)

        return state

    @cached_property
    def checkpoint_to_load(self) -> CheckpointCandidate | None:
        """Pin one checkpoint for both model construction and state restoration."""
        paths = self.checkpoint_search_paths
        load = self.config.load_checkpoint
        if load is None:
            load = any(is_checkpoint_path(path) for path in paths)
        if not load:
            source = self.config.initialize_from
            if source is None:
                return None
            if not is_checkpoint_path(source):
                raise ValueError(f"initialize_from must be a checkpoint path, got {source}")
            logger.info(f"Initializing from {source}")
            paths = [source]

        if not paths:
            raise ValueError("checkpoint_search_paths must contain at least one path")
        candidates = discover_checkpoint_candidates(*paths)
        if not candidates:
            raise FileNotFoundError(f"No complete checkpoint found in {paths}")
        return candidates[-1]

    @property
    def checkpoint_search_paths(self) -> list[str]:
        return self.config.checkpoint_search_paths(self.run_id)

    @property
    def checkpoint_path(self) -> str:
        return self.checkpoint_search_paths[0]

    def train_step(self, state: S, *batch: X, **batch_kwargs) -> StepInfo[S]:
        """
        Performs a single training step.
        """
        # jit hooks impose a nontrivial cost even when they're not run (since they defeat some compiler optimizations)
        # so we avoid running them when they're not needed
        # this results in two compiles, but the cost of the second compile is worth it
        hooks_this_time = any((state.step + 1) % h.every == 0 for h in self.hooks.jit_hooks)

        self.hooks.emit_event(ProgressEvent.TRAIN_STEP_STARTED)
        with capture_time() as step_time:
            # Annotation scoped to the compiled step only (not hooks/logging below) so
            # that GPU host-side step_num timing matches TPU device-side "Steps" semantics.
            with jax.profiler.StepTraceAnnotation("train", step_num=int(state.step)):
                if hooks_this_time:
                    result = self._maybe_save_jaxpr("train_step", self._jit_train_step_fn, state, batch, batch_kwargs)
                else:
                    result = self._maybe_save_jaxpr(
                        "train_step_hooks", self._jit_train_step_fn_no_hook, state, batch, batch_kwargs
                    )

            loss = result.loss.item()
            self.hooks.emit_event(ProgressEvent.TRAIN_STEP_FINISHED)

            if self.config.crash_on_nan and jnp.isnan(loss):
                raise RuntimeError("Loss is NaN")

            if self.config.crash_on_inf and jnp.isinf(loss):
                raise RuntimeError("Loss is Inf")

            info = StepInfo(result.new_state, loss, step_time(), _event_handler=self.hooks.emit_event)

            with capture_time() as hook_time:
                self.run_hooks(info)
                if hooks_this_time:
                    self.hooks.run_jit_hooks_outside_step(info, result.hook_infos)

            # Log metrics from loss function and throughput metrics
            metrics_to_log = {**result.loss_metrics, "throughput/hook_time": hook_time()}
            levanter.tracker.log(metrics_to_log, step=info.step)

        return info

    def training_steps(self, state: S, train_loader) -> typing.Iterator[StepInfo[S]]:
        """
        Generator that yields training steps and runs hooks.
        """
        iter_data = iter(train_loader)
        is_first_step = True

        while int(state.step) < self.num_train_steps:
            with capture_time() as loading_time:
                try:
                    example = next(iter_data)
                except StopIteration:
                    logger.info("Reached end of training data loader")
                    break

            if is_first_step:
                logger.info(
                    "First batch loaded in %.1fs, starting first train step (includes JIT compilation)...",
                    loading_time(),
                )

            info = self.train_step(state, example)
            state = info.state

            if is_first_step:
                logger.info("First train step completed in %.1fs (step %d)", info.step_duration, info.step)
                is_first_step = False

            levanter.tracker.log({"throughput/loading_time": loading_time()}, step=info.step)

            yield info

    def train(self, state: S, train_loader: Iterable[X]) -> StepInfo[S]:
        """
        Performs training until the number of steps is reached.
        """
        # Handle case where training is already complete (e.g., resuming from final checkpoint)
        if int(state.step) >= self.num_train_steps:
            logger.info(
                f"Training already complete at step {state.step} (target: {self.num_train_steps}). "
                "Running final hooks only."
            )
            info = StepInfo(state, 0.0, 0.0, _event_handler=self.hooks.emit_event)
            self.run_hooks(info, force=True)
            return info

        info: Optional[StepInfo[S]] = None
        for info in self.training_steps(state, train_loader):
            pass

        if info is None:
            raise RuntimeError(
                "No training steps were executed. The dataset may be empty or there are no steps left to run."
            )

        self.run_hooks(info, force=True)

        return info

    def _add_default_hooks(self):
        progress_watchdog = self.config.progress_watchdog.create(
            process_index=jax.process_index(),
            diagnostic=capture_stall_diagnostics,
        )
        if progress_watchdog is not None:
            self.add_hook(progress_watchdog, every=1)

        self.add_hook(levanter.callbacks.pbar_logger(total=self.config.num_train_steps), every=1)
        self.add_hook(
            levanter.callbacks.log_step_info(self.config.num_train_steps, self.config.batch_schedule), every=1
        )
        # engine.add_hook(callbacks.log_memory_usage(), every=1)
        checkpointer = self.config.checkpointer.create(self.run_id)
        self._checkpointer = checkpointer

        def checkpoint_hook(info, force=False):
            model = info.state.model
            with progress_event_scope(
                info.emit_event,
                ProgressEvent.CHECKPOINT_STARTED,
                ProgressEvent.CHECKPOINT_FINISHED,
            ):
                checkpointer.on_step(
                    tree=info.state.saveable_state,
                    step=info.step,
                    force=force,
                    metadata_provider=model if isinstance(model, CheckpointMetadataProvider) else None,
                )

        self.add_hook(checkpoint_hook, every=1)  # checkpointer manages its own frequency

        # Add watch callback if configured
        if self.config.watch.is_enabled:
            self.add_hook(self.config.watch.build(), every=self.config.watch.interval)

        profiler = self.config.profiler
        total_prof_steps = profiler.resolve_num_profile_steps(num_train_steps=self.config.num_train_steps)
        if profiler.is_enabled and total_prof_steps > 0:
            self.add_hook(
                profiler.build(
                    str(self.config.log_dir / self.run_id / "profiler"),
                    run_id=self.run_id,
                    num_steps=total_prof_steps,
                ),
                every=1,
            )

        self._xla_dump_upload = self.config.xla_dump_upload.build(self.run_id)

    def add_eval_hook(self, eval_dataset, name: Optional[str] = None):
        eval_loader = self.data_loader(eval_dataset, self.EvalBatch)

        if eval_loader and (self.config.max_eval_batches is None or self.config.max_eval_batches > 0):

            @eqx.filter_jit
            def eval_loss(model, *batch, **batch_kwargs):
                return self.loss_fn(model, *batch, **batch_kwargs, key=None)

            self.add_hook(
                levanter.callbacks.compute_validation_loss(
                    eval_loss,
                    eval_loader,
                    max_batches=self.config.max_eval_batches,
                    name=name,
                ),
                every=self.config.steps_per_eval,
            )

    def data_loader(self, dataset: AsyncDataset[X], batch: Optional[hax.Axis | int] = None) -> ArrayDataLoader[X]:
        """Creates a data loader for the given dataset and batch axis.

        Explicit raw-array loading shards only the leading example dimension.
        For feature-sharded inputs, place batches before calling ``train_step``.

        Args:
            dataset (AsyncDataset): the dataset to load
            batch: Optional batch axis or integer batch size. If None, uses the trainer batch axis
                (and schedule, if applicable).

        Returns:
            DataLoader: the data loader
        """
        if isinstance(batch, int):
            batch_name = self.config.batch_axis_name
            batch_size = batch
        elif batch is not None:
            batch_name = batch.name
            batch_size = batch.size
        else:
            batch_name = self.config.batch_axis_name
            batch_size = self.config.train_batch_size

        return self.layout.data_loader(dataset, batch_size, batch_name, self.config.allow_nondivisible_batch_size)

    @cached_property
    def _jit_train_step_fn(self):
        return self.layout.jit_step(self._train_step)

    @cached_property
    def _jit_train_step_fn_no_hook(self):
        return self.layout.jit_step(functools.partial(self._train_step, _no_hooks=True))

    def _train_step(self, state: S, batch, batch_kwargs, _no_hooks=False) -> TrainStepResult[S]:
        key, new_key = jax.random.split(state.training_key)
        model = inference_mode(state.model, False)

        # Returns (loss, grads, wrapped_metrics) where wrapped_metrics is Dict[str, Metric]
        loss, grads, wrapped_metrics = self._compute_gradients_microbatched(model, *batch, **batch_kwargs, key=key)

        # Some optimizers need to be able to access the loss function
        def obj_fun(trainable_model):
            model = eqx.combine(trainable_model, state.model)
            loss_for_opt, _ = self.loss_fn(model, *batch, **batch_kwargs, key=key)
            return loss_for_opt

        new_state, updates = state.take_step(grads, obj_fun=obj_fun, loss=loss, key=new_key)
        new_state = self.layout.place_state(new_state)

        hook_infos = None
        if not _no_hooks:
            with self.layout.parameter_context():
                jit_info: InsideJitInfo = InsideJitInfo(grads=grads, updates=updates)
                hook_infos = self.hooks.run_jit_hooks(state, jit_info, force=False)

        # extract plain metrics and prefix their keys
        plain_metrics = unwrap_metrics(wrapped_metrics)
        train_metrics = {f"train/{k}": v for k, v in plain_metrics.items()}

        result = TrainStepResult(
            loss=loss,
            new_state=new_state,
            loss_metrics=train_metrics,
            hook_infos=hook_infos,
        )
        return self.layout.place_step_result(result)

    def _compute_gradients_microbatched(self, model: M, *batch, **batch_kwargs) -> Tuple[Scalar, M, Dict[str, Metric]]:
        """
        Compute gradients, optionally with microbatching.
        Returns (loss, grads, dict[str, Metric]).
        """
        # Only batch inputs should be split; model dimensions can match the batch size.
        grad_fn = partial(eqx.filter_value_and_grad(self.loss_fn.with_aux, has_aux=True), model)
        grad_fn = self.layout.accumulate(
            grad_fn, self.microbatch_size, self.config.batch_axis_name, batch, batch_kwargs
        )

        with self.layout.compute_context():
            (loss, aux), grads = grad_fn(*batch, **batch_kwargs)

        return loss, grads, aux.metrics

    def write_artifact(self, name: str, artifact: Any, type: Optional[str] = None):
        """Saves an artifact to disk (in the run dir) and logs it to the tracker."""
        dir = self.config.log_dir / self.run_id / "artifacts"
        if not os.path.exists(dir):
            os.makedirs(dir, exist_ok=True)
        artifact_path = dir / name

        if isinstance(artifact, str):
            StoragePath(str(artifact_path)).write_text(artifact, compression="infer")
        else:
            StoragePath(str(artifact_path)).write_bytes(artifact, compression="infer")

        self.tracker.log_artifact(artifact_path, name=name, type=type)

    def _maybe_save_jaxpr(self, name: str, fn, *args, **kwargs):
        logged = False
        if self.config.log_jaxprs and name not in self._logged_jaxprs:
            logger.info("Tracing %s for jaxpr...", name)
            with capture_time() as t:
                jaxpr, _, _ = eqx.filter_make_jaxpr(fn)(*args, **kwargs)
            logger.info("Traced %s in %.1fs", name, t())
            pretty = jaxpr.pretty_print(name_stack=True, use_color=False)
            self.write_artifact(f"{name}.jaxpr.txt.gz", pretty, type="jaxpr")
            logged = True

        if self.config.log_xla_hlo and name not in self._logged_jaxprs:
            logger.info("Lowering %s to HLO...", name)
            with capture_time() as t:
                hlo = fn.lower(*args, **kwargs).as_text("stablehlo")
            logger.info("Lowered %s in %.1fs", name, t())
            self.write_artifact(f"{name}.hlo.txt", hlo, type="hlo")
            logged = True

        if logged:
            self._logged_jaxprs.add(name)

        return fn(*args, **kwargs)


def _compose_with_telemetry(config: TrackerConfig | Sequence[TrackerConfig]) -> list[TrackerConfig]:
    """The configured tracker(s), with telemetry appended unless already present."""
    configs = list(config) if isinstance(config, Sequence) else [config]
    if not any(isinstance(c, TelemetryConfig) for c in configs):
        configs = [*configs, TelemetryConfig()]
    return configs


def _initialize_global_tracker(config, run_id):
    tracker = levanter.tracker.CompositeTracker([c.init(run_id) for c in _compose_with_telemetry(config)])
    levanter.tracker.set_global_tracker(tracker)


def _tracker_run_id(tracker: TrackerConfig | Tuple[TrackerConfig, ...]) -> str | None:
    trackers = tracker if isinstance(tracker, tuple) else (tracker,)
    ids = {t.id for t in trackers if isinstance(t, WandbConfig) and t.id is not None}
    if len(ids) > 1:
        raise ValueError(f"Tracker configs set different run ids {sorted(ids)}; set trainer.id to choose one.")
    return next(iter(ids), None)


@dataclass
class TrainerConfig:
    seed: int = 0  # random seed
    mp: jmp.Policy = jmp.get_policy("f32")  # mixed precision policy
    field_dtype_overrides: dict[str, jnp.dtype] = field(default_factory=dict)
    """Model attribute name, matched at any depth (e.g. ``router_bias``), to the floating dtype it keeps.

    ``mp`` casts an overridden field only to its own dtype: in the trainer state and the compute view, on HF load in
    train_lm, train_dpo and lora_lm, and in HF exports. The eval and sampling entry points still load HF checkpoints in
    the compute dtype. In YAML: ``field_dtype_overrides: {router_bias: float32}``.
    """
    quantization: Optional[QuantizationConfig] = None
    model_averaging: ModelAveragingConfig | None = None

    wandb: Optional[WandbConfig] = None
    log_dir: Path = Path("logs/")
    id: Optional[str] = None  # run id. if None, will be set to a random string

    tracker: TrackerConfig | Tuple[TrackerConfig, ...] = field(default_factory=WandbConfig)
    watch: WatchConfig = WatchConfig()
    profiler: ProfilerConfig = ProfilerConfig()
    xla_dump_upload: XlaDumpUploadConfig = XlaDumpUploadConfig()
    progress_watchdog: ProgressWatchdogConfig = ProgressWatchdogConfig()
    """Optional deadlines for training-step and whole-process progress events."""

    log_jaxprs: bool = True
    """Whether to log the jaxpr of the training step. This is useful for debugging and understanding the model."""
    log_xla_hlo: bool = True
    """Whether to log the XLA HLO of the training step. This is useful for debugging and understanding the model."""

    # helpful checks
    crash_on_nan: bool = True
    crash_on_inf: bool = True

    # config related to partitioning
    mesh: MeshConfig = MeshConfig()
    use_explicit_mesh_axes: bool = False
    """If True, build the device mesh with `AxisType.Explicit` axes.

    This is required for code paths that call `jax.sharding.reshard(..., PartitionSpec(...))`,
    because JAX disallows using named `PartitionSpec`s under `AxisType.Auto`/`AxisType.Manual` meshes.
    """

    @property
    def precision_policy(self) -> jmp.Policy:
        """``mp`` with ``field_dtype_overrides`` applied."""
        return with_field_dtype_overrides(self.mp, self.field_dtype_overrides)

    @property
    def batch_axis_name(self) -> str | None:
        return self.mesh.batch_axis_name

    # Config related to batch sizes
    train_batch_size: int | IntSchedule = 512
    per_device_parallelism: int = -1
    """how many examples to process in parallel on each device. -1 (default) means train_batch_size/num_devices"""

    per_device_eval_parallelism: int = -1
    """how many examples to process in parallel on each device. -1 (default) means same as per_device_parallelism"""

    allow_nondivisible_batch_size: bool = False
    """
    Allow batch sizes to be non-divisible by the number of devices (or data axis size).

    This is typically used when you want a specific batch size but have a weird number of devices.
    """

    # Config related to duration
    num_train_steps: int = 400_000  # number of training steps
    steps_per_eval: int = 1_000  # how often to evaluate
    max_eval_batches: Optional[int] = None  # max number of batches to evaluate on. None means all batches

    checkpointer: CheckpointerConfig = field(default_factory=CheckpointerConfig)
    load_checkpoint: Optional[bool] = None
    """if None (default), we'll load a checkpoint if it exists. If true, we must load a checkpoint"""
    load_checkpoint_path: Optional[str | list[str]] = None
    """One checkpoint root/path, or ordered roots searched for the newest checkpoint.

    If None, search the checkpointer's permanent and temporary roots.
    """

    def checkpoint_search_paths(self, run_id: str) -> list[str]:
        if isinstance(self.load_checkpoint_path, str):
            return [self.load_checkpoint_path]
        if self.load_checkpoint_path is not None:
            return list(self.load_checkpoint_path)

        paths = [self.checkpointer.expanded_path(run_id)]
        temp_path = self.checkpointer.expanded_temporary_path(run_id)
        if temp_path is not None:
            paths.append(temp_path)
        return paths

    initialize_from: Optional[str] = None  # Levanter trainer checkpoint to initialize from
    """Load and continue training from a checkpoint. If None, will initialize from model_init."""
    allow_partial_checkpoint: bool = False
    """If True, we allow loading a checkpoint that doesn't have all the parameters in the model.
        Missing parameters are initialized from the model_init function."""

    jax_config: Mapping[str, JsonAtom] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_JAX_CONFIG)
    )  # config to pass to jax.config.update
    jax_compilation_cache_dir: Optional[str] = None

    distributed: DistributedConfig = DistributedConfig()

    # whether or not to require an accelerator (e.g. TPU or GPU).
    # default depends on the platform: on macos False, else True
    require_accelerator: Optional[bool] = None

    # whether or not to shutdown the tpu at exit. If a float, shutdown after that many seconds. True = 5 minutes
    shutdown_at_exit: Union[bool, float] = False

    @property
    def TrainBatch(self):
        if not isinstance(self.train_batch_size, int):
            raise ValueError("TrainBatch is only valid for a single batch size. Use batch_axis_at_step instead")
        return Axis(self.batch_axis_name, self.train_batch_size)

    @cached_property
    def batch_schedule(self):
        return BatchSchedule(self.train_batch_size)

    def batch_axis_at_step(self, step: int) -> Axis:
        bs = value_at_step(self.train_batch_size, step)
        return Axis(self.batch_axis_name, bs)

    @property
    def EvalBatch(self):
        return Axis(self.batch_axis_name, self.eval_batch_size)

    @property
    def microbatch_size(self) -> int | None:
        if self.per_device_parallelism < 0:
            return None
        return self.per_device_parallelism * self.data_axis_size

    def __post_init__(self):
        self.validated_data_axis_size: int | None = None
        if self.wandb is not None:
            warnings.warn(
                "wandb is deprecated. use tracker with type wandb instead",
                DeprecationWarning,
            )
            self.tracker = self.wandb

    def initialize(self):
        """Initializes jax, logging, setting the run name/id in the process"""
        self._initialize_jax_config()
        # Can't do full logging setup until we've initialized jax b/c we use jax for rank id
        pylogging.basicConfig(level=pylogging.WARNING)
        self.distributed.initialize()
        # Importing cutlass.jax may initialize the XLA backend, so install its
        # cache only after jax.distributed.initialize().
        install_cutlass_kernel_cache(cutlass_kernel_cache())

        if self.require_accelerator is None:
            self.require_accelerator = not sys.platform.startswith("darwin")

        if self.require_accelerator and jax.default_backend() == "cpu":
            raise RuntimeError("No accelerator found. Please run on a TPU or GPU.")

        self._validate_and_set_defaults()
        self.validated_data_axis_size = self.data_axis_size

        id = self._maybe_set_id()
        levanter.utils.logging.init_logging(self.log_dir, f"{id}.log")
        _initialize_global_tracker(self.tracker, id)
        levanter.tracker.log_summary({"hardware_topology": hardware_topology_summary()})

        if self.shutdown_at_exit is not False:
            if isinstance(self.shutdown_at_exit, bool):
                self.shutdown_at_exit = 5.0 * 60
            logger.info(f"At end of run, shutting down TPU VM in {self.shutdown_at_exit} seconds")
            atexit.register(cloud_utils.shutdown_tpu_vm, self.shutdown_at_exit)

    @property
    def device_mesh(self) -> Mesh:
        ici, dcn = self.mesh.axis_shapes(jax.device_count(), self.num_slices)
        axis_types = None
        if self.use_explicit_mesh_axes:
            axis_names = list(ici.keys()) + [k for k in dcn.keys() if k not in ici]
            axis_types = tuple(AxisType.Explicit for _ in axis_names)
        return create_mesh_from_axis_specs(ici_axes=ici, dcn_axes=dcn, axis_types=axis_types)

    def use_device_mesh(self) -> ContextManager[None]:
        """
        Context manager that sets the device mesh for jax, using Haliax's wrapper.

        In recent jax, this is the same as `jax.set_mesh(self.device_mesh)`, but we use Haliax's wrapper for
        compatibility with older jax versions.
        """
        return haliax.partitioning.set_mesh(self.device_mesh)

    @property
    def eval_batch_size(self):
        return self.per_device_eval_parallelism * self.data_axis_size

    @cached_property
    def num_slices(self):
        """number of nodes"""
        return max(getattr(device, "slice_index", 0) for device in jax.devices()) + 1

    @cached_property
    def mesh_axis_specs(self) -> List[str]:
        """Materialized mesh axis names; validates mesh config."""
        ici, dcn = self.mesh.axis_shapes(jax.device_count(), self.num_slices)
        return list(ici.keys() | dcn.keys())

    @cached_property
    def _mesh_axis_totals(self) -> Dict[str, int]:
        ici, dcn = self.mesh.axis_shapes(jax.device_count(), self.num_slices)
        return {name: ici.get(name, 1) * dcn.get(name, 1) for name in set(ici) | set(dcn)}

    def _axis_size(self, axis: str) -> int:
        return self._mesh_axis_totals.get(axis, 1)

    @property
    def data_axis_size(self):
        """size of the data parallel/batch parallel axis."""
        batch_map = self.compute_axis_mapping.get(self.batch_axis_name, self.compute_axis_mapping.get("batch"))
        if batch_map is None:
            raise ValueError(
                f"No mapping found for batch axis {self.batch_axis_name} in compute axis mapping."
                f"In Levanter, you must specify a mapping for the batch axis. For instance, the default is:"
                """
                             mesh:
                               compute_mapping:
                                 batch: [replica_dcn, replica, data]
                             """
            )
        axes = batch_map if isinstance(batch_map, tuple) else (batch_map,)
        prod_size = 1
        for ax in axes:
            prod_size *= self._axis_size(ax)
        return prod_size

    @property
    def compute_axis_mapping(self) -> ResourceMapping:
        """Mapping from logical axis to physical axis for compute."""
        return self.mesh.resolved_compute_mapping

    @property
    def parameter_axis_mapping(self) -> ResourceMapping:
        return self.mesh.resolved_param_mapping

    def _initialize_jax_config(self):
        for key, value in self.jax_config.items():
            jax.config.update(key, value)

        if self.jax_compilation_cache_dir is not None:
            jax.config.update("jax_compilation_cache_dir", self.jax_compilation_cache_dir)

    def _maybe_set_id(self):
        # always do this so we don't get weird hangs if the id isn't set right
        # for random ids, we want to ensure that all hosts have the same id
        # NB: do NOT use the run seed here. we want the run id to be independent of the seed
        seed = np.random.randint(0, 2**31 - 1)
        seed = multihost_utils.broadcast_one_to_all(jax.numpy.array(seed, dtype=np.int32)).item()

        # Run id priority: trainer.id, then RUN_ID, then the tracker's id, then a random string.
        if self.id is None:
            # TODO: this doesn't work with wandb sweeps. need to reconcile when we merge
            if "RUN_ID" in os.environ:
                self.id = os.environ["RUN_ID"]
            elif (tracker_id := _tracker_run_id(self.tracker)) is not None:
                self.id = tracker_id
            else:
                # wandb run ids are 8 characters [a-z0-9], which we'll emulate here
                # we also want to ensure that all hosts have the same run id
                # we do this by syncing a random seed across all hosts and then using that to generate the run id
                gen = np.random.default_rng(seed)
                self.id = "".join(gen.choice(list("abcdefghijklmnopqrstuvwxyz0123456789"), 8))

            logger.info(f"Setting run id to {self.id}")

        return self.id

    # we can't do this in post_init because we don't want to call jax.device_count before calling distributed.initialize
    def _validate_and_set_defaults(self):
        # Validate mesh early
        _ = self.mesh_axis_specs

        if self.train_batch_size == -1 and self.per_device_parallelism == -1:
            raise ValueError("either train_batch_size or per_device_parallelism must be specified (not -1)")

        if self.per_device_parallelism == -1:
            if isinstance(self.train_batch_size, int):
                self.per_device_parallelism = self.train_batch_size // self.data_axis_size
            else:
                logger.info(
                    "per_device_parallelism is not set and train_batch_size is not an int. "
                    "Not using microbatching and just maxing out the per_device_parallelism."
                )

        if self.train_batch_size == -1:
            self.train_batch_size = self.per_device_parallelism * self.data_axis_size

        # validate size of per_device_parallelism
        if self.per_device_parallelism != -1:
            if isinstance(self.train_batch_size, Sequence):
                for phase in self.train_batch_size:
                    assert isinstance(phase, ScheduleStep)
                    if phase.value % (self.per_device_parallelism * self.data_axis_size) != 0:
                        raise ValueError(
                            f"At step {phase.start}, train_batch_size ({phase.value}) must be divisible by "
                            "per_device_parallelism * data_axis_size "
                            f"({self.per_device_parallelism}, {self.data_axis_size})"
                        )
            elif self.train_batch_size % (self.per_device_parallelism * self.data_axis_size) != 0:
                raise ValueError(
                    f"train_batch_size ({self.train_batch_size}) must be divisible by per_device_parallelism *"
                    f" data_axis_size ({self.per_device_parallelism}, {self.data_axis_size})"
                )

        if self.per_device_eval_parallelism == -1:
            if self.per_device_parallelism == -1:
                tbs = max(distinct_values(self.train_batch_size))
                self.per_device_eval_parallelism = (
                    _round_up_to_multiple(tbs, self.data_axis_size) // self.data_axis_size
                )
            else:
                self.per_device_eval_parallelism = self.per_device_parallelism

            logger.info(f"Setting per_device_eval_parallelism to {self.per_device_eval_parallelism}")


class AllConfig(Protocol):
    trainer: TrainerConfig


def initialize(config: TrainerConfig | AllConfig):
    """Initializes jax and logging, then initializes tracking and logs config hyperparameters."""
    if isinstance(config, TrainerConfig):
        trainer_config = config
    else:
        trainer_config = config.trainer

    trainer_config.initialize()
    levanter.tracker.log_configuration(config)


def _ensure_scalar(x: hax.types.Scalar | hax.NamedArray) -> hax.types.Scalar:
    if isinstance(x, hax.NamedArray):
        return x.scalar()
    else:
        return x


def _resolve_axis_in_tree(tree, axis):
    """
    Resolves an axis in a tree of NamedArrays. This is useful for finding the batch axis in a batch of data.
    """
    for leaf in haliax.tree_util.tree_leaves(tree):
        if isinstance(leaf, haliax.NamedArray):
            try:
                return leaf.resolve_axis(axis)
            except ValueError:
                pass

    raise ValueError(f"Could not find axis {axis} in tree {tree}")
