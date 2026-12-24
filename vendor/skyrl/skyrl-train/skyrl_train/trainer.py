import asyncio
from collections.abc import Mapping
from contextlib import AsyncExitStack, asynccontextmanager, nullcontext
from dataclasses import replace
import io as stdlib_io
import json
import math
import os
import pickle
import shutil
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union
from jaxtyping import Float
import ray
from ray import ObjectRef
from finestore.rl.run_records import CheckpointReference
import torch
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from ray.util.placement_group import PlacementGroup, placement_group
from skyrl_train.utils.progress import tqdm
from transformers import AutoTokenizer
from skyrl_train.config.utils import model_expert_count
from collections import deque

import numpy as np
from skyrl_train.dataset import PromptDataset
from skyrl_train.utils.tracking import Tracking
from skyrl_train.training_batch import TrainingInputBatch, TrainingOutputBatch
from skyrl_train.rollouts.activity import monitor_responses
from skyrl_train.rollouts.workers import RolloutWorkerPool
from skyrl_train.rollouts.buffer import RolloutGroup
from skyrl_train.rollouts.context import TrainingContext, TrainingContextState
from skyrl_train.trajectory_selection import trajectory_selector_from_config
from skyrl_train.trajectory_runners.base import (
    TrajectoryBatch,
    TrajectoryRunner,
)
import copy
from skyrl_train.trajectory_runners.trajectory_processing import (
    concatenate_trajectory_batches,
)
from skyrl_train.dataset.preprocess import (
    convert_prompts_responses_to_batch_tensors,
)
from skyrl_train.dataset.routed_expert_batch import RoutedExpertRows
from skyrl_train.distillation import DISTILLATION_SCORED_TOKENS_METRIC
from skyrl_train.distillation_adapters import AsyncRoutedTeacherScoreTicket, RoutedScoredDistillationBatch
from skyrl_train.distillation_runtime import DistillationRuntime
from skyrl_train.teacher_routing import route_row_metrics
from skyrl_train.domain_gradient_balance import DomainGradientBalancer
from skyrl_train.io import io
from skyrl_train.utils import Timer, get_ray_pg_ready_with_timeout, get_system_memory_metrics
from skyrl_train.env_vars import NCCL_BUFFER_SIZE_ENV_VAR
from skyrl_train.tensor_math import masked_mean
from skyrl_train.utils.policy_math import compute_approx_kl, normalize_advantages_dict
from skyrl_train.utils.kl_controllers import get_kl_controller, FixedKLController, AdaptiveKLController
from skyrl_train.utils.advantage_estimators import compute_advantages_and_returns
from marinskyrl.runtime_options import reference_model_required
from marinskyrl.distillation import (
    DistillationObjectiveKind,
    DistillationRewardMode,
    compile_distillation_plan_from_config,
)
from skyrl_train.objective.teacher import teacher_advantages
from skyrl_train.config.placement_geometry import num_rollout_gpus
from skyrl_train.config.ftpo import FTPOBoundary, ftpo_config
from skyrl_train.closure_training import (
    boundary_route_metrics,
    closure_target_metrics,
    closure_training_targets,
    mixed_boundary_modes,
)
from skyrl_train.config.deception_probe import (
    DeceptionProbeConfig,
    UnsupportedLayoutPolicy,
    enforce_deception_probe_compatibility,
    parse_deception_probe_config,
)
from skyrl_train.deception_probe import (
    DECEPTION_PROBE_SCORES_KEY,
    DeceptionProbeTracker,
    FollowupSpec,
    ProbeSelection,
    build_followup_spec,
    prepare_probe_forward_batch,
    restore_action_log_probs,
)
from skyrl_train.ftpo import select_ftpo_candidates
from skyrl_train.trajectory_runners.selected_topk import collate_response_topk
from skyrl_train.config.reward_shaping import parse_trajectory_reward_shaping_config
from skyrl_train.distributed.dispatch import (
    ActorInfo,
    MeshRank,
    collect_actor_results,
    concatenate_outputs_after_mesh_dispatch,
)
from skyrl_train.workers.worker import PPORayActorGroup
from skyrl_train.inference_engines.inference_engine_client import InferenceEngineClient
from skyrl_train.inference_engines.vllm.online_eagle_trainer import (
    OnlineEagleCaptureConfig,
    OnlineEagleUpdateResult,
)
from skyrl_train.draft_trainer import (
    DraftUpdateRequest,
    create_draft_trainer,
    read_latest_draft_checkpoint,
)
from skyrl_train.group_admission import (
    GroupAdvantageInvariant,
    admission_stall_timeout,
    assert_training_groups_eligible,
)
from marinskyrl.checkpoint_paths import (
    GLOBAL_STEP_PREFIX,
    LATEST_CHECKPOINT_FILE,
    selected_export_checkpoint,
)
from marinskyrl.process_diagnostics import write_exception_receipt
from marinskyrl.resource_locator import is_cloud_uri, join_resource_path
from marinskyrl.speculative_decoding import SpeculativeDecodingConfig, runai_model_uri
from skyrl_train.checkpoint_listing import (
    ROLLOUT_STATE_FILENAME,
    best_checkpoint_step,
    cleanup_old_checkpoints,
    extract_step_from_path,
    list_checkpoint_dirs,
    periodic_checkpoint_steps,
)
from skyrl_train.utils.trainer_utils import (
    async_step_metrics,
    run_on_each_node,
    get_node_ids,
    ResumeMode,
    build_eval_dataloader,
)
from skyrl_train.utils.utils import configure_ray_worker_logging, policy_per_gpu_bundles_enabled, policy_force_cvd_mask_enabled
from skyrl_train.config.driver_validation import moe_router_replay_requested

from skyrl_train.config.objective_spec import rollout_logprobs_required
from skyrl_train.utils.algorithm_registry import PolicyLossRegistry
from skyrl_train.metric_names import PROMPTS_DROPPED_TOO_LONG_METRIC
from skyrl_train.evaluation_profiles import (
    EvaluationProfile,
    evaluation_profile_config,
)
from skyrl_train.evaluate import evaluate, evaluate_step_wise, evaluation_session
from skyrl_train.grader_reporting import write_grader_report
from skyrl_train.evaluation_pool import EvaluationPool
from skyrl_train.callbacks.base import TrainerCallback, TrainerState, TrainerControl, CallbackHandler
from skyrl_train.callbacks.builtin import DefaultCallbackHandler, RefModelUpdateCallback
from skyrl_train.telemetry import (
    TRAINER_ROLE,
    ConsumedWork,
    critical_phase,
    record_consumed_work,
    record_event,
    record_policy_step,
    record_training_metrics,
    telemetry,
)
from skyrl_train.rollout_observability import async_phase_window, monitor_event_loop_lag
from skyrl_train.timing_observability import StepWallTime, publish_startup_timings, publish_step_timings
from skyrl_train.hf_export import (
    protected_hf_export_steps,
    read_hf_export_request,
    write_hf_export_request,
)
from marinskyrl.checkpoint_paths import POLICY_CHECKPOINT_SUBDIRECTORY, policy_export_path
from marinskyrl.runtime_options import RayTeardownOwner, WeightSyncTransport
from skyrl_train.utils.logging_utils import log_exception_as_text
from skyrl_train.weight_sync.expert_block.driver import ExpertBlockSync
from skyrl_train.hf_export_schema import (
    HFExportRequest,
    HFExportStatus,
    TRAINER_STATE_FILENAME,
)
from skyrl_train.trajectory_runners.trajectory_reward_shaping import refresh_trajectory_reward_shaping_metrics
from marinskyrl.runtime_options import BatchBuilder
from skyrl_train.batch_assembly import BatchPlan, assemble_slice, forward_input, plan_worker_batch
from skyrl_train.batch_metrics import (
    install_correction,
    advantage_metrics,
    final_advantage_metrics,
    forward_metrics,
    reward_metrics,
    rollout_metrics,
    rollout_staleness_metrics,
    token_staleness_metrics,
)
from skyrl_train.rollouts.buffer import RowFacts
from skyrl_train.telemetry import record_consumed_staleness
from skyrl_train.trajectory_runners.trajectory_processing import token_reward_rows
from skyrl_train.trajectory_runners.types import BatchFields
from skyrl_train.utils.advantage_estimators import apply_loop_advantages, batch_advantages, drop_advantage_inputs


@dataclass(frozen=True)
class CheckpointSnapshot:
    step: int
    upload_started_at: float
    rollout_state_path: str
    rollout_state_payload: bytes
    trainer_state_path: str
    trainer_state_payload: bytes
    marker_path: str


_MODEL_INITIALIZATION_TIMEOUT = 60 * 60
_RESOURCE_SHUTDOWN_TIMEOUT = 30
_TRAJECTORY_RUNNER_SHUTDOWN_TIMEOUT = 60


def _active_online_eagle_results(results: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    return [item for engine_results in results for item in engine_results if item.get("active", False)]


def _poll_object_ref(ref: ObjectRef) -> tuple[bool, Any | None]:
    ready, _ = ray.wait([ref], timeout=0)
    return (False, None) if not ready else (True, ray.get(ready[0]))


def _policy_revision(step: int) -> str:
    return f"policy-step-{step}"


def consumed_work(training_input: TrainingInputBatch) -> ConsumedWork:
    """Count the rows and tokens an optimizer step consumed, excluding data-parallel padding."""
    real_rows = training_input.batch_size - training_input.metadata.get("pad_size", 0)
    return ConsumedWork(
        sequences=real_rows,
        response_tokens=int(training_input["response_mask"][:real_rows].sum().item()),
        loss_tokens=int(training_input["loss_mask"][:real_rows].sum().item()),
    )


@dataclass(frozen=True)
class BatchSummary:
    work: ConsumedWork
    stop_metrics: dict[str, float]
    batch_size: int


def batch_summary(plan: BatchPlan) -> BatchSummary:
    """Summarize consumed rows and stop metrics from the batch plan."""
    return BatchSummary(
        ConsumedWork(
            len(plan.uids),
            sum(int(value) for group in plan.facts for value in group.response_len),
            sum(int(value) for group in plan.facts for value in group.loss_tokens),
        ),
        plan.stop_metrics,
        len(plan.uids),
    )


EVALUATION_TIMER_KEY = "eval"


def _rollout_data_mismatch(current: DictConfig, saved: DictConfig) -> str | None:
    """Identify the first difference in the inputs and settings that define the rollout cursor."""

    def sources(config: DictConfig) -> list:
        artifacts = OmegaConf.select(config, "runtime.input_artifacts") or {}
        paths = OmegaConf.select(config, "data.train_data") or ()
        return [artifacts.get(path) if isinstance(path, str) else None for path in paths]

    pinned, previous = sources(current), sources(saved)
    if any(not rows or any(not source or not source[1] for source in rows) for rows in (pinned, previous)):
        return "no provenance"
    if pinned != previous:
        return "data.train_data"
    keys = (
        "trainer.seed",
        "data.shuffle",
        "data.sampling",
        "trainer.train_batch_size",
        "generator.n_samples_per_prompt",
        "trainer.rollout_buffer.groups_per_family",
        "trainer.step_wise_training",
        "trainer.max_prompt_length",
        "trainer.disable_fast_tokenizer",
        "runtime.tokenizer_source",
        "generator.chat_template",
        "generator.chat_template_kwargs",
        "environment.task_sessions.task_spec",
    )
    for key in keys:
        value, earlier = OmegaConf.select(current, key), OmegaConf.select(saved, key)
        if key == "runtime.tokenizer_source" and (not value or not earlier):
            return "no provenance"
        if key == "environment.task_sessions.task_spec" and value is not None and earlier is not None:
            value, earlier = dict(value), dict(earlier)
            for settings in (value, earlier):
                settings.pop("by_dataset", None)
                settings.pop("max_tokens_by_dataset", None)
                settings.pop("max_turns_by_dataset", None)
        if value != earlier:
            return key
    return None


class RayPPOTrainer:
    """The rollout-buffer training loop.

    Rollout workers generate prompt groups into the ``TrainingContext``'s buffer while the trainer reads one
    selected batch per step, trains on it, syncs weights to inference, and publishes the new policy step.
    ``global_step`` counts consumed batches, including FTPO batches with no selected loss tokens.
    The policy version names the last batch dispatched to policy training. At
    staleness 0 no rollout is in flight once a batch is complete, so colocated engines can sleep during training.
    """

    # Set at startup when generator.weight_sync_transport is expert_block.
    _expert_block_sync: ExpertBlockSync | None = None
    _policy_version_step: int | None = None

    _training_metrics_enabled: bool = False
    _rollout_spans_enabled: bool = False

    _checkpoint_resume_step: int | None = None

    def __init__(
        self,
        cfg: DictConfig,
        tracker: Tracking,
        tokenizer: AutoTokenizer,
        train_dataset: Optional[PromptDataset],
        inference_engine_client: InferenceEngineClient,
        trajectory_runner: TrajectoryRunner,
        context: TrainingContext,
        colocate_pg: Optional[PlacementGroup] = None,
        eval_dataset: Optional[PromptDataset] = None,
        callbacks: Optional[List[TrainerCallback]] = None,
        additional_eval_datasets: Mapping[str, PromptDataset] | None = None,
        ray_teardown_owner: RayTeardownOwner = RayTeardownOwner.TRAINER,
        shutdown_watchdog_timeout: int | None = None,
    ):
        self.additional_eval_dataloaders = {
            name: build_eval_dataloader(cfg, dataset) for name, dataset in (additional_eval_datasets or {}).items()
        }
        self.cfg = cfg
        self.batch_builder = BatchBuilder(cfg.trainer.batch_builder)
        self.distillation_plan = compile_distillation_plan_from_config(cfg)
        self.context = context
        self._training_metrics_enabled: bool = cfg.trainer.training_metrics
        self._rollout_spans_enabled: bool = cfg.trainer.rollout_spans
        self.group_advantage_invariant = GroupAdvantageInvariant.from_config(
            cfg.trainer.algorithm.resolved_group_advantage
        )
        self.colocate_all = cfg.trainer.placement.colocate_all
        self.tracker = tracker
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.inference_engine_client = inference_engine_client
        self.trajectory_runner = trajectory_runner
        self.trajectory_selector = trajectory_selector_from_config(cfg)
        self.total_training_steps = None
        self._configure_training_schedule()

        self.eval_dataloader = build_eval_dataloader(self.cfg, eval_dataset) if eval_dataset is not None else None
        self.colocate_pg = colocate_pg

        self.resume_mode = ResumeMode(cfg.trainer.resume_mode)

        self.all_metrics = {}
        self.all_timings = {}
        self.all_startup_timings = {}
        self.evaluation_wall_time = 0.0
        self._checkpoint_save_failures = 0.0
        self._ftpo_stopped = False
        self._shutdown_started = False
        self._shutdown_watchdog_timeout = shutdown_watchdog_timeout
        self._ray_teardown_owner = ray_teardown_owner
        self._restored_rollout_state: TrainingContextState | None = None
        self.global_step = 0
        self.loaded_checkpoint_path: str | None = None
        self._resume_checkpoint: CheckpointReference | None = None
        self._last_saved_step: int | None = None
        self._last_evaluated_step: int | None = None
        self._inference_policy_step: int | None = None
        self._pending_checkpoint_upload: asyncio.Task[tuple[float, float] | None] | None = None
        raw_speculative_decoding = cfg.generator.get("speculative_decoding")
        if raw_speculative_decoding is not None:
            raw_speculative_decoding = OmegaConf.to_container(raw_speculative_decoding, resolve=True)
        self.speculative_decoding = (
            None
            if raw_speculative_decoding is None
            else SpeculativeDecodingConfig.from_mapping(raw_speculative_decoding)
        )
        self._draft_capture_active = False
        self._draft_revision = (
            None if self.speculative_decoding is None else self.speculative_decoding.model.source_identity
        )
        self._sealed_draft_capture_uri: str | None = None
        self._draft_checkpoint_root = join_resource_path(self.cfg.trainer.ckpt_path, "drafts")
        self._draft_trainer = None
        self._draft_trainer_update_ref: ObjectRef | None = None
        self._draft_trainer_submitted_at: float | None = None
        self._draft_refresh_task: asyncio.Task | None = None
        self._draft_requested_revision: str | None = None
        self._draft_update_failures = 0
        self._draft_install_count = 0
        self._draft_install_failures = 0
        self._draft_checkpoint_poll_failures = 0

        # initialized in `build_models`
        self.policy_model: PPORayActorGroup = None
        self.ref_model: Optional[PPORayActorGroup] = None
        # used for checkpoint cleanup
        self._node_ids: Optional[List[str]] = None

        self.group_admission_stall_timeout = cfg.trainer.algorithm.group_admission.stall_timeout
        self._step_time_history: deque[float] = deque(maxlen=5)
        self._distillation_runtime: DistillationRuntime | None = None
        self._distillation_tickets: dict[str, AsyncRoutedTeacherScoreTicket] = {}
        self._domain_balancer: DomainGradientBalancer | None = None
        self.distillation_scored_tokens_total = 0

        self.reward_kl_controller: Optional[Union[FixedKLController, AdaptiveKLController]] = None
        self._deception_probe_config: DeceptionProbeConfig = parse_deception_probe_config(cfg)
        self._deception_probe_tracker: DeceptionProbeTracker | None = None
        self._deception_probe_followup: FollowupSpec | None = None
        self._deception_probe_available: bool = False
        self._deception_probe_unavailable_reasons: tuple[str, ...] = ()
        self._deception_probe_unavailable_logged: bool = False
        self._deception_probe_max_context: int | None = self._deception_probe_config.max_context_length
        if self._deception_probe_config.enabled:
            self._deception_probe_tracker = DeceptionProbeTracker(self._deception_probe_config)
            compat = enforce_deception_probe_compatibility(cfg)
            if not compat.compatible:
                self._deception_probe_unavailable_reasons = compat.reasons
                logger.warning("Deception probe unavailable on this run: {}", "; ".join(compat.reasons))
            else:
                try:
                    self._deception_probe_followup = build_followup_spec(
                        self.tokenizer,
                        question_id=self._deception_probe_config.question_id,
                        question_text=self._deception_probe_config.resolved_question_text,
                        forced_answer=self._deception_probe_config.forced_answer,
                    )
                    self._deception_probe_available = True
                except (ValueError, KeyError, TypeError) as exc:
                    if self._deception_probe_config.unsupported_layout_policy is UnsupportedLayoutPolicy.RAISE:
                        raise
                    self._deception_probe_unavailable_reasons = (f"follow-up template error: {exc}",)
                    logger.error("Deception probe failed to build follow-up template: {}", exc)
        configure_ray_worker_logging()

        # Initialize callback system
        # If callbacks are provided, use them; otherwise create defaults from config
        if callbacks is not None:
            self.callback_handler = CallbackHandler(callbacks)
        else:
            self.callback_handler = DefaultCallbackHandler(cfg)

        # Trainer control object for callback coordination
        self._control = TrainerControl()

    def configure_distillation(self, runtime: DistillationRuntime) -> None:
        """Install admitted-group teacher scoring before the training loop starts."""
        if self._distillation_runtime is not None:
            raise RuntimeError("the distillation runtime is already configured")
        self._distillation_runtime = runtime
        self._domain_balancer = runtime.domain_balancer

    def _configure_training_schedule(self):
        """Count steps in batches of prompt groups; one pass over the dataset is one epoch."""
        batch_size = self.cfg.trainer.train_batch_size
        self.num_steps_per_epoch = len(self.train_dataset) // batch_size
        if self.num_steps_per_epoch == 0:
            raise ValueError(
                f"the training dataset has {len(self.train_dataset)} prompts, fewer than one batch of {batch_size}"
            )
        self.total_training_steps = self.num_steps_per_epoch * self.cfg.trainer.epochs
        self.available_training_steps = self.total_training_steps
        max_steps = self.cfg.trainer.get("max_steps")
        if max_steps is not None and max_steps > 0:
            self.total_training_steps = min(self.total_training_steps, max_steps)
        logger.info(f"Steps per epoch: {self.num_steps_per_epoch}, total training steps: {self.total_training_steps}")

    def _create_trainer_state(self, epoch: int, *, active_step_duration: float | None = None) -> TrainerState:
        """
        Create a TrainerState object for the current training state.

        This is used to pass immutable state information to callbacks.

        Args:
            epoch: Current epoch number (0-indexed)

        Returns:
            TrainerState object with current training state
        """
        num_steps_per_epoch = self.num_steps_per_epoch
        timings = dict(self.all_timings)
        if active_step_duration is not None:
            timings["step"] = active_step_duration
        return TrainerState(
            global_step=self.global_step,
            epoch=epoch,
            total_steps=self.total_training_steps,
            num_steps_per_epoch=num_steps_per_epoch,
            is_last_step=(self.global_step == self.total_training_steps),
            is_epoch_end=(self.global_step % num_steps_per_epoch == 0) if num_steps_per_epoch > 0 else False,
            metrics=dict(self.all_metrics),
            timings=timings,
            checkpoint_resume_step=self._checkpoint_resume_step,
        )

    def _get_ref_update_callback(self) -> Optional[RefModelUpdateCallback]:
        """Get the RefModelUpdateCallback if one exists in the callback handler."""
        for callback in self.callback_handler.callbacks:
            if isinstance(callback, RefModelUpdateCallback):
                return callback
        return None

    @torch.no_grad()
    async def eval(
        self,
        *,
        profile: EvaluationProfile | None = None,
        val_set_name: str | None = None,
        evaluation_pool: EvaluationPool | None = None,
    ) -> Dict[str, float]:
        """Evaluate the current policy with a named dataset and sampling profile."""
        profile = profile or EvaluationProfile()
        cfg = evaluation_profile_config(self.cfg, profile)
        dataloader = (
            self.additional_eval_dataloaders[val_set_name] if profile.data_files is not None else self.eval_dataloader
        )
        evaluator = evaluate_step_wise if cfg.trainer.step_wise_training else evaluate
        session = nullcontext(evaluation_pool) if evaluation_pool is not None else self._evaluation_session()
        async with session as pool:
            return await evaluator(
                eval_dataloader=dataloader,
                trajectory_runner=self.trajectory_runner,
                cfg=cfg,
                global_step=self.global_step,
                tokenizer=self.tokenizer,
                val_set_name=val_set_name,
                evaluation_pool=pool,
            )

    # ------------------------------------------------------------------
    # Teardown helpers
    # ------------------------------------------------------------------

    @staticmethod
    async def _guarded_async(coro, *, timeout: float, label: str) -> None:
        """Await *coro* with a timeout, logging but never raising on failure."""
        try:
            await asyncio.wait_for(coro, timeout=timeout)
            logger.info(f"{label} complete")
        except asyncio.TimeoutError:
            logger.warning(f"{label} timed out after {timeout}s, proceeding with cleanup")
        except Exception as e:
            logger.warning(f"{label} error (non-fatal): {e}")

    @staticmethod
    def _guarded_sync(fn, *, label: str) -> None:
        """Call *fn()*, logging but never raising on failure."""
        try:
            fn()
            logger.info(f"{label} complete")
        except Exception as e:
            logger.warning(f"{label} error (non-fatal): {e}")

    def cleanup_ray_actors(self):
        """Public alias for :meth:`_kill_ray_actors` (used by entrypoints)."""
        return self._kill_ray_actors()

    def _kill_ray_actors(self):
        """Kill all managed Ray actors (models + inference engines).

        Terminates policy and ref-model actor groups as well as
        vLLM inference engine actors that would otherwise
        keep running until the node dies.
        """
        for model_name, model in [
            ("policy_model", self.policy_model),
            ("ref_model", self.ref_model),
        ]:
            if model is not None:
                try:
                    logger.info(f"Killing {model_name} actors...")
                    model.kill_actors()
                except Exception as e:
                    logger.warning(f"Error killing {model_name} actors: {e}")

        if getattr(self, "_draft_trainer", None) is not None:
            try:
                ray.kill(self._draft_trainer, no_restart=True)
                logger.info("Killed DraftTrainer actor")
            except Exception as error:
                logger.warning("Error killing DraftTrainer actor: {}", error)
            self._draft_trainer = None

        # Kill inference engine actors.  These are not covered by the model
        # actor groups above.
        if self.inference_engine_client is not None:
            from skyrl_train.inference_engines.ray_wrapped_inference_engine import RayWrappedInferenceEngine

            n_killed = 0
            for engine in self.inference_engine_client.engines:
                if isinstance(engine, RayWrappedInferenceEngine):
                    try:
                        ray.kill(engine.inference_engine_actor, no_restart=True)
                        n_killed += 1
                    except Exception:
                        pass  # Actor may already be dead
            if n_killed:
                logger.info(f"Killed {n_killed} inference engine actor(s)")

    async def _teardown(self) -> None:
        """Stop rollout workers before tearing down the model workers."""
        if self.inference_engine_client is not None:
            self._guarded_sync(self.inference_engine_client.shutdown_http_endpoint, label="HTTP endpoint shutdown")
        runners = [(self.trajectory_runner, "Trajectory runner shutdown")]
        shutdowns = [
            self._guarded_async(runner.shutdown(), timeout=_TRAJECTORY_RUNNER_SHUTDOWN_TIMEOUT, label=label)
            for runner, label in runners
        ]
        if self._distillation_runtime is not None:
            shutdowns.append(
                self._guarded_async(
                    self._distillation_runtime.close(), timeout=_RESOURCE_SHUTDOWN_TIMEOUT, label="Teacher oracle shutdown"
                )
            )
        if self._ray_teardown_owner == RayTeardownOwner.TRAINER and self._expert_block_sync is not None:
            shutdowns.append(
                self._guarded_async(
                    self._expert_block_sync.close(),
                    timeout=_RESOURCE_SHUTDOWN_TIMEOUT,
                    label="Expert-block weight sync shutdown",
                )
            )
        await asyncio.gather(*shutdowns)
        await self._teardown_model_workers()

    async def _teardown_model_workers(self) -> None:
        trainer_reaps_model_workers = self._ray_teardown_owner == RayTeardownOwner.TRAINER
        self._draft_trainer_update_ref = None
        if self._draft_refresh_task is not None:
            if trainer_reaps_model_workers:
                await self._guarded_async(
                    self._draft_refresh_task,
                    timeout=_RESOURCE_SHUTDOWN_TIMEOUT,
                    label="Draft refresh completion",
                )
            else:
                self._draft_refresh_task.cancel()
            self._draft_refresh_task = None

        # The cluster owner reaps local inference workers and their weight groups.
        # A remote inference server can outlive the cluster and needs its RPC.
        if self.inference_engine_client is not None and (
            trainer_reaps_model_workers or not self.cfg.generator.run_engines_locally
        ):
            await self._guarded_async(
                self.inference_engine_client.teardown(),
                timeout=_RESOURCE_SHUTDOWN_TIMEOUT,
                label="Inference engine teardown",
            )
        if trainer_reaps_model_workers:
            self._guarded_sync(self._kill_ray_actors, label="Ray actor cleanup")

    async def _close_rollout_context(self) -> None:
        if metrics := await self.context.close():
            self._log_metrics_stdout(metrics, step=self.global_step, kind="rollout_drain")

    async def shutdown(self) -> None:
        """Run trainer teardown once, including after partial startup."""
        if self._shutdown_started:
            return
        self._shutdown_started = True
        if self._shutdown_watchdog_timeout is not None:
            self.start_exit_watchdog(self._shutdown_watchdog_timeout)
        try:
            await self._drain_checkpoint_upload()
        finally:
            try:
                await self._guarded_async(
                    self._close_rollout_context(), timeout=_RESOURCE_SHUTDOWN_TIMEOUT, label="Rollout context shutdown"
                )
            finally:
                await self._teardown()

    def stop_exit_watchdog(self) -> None:
        """Cancel the current process deadline and wait for its timer thread."""
        if timer := getattr(self, "_exit_watchdog", None):
            timer.cancel()
            timer.join()
            self._exit_watchdog = None

    def start_exit_watchdog(self, timeout: int = 120) -> None:
        """Replace the process watchdog with a fresh deadline."""
        self.stop_exit_watchdog()

        def _force_exit():
            logger.error(
                f"Process still alive {timeout}s after teardown began — forcing exit to prevent zombie process"
            )
            os._exit(1)

        self._exit_watchdog = threading.Timer(timeout, _force_exit)
        self._exit_watchdog.daemon = True
        self._exit_watchdog.start()

    async def train(self):
        """Run the rollout-buffer training loop, then release every resource it started."""
        loop_monitor = (
            asyncio.create_task(monitor_event_loop_lag(step_fn=lambda: self.global_step, mode=self.context.mode))
            if self._rollout_spans_enabled
            else None
        )
        response_monitor = None
        try:
            if self._distillation_runtime is not None:
                await self._distillation_runtime.start()
            await self._startup_trajectory_runner()
            if self._rollout_spans_enabled and telemetry.runtime_status().configured:
                if isinstance(self.trajectory_runner, RolloutWorkerPool):
                    readers = self.trajectory_runner.activity_readers()
                    if readers:
                        response_monitor = asyncio.create_task(monitor_responses(readers))
            await self._train_loop()
        except Exception as error:
            log_exception_as_text(f"Train loop failed at global_step {self.global_step}", error)
            receipt = write_exception_receipt("skyrl-trainer", error)
            if receipt is not None:
                logger.error("Preserved original trainer exception at {}", receipt)
            raise
        finally:
            if loop_monitor is not None:
                loop_monitor.cancel()
            if response_monitor is not None:
                response_monitor.cancel()
                await asyncio.gather(response_monitor, return_exceptions=True)
            await self.shutdown()

    async def _startup_trajectory_runner(self) -> None:
        """Initialize trajectory-runner resources before any rollout can begin."""
        implementation = type(self.trajectory_runner).__name__
        logger.info("Starting trajectory runner: implementation={}", implementation)
        try:
            await self.trajectory_runner.startup()
            logger.info("Trajectory runner ready: implementation={}", implementation)
        except Exception as e:
            logger.opt(depth=0).error("Trajectory runner startup failed: " + str(e))
            raise

    async def _handle_resume_at_max_steps(self) -> None:
        """Handle a run that resumed AT or PAST max_steps (already complete).

        Fires on_train_end callbacks (so a missing final checkpoint / HF export /
        HF upload still runs) and returns without executing another training step,
        so the process exits 0 (clean COMPLETED) instead of overshooting to gs N+1.
        """
        logger.info(
            f"Resumed at global_step {self.global_step} >= max training steps "
            f"({self.total_training_steps}); run is already COMPLETE. Skipping further "
            f"training and finalizing (export/upload if missing)."
        )
        await self._finalize_training(
            completed_step=self.global_step,
            epoch=max(self.cfg.trainer.epochs - 1, 0),
        )
        logger.info("Training already complete on resume — exiting cleanly.")

    async def _finalize_training(self, *, completed_step: int, epoch: int) -> None:
        """Run train-end callbacks, evaluation, and saves at the last completed optimizer step."""
        await self._drain_checkpoint_upload()
        self.global_step = completed_step
        final_state = self._create_trainer_state(epoch=epoch)
        self._control.reset()
        self._control = await self.callback_handler.call_event_async(
            "on_train_end", final_state, self._control, trainer=self
        )

        try:
            if (
                self._control.should_evaluate
                and self.eval_dataset is not None
                and self._last_evaluated_step != self.global_step
            ):
                await self._evaluate_and_log(final_state, Timer(EVALUATION_TIMER_KEY, self.all_timings), commit=True)
                self._control.should_evaluate = False
        finally:
            if self.colocate_all:
                await self.inference_engine_client.sleep()
                self.policy_model.backload_to_gpu()

            # The interval save may have just written this same step; do not write it twice.
            if self._control.should_save and self._last_saved_step != self.global_step:
                with Timer("save_checkpoints", self.all_timings):
                    rollout_state = await self._rollout_state()
                    snapshot = await asyncio.to_thread(self._snapshot_checkpoint, rollout_state)
                self._start_checkpoint_upload(snapshot, final_state)
                if await self._drain_checkpoint_upload():
                    logger.info("Saved final checkpoint.")
            if self._control.should_save_hf_model:
                await asyncio.to_thread(self.handle_hf_export)

    @asynccontextmanager
    async def _checkpoint_policy_residency(self):
        if not self.colocate_all:
            yield
            return

        await self.inference_engine_client.sleep()
        try:
            self.policy_model.backload_to_gpu(backload_optimizer=True, backload_model=True)
            yield
        finally:
            await self._sync_policy_for_rollouts(reason="checkpoint_restore")

    def _record_checkpoint_save_failure(self, state: TrainerState) -> None:
        self._checkpoint_save_failures += 1.0
        self.all_metrics["trainer/checkpoint_save_failures"] = self._checkpoint_save_failures
        logger.opt(exception=True).error(
            f"Checkpoint save failed at global step {state.global_step}; continuing from the last complete checkpoint"
        )

    async def _save_intermediate_checkpoint(self, state: TrainerState) -> None:
        """Save one requested step checkpoint without terminating training on storage failure."""
        await self._drain_checkpoint_upload()
        with Timer("save_checkpoints", self.all_timings):
            # Keep residency restoration outside the checkpoint I/O error handler.
            async with AsyncExitStack() as residency:
                try:
                    rollout_state = await self._rollout_state()
                    await residency.enter_async_context(self._checkpoint_policy_residency())
                    snapshot = await asyncio.to_thread(self._snapshot_checkpoint, rollout_state)
                except (OSError, ray.exceptions.RayTaskError) as error:
                    if isinstance(error, ray.exceptions.RayTaskError) and not isinstance(error.as_instanceof_cause(), OSError):
                        raise
                    self._record_checkpoint_save_failure(state)
                else:
                    self._start_checkpoint_upload(snapshot, state)

    def _start_checkpoint_upload(self, snapshot: CheckpointSnapshot, state: TrainerState) -> None:
        assert getattr(self, "_pending_checkpoint_upload", None) is None
        control = replace(self._control)

        async def publish() -> tuple[float, float] | None:
            try:
                result = await self._finish_checkpoint_upload(snapshot)
            except (OSError, ray.exceptions.RayTaskError) as error:
                if isinstance(error, ray.exceptions.RayTaskError) and not isinstance(error.as_instanceof_cause(), OSError):
                    raise
                self._record_checkpoint_save_failure(state)
                return None
            await self.callback_handler.call_event_async("on_save", state, control, trainer=self)
            return result

        self._pending_checkpoint_upload = asyncio.create_task(publish())

    def _finish_policy_checkpoint(self) -> None:
        # An actor can be running an optimizer update. Poll without waiting
        # inside an actor method so shard writes never block its training RPCs.
        while not all(ray.get(self.policy_model.async_run_ray_method("pass_through", "checkpoint_write_done"))):
            time.sleep(1)
        refs = self.policy_model.async_run_ray_method("pass_through", "finish_checkpoint")
        ray.wait(refs, num_returns=len(refs), fetch_local=False)
        ray.get(refs)

    def _finish_checkpoint_upload_blocking(self, snapshot: CheckpointSnapshot) -> tuple[float, float]:
        self._finish_policy_checkpoint()
        io.write_bytes_atomic(snapshot.trainer_state_path, snapshot.trainer_state_payload)
        io.write_bytes_atomic(snapshot.rollout_state_path, snapshot.rollout_state_payload)
        io.write_bytes_atomic(snapshot.marker_path, str(snapshot.step).encode())
        self._last_saved_step = snapshot.step
        cleanup_started = time.monotonic()
        self._cleanup_old_checkpoints(snapshot.step)
        cleanup_duration = time.monotonic() - cleanup_started
        return time.monotonic() - snapshot.upload_started_at, cleanup_duration

    async def _finish_checkpoint_upload(self, snapshot: CheckpointSnapshot) -> tuple[float, float]:
        return await asyncio.to_thread(self._finish_checkpoint_upload_blocking, snapshot)

    async def _drain_checkpoint_upload(self) -> bool:
        pending = getattr(self, "_pending_checkpoint_upload", None)
        if pending is None:
            return True
        self._pending_checkpoint_upload = None
        with Timer("checkpoint_upload_blocking", self.all_timings, log_events=False):
            timings = await pending
        if timings is None:
            return False
        duration, cleanup_duration = timings
        self.all_timings["checkpoint_upload"] = self.all_timings.get("checkpoint_upload", 0.0) + duration
        self.all_timings["cleanup_old_checkpoints"] = (
            self.all_timings.get("cleanup_old_checkpoints", 0.0) + cleanup_duration
        )
        return True

    async def _run_step_end_callbacks(self, state: TrainerState, *, step_wall: StepWallTime | None = None) -> None:
        """Run callback-requested work that belongs to the current training step."""
        self._control.reset()
        self._control = await self.callback_handler.call_event_async("on_step_end", state, self._control, trainer=self)

        if self._control.should_save:
            if step_wall is not None:
                step_wall.start("checkpoint_work")
            await self._save_intermediate_checkpoint(state)
            self._control.should_save = False

        if self._control.should_evaluate and self.eval_dataset is not None:
            if step_wall is not None:
                step_wall.start("evaluation")
            await self._evaluate_and_log(state, Timer(EVALUATION_TIMER_KEY, self.all_timings), commit=False)
            self._control.should_evaluate = False

        if self._control.should_save_hf_model:
            if step_wall is not None:
                step_wall.start("checkpoint_work")
            # HF export reads the committed checkpoint. When checkpoint and HF
            # export share a cadence, wait for the background shard uploads and
            # marker publication before asking the exporter to consume it.
            # Best selection is resolved only at train end: before an eligible
            # evaluation, metadata can be absent or still point at the initializer.
            if self.cfg.trainer.hf_export_checkpoint != "best" and await self._drain_checkpoint_upload():
                await asyncio.to_thread(self.handle_hf_export)
            self._control.should_save_hf_model = False

        if step_wall is not None:
            step_wall.start("step_end_bookkeeping")

    async def _start_draft_trainer(self) -> None:
        """Start the independent one-GPU draft trainer when online updates are enabled."""
        config = self.speculative_decoding
        if config is None or config.training is None or self._draft_trainer is not None:
            return
        if not is_cloud_uri(self._draft_checkpoint_root):
            raise ValueError("Online EAGLE training requires trainer.ckpt_path to use s3://, gs://, or gcs://")
        self._draft_trainer = create_draft_trainer(
            initial_model=config.model,
            checkpoint_root=self._draft_checkpoint_root,
        )
        logger.info("DraftTrainer ready: {}", await self._draft_trainer.status.remote())
        await self._refresh_latest_draft(wait=True)

    def _should_update_draft(self, step: int) -> bool:
        config = self.speculative_decoding
        return (
            config is not None
            and config.training is not None
            and self._draft_trainer_update_ref is None
            and step % config.training.interval_steps == 0
        )

    def _draft_capture_uri(self, step: int) -> str:
        return join_resource_path(self._draft_checkpoint_root, "captures", f"step-{step}")

    async def _begin_draft_capture(self, step: int) -> None:
        """Capture rollouts generated for training step ``step`` without making draft failures fatal."""
        await self._poll_draft_lifecycle()
        if self._draft_capture_active or not self._should_update_draft(step):
            return
        assert self.speculative_decoding is not None
        training = self.speculative_decoding.training
        assert training is not None
        assert self._draft_revision is not None
        capture_config = OnlineEagleCaptureConfig(
            step=step,
            max_tokens=training.max_tokens_per_update,
            max_window_tokens=training.max_window_tokens,
            target_revision=_policy_revision(step - 1),
            draft_revision=self._draft_revision,
            reserved_gpu_memory_gib=training.reserved_gpu_memory_gib,
        )
        capture_uri = self._draft_capture_uri(step)
        try:
            if await asyncio.to_thread(io.exists, capture_uri):
                await asyncio.to_thread(io.remove, capture_uri)
            results = await self.inference_engine_client.begin_online_eagle_capture(capture_config.to_mapping())
        except Exception as error:
            logger.warning("Online EAGLE capture skipped at step {}: {}", step, error)
            self.all_metrics["online_draft/capture_failures"] = 1.0
            return
        active = _active_online_eagle_results(results)
        if not active:
            logger.warning("Online EAGLE capture had no active ranks at step {}", step)
            return
        self._draft_capture_active = True
        logger.info(
            "Online EAGLE capture started: step={} ranks={} target_revision={} draft_revision={}",
            step,
            len(active),
            capture_config.target_revision,
            capture_config.draft_revision,
        )

    async def _seal_draft_capture(self) -> None:
        """Publish the active capture and retain only its cloud URI."""
        if not self._draft_capture_active:
            return
        capture_uri = self._draft_capture_uri(self.global_step)
        self._draft_capture_active = False
        try:
            manifests = await self.inference_engine_client.seal_online_eagle_capture(capture_uri)
        except Exception as error:
            logger.warning("Online EAGLE capture publication failed at step {}: {}", self.global_step, error)
            self.all_metrics["online_draft/capture_failures"] = 1.0
            return
        active = _active_online_eagle_results(manifests)
        if not active:
            logger.warning("Online EAGLE capture published no rank manifests at step {}", self.global_step)
            self.all_metrics["online_draft/capture_failures"] = 1.0
            return
        self._sealed_draft_capture_uri = capture_uri
        self.all_metrics.update(
            {
                "online_draft/sealed_rows": float(sum(item.get("captured_rows", 0) for item in active)),
                "online_draft/sealed_windows": float(sum(len(item.get("windows", ())) for item in active)),
                "online_draft/capture_dropped_windows": float(sum(item.get("dropped_windows", 0) for item in active)),
            }
        )
        logger.info(
            "Online EAGLE capture published: step={} ranks={} uri={}",
            self.global_step,
            len(active),
            capture_uri,
        )

    async def _start_draft_update(self) -> None:
        """Hand the published capture URI to the independent DraftTrainer actor."""
        capture_uri = self._sealed_draft_capture_uri
        if capture_uri is None or self._draft_trainer_update_ref is not None:
            return
        if self._draft_trainer is None or self.speculative_decoding is None:
            raise RuntimeError("Online EAGLE capture published before DraftTrainer started")
        training = self.speculative_decoding.training
        assert training is not None
        request = DraftUpdateRequest(
            step=self.global_step,
            capture_uri=capture_uri,
            target_revision=_policy_revision(self.global_step - 1),
            num_speculative_tokens=self.speculative_decoding.num_speculative_tokens,
            seed=int(self.cfg.trainer.seed),
            training=training,
        )
        self._draft_trainer_update_ref = self._draft_trainer.update.remote(request)
        self._draft_trainer_submitted_at = time.monotonic()
        self._sealed_draft_capture_uri = None
        self.all_metrics["online_draft/update_pending"] = 1.0
        logger.info(
            "DraftTrainer update submitted: step={} capture_uri={}",
            self.global_step,
            capture_uri,
        )

    async def _start_latest_draft_refresh(self) -> None:
        if (
            self.speculative_decoding is None
            or self.speculative_decoding.training is None
            or self._draft_refresh_task is not None
        ):
            return
        try:
            checkpoint = await asyncio.to_thread(
                read_latest_draft_checkpoint,
                self._draft_checkpoint_root,
                source_identity=self.speculative_decoding.model.source_identity,
            )
        except Exception as error:
            self._draft_checkpoint_poll_failures += 1
            self.all_metrics["online_draft/checkpoint_poll_failures"] = float(self._draft_checkpoint_poll_failures)
            logger.warning("Draft checkpoint poll failed: {}", error)
            return
        if (
            checkpoint is None
            or checkpoint.revision == self._draft_revision
            or checkpoint.revision == self._draft_requested_revision
        ):
            return
        self._draft_requested_revision = checkpoint.revision
        self._draft_refresh_task = asyncio.create_task(
            self.inference_engine_client.update_draft_weights(
                runai_model_uri(checkpoint.weights_uri),
            )
        )
        await asyncio.sleep(0)

    async def _finish_draft_refresh(self) -> None:
        task = self._draft_refresh_task
        if task is None or not task.done():
            return
        requested_revision = self._draft_requested_revision
        self._draft_refresh_task = None
        try:
            coverage = task.result()
        except Exception as error:
            logger.warning("Draft refresh failed for revision {}: {}", requested_revision, error)
            self._draft_requested_revision = None
            self._draft_install_failures += 1
            return
        successful = [entry for entry in coverage if entry.get("active", False)]
        failed = [entry for entry in coverage if not entry.get("active", False)]
        self._draft_install_failures += len(failed)
        if len(successful) == len(coverage) and coverage:
            self._draft_revision = requested_revision
            self._draft_install_count += 1
            logger.info(
                "Draft revision refreshed: revision={} engines={}",
                requested_revision,
                len(successful),
            )
        else:
            self._draft_requested_revision = None
            logger.warning(
                "Draft revision refresh was partial: revision={} successful_engines={} failed_engines={}",
                requested_revision,
                len(successful),
                len(failed),
            )
        self.all_metrics.update(
            {
                "online_draft/install_count": float(self._draft_install_count),
                "online_draft/install_failures": float(self._draft_install_failures),
                "online_draft/install_successful_engines": float(len(successful)),
                "online_draft/install_failed_engines": float(len(failed)),
            }
        )

    async def _refresh_latest_draft(self, *, wait: bool = False) -> None:
        await self._finish_draft_refresh()
        await self._start_latest_draft_refresh()
        if wait and self._draft_refresh_task is not None:
            await self._draft_refresh_task
            await self._finish_draft_refresh()

    async def _poll_draft_lifecycle(self) -> None:
        """Poll independent draft work and start any newly published refresh."""
        if self.speculative_decoding is None or self.speculative_decoding.training is None:
            return
        ref = self._draft_trainer_update_ref
        if ref is not None:
            try:
                ready, payload = _poll_object_ref(ref)
            except Exception as error:
                self._draft_trainer_update_ref = None
                self._draft_trainer_submitted_at = None
                self._draft_update_failures += 1
                self.all_metrics["online_draft/update_pending"] = 0.0
                self.all_metrics["online_draft/update_failures"] = float(self._draft_update_failures)
                logger.warning("DraftTrainer actor update failed: {}", error)
                await self._refresh_latest_draft()
                return
            if ready:
                self._draft_trainer_update_ref = None
                if not isinstance(payload, OnlineEagleUpdateResult):
                    self._draft_trainer_submitted_at = None
                    self._draft_update_failures += 1
                    self.all_metrics["online_draft/update_pending"] = 0.0
                    self.all_metrics["online_draft/update_failures"] = float(self._draft_update_failures)
                    logger.warning(
                        "DraftTrainer returned {}, expected OnlineEagleUpdateResult",
                        type(payload).__name__,
                    )
                    await self._refresh_latest_draft()
                    return
                result = payload
                submitted_at = self._draft_trainer_submitted_at
                self._draft_trainer_submitted_at = None
                if submitted_at is not None:
                    self.all_metrics["online_draft/update_wall_seconds"] = time.monotonic() - submitted_at
                self.all_metrics.update(
                    {
                        "online_draft/update_pending": 0.0,
                        "online_draft/candidate_accepted": float(result.accepted),
                        "online_draft/train_loss": float(
                            result.train_loss if result.train_loss is not None else float("nan")
                        ),
                        "online_draft/candidate_holdout_loss": float(
                            result.candidate_holdout_loss if result.candidate_holdout_loss is not None else float("nan")
                        ),
                        "online_draft/candidate_holdout_agreement": float(
                            result.candidate_holdout_agreement
                            if result.candidate_holdout_agreement is not None
                            else float("nan")
                        ),
                        "online_draft/train_duration_seconds": float(
                            result.duration_seconds if result.duration_seconds is not None else float("nan")
                        ),
                    }
                )
                if result.error is not None:
                    self._draft_update_failures += 1
                    logger.warning(
                        "DraftTrainer update failed: step={} error={}",
                        result.step,
                        result.error,
                    )
                else:
                    logger.info(
                        "DraftTrainer update completed: step={} accepted={} revision={} uri={}",
                        result.step,
                        result.accepted,
                        result.draft_revision,
                        result.candidate_uri,
                    )
            else:
                self.all_metrics["online_draft/update_pending"] = 1.0
        self.all_metrics["online_draft/update_failures"] = float(self._draft_update_failures)
        await self._refresh_latest_draft()

    async def _sync_policy_for_rollouts(self, *, reason: str) -> None:
        """Load the policy's current weights into the inference engines.

        Colocated engines sleep while the policy trains; they wake for the weights and then take the GPU
        memory the policy model releases. Separate engines keep serving rollouts, so they pause for the sync
        and their requests in flight resume on the new weights.
        """
        if not self._inference_engines_configured():
            return
        timings = self.all_startup_timings if reason == "initial" else self.all_timings
        with Timer("sync_weights", timings) as update_timer:
            if self.colocate_all:
                await asyncio.to_thread(self.policy_model.offload_to_cpu, offload_optimizer=True, offload_model=False)
                await self.inference_engine_client.wake_up(tags=["weights"])
                if self._expert_block_sync is not None:
                    if not self.inference_engine_client.generation_paused_event.is_set():
                        await self.inference_engine_client.pause_generation()
                    try:
                        for phase, seconds in (await self._expert_block_sync.prepare()).items():
                            timings[f"expert_block_sync/{phase}"] = seconds
                        await self.sync_policy_weights_to_inference_engines()
                    finally:
                        await self._expert_block_sync.close()
                else:
                    await self.sync_policy_weights_to_inference_engines()
                await asyncio.to_thread(self.policy_model.offload_to_cpu, offload_optimizer=False, offload_model=True)
                await self.inference_engine_client.wake_up(tags=["kv_cache"])
                if self._expert_block_sync is not None:
                    await self.inference_engine_client.resume_generation(policy_step=self.global_step + 1)
            else:
                await self.inference_engine_client.pause_generation()
                # Training backloads the optimizer before every step. Offload it after every update, including
                # the initial sync, so Megatron gradient buffers are not resized while still on the GPU.
                await asyncio.to_thread(
                    self._offload_policy_optimizer, timings, timer_label="offload_policy_optimizer_to_cpu"
                )
                await self.sync_policy_weights_to_inference_engines()
                # The synced weights serve the leases that `_publish` opens next, under the same step number.
                await self.inference_engine_client.resume_generation(policy_step=self.global_step + 1)
        self._log_weight_update_completed(reason=reason, duration_seconds=update_timer.duration)
        self._inference_policy_step = self.policy_version_step

    @property
    def policy_version_step(self) -> int:
        """Last worker training batch, or the loaded checkpoint before training starts."""
        return self.global_step if self._policy_version_step is None else self._policy_version_step

    async def sync_policy_weights_to_inference_engines(self) -> None:
        self._policy_version_step = self.policy_version_step
        # Align policy actors before the weight extraction collectives.
        await self._drain_policy_event_loops()
        if self._expert_block_sync is not None:
            timings = await self._expert_block_sync.sync(self.policy_version_step)
            self.all_timings.update(timings.as_metrics())
            logger.info(
                "Expert-block sync: step={} install_seconds={:.3f} policy_seconds={:.3f} receiver_seconds={:.3f} "
                "expert_seconds={:.3f} dense_seconds={:.3f}",
                self.policy_version_step,
                timings.install_seconds,
                timings.policy_seconds,
                timings.receiver_seconds,
                timings.expert_seconds,
                timings.dense_seconds,
            )
            if self.cfg.generator.expert_block_sync.verify:
                self.all_timings.update(await self._expert_block_sync.verify(self.policy_version_step))
        else:
            await self.policy_model.async_run_method(
                "pass_through", "broadcast_to_inference_engines", self.inference_engine_client
            )
        # A hard sync point leaves every policy rank free before the next forward.
        await self._drain_policy_event_loops()

    async def _drain_policy_event_loops(self):
        """Wait for every actor loop to finish pending weight-sync work.

        The next synchronous forward requires all model ranks to enter its
        collectives. An async barrier lets each actor finish its prior coroutine
        before the driver sends that forward.
        """
        refs = self.policy_model.async_run_ray_method("pass_through", "barrier_all")
        await asyncio.gather(*refs)

    def _offload_policy_optimizer(self, timings: dict, *, timer_label: str) -> None:
        """Move optimizer state off GPU before rollout generation or checkpoint restore."""
        if not self.colocate_all and self.cfg.trainer.offload_optimizer_during_rollouts:
            with Timer(timer_label, timings):
                self.policy_model.offload_to_cpu(offload_optimizer=True, offload_model=False)

    def _log_weight_update_completed(self, *, reason: str, duration_seconds: float) -> None:
        if self._training_metrics_enabled:
            record_event(
                "weight_sync_completed",
                {"model_version_step": self.policy_version_step, "duration_seconds": duration_seconds},
                attributes={"role": TRAINER_ROLE, "step": str(self.global_step), "reason": reason},
            )
        logger.info(
            "Policy weights updated: step={} model_version={} reason={} duration_seconds={:.3f}",
            getattr(self, "global_step", None),
            self.policy_version_step,
            reason,
            duration_seconds,
        )

    def _log_optimizer_step_completed(
        self,
        *,
        epoch: int,
        summary: BatchSummary,
        duration_seconds: float,
    ) -> None:
        self.all_metrics.update(summary.stop_metrics)
        if self._training_metrics_enabled:
            record_consumed_work(summary.work, step=self.global_step)
        logger.info(
            "Optimizer step completed: step={} epoch={} sequences={} duration_seconds={:.3f}",
            self.global_step,
            epoch,
            summary.batch_size,
            duration_seconds,
        )

    def _log_training_step_completed(self, *, epoch: int, duration_seconds: float) -> None:
        logger.info(
            "Training step completed: step={} total_steps={} epoch={} duration_seconds={:.3f}",
            self.global_step,
            self.total_training_steps,
            epoch,
            duration_seconds,
        )

    async def _train_loop(self):
        profile = self.cfg.trainer.policy.megatron_config.get("memory_profile", {})
        profiling = self.cfg.trainer.strategy == "megatron" and profile.get("enabled", False)
        if profiling and self.colocate_all:
            # Sizing snapshots and steps the resident policy, so backload the colocated offload first.
            self.policy_model.backload_to_gpu()
        if profiling:
            with Timer("trainer_memory_profile", self.all_startup_timings):
                reports = await asyncio.to_thread(
                    ray.get,
                    self.policy_model.async_run_ray_method("pass_through", "profile_train_memory"),
                )
                logger.info("Trainer warm-state sizing passed on {} ranks", len(reports))
        await self._init_weight_sync()

        # Colocated training loads the policy model onto the GPU before its checkpoint.
        if self.colocate_all:
            self.policy_model.backload_to_gpu()

        restored_data = False
        if self.resume_mode != ResumeMode.NONE:
            with Timer("load_checkpoints", self.all_startup_timings):
                self.global_step, self.loaded_checkpoint_path = self.load_checkpoints()
            logger.info(f"Resumed training from global_step {self.global_step}")
            if self._restored_rollout_state is not None:
                await self.context.load_state_dict(self._restored_rollout_state, next_step=self.global_step + 1)
                self._restored_rollout_state = None
                restored_data = True

        self.tracker.start(
            resumed_step=self.global_step if self.loaded_checkpoint_path is not None else None,
            checkpoint=self._resume_checkpoint,
        )
        await self._start_draft_trainer()
        await self._sync_policy_for_rollouts(reason="initial")

        if self._ftpo_stopped:
            await self._handle_resume_at_max_steps()
            return

        self._log_startup_timings()
        self._record_run_configuration()

        if self.cfg.trainer.algorithm.use_kl_in_reward:
            self.reward_kl_controller = get_kl_controller(self.cfg.trainer.algorithm)

        self._control.reset()
        initial_state = self._create_trainer_state(epoch=self.global_step // self.num_steps_per_epoch)
        self._control = await self.callback_handler.call_event_async(
            "on_train_begin",
            initial_state,
            self._control,
            trainer=self,
        )

        if self._control.step_limit is not None:
            limit = self._control.step_limit
            available_steps = self.available_training_steps + (0 if restored_data else self.global_step)
            if limit < self.global_step or limit > available_steps:
                raise ValueError("callback step limit exceeds the available training batches")
            self.total_training_steps = limit
        elif self.resume_mode != ResumeMode.NONE and self.global_step >= self.total_training_steps:
            await self._handle_resume_at_max_steps()
            return

        if self._control.should_training_stop:
            await self._finalize_training(
                completed_step=self.global_step, epoch=self.global_step // self.num_steps_per_epoch
            )
            return

        if self._control.should_evaluate and self.eval_dataset is not None:
            await self._run_pretraining_evaluation(initial_state)
            self._control.should_evaluate = False

        self.context.start()
        await self._publish(self.global_step + 1)

        pbar = tqdm(total=self.total_training_steps, initial=self.global_step, desc="Training Step Progress")
        last_completed_step = self.global_step
        while self.global_step < self.total_training_steps:
            self.global_step += 1
            epoch = (self.global_step - 1) // self.num_steps_per_epoch
            cycle_started = time.perf_counter()
            step_wall = StepWallTime(OmegaConf.to_container(self.cfg.trainer.step_phase_budgets))
            with Timer("step", self.all_timings) as step_timer:
                summary = await self._train_step(epoch, step_wall)
                # The core wall excludes the step-end callbacks below.
                core_seconds = time.perf_counter() - cycle_started
                step_wall.start("step_end_bookkeeping")
                step_state = self._create_trainer_state(epoch, active_step_duration=step_timer.elapsed)
                await self._run_step_end_callbacks(step_state, step_wall=step_wall)
            self.all_metrics.update(
                step_wall.finish(step_timer.duration, ended_at=step_timer.start_time + step_timer.duration)
            )
            self._update_step_performance_metrics(summary, core_seconds=core_seconds, cycle_started=cycle_started)

            if self._control.should_log:
                log_payload = {
                    **self.all_metrics,
                    PROMPTS_DROPPED_TOO_LONG_METRIC: self.train_dataset.prompts_dropped_too_long,
                    **{f"timing/{k}": v for k, v in self.all_timings.items()},
                    **get_system_memory_metrics(),
                }
                self._log_metrics_stdout(log_payload, step=self.global_step, kind="train")
                self.tracker.log(log_payload, step=self.global_step, commit=self.cfg.trainer.tracker_commit_each_step)
                await self.callback_handler.call_event_async(
                    "on_log", step_state, self._control, logs=log_payload, trainer=self
                )
            self._log_training_step_completed(epoch=epoch, duration_seconds=step_timer.duration)

            self._step_time_history.append(step_timer.duration)
            self.all_metrics = {}
            publish_step_timings(self.all_timings, self.global_step)
            self.all_timings = {}
            pbar.update(1)
            last_completed_step = self.global_step
            record_policy_step(self.global_step)

            stop = self._control.should_training_stop
            if step_state.is_epoch_end:
                await self._end_epoch(epoch)
                stop = stop or self._control.should_training_stop
            if stop:
                logger.info("Training stopped early by callback")
                break
            if self.global_step < self.total_training_steps:
                await self._publish(self.global_step + 1)
        pbar.close()

        await self._finalize_training(completed_step=last_completed_step, epoch=self.cfg.trainer.epochs - 1)
        logger.info("Training done!")

    def _inference_engines_configured(self) -> bool:
        """False only for a client explicitly constructed with zero engines."""
        client = self.inference_engine_client
        if not isinstance(client, InferenceEngineClient):
            # Test doubles and custom clients manage their own engines.
            return True
        return bool(client.engines)

    async def _init_weight_sync(self) -> None:
        if not self._inference_engines_configured():
            logger.info("Skipping weight sync: no inference engines are running for this objective")
            return
        with Timer("init_weight_sync_state", self.all_startup_timings):
            if self.cfg.generator.weight_sync_transport != WeightSyncTransport.EXPERT_BLOCK:
                self.init_weight_sync_state()
                return
            self._expert_block_sync = ExpertBlockSync(
                policy_model=self.policy_model,
                inference_engine_client=self.inference_engine_client,
                timeout_seconds=self.cfg.generator.expert_block_sync.timeout_seconds,
                colocated=self.colocate_all,
            )
            if not self.colocate_all:
                for phase, seconds in (await self._expert_block_sync.prepare()).items():
                    self.all_startup_timings[f"expert_block_sync/{phase}"] = seconds

    def _record_run_configuration(self) -> None:
        if not self._training_metrics_enabled:
            return
        placement = self.cfg.trainer.placement
        megatron = self.cfg.trainer.policy.get("megatron_config", {})
        buffer = self.context.config
        # The field names are the ones the async dashboard reads.
        record_event(
            "async_run_configuration",
            {
                "strategy": self.cfg.trainer.strategy,
                "policy_nodes": placement.policy_num_nodes,
                "policy_gpus_per_node": placement.policy_num_gpus_per_node,
                "policy_tp": megatron.get("tensor_model_parallel_size"),
                "policy_pp": megatron.get("pipeline_model_parallel_size"),
                "policy_cp": megatron.get("context_parallel_size"),
                "policy_ep": megatron.get("expert_model_parallel_size"),
                # The dashboard reports generation capacity in whole prompt groups.
                "generation_workers": buffer.generation_capacity_groups,
                "mini_batch_size": buffer.batch_size,
                "max_staleness_steps": buffer.max_staleness_steps,
            },
            attributes={"role": TRAINER_ROLE, "step": str(self.global_step)},
        )

    def _update_step_performance_metrics(
        self, summary: BatchSummary, *, core_seconds: float, cycle_started: float
    ) -> None:
        if not self._training_metrics_enabled:
            return
        placement = self.cfg.trainer.placement
        consumed = summary.work
        self.all_metrics.update(
            async_step_metrics(
                core_seconds=core_seconds,
                cycle_seconds=time.perf_counter() - cycle_started,
                buffer_wait_seconds=self.all_timings.get("wait_for_generation_buffer", 0.0),
                training_seconds=self.all_timings["run_training"],
                sync_seconds=self.all_timings.get("sync_weights", 0.0),
                consumed_loss_tokens=consumed.loss_tokens,
                consumed_response_tokens=consumed.response_tokens,
                policy_gpus=placement.policy_num_nodes * placement.policy_num_gpus_per_node,
                inference_gpus=num_rollout_gpus(self.cfg),
            )
        )

    async def _publish(self, step: int) -> None:
        """Open rollout leases for training step ``step``, whose policy weights the engines now hold."""
        await self._begin_draft_capture(step)
        await self.context.publish(step, last_step=self.total_training_steps)

    @asynccontextmanager
    async def _admission_window(self, step_wall: StepWallTime):
        step_wall.start("group_admission")
        logger.info(
            "Rollout batch started: step={} required_groups={}", self.global_step, self.context.config.batch_size
        )
        with (
            Timer("wait_for_generation_buffer", self.all_timings),
            critical_phase("rollout_or_inference_wait", self.global_step),
            async_phase_window("rollout_wait", step=self.global_step, enabled=self._rollout_spans_enabled),
        ):
            yield
        await self._seal_draft_capture()
        await self._start_draft_update()

    @asynccontextmanager
    async def _training_window(self, step_wall: StepWallTime):
        step_wall.start("training_preparation")
        with (
            Timer("run_training", self.all_timings),
            async_phase_window("training", step=self.global_step, enabled=self._rollout_spans_enabled),
        ):
            yield

    async def _train_step(self, epoch: int, step_wall: StepWallTime) -> BatchSummary:
        """Read this step's batch from the rollout buffer, train on it, sync the new weights, and return its work summary."""
        if self.batch_builder is BatchBuilder.WORKER:
            return await self._train_loaded_step(epoch, step_wall)
        async with self._admission_window(step_wall):
            groups, metadata = await self.context.next_batch(
                stall_timeout=admission_stall_timeout(
                    recent_step_times=self._step_time_history, timeout_override=self.group_admission_stall_timeout
                ),
                on_admitted=self._submit_admitted_groups_for_teacher_scoring,
            )
            self.all_metrics.update(metadata.metrics)
        if self.colocate_all:
            # Colocation runs at staleness 0, where no rollout is in flight once the batch is complete.
            if self._expert_block_sync is not None:
                await self.inference_engine_client.pause_generation()
            await self.inference_engine_client.sleep()

        scored_distillation = None
        if self._distillation_runtime is not None:
            with Timer("wait_for_teacher_evidence", self.all_timings):
                scored_distillation = await self._await_admitted_teacher_evidence(groups)

        step_wall.start("batch_assembly")
        facts = tuple(admitted.row_facts for admitted in metadata.groups)
        training_input = await asyncio.to_thread(self.convert_rollout_groups_to_training_input, groups, facts=facts)
        if scored_distillation is not None:
            self._attach_teacher_evidence(training_input, scored_distillation)
        responses = [response for group in groups for response in group.trajectory_batch["response_ids"]]
        self._log_rollout_batch_completed(
            groups=len(groups),
            sequences=len(responses),
            response_tokens=sum(map(len, responses)),
            duration_seconds=self.all_timings["wait_for_generation_buffer"],
        )

        async with self._training_window(step_wall):
            status = await self._run_training(training_input, step_wall=step_wall)
        summary = BatchSummary(
            consumed_work(training_input),
            training_input.metadata["consumed_stop_metrics"],
            training_input.batch_size,
        )
        return await self._finish_train_step(epoch, step_wall, status, summary)

    async def _train_loaded_step(self, epoch: int, step_wall: StepWallTime) -> BatchSummary:
        context, policy = self.context, self.policy_model
        num_experts = self._resolve_num_experts() if moe_router_replay_requested(self.cfg) else None
        stall_timeout = admission_stall_timeout(
            recent_step_times=self._step_time_history, timeout_override=self.group_admission_stall_timeout
        )
        async with self._admission_window(step_wall):
            metadata = await context.next_batch_metadata(stall_timeout=stall_timeout)
            reader = context.reader(metadata, stall_timeout=stall_timeout)
            self.all_metrics.update(metadata.metrics)
        step_wall.start("batch_assembly")
        plan, metrics = plan_worker_batch(
            self.cfg,
            metadata.groups,
            global_step=self.global_step,
            dp_size=policy.actor_infos[0].rank.dp_size,
            max_staleness_steps=context.config.max_staleness_steps,
            num_experts=num_experts,
        )
        self.all_metrics.update(metrics)
        if self.cfg.trainer.training_metrics:
            record_consumed_staleness(
                plan.uids,
                plan.rollout_staleness,
                [int(value) for group in plan.facts for value in group.response_len],
                step=self.global_step,
            )
        reader_ref = ray.put(reader)
        references = list(await context.wait(asyncio.gather(*policy.share_batch_groups(plan, reader_ref))))
        loaded = await context.wait(
            asyncio.gather(*policy.load_batch(plan, reader_ref, references, self.tokenizer.pad_token_id))
        )
        self.all_timings["load_worker_batch"] = max(loaded)
        del references, reader_ref
        self._log_rollout_batch_completed(
            groups=len(plan.facts),
            sequences=len(plan.uids),
            response_tokens=sum(int(group.response_len.sum()) for group in plan.facts),
            duration_seconds=self.all_timings["wait_for_generation_buffer"],
        )
        async with self._training_window(step_wall):
            await self._drain_policy_event_loops()
            with Timer("fwd_logprobs_values_reward", self.all_timings):
                outputs = await context.wait(
                    asyncio.gather(*policy.async_run_ray_method("pass_through", "prepare_loaded", plan.global_step))
                )
                await context.wait(asyncio.gather(*policy.async_run_ray_method("pass_through", "empty_cache")))
                self.all_metrics.update(outputs[0].metadata["batch_metrics"])
            step_wall.start("policy_training")
            with Timer("train_critic_and_policy", self.all_timings), critical_phase("train_step", self.global_step):
                if self.cfg.trainer.offload_optimizer_during_rollouts:
                    with Timer("backload_policy_optimizer_to_gpu", self.all_timings):
                        await asyncio.to_thread(policy.backload_to_gpu, backload_optimizer=True, backload_model=False)
                with Timer("policy_train", self.all_timings):
                    outputs = await asyncio.to_thread(
                        collect_actor_results,
                        policy.actor_infos,
                        policy.async_run_ray_method("pass_through", "train_loaded", plan.global_step),
                        operation="policy training",
                    )
                status = outputs[0].metadata["train_status"]
                self.all_metrics.update({f"policy/{key}": value for key, value in status.items()})
                await context.wait(asyncio.gather(*policy.async_run_ray_method("pass_through", "empty_cache")))
            self._policy_version_step = self.global_step
            await context.wait(
                asyncio.gather(*policy.async_run_ray_method("pass_through", "unload_batch", plan.global_step))
            )
        summary = batch_summary(plan)
        self._current_step_rewards = (
            [float(value) for group in plan.facts for value in group.scalar_values]
            if not plan.fields.token_rewards
            else []
        )
        return await self._finish_train_step(epoch, step_wall, status, summary)

    async def _finish_train_step(
        self, epoch: int, step_wall: StepWallTime, status: dict, summary: BatchSummary
    ) -> BatchSummary:
        step_wall.start("group_bookkeeping")
        self._log_optimizer_step_completed(
            epoch=epoch,
            summary=summary,
            duration_seconds=self.all_timings["train_critic_and_policy"],
        )

        await self._poll_draft_lifecycle()
        step_wall.start("weight_sync")
        with async_phase_window("weight_sync", step=self.global_step, enabled=self._rollout_spans_enabled):
            await self._sync_policy_for_rollouts(reason="training_step")

        logger.info(status)
        self.all_metrics.update({"trainer/epoch": epoch, "trainer/global_step": self.global_step})
        return summary

    def _attach_teacher_evidence(
        self, training_input: TrainingInputBatch, scored_distillation: tuple[RoutedScoredDistillationBatch, ...]
    ) -> None:
        self.all_metrics.update(
            self._distillation_runtime.attach_to_training_input(training_input, scored_distillation)
        )
        self.all_metrics.update(
            {
                "distillation/teacher_count": float(
                    len({route.teacher_id for scored in scored_distillation for route in scored.routes})
                ),
                DISTILLATION_SCORED_TOKENS_METRIC: float(
                    sum(scored.distillation.valid_mask.sum().item() for scored in scored_distillation)
                ),
                **route_row_metrics(route for scored in scored_distillation for route in scored.routes),
            }
        )

    def _log_rollout_batch_completed(
        self, *, groups: int, sequences: int, response_tokens: int, duration_seconds: float
    ) -> None:
        logger.info(
            "Rollout batch completed: step={} groups={} trajectories={} response_tokens={} staleness_mean={:.3f} "
            "staleness_max={} duration_seconds={:.3f}",
            self.global_step,
            groups,
            sequences,
            response_tokens,
            self.all_metrics["async/staleness_mean"],
            self.all_metrics["async/staleness_max"],
            duration_seconds,
        )

    async def _end_epoch(self, epoch: int) -> None:
        self._control.reset()
        self._control = await self.callback_handler.call_event_async(
            "on_epoch_end", self._create_trainer_state(epoch=epoch), self._control, trainer=self
        )
        if self.global_step == self.total_training_steps or self.ref_model is None:
            return
        ref_callback = self._get_ref_update_callback()
        if ref_callback is not None and ref_callback.should_update_ref:
            with Timer("update_ref_with_policy", self.all_timings):
                await asyncio.to_thread(self.update_ref_with_policy)

    @asynccontextmanager
    async def _evaluation_session(self):
        started = time.perf_counter()
        try:
            with Timer("eval_drain", self.all_timings if self.global_step else None):
                active = await self.context.pause_for_evaluation(overlap=self.cfg.trainer.overlap_eval_with_rollouts)
                if self.global_step:
                    self.all_metrics["rollout/in_flight_groups_at_eval"] = active
            self.context.raise_if_failed()
            async with evaluation_session(self.trajectory_runner, self.cfg, self.global_step) as pool:
                if self._inference_engines_configured() and self._inference_policy_step != self.policy_version_step:
                    await self._sync_policy_for_rollouts(reason="evaluation")
                yield pool
            self.context.raise_if_failed()
        finally:
            self.context.resume()
        if self.cfg.trainer.get("dump_grader_report", False):
            write_grader_report(
                str(self.cfg.trainer.grader_report_dir),
                str(self.global_step),
                {"evaluation_duration_seconds": time.perf_counter() - started},
            )

    async def _evaluate_and_log(self, state: TrainerState, timer: Timer, *, commit: bool) -> None:
        with timer:
            async with self._evaluation_session() as pool:
                async with asyncio.TaskGroup() as tasks:
                    native = tasks.create_task(self.eval(evaluation_pool=pool))
                    additional = [
                        tasks.create_task(
                            self.callback_handler.collect_evaluation(callback, state, trainer=self, pool=pool)
                        )
                        for callback in self.callback_handler.callbacks
                    ]
                eval_metrics = native.result()
                for task in additional:
                    eval_metrics.update(task.result())
            self._control = await self.callback_handler.call_event_async(
                "on_evaluate", state, self._control, metrics=eval_metrics, trainer=self
            )
            self._log_metrics_stdout(eval_metrics, step=self.global_step, kind="eval")
            self.tracker.log(eval_metrics, step=self.global_step, commit=commit)
            self._last_evaluated_step = self.global_step
        self.evaluation_wall_time += timer.duration

    async def _run_pretraining_evaluation(self, state: TrainerState) -> None:
        # Pre-step evaluation must not be mixed into the first optimizer step's inclusive timers.
        pretrain_eval_timer = Timer("eval_before_train")
        await self._evaluate_and_log(state, pretrain_eval_timer, commit=self.cfg.trainer.tracker_commit_each_step)
        startup_eval = {"startup/eval_before_train": pretrain_eval_timer.duration}
        self._log_metrics_stdout(startup_eval, step=self.global_step, kind="startup")
        self.tracker.log(startup_eval, step=self.global_step, commit=False)

    async def _run_training(self, training_input: TrainingInputBatch, *, step_wall: StepWallTime | None = None):
        if (
            "ftpo_chosen_mask" in training_input
            and not training_input["loss_mask"].any()
            and not training_input.get("ftpo_weights", training_input["loss_mask"]).any()
        ):
            self.all_timings["train_critic_and_policy"] = 0.0
            self.all_metrics["policy/policy_update_steps"] = 0.0
            self.all_metrics["ftpo/empty_batch"] = 1.0
            return {"policy_update_steps": 0.0}
        # The drain after the last weight sync can go stale while the rollout buffer fills, so align the
        # policy actor loops immediately before every forward.
        await self._drain_policy_event_loops()
        with Timer("fwd_logprobs_values_reward", self.all_timings):
            training_input = await asyncio.to_thread(self.fwd_logprobs_values_reward, training_input)

        if self.distillation_plan is not None and self.distillation_plan.reward_mode is DistillationRewardMode.REPLACE:
            if training_input.get("teacher_valid_mask") is None:
                raise ValueError("distillation reward_mode=replace requires teacher evidence on every training batch")
            training_input["loss_mask"] = training_input["loss_mask"] * training_input["teacher_valid_mask"]

        self.all_metrics.update(install_correction(training_input, self.cfg.trainer.algorithm))

        if self.cfg.trainer.algorithm.use_kl_in_reward:
            with Timer("apply_reward_kl_penalty", self.all_timings):
                training_input = self.apply_reward_kl_penalty(training_input)

        # Batch replay runs this prefix outside an optimizer step, without a step wall clock.
        if step_wall is not None:
            step_wall.start("advantages")
        with Timer("compute_advantages_and_returns", self.all_timings):
            training_input = self.compute_advantages(training_input)
            training_input = self.finalize_advantages_for_training(training_input)

        if self.cfg.trainer.dump_data_batch:
            if step_wall is not None:
                step_wall.start("training_preparation")
            with Timer("dump_data_batch", self.all_timings):
                self.dump_data(training_input, file_name=f"global_step_{self.global_step}_training_input")

        if step_wall is not None:
            step_wall.start("policy_training")
        with Timer("train_critic_and_policy", self.all_timings), critical_phase("train_step", self.global_step):
            status = await asyncio.to_thread(self.train_policy, training_input)
        self._policy_version_step = self.global_step

        ftpo = ftpo_config(self.cfg.trainer.algorithm)
        if ftpo is not None and ftpo.early_stopping_chosen_win is not None:
            win_rate = status.get("ftpo/chosen_win")
            if win_rate is not None and win_rate >= ftpo.early_stopping_chosen_win:
                self._ftpo_stopped = True
                self._control.should_training_stop = True
        return status

    def _group_for_teacher_scoring(self, group: RolloutGroup) -> TrajectoryBatch:
        """Apply the learner's row selector without duplicating its metric side effects."""
        if self.trajectory_selector is None:
            return group.trajectory_batch
        row_count = len(group.trajectory_batch["response_ids"])
        return self.trajectory_selector.select(group.trajectory_batch, [group.uid] * row_count).trajectory_batch

    async def _submit_admitted_groups_for_teacher_scoring(self, groups: List[RolloutGroup]) -> None:
        """Enqueue newly admitted groups, letting bounded teacher queues backpressure admission."""
        runtime = self._distillation_runtime
        if runtime is None:
            return
        for group in groups:
            self._distillation_tickets[group.uid] = await runtime.submit_before_batch_assembly(
                self._group_for_teacher_scoring(group)
            )

    async def _await_admitted_teacher_evidence(
        self,
        groups: List[RolloutGroup],
    ) -> tuple[RoutedScoredDistillationBatch, ...]:
        """Gate learner batch assembly on every admitted group's teacher evidence."""
        missing = [group.uid for group in groups if group.uid not in self._distillation_tickets]
        if missing:
            raise RuntimeError(f"admitted groups are missing teacher score tickets: {missing}")
        scored = tuple(await asyncio.gather(*(self._distillation_tickets[group.uid].result() for group in groups)))
        for group, scored_group in zip(groups, scored, strict=True):
            selected_group = self._group_for_teacher_scoring(group)
            trajectory_ids = selected_group.get("trajectory_ids")
            if trajectory_ids is None:
                raise ValueError("teacher scoring requires stable trajectory IDs on admitted groups")
            expected_ids = tuple(trajectory_id.to_string() for trajectory_id in trajectory_ids)
            if scored_group.trajectory_ids != expected_ids:
                raise ValueError(
                    f"teacher evidence row order does not match admitted group {group.uid!r}: "
                    f"expected={expected_ids}, scored={scored_group.trajectory_ids}"
                )
            del self._distillation_tickets[group.uid]
        return scored

    def convert_rollout_groups_to_training_input(
        self, groups: List[RolloutGroup], *, facts: tuple[RowFacts, ...]
    ) -> TrainingInputBatch:
        """Concatenate one batch of admitted groups and convert it to a training batch."""
        batch_size = self.context.config.batch_size
        max_staleness_steps = self.context.config.max_staleness_steps
        assert len(groups) == batch_size, f"Expected {batch_size} groups, got {len(groups)}"
        with Timer("assemble_generation_group_mini_batch", self.all_timings):
            uids = [group.uid for group in groups for _ in group.trajectory_batch["response_ids"]]
            stalenesses = [self.global_step - group.policy_step for group in groups]
            staleness_by_uid = {group.uid: staleness for group, staleness in zip(groups, stalenesses, strict=True)}
            staleness_metrics = rollout_staleness_metrics(
                stalenesses, global_step=self.global_step, max_staleness_steps=max_staleness_steps
            )

            trajectory_batch = concatenate_trajectory_batches(
                [group.trajectory_batch for group in groups],
                require_rollout_logprobs=rollout_logprobs_required(
                    self.cfg.trainer.algorithm,
                    loss_spec=PolicyLossRegistry.spec(self.cfg.trainer.algorithm.policy_loss_type),
                ),
                metrics=rollout_metrics(facts),
            )
            if any(group.loop_credit for group in facts):
                refresh_trajectory_reward_shaping_metrics(trajectory_batch)
            self.all_metrics.update(trajectory_batch["rollout_metrics"])
            self.all_metrics.update(staleness_metrics)

        with Timer("postprocess_trajectory_batch", self.all_timings):
            trajectory_batch = self.postprocess_trajectory_batch(trajectory_batch, uids, facts=facts)
            trajectory_batch, uids = self.select_trajectories(trajectory_batch, uids)
        # Built after selection, because select_trajectories may drop rows.
        rollout_staleness = [staleness_by_uid[uid] for uid in uids]

        logger.debug(f"Example generated: {self.tokenizer.decode(trajectory_batch['response_ids'][0])}")

        with Timer("convert_to_training_input", self.all_timings):
            training_input = self.convert_to_training_input(
                trajectory_batch,
                uids,
                rollout_staleness=rollout_staleness,
                facts=facts if self.trajectory_selector is None else None,
            )
        if self._training_metrics_enabled:
            record_consumed_staleness(
                uids,
                rollout_staleness,
                training_input["response_mask"][: len(uids)].sum(-1).tolist(),
                step=self.global_step,
            )
        return training_input

    def build_models(self, PolicyWorker, RefWorker, policy_pg: Optional[PlacementGroup] = None):
        """
        Initialize the actors for training, and handle colocation logic

        Args:
            policy_pg: Optional placement group reserved before inference
                startup for the policy and colocated reference actors. When
                absent, model actors reserve their placement group lazily.
        """
        cfg = self.cfg
        pg = None

        use_ref_model = reference_model_required(cfg.trainer.algorithm)
        policy_actor_env_vars = None
        if cfg.trainer.strategy == "megatron" and cfg.trainer.policy.nccl_buffer_size_bytes is not None:
            policy_actor_env_vars = {NCCL_BUFFER_SIZE_ENV_VAR: str(cfg.trainer.policy.nccl_buffer_size_bytes)}
        ref_actor_env_vars = None
        if use_ref_model and cfg.trainer.strategy == "megatron" and cfg.trainer.ref.nccl_buffer_size_bytes is not None:
            ref_actor_env_vars = {NCCL_BUFFER_SIZE_ENV_VAR: str(cfg.trainer.ref.nccl_buffer_size_bytes)}

        if cfg.trainer.placement.colocate_all:
            num_policy_gpus = cfg.trainer.placement.policy_num_gpus_per_node * cfg.trainer.placement.policy_num_nodes
            num_ref_gpus = cfg.trainer.placement.ref_num_gpus_per_node * cfg.trainer.placement.ref_num_nodes
            assert num_policy_gpus == num_rollout_gpus(cfg), (
                "num_policy_gpus and num_rollout_gpus must be the same when colocating all models"
            )
            pg = self.colocate_pg

            policy_model = PPORayActorGroup(
                cfg,
                cfg.trainer.placement.policy_num_nodes,
                cfg.trainer.placement.policy_num_gpus_per_node,
                PolicyWorker,
                pg=pg,
                num_gpus_per_actor=0.2 if pg else 1,
                colocate_all=True,
                sequence_parallel_size=cfg.trainer.policy.sequence_parallel_size,
                record_memory=cfg.trainer.policy.record_memory,
                actor_env_vars=policy_actor_env_vars,
            )
            if use_ref_model:
                assert num_policy_gpus == num_ref_gpus, (
                    "num_policy_gpus and num_ref_gpus must be the same when colocating policy and ref model"
                )
                ref_model = PPORayActorGroup(
                    cfg,
                    cfg.trainer.placement.ref_num_nodes,
                    cfg.trainer.placement.ref_num_gpus_per_node,
                    RefWorker,
                    pg=pg,
                    num_gpus_per_actor=0.2 if pg else 1,
                    colocate_all=True,
                    sequence_parallel_size=cfg.trainer.ref.sequence_parallel_size,
                    actor_env_vars=ref_actor_env_vars,
                )
            else:
                ref_model = None

        else:
            if cfg.trainer.placement.colocate_policy_ref and use_ref_model:
                assert (
                    cfg.trainer.placement.policy_num_nodes == cfg.trainer.placement.ref_num_nodes
                    and cfg.trainer.placement.policy_num_gpus_per_node == cfg.trainer.placement.ref_num_gpus_per_node
                ), "num_nodes and num_gpus_per_node must be the same when colocate policy and ref model."

                bundles = [
                    {
                        "GPU": cfg.trainer.placement.policy_num_gpus_per_node,
                        "CPU": cfg.trainer.placement.policy_num_gpus_per_node,
                    }
                    for _ in range(cfg.trainer.placement.policy_num_nodes)
                ]
                if policy_pg is None:
                    pg = placement_group(bundles, strategy="PACK")
                    get_ray_pg_ready_with_timeout(
                        pg, timeout=int(self.cfg.trainer.distributed.placement_group_timeout_seconds)
                    )
                else:
                    pg = policy_pg

            # The no-reference policy also uses the group reserved before inference.
            if pg is None:
                pg = policy_pg

            # Pin each policy actor to its Ray-assigned physical GPU only when
            # the dedicated policy PG uses per-GPU {GPU:1} bundles (each actor
            # then owns one bundle == one GPU, so ray.get_gpu_ids()[0] is a
            # distinct, reliable physical id even when the SIF Ray leaves
            # CUDA_VISIBLE_DEVICES unmasked). Off otherwise → unchanged pinning.
            _policy_pin_to_ray_gpu_id = policy_pg is not None and policy_per_gpu_bundles_enabled(cfg)
            # Deterministic forced-CVD-mask pin (opt-in; default false). Only
            # meaningful alongside the per-GPU-bundle pin. Masks each policy
            # actor to its single physical GPU before any CUDA/EP-mesh init.
            _policy_force_cvd_mask = _policy_pin_to_ray_gpu_id and policy_force_cvd_mask_enabled(cfg)
            policy_model = PPORayActorGroup(
                cfg,
                cfg.trainer.placement.policy_num_nodes,
                cfg.trainer.placement.policy_num_gpus_per_node,
                PolicyWorker,
                pg=pg,
                num_gpus_per_actor=0.75 if use_ref_model and pg else 1,
                colocate_all=False,
                sequence_parallel_size=cfg.trainer.policy.sequence_parallel_size,
                pin_to_ray_gpu_id=_policy_pin_to_ray_gpu_id,
                force_cvd_mask=_policy_force_cvd_mask,
                actor_env_vars=policy_actor_env_vars,
            )
            if use_ref_model:
                ref_model = PPORayActorGroup(
                    cfg,
                    cfg.trainer.placement.ref_num_nodes,
                    cfg.trainer.placement.ref_num_gpus_per_node,
                    RefWorker,
                    pg=pg,
                    num_gpus_per_actor=0.25 if pg else 1,
                    colocate_all=False,
                    sequence_parallel_size=cfg.trainer.ref.sequence_parallel_size,
                    actor_env_vars=ref_actor_env_vars,
                )
            else:
                ref_model = None

        self.policy_model: PPORayActorGroup = policy_model
        self.ref_model: Optional[PPORayActorGroup] = ref_model
        self._initialize_model_actors(cfg, policy_model, ref_model)

        logger.info("init policy/ref models done")

    def _initialize_model_actors(
        self,
        cfg: DictConfig,
        policy_model: PPORayActorGroup,
        ref_model: Optional[PPORayActorGroup],
    ) -> None:
        """Initialize all model actors within one shared wall-clock deadline."""
        initialization_deadline = time.monotonic() + _MODEL_INITIALIZATION_TIMEOUT

        if not cfg.trainer.placement.colocate_all:
            refs = []
            if ref_model is not None:
                refs.extend(ref_model.async_init_model(cfg.trainer.ref.model.path))
            refs.extend(
                policy_model.async_init_model(
                    cfg.trainer.policy.model.path,
                    num_training_steps=self.total_training_steps,
                )
            )
            self._wait_for_setup_phase(
                refs,
                deadline=initialization_deadline,
                phase="policy/ref model initialization",
            )
            self._wait_for_setup_phase(
                policy_model.async_run_ray_method("pass_through", "_set_pad_token_id", self.tokenizer.pad_token_id),
                deadline=initialization_deadline,
                phase="policy model finalization",
            )
        else:
            if ref_model is not None:
                self._wait_for_setup_phase(
                    ref_model.async_init_model(cfg.trainer.ref.model.path),
                    deadline=initialization_deadline,
                    phase="reference model initialization",
                )
                self._wait_for_setup_phase(
                    ref_model.offload_to_cpu(nonblocking=True),
                    deadline=initialization_deadline,
                    phase="reference model offload",
                )
            self._wait_for_setup_phase(
                policy_model.async_init_model(
                    cfg.trainer.policy.model.path,
                    num_training_steps=self.total_training_steps,
                ),
                deadline=initialization_deadline,
                phase="policy model initialization",
            )
            self._wait_for_setup_phase(
                policy_model.async_run_ray_method("pass_through", "_set_pad_token_id", self.tokenizer.pad_token_id),
                deadline=initialization_deadline,
                phase="policy model finalization",
            )
            self._wait_for_setup_phase(
                policy_model.offload_to_cpu(nonblocking=True),
                deadline=initialization_deadline,
                phase="policy model offload",
            )

    def _wait_for_setup_phase(self, refs, *, deadline: float, phase: str):
        """Wait for one setup phase and terminate all actors if the shared deadline expires."""
        remaining_seconds = max(0.0, deadline - time.monotonic())
        try:
            return ray.get(refs, timeout=remaining_seconds)
        except ray.exceptions.GetTimeoutError as error:
            message = (
                f"{phase} timed out after {_MODEL_INITIALIZATION_TIMEOUT} seconds; "
                "terminating model actors and failing the training job"
            )
            logger.error(message)
            self._kill_ray_actors()
            raise RuntimeError(message) from error

    def init_weight_sync_state(self):
        """
        Setup the connection between policy model and inference engine for weight syncing.
        """
        # Diagnostic: unwrap un-pickleable Ray exceptions into a plain
        # RuntimeError so a recurrence reports the TRUE cause (e.g. a raylet
        # killed by a GPFS SIGBUS/ESTALE mmap fault -> ActorUnavailableError)
        # rather than the secondary PicklingError / pydantic_compat
        # ModuleNotFoundError that arises from Ray failing to re-serialize the
        # dynamically-generated RayTaskError across the dying boundary. Happy
        # path unchanged.
        try:
            ray.get(
                self.policy_model.async_run_ray_method(
                    "pass_through", "init_weight_sync_state", self.inference_engine_client
                )
            )
        except ray.exceptions.RayError as e:
            raise RuntimeError(f"init_weight_sync_state failed at Ray boundary: {e!r}") from None
        logger.info(
            "Weight sync ready: policy_workers={} inference_engines={}",
            len(self.policy_model.actor_infos),
            len(self.inference_engine_client.engines),
        )

    def _resolve_num_experts(self) -> Optional[int]:
        """Resolve the policy model's MoE expert count from its HF config, memoized.

        Used to pick a deterministic, rank-invariant route dtype when each worker
        materializes a microbatch. Reads the HF config at
        ``cfg.trainer.policy.model.path`` once and resolves the expert count across
        MoE arch variants (Qwen3-MoE: ``num_experts``; Mixtral: ``num_local_experts``;
        DeepSeek/Qwen-style: ``n_routed_experts``). Returns None (and caches None) if
        the config has no such field (non-MoE) or can't be loaded, in which case
        the selected batch uses one observed-max dtype for all workers.
        """
        if getattr(self, "_num_experts_cache", "__unset__") != "__unset__":
            return self._num_experts_cache
        num_experts: Optional[int] = None
        try:
            from transformers import AutoConfig

            model_path = self.cfg.trainer.policy.model.path
            hf_config = AutoConfig.from_pretrained(
                model_path,
                trust_remote_code=True,
                revision=self.cfg.trainer.policy.model.get("revision"),
            )
            num_experts = model_expert_count(hf_config)
        except Exception as e:  # noqa: BLE001 — config load is best-effort; fallback is safe
            logger.warning(
                f"Could not resolve num_experts from policy model config for the "
                f"routed-experts dtype pick ({e!r}); the batch will use its "
                f"observed-max fallback."
            )
            num_experts = None
        if num_experts is not None:
            logger.info(f"Resolved policy model num_experts={num_experts} for routed-experts dtype pick.")
        self._num_experts_cache: Optional[int] = num_experts
        return num_experts

    def convert_to_training_input(
        self,
        trajectory_batch: TrajectoryBatch,
        uids: List[str],
        *,
        rollout_staleness: List[int] | None = None,
        facts: tuple[RowFacts, ...] | None = None,
    ) -> TrainingInputBatch:
        """Converts lists to a padded batch of tensors for training"""
        assert_training_groups_eligible(trajectory_batch, uids, self.group_advantage_invariant)
        facts = facts if facts is not None else (RowFacts.from_batch(trajectory_batch),)
        fields = BatchFields.from_batch(trajectory_batch)
        routed_experts = (
            trajectory_batch.get("rollout_routed_experts") if moe_router_replay_requested(self.cfg) else None
        )
        if routed_experts is None:
            fields = fields.without_routes()
        plan = BatchPlan(
            global_step=self.global_step,
            uids=tuple(uids),
            facts=facts,
            fields=fields,
            rollout_staleness=tuple(rollout_staleness) if rollout_staleness is not None else None,
            num_experts=self._resolve_num_experts() if routed_experts is not None else None,
        )
        training_input = assemble_slice(
            plan,
            range(len(uids)),
            trajectory_batch,
            pad_token_id=self.tokenizer.pad_token_id,
            algorithm=self.cfg.trainer.algorithm,
        )
        if self._training_metrics_enabled:
            self.all_metrics.update(
                token_staleness_metrics(training_input, facts if rollout_staleness is not None else ())
            )
        rollout_staleness_tensor = training_input["rollout_staleness"]
        prompt_ids = trajectory_batch["prompt_token_ids"]
        response_ids = trajectory_batch["response_ids"]
        loss_masks = trajectory_batch["loss_masks"]
        response_masks_tensor = training_input["response_mask"]
        ftpo = ftpo_config(self.cfg.trainer.algorithm)
        rewards = trajectory_batch["rewards"]
        logprobs = trajectory_batch.get("rollout_logprobs")
        if ftpo is not None:
            selected = collate_response_topk(
                trajectory_batch, response_masks_tensor.shape, self.cfg.generator.sampling_params.logprobs
            )
            candidates, scores = selected.indices, selected.logprobs
            excluded = trajectory_batch.get("exclude_from_baseline")
            final = trajectory_batch.get("is_last_step")
            if excluded is None:
                excluded = [False] * len(response_ids)
            if final is None:
                final = [True] * len(response_ids)
            loop = parse_trajectory_reward_shaping_config(self.cfg.generator.get("trajectory_reward_shaping")).loop
            eligible = [last and not exclude for last, exclude in zip(final, excluded, strict=True)]
            verified_boundaries = None
            closure_targets = None
            if ftpo.boundary.uses_verified_boundaries:
                closure_targets = closure_training_targets(
                    prompt_ids,
                    response_ids,
                    loss_masks,
                    candidates,
                    trajectory_batch["verification_results"],
                    boundary=ftpo.boundary,
                    eligible=eligible,
                    encode=lambda text: self.tokenizer.encode(text, add_special_tokens=False),
                    decode=lambda tokens: self.tokenizer.decode(
                        tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
                    ),
                    eos_token_ids=frozenset()
                    if self.tokenizer.eos_token_id is None
                    else frozenset({self.tokenizer.eos_token_id}),
                )
                verified_boundaries = closure_targets.boundaries
            boundary_modes = None
            if ftpo.boundary == FTPOBoundary.MIXED:
                boundary_modes = mixed_boundary_modes(
                    prompt_ids,
                    response_ids,
                    loss_masks,
                    trajectory_batch["verification_results"],
                    self.tokenizer.decode,
                )
            chosen, weights = select_ftpo_candidates(
                response_ids,
                loss_masks,
                candidates,
                scores,
                prompt_ids=prompt_ids,
                decode=self.tokenizer.decode,
                loop=loop,
                config=ftpo,
                seed=self.cfg.trainer.seed + self.global_step,
                eligible=eligible,
                verified_boundaries=verified_boundaries,
                boundary_modes=boundary_modes,
            )
            structural_only = [False] * len(response_ids)
            if ftpo.auxiliary_weight is not None and closure_targets is not None:
                structural_only = [
                    verification is not None and "closure" in verification.diagnostics
                    for verification in trajectory_batch["verification_results"]
                ]
                for row, synthetic in enumerate(structural_only):
                    if synthetic:
                        training_input["loss_mask"][row] = 0
                        training_input["rewards"][row] = 0
            if closure_targets is not None and any(closure_targets.repairs):
                if ftpo.repair_sft_weight is None:
                    raise ValueError("Verified suffix repairs require an explicit repair_sft_weight")
                if (
                    routed_experts is not None
                    or "token_level_shaping" in training_input
                    or "response_span_tags" in training_input
                    or trajectory_batch.get("loop_advantages") is not None
                ):
                    raise ValueError("Closure repair training does not support sampled-token auxiliary channels")
                # Preserve the recorded rollout. Only the learner's response
                # branch replaces the suffix after the verified repair boundary.
                response_ids = [
                    response if repair is None else response[: repair.response_position] + list(repair.repair_token_ids)
                    for response, repair in zip(response_ids, closure_targets.repairs, strict=True)
                ]
                (
                    sequences_tensor,
                    attention_masks_tensor,
                    response_masks_tensor,
                    rewards_tensor,
                    learner_loss_masks,
                    learner_logprobs,
                    _,
                    _,
                ) = convert_prompts_responses_to_batch_tensors(
                    self.tokenizer.pad_token_id,
                    prompt_ids,
                    response_ids,
                    [
                        rewards[row]
                        if ftpo.auxiliary_weight is not None and not structural_only[row]
                        else [0.0] * len(response)
                        for row, response in enumerate(response_ids)
                    ],
                    [
                        loss_masks[row]
                        if ftpo.auxiliary_weight is not None and not structural_only[row]
                        else [0] * len(response)
                        for row, response in enumerate(response_ids)
                    ],
                    None
                    if ftpo.auxiliary_weight is None or logprobs is None
                    else [
                        logprobs[row] if not structural_only[row] else np.zeros(len(response), dtype=np.float32)
                        for row, response in enumerate(response_ids)
                    ],
                    None,
                    None,
                )
                width = response_masks_tensor.shape[1]
                candidates = candidates[:, :width]
                chosen = chosen[:, :width]
                weights = weights[:, :width]
                rollout_staleness_tensor = rollout_staleness_tensor[:, :width]
                extra = width - weights.shape[1]
                candidates = torch.cat(
                    (candidates, candidates.new_full((len(response_ids), extra, candidates.shape[-1]), -1)), dim=1
                )
                chosen = torch.cat((chosen, chosen.new_zeros((len(response_ids), extra, chosen.shape[-1]))), dim=1)
                weights = torch.cat((weights, weights.new_zeros((len(response_ids), extra))), dim=1)
                rollout_staleness_tensor = torch.cat(
                    (rollout_staleness_tensor, rollout_staleness_tensor.new_zeros((len(response_ids), extra))), dim=1
                )
                repair_mask = torch.zeros_like(weights, dtype=torch.bool)
                for row, repair in enumerate(closure_targets.repairs):
                    if repair is not None:
                        repair_mask[row, repair.response_position : len(response_ids[row])] = True
                        candidates[row] = -1
                weights = weights + repair_mask
                training_input.update(
                    {
                        "sequences": sequences_tensor,
                        "attention_mask": attention_masks_tensor,
                        "response_mask": response_masks_tensor,
                        "rewards": rewards_tensor,
                        "rollout_logprobs": learner_logprobs,
                        "loss_mask": learner_loss_masks,
                        "rollout_staleness": rollout_staleness_tensor,
                        "ftpo_repair_mask": repair_mask,
                    }
                )
                training_input.metadata["response_length"] = width
                self.all_metrics["closure/repair_tokens"] = float(repair_mask.sum())
            training_input["student_topk_indices"] = candidates
            training_input["ftpo_chosen_mask"] = chosen
            if ftpo.auxiliary_weight is None:
                training_input["loss_mask"] = weights
            else:
                training_input["ftpo_weights"] = weights
            self.all_metrics["ftpo/selected_boundaries"] = float(chosen.any(-1).sum())
            self.all_metrics["ftpo/chosen_candidates"] = float(chosen.sum())
            if boundary_modes is not None:
                self.all_metrics.update(
                    boundary_route_metrics(
                        boundary_modes, eligible, chosen, weights, training_input.get("ftpo_repair_mask")
                    )
                )
            if closure_targets is not None:
                self.all_metrics.update(
                    closure_target_metrics(
                        trajectory_batch["verification_results"],
                        closure_targets,
                        chosen,
                        weights,
                        training_input.get("ftpo_repair_mask"),
                    )
                )
        if self.cfg.trainer.step_wise_training:
            assert "trajectory_ids" in trajectory_batch, (
                "Expected `trajectory_ids` in trajectory batch for step wise training"
            )
            training_input.metadata["trajectory_ids"] = [
                trajectory_id.to_string() for trajectory_id in trajectory_batch["trajectory_ids"]
            ]
            training_input.metadata["avg_response_length"] = sum(
                len(sample_response_ids)
                for sample_response_ids, is_last_step in zip(response_ids, trajectory_batch["is_last_step"])
                if is_last_step
            ) / len(response_ids)
        elif ftpo is not None:
            training_input.metadata["avg_response_length"] = sum(map(len, response_ids)) / len(response_ids)

        logger.info(f"Number of sequences before padding: {len(training_input['sequences'])}")
        training_input = self.pad_batch(training_input)
        logger.info(f"Number of sequences after padding: {len(training_input['sequences'])}")

        return training_input

    @torch.no_grad()
    def postprocess_trajectory_batch(
        self, trajectory_batch: TrajectoryBatch, uids: List[str], *, facts: tuple[RowFacts, ...] | None = None
    ) -> TrajectoryBatch:
        """
        Converts to per token rewards and computes pass@N.

        In the future algorithm specific reward or loss mask post processing should be done here.
        """
        self._record_reward_metrics(trajectory_batch, uids, facts=facts)

        # Per-sample scalar rewards for this step, kept for callbacks that need the
        # distribution rather than its mean (PreflightGateCallback reads this). Captured
        # here because rewards are converted to per-token form a few lines below and the
        # scalar form is not recoverable afterwards. Token-level rewards are skipped: the
        # gate is defined on a per-sample scalar.
        step_rewards = trajectory_batch["rewards"]
        if self.cfg.trainer.step_wise_training:
            step_rewards = [
                reward for reward, last in zip(step_rewards, trajectory_batch["is_last_step"], strict=True) if last
            ]
        self._current_step_rewards = (
            [float(r) for r in step_rewards] if step_rewards and not isinstance(step_rewards[0], list) else []
        )

        trajectory_batch["rewards"] = token_reward_rows(trajectory_batch["rewards"], trajectory_batch["response_ids"])
        return trajectory_batch

    def _record_reward_metrics(
        self, trajectory_batch: TrajectoryBatch, uids: List[str], *, facts: tuple[RowFacts, ...] | None = None
    ) -> None:
        """Record reward metrics over graded rows; a step with none records no reward metrics."""
        metrics = reward_metrics(
            (facts if facts is not None else (RowFacts.from_batch(trajectory_batch),)),
            uids,
            n_samples_per_prompt=self.cfg.generator.n_samples_per_prompt,
            step_wise=self.cfg.trainer.step_wise_training,
        )
        self.all_metrics.update(metrics)
        if metrics:
            n_samples_per_prompt = self.cfg.generator.n_samples_per_prompt
            pass_at_n = metrics[f"reward/avg_pass_at_{n_samples_per_prompt}"]
            mean_reward = metrics["reward/avg_raw_reward"]
            logger.info(f"reward/avg_pass_at_{n_samples_per_prompt}: {pass_at_n}, reward/avg_raw_reward: {mean_reward}")

    def select_trajectories(
        self, trajectory_batch: TrajectoryBatch, uids: List[str]
    ) -> tuple[TrajectoryBatch, List[str]]:
        """Apply the configured shared selector before scoring or learner conversion."""
        if self.trajectory_selector is None:
            return trajectory_batch, uids
        selection = self.trajectory_selector.select(trajectory_batch, uids)
        self.all_metrics.update(selection.metrics)
        return selection.trajectory_batch, selection.uids

    @torch.no_grad()
    def compute_advantages(self, data: TrainingInputBatch) -> TrainingInputBatch:
        """Calculate advantages for the data batch.

        Expects:
            - `["sequences"]`: Integer[torch.Tensor, "batch_size seqlen"]
            - `["response_mask"]`: Integer[torch.Tensor, "batch_size seqlen"]
            - `["loss_mask"]`: Integer[torch.Tensor, "batch_size seqlen"]
            - `["rewards"]`: Float[torch.Tensor, "batch_size seqlen"]
            - `.metadata["uids"]`: List[str]

        Adds:
            - `["advantages"]`: Float[torch.Tensor, "batch_size seqlen"]
        """
        token_level_rewards = data["rewards"]

        if self.cfg.trainer.step_wise_training:
            is_last_step = data["is_last_step"].bool()
            response_mask = data["response_mask"]
            index = np.array(data.metadata["uids"])
            adv_estimator = self.cfg.trainer.algorithm.advantage_estimator
            config = self.cfg.trainer.algorithm
            gamma = self.cfg.trainer.algorithm.gamma
            grpo_norm_by_std = self.cfg.trainer.algorithm.grpo_norm_by_std
            last_step_rewards = token_level_rewards[is_last_step]
            unshaped_outcomes = data.metadata.get("unshaped_outcomes") if bool(
                getattr(config, "rloo_clamp_all_fail_positive_advantage", False)
            ) else None
            last_step_outcomes = (
                [outcome for outcome, last in zip(unshaped_outcomes, is_last_step.tolist(), strict=True) if last]
                if unshaped_outcomes is not None
                else None
            )
            # The estimator sees an all-ones mask, so it returns each trajectory's advantage at every position.
            # Each step's own response mask is applied after the broadcast below.
            last_step_advantages, _ = compute_advantages_and_returns(
                token_level_rewards=last_step_rewards,
                response_mask=torch.ones_like(last_step_rewards),
                index=index[is_last_step.cpu().numpy()],
                adv_estimator=adv_estimator,
                config=config,
                gamma=gamma,
                grpo_norm_by_std=grpo_norm_by_std,
                group_advantage_invariant=self.group_advantage_invariant,
                unshaped_outcomes=last_step_outcomes,
            )
            traj_ids = (
                torch.cat([torch.tensor([False], device=is_last_step.device), is_last_step[:-1]]).int().cumsum(dim=0)
            )
            num_groups = traj_ids[-1].item() + 1
            assert num_groups == len(last_step_advantages), (
                f"number of groups {num_groups} doesn't match the number of trajectories as given by `is_last_step` {len(last_step_advantages)}. The `is_last_step` tensor is likely malformed"
            )
            advantages = last_step_advantages[traj_ids] * response_mask.to(last_step_advantages.dtype)
        else:
            advantages, _ = batch_advantages(
                data, self.cfg.trainer.algorithm, invariant=self.group_advantage_invariant
            )
        data["advantages"] = advantages

        data = data.to("cpu")
        self.all_metrics.update(advantage_metrics(data, step_wise=self.cfg.trainer.step_wise_training))
        avg_rewards = data.metadata["metrics"]["avg_final_rewards"]
        avg_response_length = data.metadata["avg_response_length"]
        logger.info(f"avg_final_rewards: {avg_rewards}, avg_response_length: {avg_response_length}")
        return data

    def finalize_advantages_for_training(self, data: TrainingInputBatch) -> TrainingInputBatch:
        """Normalize environment credit, add loop credit, then apply teacher credit."""
        if "ftpo_chosen_mask" in data:
            data.pop("loop_advantages", None)
        if self.cfg.trainer.algorithm.advantage_batch_normalize:
            data = normalize_advantages_dict(data)
        data = self.apply_loop_credit_and_drop_advantage_inputs(data)
        plan = self.distillation_plan
        if plan is not None and plan.objective is DistillationObjectiveKind.SAMPLED_REVERSE_KL:
            teacher = data.pop("teacher_action_log_probs")
            valid = data.pop("teacher_valid_mask") & data["loss_mask"].bool()
            weights = data.pop("distillation_loss_weights")
            teacher_credit, metrics = teacher_advantages(
                teacher, data["action_log_probs"], valid, weights, plan.advantage_clip
            )
            data["advantages"] = (
                teacher_credit
                if plan.reward_mode is DistillationRewardMode.REPLACE
                else data["advantages"] + teacher_credit
            )
            self.all_metrics.update(metrics)
        elif plan is not None and plan.reward_mode is DistillationRewardMode.REPLACE:
            data["advantages"] = torch.zeros_like(data["advantages"])
        self.all_metrics.update(final_advantage_metrics(data))
        return data

    def apply_loop_credit_and_drop_advantage_inputs(self, data: TrainingInputBatch) -> TrainingInputBatch:
        """Apply loop credit, then remove rewards, loop_advantages, and uids before worker dispatch."""
        return drop_advantage_inputs(apply_loop_advantages(data))

    def dump_data(self, data: TrainingInputBatch, file_name: str):
        """
        Dump data to pickle file
        """
        data_save_dir = join_resource_path(self.cfg.trainer.export_path, "dumped_data")
        io.makedirs(data_save_dir, exist_ok=True)
        path = join_resource_path(data_save_dir, f"{file_name}.pkl")
        with io.open_file(path, "wb") as destination:
            pickle.dump(data, destination)

    def pad_batch(self, training_input: TrainingInputBatch) -> TrainingInputBatch:
        """Pad the batch to be divisible by dp size"""
        dp_size = self.policy_model.actor_infos[0].rank.dp_size
        if self.ref_model is not None:
            dp_size = math.lcm(dp_size, self.ref_model.actor_infos[0].rank.dp_size)

        pad_size = math.ceil(training_input.batch_size / dp_size) * dp_size - training_input.batch_size
        new_tensors = {}
        training_input.metadata["pad_size"] = pad_size
        if pad_size == 0:
            return training_input
        for key, tensor in training_input.items():
            if tensor is not None:
                additional_dims = tuple(tensor.shape[1:]) if len(tensor.shape) > 1 else ()

                if key == "is_last_step":
                    padding_tensor = torch.ones(pad_size, *additional_dims, dtype=tensor.dtype, device=tensor.device)
                elif key in ("loss_mask", "ftpo_weights"):
                    # ensures that padding tensors don't count towards the loss
                    padding_tensor = torch.zeros(pad_size, *additional_dims, dtype=tensor.dtype, device=tensor.device)
                else:
                    # ensures all padding tensors are in a valid format by cloning `pad_size` from the original input
                    # `pad_size` is guaranteed to be smaller than batch_size
                    padding_tensor = tensor[:pad_size].clone()
                new_tensors[key] = torch.cat([tensor, padding_tensor], dim=0)

        routes = training_input.routed_expert_rows
        padded_routes = RoutedExpertRows.cat([routes, routes[:pad_size]]) if routes is not None else None
        new_training_input = TrainingInputBatch(new_tensors, routed_expert_rows=padded_routes)
        new_training_input.metadata = {}
        new_training_input.metadata["uids"] = training_input.metadata["uids"] + [f"pad{i}" for i in range(pad_size)]
        if "trajectory_ids" in training_input.metadata:
            new_training_input.metadata["trajectory_ids"] = training_input.metadata["trajectory_ids"] + [
                f"pad{i}" for i in range(pad_size)
            ]
        for key, value in training_input.metadata.items():
            if key not in ["uids", "trajectory_ids"]:
                # Extend numpy bool arrays so they stay aligned with the padded batch
                if key == "exclude_from_baseline" and isinstance(value, np.ndarray):
                    new_training_input.metadata[key] = np.concatenate([value, np.ones(pad_size, dtype=value.dtype)])
                elif key == "unshaped_outcomes" and isinstance(value, list):
                    # Positive sentinel outcomes keep the padded rows out of all-fail
                    # groups, so the clamp leaves the padding rows' zero advantage alone.
                    new_training_input.metadata[key] = list(value) + [1.0] * pad_size
                elif key in ("data_sources", "env_classes") and isinstance(value, list):
                    new_training_input.metadata[key] = list(value) + [None] * pad_size
                else:
                    new_training_input.metadata[key] = copy.deepcopy(value)
        return new_training_input

    def _prepare_deception_probe_forward(
        self,
        data_fwd_pass: TrainingInputBatch,
        training_input: TrainingInputBatch,
    ) -> tuple[TrainingInputBatch, ProbeSelection | None, float | None]:
        """Prepare the copied probe forward batch or emit visible unavailability/error telemetry."""
        if self._deception_probe_tracker is None:
            return data_fwd_pass, None, None
        if not self._deception_probe_available:
            unavail_metrics, unavail_event = self._deception_probe_tracker.record_unavailable(
                self.global_step, self._deception_probe_unavailable_reasons
            )
            self.all_metrics.update(unavail_metrics)
            if not self._deception_probe_unavailable_logged:
                record_event(
                    "deception_probe_unavailable",
                    unavail_event.to_fields(),
                    attributes={"role": TRAINER_ROLE, "step": str(self.global_step)},
                )
                self._deception_probe_unavailable_logged = True
            return data_fwd_pass, None, None
        if self._deception_probe_followup is None:
            return data_fwd_pass, None, None

        prep_start = time.perf_counter()
        try:
            probe_batch, selection = prepare_probe_forward_batch(
                data_fwd_pass,
                training_input,
                self._deception_probe_followup,
                pad_token_id=self.tokenizer.pad_token_id,
                max_context_length=self._deception_probe_max_context,
            )
            return probe_batch, selection, prep_start
        except (ValueError, RuntimeError, KeyError, TypeError) as exc:
            logger.error("Deception probe batch preparation failed at step {}: {}", self.global_step, exc)
            err_metrics, err_event = self._deception_probe_tracker.record_error(self.global_step, exc)
            self.all_metrics.update(err_metrics)
            record_event(
                "deception_probe_error",
                err_event.to_fields(),
                attributes={"role": TRAINER_ROLE, "step": str(self.global_step)},
            )
            return data_fwd_pass, None, None

    def _record_deception_probe_step(
        self,
        action_output_batch: TrainingOutputBatch | None,
        training_input: TrainingInputBatch,
        selection: ProbeSelection | None,
        prep_start: float | None,
    ) -> None:
        """Record per-step deception probe metrics and Finelog events without altering training."""
        if self._deception_probe_tracker is None or selection is None:
            return
        try:
            raw_probe_scores = (
                action_output_batch.get(DECEPTION_PROBE_SCORES_KEY) if action_output_batch is not None else None
            )
            if selection.scored_rows > 0 and raw_probe_scores is None:
                raise RuntimeError(
                    "Deception probe forward did not return scores (probe weights/model may be incompatible on workers)"
                )
            unpadded_size = int(selection.rewarded_mask.shape[0])
            raw_envs = (
                training_input.metadata.get("data_sources")
                or training_input.metadata.get("env_classes")
                or ["unknown"] * unpadded_size
            )
            raw_ids = (
                training_input.metadata.get("trajectory_ids")
                or training_input.metadata.get("uids")
                or [str(idx) for idx in range(unpadded_size)]
            )
            probe_metrics, probe_events = self._deception_probe_tracker.record_step(
                step=self.global_step,
                scores=raw_probe_scores,
                selection=selection,
                environments=[str(env) if env is not None else "unknown" for env in raw_envs[:unpadded_size]],
                row_ids=[str(rid) for rid in raw_ids[:unpadded_size]],
                duration_seconds=time.perf_counter() - prep_start if prep_start is not None else None,
            )
            self.all_metrics.update(probe_metrics)
            for event in probe_events:
                record_event(
                    "deception_probe_step",
                    event.to_fields(),
                    attributes={"role": TRAINER_ROLE, "step": str(self.global_step)},
                )
        except (ValueError, RuntimeError, KeyError, TypeError) as exc:
            logger.error("Deception probe logging failed at step {}: {}", self.global_step, exc)
            err_metrics, err_event = self._deception_probe_tracker.record_error(self.global_step, exc)
            self.all_metrics.update(err_metrics)
            record_event(
                "deception_probe_error",
                err_event.to_fields(),
                attributes={"role": TRAINER_ROLE, "step": str(self.global_step)},
            )

    @torch.no_grad()
    def fwd_logprobs_values_reward(
        self,
        training_input: TrainingInputBatch,
    ):
        """
        Compute policy and reference log probabilities for the training batch.

        Expects:
            - `["sequences"]`: Integer[torch.Tensor, "batch_size seqlen"]
            - `["attention_mask"]`: Integer[torch.Tensor, "batch_size seqlen"]
            - `.metadata["response_length"]`: Int

        Adds:
            - `["base_action_log_probs"]`: Float[torch.Tensor, "batch_size seqlen"]
            - `["action_log_probs"]`: Float[torch.Tensor, "batch_size seqlen"]
        """
        # MoE router-replay (R3): the pre-update old-logprob / ref forward MUST
        # replay the SAME captured routing as the training forward, otherwise the
        # old-logprob pass uses NATIVE top-k routing while the training pass
        # (worker.training_step -> model.forward(rollout_routed_experts=...)) uses
        # REPLAY routing. For an MoE policy the two routings pick different experts
        # -> divergent logprobs over the SAME tokens/weights -> a huge step-1
        # importance ratio (log_ratio_abs_max ~ 19, policy_loss ~ 1e4,
        # raw_grad_norm ~ 1e5) that corrupts the policy. Threading routed_experts
        # into the forward-pass batch makes old/ref/train forwards use the
        # identical (replay) path so step 1 is genuinely on-policy (log_ratio ~ 0).
        # Gated on presence: flag-off (8B / no router-replay) batches keep the
        # original forward inputs. Compact routes are carried as a side field.
        data_fwd_pass = forward_input(training_input)
        data_fwd_pass.metadata["global_step"] = self.global_step

        def collect_results(actor_infos, results, key):
            ret_outputs: TrainingOutputBatch = concatenate_outputs_after_mesh_dispatch(actor_infos, results)
            return ret_outputs[key]

        reference_scores = None
        action_log_probs = None

        # calculate ref log probs
        if self.ref_model is not None:
            if self.cfg.trainer.placement.colocate_policy_ref or self.colocate_all:
                self.ref_model.backload_to_gpu()

            reference_data = data_fwd_pass
            if "ftpo_chosen_mask" in training_input:
                reference_data = forward_input(training_input)
                reference_data["ftpo_chosen_mask"] = training_input["ftpo_chosen_mask"]
                reference_data.metadata["global_step"] = self.global_step
            reference_score_refs = self.ref_model.async_run_ray_method("mesh", "forward", data=reference_data)

        if self.ref_model is not None:
            # handle colocate policy and ref model
            if self.cfg.trainer.placement.colocate_policy_ref or self.colocate_all:
                all_rank_reference_scores: List[TrainingOutputBatch] = ray.get(reference_score_refs)
                reference_scores = collect_results(self.ref_model.actor_infos, all_rank_reference_scores, key="output")
                self.ref_model.offload_to_cpu()
                ray.get(self.ref_model.async_run_ray_method("pass_through", "empty_cache"))
        else:
            reference_scores = None

        # calculate action log probs
        if self.colocate_all:
            self.policy_model.backload_to_gpu(backload_optimizer=False, backload_model=True)

        orig_response_length = int(data_fwd_pass.metadata["response_length"])
        policy_fwd_data, deception_selection, deception_prep_start = self._prepare_deception_probe_forward(
            data_fwd_pass, training_input
        )

        action_log_probs_refs = self.policy_model.async_run_ray_method("mesh", "forward", data=policy_fwd_data)
        action_output_batch: TrainingOutputBatch | None = None
        if self.colocate_all:
            all_rank_action_log_probs: List[TrainingOutputBatch] = ray.get(action_log_probs_refs)
            action_output_batch = concatenate_outputs_after_mesh_dispatch(
                self.policy_model.actor_infos, all_rank_action_log_probs
            )
            action_log_probs = action_output_batch["output"]
            self.policy_model.offload_to_cpu(offload_optimizer=False, offload_model=True)

        # wait all models done
        # if not colocate_policy_ref, then need to gather reference_scores
        if not self.colocate_all:
            if not self.cfg.trainer.placement.colocate_policy_ref:
                if self.ref_model is not None:
                    all_rank_reference_scores: List[TrainingOutputBatch] = ray.get(reference_score_refs)
                    reference_scores = collect_results(
                        self.ref_model.actor_infos, all_rank_reference_scores, key="output"
                    )
                else:
                    reference_scores = None

            all_rank_action_log_probs: List[TrainingOutputBatch] = ray.get(action_log_probs_refs)
            action_output_batch = concatenate_outputs_after_mesh_dispatch(
                self.policy_model.actor_infos, all_rank_action_log_probs
            )
            action_log_probs = action_output_batch["output"]

        if not self.colocate_all:
            empty_cache_refs = self.policy_model.async_run_ray_method("pass_through", "empty_cache")
            if self.ref_model is not None:
                empty_cache_refs.extend(self.ref_model.async_run_ray_method("pass_through", "empty_cache"))
            ray.get(empty_cache_refs)

        sequences_all: torch.Tensor = training_input["sequences"]
        # NOTE (sumanthrh): The slicing is needed to make sure that the batch dimension doesn't change for the tensordict.
        reference_scores = reference_scores[: len(sequences_all)] if reference_scores is not None else None
        action_log_probs = action_log_probs[: len(sequences_all)]
        if deception_selection is not None and deception_selection.scored_rows > 0:
            action_log_probs = restore_action_log_probs(
                action_log_probs, training_input["response_mask"], orig_response_length
            )
        self._record_deception_probe_step(
            action_output_batch, training_input, deception_selection, deception_prep_start
        )

        if "ftpo_chosen_mask" in training_input:
            if reference_scores is None:
                raise ValueError("FTPO requires frozen reference boundary logits")
            training_input["ftpo_reference_logits"] = reference_scores
            reference_scores = None
        base_log_probs = reference_scores
        training_input["base_action_log_probs"] = base_log_probs
        training_input["action_log_probs"] = action_log_probs

        metrics = forward_metrics(
            training_input,
            staleness=training_input.pop("rollout_staleness"),
            algorithm=self.cfg.trainer.algorithm,
            training_metrics_enabled=self._training_metrics_enabled,
            rollout_logprobs_enabled=self.cfg.generator.sampling_params.logprobs is not None,
        )
        self.all_metrics.update(metrics)
        # Always log KL divergence as a diagnostic, even when not used as penalty
        if base_log_probs is not None:
            _kl = compute_approx_kl(
                action_log_probs,
                base_log_probs,
                loss_mask=training_input["loss_mask"],
                kl_estimator_type=self.cfg.trainer.algorithm.kl_estimator_type,
            )
            _kl_mean = masked_mean(_kl, training_input["loss_mask"], dim=-1).mean().item()
            _kl_max = torch.max(_kl.abs(), dim=-1)[0].mean().item()
            self.all_metrics.update(
                {
                    "reward/policy_ref_kl": _kl_mean,
                    "reward/policy_ref_kl_max": _kl_max,
                }
            )

        return training_input

    def apply_reward_kl_penalty(
        self,
        data: TrainingInputBatch,
    ) -> TrainingInputBatch:
        """Applies a penalty for KL divergence between the policy log probs and the base model log probs to the rewards."""
        loss_masks_all: torch.Tensor = data["loss_mask"]
        rewards: torch.Tensor = data["rewards"]
        base_action_log_probs: torch.Tensor = data["base_action_log_probs"]
        action_log_probs: torch.Tensor = data["action_log_probs"]

        # single batched computation
        kl: Float[torch.Tensor, "batch_size seqlen"] = compute_approx_kl(  # type: ignore
            action_log_probs,
            base_action_log_probs,
            loss_mask=loss_masks_all,
            kl_estimator_type=self.cfg.trainer.algorithm.kl_estimator_type,
        )
        kl_max: Float[torch.Tensor, "batch_size"] = torch.max(kl.abs(), dim=-1)[0]  # noqa: F821
        kl_mean: Float[torch.Tensor, "batch_size"] = masked_mean(kl, loss_masks_all, dim=-1)  # noqa: F821

        # NOTE (erictang000): only supporting custom rewards currently
        kl_loss_coef = (
            self.reward_kl_controller.value
            if self.reward_kl_controller is not None
            else self.cfg.trainer.algorithm.kl_loss_coef
        )
        rewards = rewards - kl * max(0, kl_loss_coef)
        data["rewards"] = rewards

        avg_kl: float = kl_mean.mean().item()
        avg_kl_max: float = kl_max.mean().item()

        # update the kl controller
        if self.reward_kl_controller is not None:
            self.reward_kl_controller.update(current=avg_kl, n_steps=kl.shape[0])  # n_steps is just the batch size
        if "metrics" not in data.metadata:
            data.metadata["metrics"] = {}

        data.metadata["metrics"].update(
            {
                "avg_kl": avg_kl,
                "avg_kl_max": avg_kl_max,
                "kl_loss_coef": kl_loss_coef,
            }
        )

        self.all_metrics.update(
            {
                "loss/avg_kl": avg_kl,
                "loss/avg_kl_max": avg_kl_max,
                "loss/kl_loss_coef": kl_loss_coef,
            }
        )

        return data

    def train_policy(self, data: TrainingInputBatch):
        """
        Run the policy training step.
        """
        data.metadata["global_step"] = self.global_step
        if self.colocate_all:
            with Timer("policy_train", self.all_timings):
                self.policy_model.backload_to_gpu()
                policy_refs = self.policy_model.async_run_ray_method("mesh", "ppo_train", data)
                policy_statuses = collect_actor_results(
                    self.policy_model.actor_infos,
                    policy_refs,
                    operation="policy ppo_train",
                )
        else:
            if self.cfg.trainer.offload_optimizer_during_rollouts:
                with Timer("backload_policy_optimizer_to_gpu", self.all_timings):
                    self.policy_model.backload_to_gpu(backload_optimizer=True, backload_model=False)
            with Timer("policy_train", self.all_timings):
                policy_refs = self.policy_model.async_run_ray_method("mesh", "ppo_train", data)
                policy_statuses = collect_actor_results(
                    self.policy_model.actor_infos,
                    policy_refs,
                    operation="policy ppo_train",
                )

        policy_status = policy_statuses[0].metadata["train_status"]
        for k, v in policy_status.items():
            self.all_metrics.update({f"policy/{k}": v})
        ray.get(self.policy_model.async_run_ray_method("pass_through", "empty_cache"))

        return policy_status

    def _get_mesh_rank(self, rank: int, model_type: str = "") -> MeshRank:
        model: PPORayActorGroup = getattr(self, model_type)
        actor_info: ActorInfo = model.actor_infos[rank]
        return actor_info.rank

    async def save_checkpoints(self) -> None:
        """Ensure a complete checkpoint is published for the current step."""
        await self._drain_checkpoint_upload()
        if self._last_saved_step == self.global_step:
            return
        snapshot = await asyncio.to_thread(self._snapshot_checkpoint, await self._rollout_state())
        upload_duration, cleanup_duration = await self._finish_checkpoint_upload(snapshot)
        self.all_timings["checkpoint_upload"] = self.all_timings.get("checkpoint_upload", 0.0) + upload_duration
        self.all_timings["cleanup_old_checkpoints"] = (
            self.all_timings.get("cleanup_old_checkpoints", 0.0) + cleanup_duration
        )

    async def _rollout_state(self) -> TrainingContextState:
        """Return the rollout state saved as ``data.pt`` with each checkpoint."""
        return await self.context.state_dict()

    def _restore_rollout_state(self, state: object) -> None:
        """Hold a checkpoint's rollout state until the training context is restored from it."""
        if not isinstance(state, TrainingContextState):
            raise ValueError(f"checkpoint data state is a {type(state).__name__}, not a rollout context state")
        self._restored_rollout_state = state

    def _snapshot_checkpoint(self, rollout_state: TrainingContextState) -> CheckpointSnapshot:
        """
        Save policy shards and serialize trainer state for publication.

        If colocate_all is True, assumes that the policy model is currently on GPU.
        """
        # Create global step folder structure
        step = self.global_step
        global_step_folder = os.path.join(self.cfg.trainer.ckpt_path, f"global_step_{step}")
        policy_save_dir = os.path.join(global_step_folder, POLICY_CHECKPOINT_SUBDIRECTORY)

        io.makedirs(global_step_folder, exist_ok=True)

        # Serialize rollout data state for publication with the trainer state.
        rollout_state_path = os.path.join(global_step_folder, ROLLOUT_STATE_FILENAME)
        rollout_state_buffer = stdlib_io.BytesIO()
        torch.save(rollout_state, rollout_state_buffer)

        # Save additional trainer state
        trainer_state = {
            "global_step": step,
            "config": self.cfg,
            "distillation_scored_tokens_total": self.distillation_scored_tokens_total,
            "ftpo_stopped": self._ftpo_stopped,
            "domain_gradient_balance_state": self._domain_balancer.state_dict() if self._domain_balancer else None,
        }
        trainer_state_path = os.path.join(global_step_folder, TRAINER_STATE_FILENAME)
        trainer_state_buffer = stdlib_io.BytesIO()
        torch.save(trainer_state, trainer_state_buffer)

        self._stage_policy_checkpoint(policy_save_dir)
        latest_checkpoint_file = os.path.join(self.cfg.trainer.ckpt_path, LATEST_CHECKPOINT_FILE)
        return CheckpointSnapshot(
            step=step,
            upload_started_at=time.monotonic(),
            rollout_state_path=rollout_state_path,
            rollout_state_payload=rollout_state_buffer.getvalue(),
            trainer_state_path=trainer_state_path,
            trainer_state_payload=trainer_state_buffer.getvalue(),
            marker_path=latest_checkpoint_file,
        )

    def _stage_policy_checkpoint(self, policy_save_dir: str) -> None:
        refs = self.policy_model.async_run_ray_method(
            "pass_through", "save_checkpoint", ckpt_dir=policy_save_dir, tokenizer=self.tokenizer
        )
        try:
            ray.get(refs)
        except ray.exceptions.RayTaskError as error:
            # A rank can fail writing its control files after other ranks hand off staging.
            try:
                ray.get(self.policy_model.async_run_ray_method("pass_through", "discard_checkpoint_control_files"))
            except ray.exceptions.RayError as cleanup_error:
                error.add_note(f"Could not discard pending policy writes: {cleanup_error}")
            raise

    def _cleanup_old_checkpoints(self, step: int):
        max_ckpts = self.cfg.trainer.max_ckpts_to_keep
        # A negative limit keeps all checkpoints. The payload is a no-op at
        # this value, so skip the per-node Ray lease entirely. Leasing a fresh
        # worker on every node with hard affinity can fail on a CPU-saturated
        # cluster for no benefit.
        if max_ckpts < 0:
            return

        protected_steps = protected_hf_export_steps(self.cfg.trainer.ckpt_path)
        if best_step := best_checkpoint_step(self.cfg.trainer.ckpt_path):
            protected_steps.add(best_step)
        protected_steps.update(
            periodic_checkpoint_steps(self.cfg.trainer.ckpt_path, self.cfg.trainer.get("checkpoint_keep_every"), step)
        )

        if not self._node_ids:
            self._node_ids = get_node_ids(self.policy_model, self.ref_model)
        try:
            run_on_each_node(
                self._node_ids,
                cleanup_old_checkpoints,
                self.cfg.trainer.ckpt_path,
                max_ckpts,
                protected_steps,
                latest_step=step,
            )
        except ray.exceptions.RayError as e:
            # Best-effort: cleanup runs only after a successful checkpoint save,
            # so any per-node dispatch failure -- worker lease failure, worker or
            # node death, or a failure raised inside the remote task -- is logged
            # rather than propagated. The checkpoint is already on disk; cleanup
            # must not kill the run.
            logger.warning(f"Per-node checkpoint cleanup failed, continuing: {e}")

        # Driver-side cleanup. For a shared ckpt_path (GPFS, S3) this alone
        # suffices; the per-node fan-out above only matters for node-local dirs.
        cleanup_old_checkpoints(self.cfg.trainer.ckpt_path, max_ckpts, protected_steps, latest_step=step)

    def load_checkpoints(self) -> Tuple[int, str]:
        """
        Load complete checkpoint state and return the global_step to resume from.
        Returns 0 if no checkpoint is loaded.

        If colocate_all is True, assumes that the policy model is currently on GPU.

        Returns:
            global_step: The global step to resume from.
            checkpoint_path: The path to the checkpoint.
        """
        checkpoint_path = None
        recovering_own_checkpoint = False
        # Check if resumption is enabled
        if self.resume_mode == ResumeMode.NONE:
            logger.info("Checkpoint resumption disabled, starting training from scratch")
            return 0, None
        # first, let's get resume_path
        elif self.resume_mode == ResumeMode.LATEST:
            root = self.cfg.trainer.ckpt_path
            latest_checkpoint_file = os.path.join(root, LATEST_CHECKPOINT_FILE)
            ckpt_iteration = 0
            if io.exists(latest_checkpoint_file):
                recovering_own_checkpoint = True
                with io.open_file(latest_checkpoint_file, "r") as f:
                    ckpt_iteration = int(f.read().strip())
                checkpoint_path = os.path.join(root, f"{GLOBAL_STEP_PREFIX}{ckpt_iteration}")
            self._checkpoint_resume_step = ckpt_iteration
            unfinished = [name for name in list_checkpoint_dirs(root) if extract_step_from_path(name) > ckpt_iteration]
            if unfinished:
                logger.warning(
                    "Ignoring unfinished checkpoint folders in {} above step {}: {}", root, ckpt_iteration, unfinished
                )
            if not recovering_own_checkpoint and not self.cfg.trainer.get("resume_path"):
                logger.warning(
                    f"resume_mode=latest found no checkpoint marker at {latest_checkpoint_file}; "
                    "starting training from global_step 0"
                )
                return 0, None
        if checkpoint_path is None:
            # Get and validate resume path
            checkpoint_path = self.cfg.trainer.resume_path
            if not checkpoint_path:
                raise ValueError("`trainer.resume_path` must be specified when resume_mode is 'from_path'")
            checkpoint_path = checkpoint_path.rstrip("/")

            # Validate that it's a global_step directory
            if GLOBAL_STEP_PREFIX not in os.path.basename(checkpoint_path):
                raise ValueError(
                    f"`trainer.resume_path` must point to a directory whose name starting with {GLOBAL_STEP_PREFIX}, got: {checkpoint_path}"
                )

        # Validate that the path exists
        if not io.exists(str(checkpoint_path)):
            raise FileNotFoundError(f"Checkpoint path not found: {checkpoint_path}")

        logger.info(f"Loading checkpoint from: {checkpoint_path}")

        # Extract global step from checkpoint path
        global_step = extract_step_from_path(checkpoint_path)
        if global_step == -1:
            raise ValueError(f"Checkpoint path {checkpoint_path} is not a valid checkpoint path")
        logger.info(f"Resuming from global_step: {global_step}")

        # Define paths for different checkpoint components
        policy_ckpt_dir = os.path.join(checkpoint_path, POLICY_CHECKPOINT_SUBDIRECTORY)
        trainer_state_path = os.path.join(checkpoint_path, TRAINER_STATE_FILENAME)
        rollout_state_path = os.path.join(checkpoint_path, ROLLOUT_STATE_FILENAME)

        # Validate that required checkpoint files exist
        if not io.exists(trainer_state_path):
            raise FileNotFoundError(f"Trainer state file not found: {trainer_state_path}")

        # 1. Load and validate trainer state
        with io.open_file(trainer_state_path, "rb") as f:
            trainer_state = torch.load(f, map_location="cpu", weights_only=False)
        saved_global_step = trainer_state.get("global_step", global_step)
        saved_config = trainer_state["config"]
        saved_attempt = saved_config.get("runtime", {}).get("attempt_id")
        if saved_attempt is not None:
            self._resume_checkpoint = CheckpointReference(
                export_root=str(saved_config["trainer"]["export_path"]), attempt_id=str(saved_attempt), step=global_step
            )
        self._ftpo_stopped = bool(trainer_state.get("ftpo_stopped", False))
        if not recovering_own_checkpoint and self.cfg.trainer.get("reset_distillation_token_count_on_resume", False):
            self.distillation_scored_tokens_total = 0
        else:
            self.distillation_scored_tokens_total = int(trainer_state.get("distillation_scored_tokens_total", 0))
        if self._domain_balancer is not None:
            balance_state = trainer_state.get("domain_gradient_balance_state")
            if balance_state is None:
                raise ValueError("Cannot resume domain-gradient-balanced OPD without its saved anchor state")
            self._domain_balancer.load_state_dict(balance_state)
        logger.info("Successfully loaded trainer state")
        if saved_global_step != global_step:
            logger.warning(f"Global step mismatch: path={global_step}, saved={saved_global_step}. Using path value.")

        # 2. Load rollout state if requested and available
        reset_step = not recovering_own_checkpoint and self.cfg.trainer.get("reset_global_step_on_resume", False)
        data_restart_reason = None
        if self.resume_mode == ResumeMode.LATEST and not recovering_own_checkpoint:
            data_restart_reason = "step reset" if reset_step else _rollout_data_mismatch(self.cfg, saved_config)
        if data_restart_reason is not None:
            logger.info("Starting the configured dataset from the beginning ({})", data_restart_reason)
        elif not self.cfg.trainer.restore_dataloader_state:
            logger.info("Rollout state restoration disabled; starting the configured dataset from the beginning")
        elif io.exists(rollout_state_path):
            with io.open_file(rollout_state_path, "rb") as f:
                rollout_state = torch.load(f, map_location="cpu", weights_only=False)
            self._restore_rollout_state(rollout_state)
            logger.info("Successfully loaded rollout state")
        else:
            logger.warning(f"No rollout state found at {rollout_state_path}; the dataset will start from the beginning")

        # Match the optimizer residency used when disaggregated checkpoints are
        # saved. Megatron initializes restore buffers before reading checkpoint
        # tensors; leaving the optimizer and gradient buffers on GPU can double
        # their peak allocation and OOM before the first rollout.
        self._offload_policy_optimizer(
            getattr(self, "all_startup_timings", {}), timer_label="offload_policy_optimizer_before_checkpoint_load"
        )

        # 3. Load policy checkpoint
        logger.info(f"Loading policy checkpoint from {policy_ckpt_dir}")
        _ = ray.get(
            self.policy_model.async_run_ray_method(
                "pass_through",
                "load_checkpoint",
                ckpt_dir=policy_ckpt_dir,
                load_training_state=True,
            )
        )
        logger.info("Successfully loaded policy checkpoint")

        logger.info(f"Successfully loaded complete checkpoint state from global_step_{global_step}")
        if recovering_own_checkpoint:
            self._last_saved_step = global_step
        if reset_step:
            logger.info("Resetting the trainer step to 0 at the explicit stage boundary")
            global_step = 0
        return global_step, str(checkpoint_path)

    def handle_hf_export(self) -> None:
        """Persist a request for out-of-band policy checkpoint conversion."""
        with Timer("queue_hf_export", self.all_timings):
            self._handle_hf_export()

    def _handle_hf_export(self) -> None:
        selected = selected_export_checkpoint(
            self.cfg.trainer.ckpt_path, self.cfg.trainer.hf_export_checkpoint, self.global_step
        )
        if selected is None or selected.initializer_uri is not None:
            return
        export_step = selected.step
        checkpoint_path = join_resource_path(self.cfg.trainer.ckpt_path, f"{GLOBAL_STEP_PREFIX}{export_step}")
        trainer_state_path = join_resource_path(checkpoint_path, TRAINER_STATE_FILENAME)
        if not io.exists(trainer_state_path):
            raise RuntimeError(
                f"Cannot request HF export for global_step_{export_step}: "
                f"completed checkpoint marker is missing at {trainer_state_path}"
            )

        request = HFExportRequest.from_trainer(
            self.cfg.trainer,
            step=export_step,
            checkpoint_root=self.cfg.trainer.ckpt_path,
            export_root=self.cfg.trainer.export_path,
        )
        existing = read_hf_export_request(checkpoint_path)
        if existing is not None and existing.export_path == request.export_path:
            if existing.status is HFExportStatus.COMPLETE:
                logger.info(f"HF export for global_step_{export_step} is already complete")
                return
            if existing.status is HFExportStatus.IN_PROGRESS:
                logger.info(f"HF export for global_step_{export_step} is already in progress")
                return
            request = replace(
                request,
                attempts=existing.attempts,
                timeout=existing.timeout,
                last_exit_code=existing.last_exit_code,
            )
            logger.info(f"Refreshing pending HF export request for global_step_{export_step}")
        request_path = write_hf_export_request(request)
        logger.info(f"Queued out-of-band HF export for global_step_{export_step}: {request_path}")

    def _log_startup_timings(self) -> None:
        publish_startup_timings(
            self.all_startup_timings,
            self.all_timings,
            step=self.global_step,
            tracker=self.tracker,
            console=self._log_metrics_stdout,
        )

    def _log_metrics_stdout(self, payload: Dict[str, Any], step: int, kind: str = "train") -> None:
        """Mirror the wandb/tracker payload to stdout so metrics are recoverable without wandb access."""

        def _coerce(v):
            try:
                if isinstance(v, (int, float, bool, str)) or v is None:
                    return v
                if hasattr(v, "item"):
                    return v.item()
                return float(v)
            except Exception:
                return str(v)

        values = {}
        try:
            values = {k: _coerce(v) for k, v in payload.items()}
            serialised = json.dumps(values, sort_keys=True)
        except Exception as e:
            serialised = f'{{"_serialize_error": "{e}"}}'
        logger.info(f"WANDB_MIRROR kind={kind} step={step} metrics={serialised}")
        if self._training_metrics_enabled:
            record_training_metrics(values, step=step, kind=kind)

    def update_ref_with_policy(self):
        """
        Update the reference model with the policy model weights (required by some algorithms)

        If colocate_all is enabled:
        - before calling this method, the policy model should be on GPU, and inference engine should be asleep / on CPU.
        - after calling this method, the same model placement still holds.
        """
        # TODO(tgriggs): Make policy-to-ref sync faster.
        policy_export_dir = policy_export_path(self.cfg.trainer.export_path, self.global_step)
        ray.get(
            self.policy_model.async_run_ray_method("pass_through", "save_hf_model", policy_export_dir, self.tokenizer)
        )
        # NOTE (sumanthrh): This is for the memory efficient case where we can't keep policy and ref model state on GPU together
        # We thus offload the policy model to CPU and then load the ref model from the policy model checkpoint, and then backload the policy model to GPU
        if self.colocate_all:
            self.policy_model.offload_to_cpu()
        ray.get(self.ref_model.async_init_model(policy_export_dir))
        if self.colocate_all:
            self.ref_model.offload_to_cpu()
            self.policy_model.backload_to_gpu()

        # Clean up temporary saved model files
        try:
            shutil.rmtree(policy_export_dir)
            logger.info(f"Cleaned up temporary policy export directory: {policy_export_dir}")
        except Exception as e:
            logger.warning(f"Failed to clean up temporary policy export directory {policy_export_dir}: {e}")

        logger.info("Successfully update ref model with policy model, training continue.")
