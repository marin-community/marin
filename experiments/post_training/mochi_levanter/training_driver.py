# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the standard SkyRL rolling buffer and callbacks with a native Mochi optimizer."""

import asyncio
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import numpy as np
import ray
from marinskyrl.checkpoint_paths import LATEST_CHECKPOINT_FILE
from marinskyrl.resource_locator import join_resource_path
from marinskyrl.runtime_options import RayTeardownOwner
from omegaconf import DictConfig, OmegaConf
from skyrl_train.checkpoint_listing import cleanup_old_checkpoints, committed_checkpoint_steps
from skyrl_train.entrypoints.main_base import TRAINER_SHUTDOWN_WATCHDOG_TIMEOUT, BasePPOExp, run_ray_driver
from skyrl_train.io import io
from skyrl_train.telemetry import critical_phase
from skyrl_train.trainer import RayPPOTrainer
from skyrl_train.utils import Timer

from experiments.post_training.mochi_assets import MOCHI_RESTART_PROBE
from experiments.post_training.mochi_levanter.monitoring import policy_metrics
from experiments.post_training.mochi_levanter.replay_online import (
    CONTEXT_LENGTH,
    TRAINING_CONTEXT_SIZE,
    OnlineBatch,
    skyrl_replay,
)
from experiments.post_training.mochi_levanter.training_group import LevanterPolicyGroup
from experiments.post_training.mochi_levanter.validation import validate_learner

logger = logging.getLogger(__name__)


def learner_checkpoint_path(policy_dir: str, attempt_id: str, step: int) -> str:
    """Isolate writes abandoned before SkyRL commits its marker from the next attempt."""
    if not attempt_id:
        raise ValueError("Native checkpoints require a SkyRL attempt ID")
    root = join_resource_path(policy_dir, f"attempt-{quote(attempt_id, safe='')}")
    return join_resource_path(root, f"step-{step}")


def _identity(section: DictConfig) -> str:
    payload = OmegaConf.to_container(section, resolve=True)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _restore_buffer_identity(current: DictConfig, source_config: DictConfig | None, *, change_mix: bool) -> str:
    """Validate buffer changes before reading the writer's learner checkpoint."""
    if source_config is None:
        return _identity(current)

    saved = source_config.trainer.rollout_buffer
    expected = saved.copy()
    if change_mix:
        if saved.batch_policy != "rolling":
            raise ValueError("A mix transition requires rolling admission")
        expected.groups_per_family = current.groups_per_family
    for name in ("max_in_flight", "dispatch_batches"):
        before, after = saved[name], current[name]
        if before != after:
            if before is None or after is None or after < before:
                raise ValueError(f"Cannot shrink or unset rollout_buffer.{name} on resume")
            expected[name] = after
    # A larger age bound keeps every previously assigned rolling slot valid.
    # Require a fixed dispatch window so the age change cannot silently increase concurrency.
    if saved.max_staleness_steps != current.max_staleness_steps:
        if (
            saved.batch_policy != "rolling"
            or saved.dispatch_batches is None
            or saved.max_staleness_steps == 0
            or current.max_staleness_steps < saved.max_staleness_steps
        ):
            raise ValueError("Can only increase max_staleness_steps on an async rolling resume with explicit dispatch")
        expected.max_staleness_steps = current.max_staleness_steps
    # Committed payloads have absolute URIs. New groups can use a fresh S3 prefix.
    if saved.object_store_root != current.object_store_root:
        if not all((root or "").startswith("s3://") for root in (saved.object_store_root, current.object_store_root)):
            raise ValueError("Changing rollout storage on resume requires two S3 roots")
        expected.object_store_root = current.object_store_root
    if _identity(expected) != _identity(current):
        raise ValueError("Checkpoint rollout buffer settings differ beyond dispatch capacity, rolling age and storage")
    return _identity(saved)


def _multi_turn_metrics(batch: OnlineBatch, histories: list[list[tuple[int, int]]]) -> dict[str, int]:
    """Check unpadded replay against SkyRL's half-open sampled-token spans."""
    trained = nonzero = positive = negative = observations = 0
    for row, spans in zip(batch.rows, histories, strict=True):
        if len(spans) < 2:
            continue
        if spans[0][0] != 0 or spans[-1][1] != len(row.loss_mask):
            raise ValueError("Model turns must start and end the unpadded response")
        assert row.advantages is not None
        previous_end = trained_turns = positive_turns = negative_turns = 0
        for start, end in spans:
            if not previous_end <= start < end <= len(row.loss_mask):
                raise ValueError("Invalid or overlapping model turn spans")
            # The exact-token recorder appends the next prompt suffix (including
            # template framing) between turns. Model tokens can also be masked.
            if np.any(row.loss_mask[previous_end:start]):
                raise ValueError("Observation tokens between model turns must have zero loss")
            observations += start - previous_end
            credit = row.advantages[start:end][row.loss_mask[start:end] > 0]
            if credit.size:
                trained_turns += 1
                positive_turns += int(np.any(credit > 0))
                negative_turns += int(np.any(credit < 0))
            previous_end = end
        if trained_turns >= 2:
            trained += 1
            nonzero += int(positive_turns + negative_turns > 0)
            # A token-local marker penalty alone cannot establish cross-turn credit.
            positive += int(positive_turns >= 2)
            negative += int(negative_turns >= 2)
    return {
        "rollout/trained_multi_turn_rows": trained,
        "rollout/nonzero_advantage_multi_turn_rows": nonzero,
        "rollout/positive_advantage_multi_turn_rows": positive,
        "rollout/negative_advantage_multi_turn_rows": negative,
        "rollout/masked_observation_tokens": observations,
    }


@dataclass(frozen=True)
class _RolloutMetrics:
    ages: np.ndarray
    lengths: np.ndarray
    metrics: dict[str, float]


def _rollout_metrics(batch: OnlineBatch, spans) -> _RolloutMetrics:
    turn_metrics = _multi_turn_metrics(batch, spans) if spans is not None else {}
    # Tool responses are part of the attention context. Only model actions
    # have a sampling policy, so exclude observations from policy-age metrics.
    ages = np.concatenate([age[row.loss_mask > 0] for row, age in zip(batch.rows, batch.staleness, strict=True)])
    lengths = np.array([len(row.tokens) for row in batch.rows])
    if not ages.size or lengths.max() > CONTEXT_LENGTH:
        raise ValueError("Expected trainable actions in trajectories that fit the Mochi context window")
    turn_metrics.update(
        {
            "rollout/full_context_rows": int(np.sum(lengths == CONTEXT_LENGTH)),
            "rollout/trajectory_tokens_p50": float(np.median(lengths)),
            "rollout/trajectory_tokens_p95": float(np.percentile(lengths, 95)),
            "rollout/trained_tokens": int(ages.size),
            "rollout/token_age_p95": float(np.percentile(ages, 95)),
            "rollout/token_age_max": float(np.max(ages)),
            "rollout/current_token_fraction": float(np.mean(ages == 0)),
        }
    )
    return _RolloutMetrics(ages=ages, lengths=lengths, metrics=turn_metrics)


class MochiTrainer(RayPPOTrainer):
    """Run one native policy update per admitted SkyRL rollout batch."""

    def _policy_parallelism(self) -> dict[str, int | None]:
        placement = self.cfg.trainer.placement
        world = placement.policy_num_nodes * placement.policy_num_gpus_per_node
        return {
            "policy_tp": 1,
            "policy_pp": 1,
            "policy_cp": TRAINING_CONTEXT_SIZE,
            "policy_ep": world // TRAINING_CONTEXT_SIZE,
        }

    def convert_to_training_input(self, trajectory_batch, uids, *, rollout_staleness=None, facts=None):
        spans = trajectory_batch.get("response_turn_spans")
        if spans is not None:
            turns = np.array([len(row) for row in spans])
            lengths = np.array(
                [
                    len(prompt) + len(response)
                    for prompt, response in zip(
                        trajectory_batch["prompt_token_ids"], trajectory_batch["response_ids"], strict=True
                    )
                ]
            )
            if turns.shape != lengths.shape:
                raise ValueError("Expected one turn history for each trajectory")
            self.all_metrics.update(
                {
                    "rollout/turns_p50": float(np.median(turns)),
                    "rollout/turns_p95": float(np.percentile(turns, 95)),
                    "rollout/multi_turn_rows": int(np.sum(turns > 1)),
                    "rollout/full_context_multi_turn_rows": int(np.sum((turns > 1) & (lengths == CONTEXT_LENGTH))),
                }
            )
        training_input = super().convert_to_training_input(
            trajectory_batch, uids, rollout_staleness=rollout_staleness, facts=facts
        )
        if spans is not None:
            assert training_input.metadata is not None
            training_input.metadata["response_turn_spans"] = spans
        return training_input

    def pad_batch(self, training_input):
        # The native group pads packed rows across hosts after advantage computation.
        training_input.metadata["pad_size"] = 0
        return training_input

    def _acknowledge_update(self, status, batch: OnlineBatch, rollout: _RolloutMetrics) -> None:
        if (
            status["step"] != self.global_step
            or status["nonpadding"] != rollout.lengths.sum()
            or status["trained_tokens"] != rollout.ages.size
        ):
            raise RuntimeError(f"Native acknowledgment differs from admitted batch at {self.global_step}")
        if status["replayed_tokens"] != batch.captured_tokens:
            raise RuntimeError(
                f"Router replay count differs at step {self.global_step}: "
                f"{status['replayed_tokens']} replayed vs {batch.captured_tokens} captured"
            )
        # Count every unpadded response position, including tool observations and masked model tokens.
        response_tokens = sum(len(row.loss_mask) for row in batch.rows)
        status["router_replay/hit_fraction"] = status["replayed_tokens"] / batch.captured_tokens
        status["router_replay/sentinel_fraction"] = (response_tokens - batch.captured_tokens) / response_tokens
        self._policy_version_step = self.global_step

    async def _run_training(self, training_input, *, step_wall=None):
        if self.distillation_plan is not None:
            raise ValueError("The native Mochi update requires environment rewards only")
        if step_wall is not None:
            step_wall.start("advantages")
        with Timer("compute_advantages_and_returns", self.all_timings):
            data = self.finalize_advantages_for_training(self.compute_advantages(training_input))
            batch = await asyncio.to_thread(
                skyrl_replay, data, max_staleness_steps=self.cfg.trainer.rollout_buffer.max_staleness_steps
            )
        if self.cfg.generator.sampling_params.logprobs and any(row.score_topk_indices is None for row in batch.rows):
            raise ValueError("Missing behavior candidates for score centering")
        rollout = _rollout_metrics(batch, data.metadata.get("response_turn_spans"))
        if step_wall is not None:
            step_wall.start("policy_training")
        with Timer("train_critic_and_policy", self.all_timings), critical_phase("train_step", self.global_step):
            status, actions = await asyncio.to_thread(self.policy_model.train_batch, batch, self.global_step)
        self._acknowledge_update(status, batch, rollout)
        self.all_metrics.update(rollout.metrics)
        with Timer("policy_metrics", self.all_timings):
            diagnostics = await asyncio.to_thread(
                policy_metrics,
                data,
                actions,
                algorithm=self.cfg.trainer.algorithm,
                training_metrics_enabled=self._training_metrics_enabled,
                rollout_logprobs_enabled=self.cfg.generator.sampling_params.logprobs is not None,
            )
        self.all_metrics.update(diagnostics)
        status.update(
            raw_grad_norm=status["grad_norm"],
            policy_loss=status["loss"],
            final_loss=status["loss"],
            skipped_steps=0.0,
            policy_update_steps=1.0,
        )
        self.all_metrics.update({f"policy/{key}": value for key, value in status.items()})
        return status

    def _stage_policy_checkpoint(self, policy_save_dir: str) -> None:
        marker = join_resource_path(self.cfg.trainer.ckpt_path, LATEST_CHECKPOINT_FILE)
        if io.exists(marker) and int(io.read_bytes(marker)) >= self.global_step:
            raise RuntimeError(f"Refusing to replace a committed checkpoint at step {self.global_step}")
        path = learner_checkpoint_path(policy_save_dir, self.cfg.runtime.attempt_id, self.global_step)
        checkpoint = self.policy_model.save(path)
        if checkpoint != path:
            raise RuntimeError(f"Checkpoint version mismatch at {checkpoint}")

    def _finish_policy_checkpoint(self) -> None:
        # Native writes include all shards and a barrier before save() returns.
        return None

    def _restore_policy_checkpoint(
        self, policy_ckpt_dir: str, global_step: int, *, source_config: DictConfig | None
    ) -> None:
        change_mix = source_config is not None and self.cfg.trainer.levanter_mix_transition is not None
        buffer_identity = _restore_buffer_identity(self.cfg.trainer.rollout_buffer, source_config, change_mix=change_mix)
        if self._restored_rollout_state is None or self.cfg.trainer.reset_global_step_on_resume:
            raise RuntimeError("Mochi continuation requires the recorded rollout state and policy version")
        # SkyRL restores the writer's identity from the saved trainer state before this hook.
        if self._resume_checkpoint is None:
            raise RuntimeError("Missing writer attempt for the native checkpoint")
        path = learner_checkpoint_path(policy_ckpt_dir, self._resume_checkpoint.attempt_id, global_step)
        ledger = self._restored_rollout_state
        data_identity = _identity(self.cfg.data.train_data)
        if change_mix:
            # Only an explicit import in latest mode has verified both selections and quotas.
            assert source_config is not None
            source = source_config.trainer
            marker = join_resource_path(source.ckpt_path, LATEST_CHECKPOINT_FILE)
            if not io.exists(marker) or int(io.read_bytes(marker)) != global_step:
                raise ValueError("A mix transition requires the latest committed writer checkpoint")
            orders = ledger.loader.order.get("family_orders", {})
            if set(orders) != set(source.rollout_buffer.groups_per_family) or (
                ledger.object_store_root != source.rollout_buffer.object_store_root
            ):
                raise ValueError("Writer rollout ledger does not match its family quotas and storage")
            data_identity = _identity(source_config.data.train_data)
        if self.policy_model.restore(path, buffer_identity=buffer_identity, data_identity=data_identity) != global_step:
            raise RuntimeError(f"Restored version mismatch at {path}")
        if change_mix:
            # The saved retries include all unfinished leases. Leave their old payloads intact
            # for recovery of the original run. The new context starts empty after publication.
            self.all_metrics["rollout/transition_discarded_ready"] = len(ledger.ready)
            self.all_metrics["rollout/transition_discarded_retries_and_pending"] = len(ledger.loader.retries)
            logger.info(
                "Starting fresh family cursors at learner step %d. "
                "Discarded %d ready groups and %d retries or pending prompts",
                global_step,
                len(ledger.ready),
                len(ledger.loader.retries),
            )
            self._restored_rollout_state = None

    def _cleanup_old_checkpoints(self, step: int) -> None:
        # The native checkpoint is shared S3 storage, so no per-host deletion RPCs are needed.
        keep = self.cfg.trainer.max_ckpts_to_keep
        if keep < 0:
            return
        root = self.cfg.trainer.ckpt_path
        # A failed upload may leave a newer directory without a rollout ledger.
        committed = committed_checkpoint_steps(root, step, strict=True)
        if step in committed:
            recent = set(sorted(committed, reverse=True)[:keep])
            protected = self._protected_checkpoint_steps(step) | recent
            cleanup_old_checkpoints(root, 0, protected, latest_step=step)

    async def _teardown_model_workers(self) -> None:
        try:
            if self.policy_model is not None:
                if self._ray_teardown_owner == RayTeardownOwner.CLUSTER_RUNTIME and self._expert_block_sync is not None:
                    await self._expert_block_sync.close()
                await asyncio.to_thread(self.policy_model.shutdown)
        finally:
            await super()._teardown_model_workers()


class MochiExperiment(BasePPOExp):
    def trainer_class(self):
        if self.cfg.trainer.run_name == MOCHI_RESTART_PROBE:
            # The probe subclasses MochiTrainer and imports this module.
            from experiments.post_training.mochi_levanter.restart import RestartTrainer  # noqa: PLC0415

            return RestartTrainer
        return MochiTrainer

    def start_policy(self, trainer) -> int:
        """Start native learners and return the number of policy GPU ranks."""
        cfg = self.cfg
        placement = cfg.trainer.placement
        learner = Path(__file__).resolve().parents[3] / ".levanter/bin/python"
        policy = LevanterPolicyGroup(
            cfg,
            self.policy_pg,
            learner_python=str(learner),
            total_steps=trainer.total_training_steps,
            provenance={
                "algorithm": _identity(cfg.trainer.algorithm),
                "sampling": _identity(cfg.generator.sampling_params),
                "buffer": _identity(cfg.trainer.rollout_buffer),
                "data": _identity(cfg.data.train_data),
            },
        )
        trainer.policy_model = policy
        policy.initialize()
        return placement.policy_num_nodes * placement.policy_num_gpus_per_node


@ray.remote(num_cpus=1, max_retries=0, max_calls=1)
def train(cfg: DictConfig, *, ray_teardown_owner: RayTeardownOwner):
    validate_learner(cfg)
    if cfg.trainer.algorithm.use_entropy_loss:
        raise ValueError("Mochi reports policy entropy but does not optimize an entropy penalty")
    experiment = MochiExperiment(
        cfg, ray_teardown_owner=ray_teardown_owner, shutdown_watchdog_timeout=TRAINER_SHUTDOWN_WATCHDOG_TIMEOUT
    )
    experiment.run()


def run(cfg: DictConfig) -> None:
    run_ray_driver(cfg, train, failure_message="Mochi Levanter training failed")
