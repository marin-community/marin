# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Qualify a fresh SkyRL driver against a committed Mochi checkpoint.

Run launch --mode restart with a fresh version. The first attempt must report
RestartInjected after publishing and committing update 1. Only after that
attempt exits, repeat the same launch with the same version and source.
Require a successful second attempt and both restart-1.json and restart-2.json
under the checkpoint root. In-flight prompts may be regenerated.
"""

import asyncio
import hashlib
import json
import logging
from dataclasses import asdict, dataclass

from marinskyrl.checkpoint_paths import GLOBAL_STEP_PREFIX, LATEST_CHECKPOINT_FILE, policy_export_path
from marinskyrl.resource_locator import join_resource_path
from omegaconf import DictConfig, OmegaConf
from skyrl_train.callbacks.base import CallbackErrorBehavior, TrainerCallback, TrainerControl, TrainerState
from skyrl_train.io import io
from skyrl_train.rollouts.buffer import ReadyRollout
from skyrl_train.rollouts.context import TrainingContextState
from skyrl_train.rollouts.loader import PromptLoaderState
from skyrl_train.timing_observability import StepWallTime
from skyrl_train.trainer import CheckpointSnapshot

from experiments.post_training.mochi_levanter.training_driver import MochiTrainer, learner_attempt_root

logger = logging.getLogger(__name__)


class RestartInjected(RuntimeError):
    """Expected termination of the first driver after update 1 is durable."""


@dataclass
class _InterruptAfterLog(TrainerCallback):
    """Let SkyRL flush the checkpointed step's metrics before the driver exits."""

    receipt: str
    error_behavior = CallbackErrorBehavior.RAISE

    def on_log(self, state: TrainerState, control: TrainerControl, logs: dict, **kwargs) -> None:
        if state.global_step != 1 or logs["policy/step"] != 1:
            raise RuntimeError("Expected the first update's training metrics before interruption")
        raise RestartInjected(
            f"Committed, published and logged step 1. Restart with the same version. Receipt: {self.receipt}"
        )


@dataclass(frozen=True)
class RolloutLedger:
    ready_groups: int
    retries: int
    sha256: str


def _ledger(cfg: DictConfig, loader: PromptLoaderState, ready: list[ReadyRollout]) -> RolloutLedger:
    # Never copy rollout payloads into the receipt. The clock and Ray object
    # references change on restore, but admission order and policy leases must match.
    identities = {
        # SeededPasses regenerates its permutation from the current driver settings.
        "seed": cfg.trainer.seed,
        "shuffle": cfg.data.shuffle,
        "sampling": OmegaConf.to_container(cfg.data.sampling, resolve=True),
        "order": loader.order,
        "retries": [row["uid"] for row in loader.retries],
        "ready": [
            (r.lease_id, r.verdict.uid, r.policy_step, r.batch_id, r.verdict.selection, r.verdict.rejections)
            for r in ready
        ],
    }
    digest = hashlib.sha256(json.dumps(identities, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return RolloutLedger(len(ready), len(loader.retries), digest)


def _committed_digest(root: str, step: int, attempt_id: str) -> str:
    marker = int(io.read_bytes(join_resource_path(root, LATEST_CHECKPOINT_FILE)))
    writer = learner_attempt_root(policy_export_path(root, step), attempt_id)
    path = join_resource_path(writer, f"step-{step}", "metadata.json")
    native = json.loads(io.read_bytes(path))
    if marker != step or native["step"] != step:
        raise RuntimeError(f"SkyRL marker {marker} or learner metadata disagrees with step {step}")
    return native["state_sha256"]


class RestartTrainer(MochiTrainer):
    """Fail after a completed checkpoint, then verify a single resumed update."""

    _saved_ledger: RolloutLedger
    _initial_step: int
    _restored_digest: str | None = None

    def _snapshot_checkpoint(self, rollout_state: TrainingContextState) -> CheckpointSnapshot:
        self._saved_ledger = _ledger(self.cfg, rollout_state.loader, rollout_state.ready)
        return super()._snapshot_checkpoint(rollout_state)

    async def _check_resume(self) -> None:
        root = self.cfg.trainer.ckpt_path
        runtime = self.cfg.runtime
        path = join_resource_path(root, "restart-1.json")
        if self.total_training_steps != 2 or not runtime.run_id.startswith("rl/mochi-levanter/restart-"):
            raise RuntimeError("Restart injection requires the dedicated two-update restart run")
        if self.global_step == 0:
            if self.loaded_checkpoint_path is not None or await asyncio.to_thread(io.exists, path):
                raise RuntimeError("Cannot restart from step zero after recording a checkpoint")
            return

        prior = self._resume_checkpoint
        if (
            self.global_step != 1
            or self.loaded_checkpoint_path != join_resource_path(root, f"{GLOBAL_STEP_PREFIX}1")
            or prior is None
            or prior.step != 1
            or prior.attempt_id == runtime.attempt_id
            or prior.export_root != self.cfg.trainer.export_path
        ):
            raise RuntimeError("Expected another attempt of this run to restore its own step 1 checkpoint")

        saved = json.loads(await asyncio.to_thread(io.read_bytes, path))
        # Context restoration has finished but the dispatcher has not started.
        # Read buffer metadata directly to avoid fetching every trajectory again.
        snapshot = await self.context._buffer.snapshot.remote()
        ledger = _ledger(self.cfg, self.context.loader.state_dict(), snapshot.ready)
        restored_digest = await asyncio.to_thread(_committed_digest, root, 1, prior.attempt_id)
        if (
            snapshot.leases
            or snapshot.retries
            or saved["rollouts"] != asdict(ledger)
            or saved["attempt_id"] != prior.attempt_id
            or saved["run_id"] != runtime.run_id
            or saved["state_sha256"] != restored_digest
        ):
            raise RuntimeError("Restored attempt, learner or rollout buffer differs from the step 1 receipt")
        self._restored_digest = restored_digest
        logger.info("Verified restored rollout ledger %s from attempt %s", ledger, prior.attempt_id)

    async def _sync_policy_for_rollouts(self, *, reason: str) -> None:
        if reason == "initial":
            self._initial_step = self.global_step
            await self._check_resume()
        # Startup and the first training step share the same timing dictionary.
        self.all_timings.pop("verify_seconds", None)
        await super()._sync_policy_for_rollouts(reason=reason)
        if (
            self.policy_model.step != self.global_step
            or self._inference_policy_step != self.global_step
            or "verify_seconds" not in self.all_timings
        ):
            raise RuntimeError(f"Missing verified publication of learner step {self.global_step} during {reason}")

    async def _run_step_end_callbacks(self, state: TrainerState, *, step_wall: StepWallTime | None = None) -> None:
        step = self.global_step
        if (
            step != self._initial_step + 1
            or self._inference_policy_step != step
            or self.context._policy_step != step
            or state.metrics["policy/step"] != step
            or state.metrics["policy/trained_tokens"] <= 0
            or state.metrics["rollout/token_age_max"] > self.context.config.max_staleness_steps
        ):
            raise RuntimeError(f"Rollout lease or learner update disagrees with restart step {step}")
        await super()._run_step_end_callbacks(state, step_wall=step_wall)
        if not await self._drain_checkpoint_upload() or self._last_saved_step != step:
            raise RuntimeError(f"Restart checkpoint did not commit at step {step}")
        root = self.cfg.trainer.ckpt_path
        receipt = {
            "run_id": self.cfg.runtime.run_id,
            "attempt_id": self.cfg.runtime.attempt_id,
            "restored_attempt": self._resume_checkpoint.attempt_id if self._resume_checkpoint else None,
            "restored_state_sha256": self._restored_digest,
            "initial_version": self._initial_step,
            "published_version": self._inference_policy_step,
            "state_sha256": await asyncio.to_thread(_committed_digest, root, step, self.cfg.runtime.attempt_id),
            "rollouts": asdict(self._saved_ledger),
            "trained_tokens": int(state.metrics["policy/trained_tokens"]),
            "max_token_age": int(state.metrics["rollout/token_age_max"]),
        }
        path = join_resource_path(root, f"restart-{step}.json")
        await asyncio.to_thread(io.write_bytes_atomic, path, json.dumps(receipt, sort_keys=True).encode())
        if step == 1:
            self._control.should_log = True
            self.callback_handler.add_callback(_InterruptAfterLog(path))
            return
        logger.info("Verified fresh-driver restart and committed update 2 at %s", path)
