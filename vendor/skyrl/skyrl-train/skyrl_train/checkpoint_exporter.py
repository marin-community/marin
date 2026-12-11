"""Policy-only conversion of distributed checkpoints to Hugging Face format."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from time import monotonic
from typing import Callable, Protocol, Sequence

import ray
import torch
from loguru import logger
from omegaconf import DictConfig
from ray.util.placement_group import PlacementGroup, placement_group, remove_placement_group
from transformers import PreTrainedTokenizerBase

from marinskyrl.checkpoint_paths import POLICY_CHECKPOINT_SUBDIRECTORY, policy_export_path
from marinskyrl.resource_locator import join_resource_path
from rigging.filesystem.conditional_object import conditional_object
from skyrl_train import hf_model_io
from skyrl_train.hf_export_schema import TRAINER_STATE_FILENAME
from skyrl_train.tokenizer import tokenizer_from_config
from skyrl_train.utils import get_ray_pg_ready_with_timeout
from skyrl_train.io import io
from skyrl_train.utils.utils import (
    policy_force_cvd_mask_enabled,
    policy_per_gpu_bundles_enabled,
    policy_spread_bundles,
)
from skyrl_train.workers.worker import PPORayActorGroup


@dataclass(frozen=True)
class CheckpointExportPlan:
    """Inputs required to convert one immutable policy checkpoint."""

    step: int
    checkpoint_path: str
    export_root: str
    model_path: str
    policy_hosts: int
    policy_gpus_per_host: int
    writer_options: hf_model_io.HfExportOptions = hf_model_io.HfExportOptions()

    @property
    def policy_checkpoint_path(self) -> str:
        return os.path.join(self.checkpoint_path, POLICY_CHECKPOINT_SUBDIRECTORY)

    @property
    def policy_export_path(self) -> str:
        return policy_export_path(self.export_root, self.step)


@dataclass(frozen=True)
class CheckpointExportResult:
    step: int
    export_path: str


class PolicyExportWorkers(Protocol):
    """Distributed policy operations required by checkpoint conversion."""

    def initialize(self, model_path: str) -> None: ...

    def load_model_checkpoint(self, checkpoint_path: str) -> None: ...

    def save_hf_model(self, export_path: str, tokenizer: PreTrainedTokenizerBase) -> hf_model_io.HfExportTiming: ...

    def close(self) -> None: ...


class RayPolicyExportWorkers:
    """Adapt a policy Ray actor group to the model-only export protocol."""

    def __init__(
        self,
        actor_group: PPORayActorGroup,
        placement: PlacementGroup | None = None,
        resolve: Callable[[Sequence[object]], Sequence[object]] = ray.get,
        writer_options: hf_model_io.HfExportOptions = hf_model_io.HfExportOptions(),
    ):
        self._actor_group = actor_group
        self._placement = placement
        self._resolve = resolve
        self._writer_options = writer_options

    def _run(self, method_name: str, *args, **kwargs) -> Sequence[object]:
        refs = self._actor_group.async_run_ray_method("pass_through", method_name, *args, **kwargs)
        return self._resolve(refs)

    def initialize(self, model_path: str) -> None:
        self._run("init_model_for_export", model_path)

    def load_model_checkpoint(self, checkpoint_path: str) -> None:
        self._run(
            "load_checkpoint",
            ckpt_dir=checkpoint_path,
            load_training_state=False,
        )

    def save_hf_model(self, export_path: str, tokenizer: PreTrainedTokenizerBase) -> hf_model_io.HfExportTiming:
        results = self._run("save_hf_model", export_path, tokenizer, writer_options=self._writer_options)
        if self._writer_options.parallel_writers or self._writer_options.stream_weights:
            fragments = [result for result in results if isinstance(result, hf_model_io.HfExportFragment)]
            expected = len(results) if self._writer_options.parallel_writers else 1
            if not fragments or len(fragments) != expected:
                raise RuntimeError(f"Expected {expected} export fragments, received {len(fragments)}")
            return hf_model_io.finish_hf_export_fragments(fragments, export_path)
        (timing,) = (result for result in results if isinstance(result, hf_model_io.HfExportTiming))
        return timing

    def close(self) -> None:
        self._actor_group.kill_actors()
        if self._placement is not None:
            remove_placement_group(self._placement)


class CheckpointExporter:
    """Validate, load, and convert one policy checkpoint."""

    def __init__(
        self,
        plan: CheckpointExportPlan,
        workers: PolicyExportWorkers,
        tokenizer: PreTrainedTokenizerBase,
    ):
        self._plan = plan
        self._workers = workers
        self._tokenizer = tokenizer

    def _validate_checkpoint(self) -> None:
        trainer_state_path = os.path.join(self._plan.checkpoint_path, TRAINER_STATE_FILENAME)
        if not io.exists(trainer_state_path):
            raise FileNotFoundError(f"completed checkpoint marker not found: {trainer_state_path}")
        with io.open_file(trainer_state_path, "rb") as source:
            trainer_state = torch.load(source, map_location="cpu", weights_only=False)
        saved_step = trainer_state.get("global_step")
        if saved_step != self._plan.step:
            raise ValueError(
                f"checkpoint step mismatch: requested global_step_{self._plan.step}, marker records {saved_step!r}"
            )
        if not io.exists(self._plan.policy_checkpoint_path):
            raise FileNotFoundError(f"policy checkpoint not found: {self._plan.policy_checkpoint_path}")

    def run(self) -> CheckpointExportResult:
        try:
            self._validate_checkpoint()
            step_root = os.path.dirname(self._plan.policy_export_path)
            options = self._plan.writer_options
            if options.parallel_writers or options.stream_weights:
                claim = join_resource_path(step_root, "export-writer-claim")
                conditional_object(claim).write(self._plan.checkpoint_path.encode(), expected_version=None)
            started = monotonic()
            self._workers.initialize(self._plan.model_path)
            ready = monotonic()
            self._workers.load_model_checkpoint(self._plan.policy_checkpoint_path)
            loaded = monotonic()
            timing = self._workers.save_hf_model(self._plan.policy_export_path, self._tokenizer)
            hf_model_io.verify_hf_model_export(self._plan.policy_export_path)
            wall_seconds = monotonic() - started
            policy_gpus = self._plan.policy_hosts * self._plan.policy_gpus_per_host
            record = {
                "step": self._plan.step,
                "checkpoint_path": self._plan.checkpoint_path,
                "export_path": self._plan.policy_export_path,
                "initialize_policy_seconds": ready - started,
                "load_native_seconds": loaded - ready,
                "wall_seconds": wall_seconds,
                "policy_hosts": self._plan.policy_hosts,
                "policy_gpus": policy_gpus,
                "policy_gpu_hours": wall_seconds * policy_gpus / 3600,
                **asdict(timing),
            }
            timings_path = join_resource_path(step_root, hf_model_io.EXPORT_TIMINGS_FILENAME)
            try:
                io.write_bytes_atomic(timings_path, (json.dumps(record, indent=2, sort_keys=True) + "\n").encode())
            except Exception:
                logger.exception("Failed to publish timing record for completed HF export at {}", timings_path)
            return CheckpointExportResult(step=self._plan.step, export_path=self._plan.policy_export_path)
        finally:
            self._workers.close()


def checkpoint_export_plan(cfg: DictConfig) -> CheckpointExportPlan:
    """Resolve and validate the dedicated checkpoint-export configuration."""
    export_cfg = cfg.checkpoint_export
    step = export_cfg.get("step")
    checkpoint_path = export_cfg.get("checkpoint_path")
    export_root = export_cfg.get("export_root")
    if not isinstance(step, int) or step < 0:
        raise ValueError("checkpoint_export.step must be a non-negative integer")
    if not checkpoint_path:
        raise ValueError("checkpoint_export.checkpoint_path is required")
    if not export_root:
        raise ValueError("checkpoint_export.export_root is required")
    stream_weights = export_cfg.get("stream_weights", False)
    parallel_writers = export_cfg.get("parallel_writers", False)
    concurrency = export_cfg.get("upload_max_concurrency")
    if stream_weights and concurrency is not None:
        raise ValueError("The streaming writer uses sequential parts per file")
    if concurrency is not None and (type(concurrency) is not int or concurrency < 1):
        raise ValueError("checkpoint_export.upload_max_concurrency must be a positive integer")
    if concurrency is not None and not export_root.startswith("s3://"):
        raise ValueError("Multipart concurrency requires an S3 export root")
    if stream_weights or parallel_writers:
        path = policy_export_path(export_root, step)
        if not path.startswith("s3://") or io.exists(path):
            raise ValueError("The experimental writers require a fresh S3 policy prefix")
    return CheckpointExportPlan(
        step=step,
        checkpoint_path=str(checkpoint_path).rstrip("/"),
        export_root=str(export_root).rstrip("/"),
        model_path=str(cfg.trainer.policy.model.path),
        policy_hosts=int(cfg.trainer.placement.policy_num_nodes),
        policy_gpus_per_host=int(cfg.trainer.placement.policy_num_gpus_per_node),
        writer_options=hf_model_io.HfExportOptions(
            upload_max_concurrency=concurrency, parallel_writers=parallel_writers, stream_weights=stream_weights
        ),
    )


def policy_export_workers(cfg: DictConfig, writer_options: hf_model_io.HfExportOptions) -> RayPolicyExportWorkers:
    """Create exactly one policy worker per saved policy rank."""
    if cfg.trainer.strategy == "megatron":
        from skyrl_train.workers.megatron.megatron_worker import PolicyWorker
    else:
        raise ValueError(f"checkpoint export does not support strategy {cfg.trainer.strategy!r}")

    placement_config = cfg.trainer.placement
    per_gpu_bundles = policy_per_gpu_bundles_enabled(cfg)
    policy_placement = placement_group(
        policy_spread_bundles(cfg),
        strategy="PACK" if per_gpu_bundles else "STRICT_SPREAD",
    )
    try:
        get_ray_pg_ready_with_timeout(
            policy_placement, timeout=int(cfg.trainer.distributed.placement_group_timeout_seconds)
        )
        actor_group = PPORayActorGroup(
            cfg,
            placement_config.policy_num_nodes,
            placement_config.policy_num_gpus_per_node,
            PolicyWorker,
            pg=policy_placement,
            num_gpus_per_actor=1,
            colocate_all=False,
            sequence_parallel_size=cfg.trainer.policy.sequence_parallel_size,
            pin_to_ray_gpu_id=per_gpu_bundles,
            force_cvd_mask=per_gpu_bundles and policy_force_cvd_mask_enabled(cfg),
        )
    except Exception:
        remove_placement_group(policy_placement)
        raise
    return RayPolicyExportWorkers(actor_group, placement=policy_placement, writer_options=writer_options)


def checkpoint_exporter(cfg: DictConfig) -> CheckpointExporter:
    """Construct the standalone exporter from a resolved Hydra configuration."""
    plan = checkpoint_export_plan(cfg)
    return CheckpointExporter(
        plan,
        policy_export_workers(cfg, plan.writer_options),
        tokenizer_from_config(cfg),
    )
