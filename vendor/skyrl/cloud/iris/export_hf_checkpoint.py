#!/usr/bin/env python
"""Export a banked training checkpoint to HF safetensors as an Iris job.

WHY THIS EXISTS
---------------
Normal training records ``hf_export_request.json`` beside each checkpoint selected by
``hf_save_interval``. It never gathers live weights for Hugging Face serialization. Pass
that checkpoint directory with ``--request`` to run the conversion on a separate Iris
gang. The request remains pending after failure and becomes complete only after Iris
reports success, so an interrupted or partial export is explicitly rerunnable.

Converting those checkpoints on a laptop is not practical for the Megatron strategy. It
writes a ``torch.distributed.checkpoint`` set (``__N_0.distcp`` + ``.metadata``) whose
tensors are Megatron-native — layer-stacked keys, grouped experts — and the conversion
to HF layout runs through ``bridge.save_hf_weights`` (mbridge), which needs the Megatron
runtime and a live process group at the saved parallel geometry.

The task enters ``skyrl_train.entrypoints.checkpoint_export`` instead of an RL entrypoint.
It creates only the saved policy worker group, restores only model tensors, invokes the
strategy's existing HF converter, and exits. It does not create rollout engines, datasets,
generators, tracking, reference models, optimizers, or schedulers. ``--timeout``
belongs to this export job and is independent of the source training gang's process-group
timeout.

The export lands in ``export_path`` on durable storage. Once the GPU job has exited,
a CPU job publishes that verified artifact to the training run's Hub destination.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from connectrpc.errors import ConnectError
from iris.cli.connect import IRIS_CLUSTER_CONFIG_DIRS
from iris.cluster.config import load_config
from iris.cluster.constraints import region_constraint
from iris.cluster.runtime.env import SCRATCH_CACHE_PATH
from iris.cluster.types import Entrypoint, EnvironmentSpec, ResourceSpec
from iris.resources.state import JobState
from iris.rpc import job_pb2
from rigging.config_discovery import find_project_root, resolve_cluster_config
from rigging.filesystem.cluster_config import get_bucket_location
from rigging.filesystem.distributed_lock import create_lock, lease_refresh
from rigging.timing import Duration

from cloud.iris.launch_config import RunMode, SubmissionMode, load_launch_config, validate_launch_config
from cloud.iris.paths import PROJECT_ROOT
from cloud.iris.runtime_environment import CHECKPOINT_EXPORT_ENTRYPOINT, IRIS_TASK_IMAGE
from cloud.iris.runtime_environment import RuntimeMode, RuntimeProfile, runtime_profile_for_strategy, task_setup_command
from cloud.iris.submission import submission_client
from marinskyrl.checkpoint_paths import (
    GLOBAL_STEP_PREFIX,
    POLICY_CHECKPOINT_SUBDIRECTORY,
    learner_attempt_root,
    policy_export_path,
    read_latest_checkpoint_step,
    score_export_lease_path,
    selected_export_checkpoint,
)
from marinskyrl.resource_locator import ModelLocatorError
from marinskyrl.resource_locator import join_resource_path
from marinskyrl.model_files import MODEL_MANIFEST_FILENAME
from marinskyrl.model_manifest import ModelManifest
from omegaconf import DictConfig, OmegaConf
from rigging.filesystem.storage_path import StoragePath
from skyrl_train.checkpoint_listing import ROLLOUT_STATE_FILENAME
from skyrl_train.hf_export_schema import (
    DEFAULT_HF_EXPORT_TIMEOUT,
    DEFAULT_HF_HUB_REVISION,
    DEFAULT_HF_UPLOAD_MODE,
    ExportFailed,
    HFExportRequest,
    HFExportStatus,
    HFUploadMode,
    TRAINER_STATE_FILENAME,
)
from skyrl_train.hf_publisher import publish_verified_hf_export
from skyrl_train.io import io


def _read_hf_export_request(checkpoint_path: str) -> HFExportRequest | None:
    from skyrl_train.hf_export import read_hf_export_request  # noqa: PLC0415 - keep launcher imports Torch-free

    return read_hf_export_request(checkpoint_path)


def _write_hf_export_request(request: HFExportRequest) -> None:
    from skyrl_train.hf_export import write_hf_export_request  # noqa: PLC0415 - keep launcher imports Torch-free

    write_hf_export_request(request)


def _verify_hf_model_export(export_path: str) -> None:
    from skyrl_train.hf_model_io import verify_hf_model_export  # noqa: PLC0415 - keep launcher imports Torch-free

    verify_hf_model_export(export_path)


def _has_completed_hf_model_export(export_path: str) -> bool:
    from skyrl_train.hf_model_io import has_completed_hf_model_export  # noqa: PLC0415 - keep launcher imports Torch-free

    return has_completed_hf_model_export(export_path)


@dataclass(frozen=True)
class ExportJobSpec:
    request: HFExportRequest
    cluster: str
    priority: str
    gpu_variant: str
    job_name: str | None
    timeout: int
    no_wait: bool
    cluster_config: str | None = None
    target_cluster: str | None = None
    parent_cluster_config: str | None = None
    cpu: float | None = None
    memory: str | None = None
    disk: str | None = None
    allocation_gpus_per_node: int | None = None
    launch_config_path: str | None = None
    attempts_root: str | None = None
    strategy: str = "megatron"

    @property
    def allocated_gpus_per_node(self) -> int:
        allocation = self.allocation_gpus_per_node
        if allocation is None:
            allocation = self.request.gpus_per_node
        if allocation < self.request.gpus_per_node:
            raise ValueError("Export allocation cannot have fewer GPUs than the saved policy geometry")
        return allocation


def checkpoint_export_launch_config(
    training_config: DictConfig,
    request: HFExportRequest,
    spec: ExportJobSpec,
) -> DictConfig:
    """Derive the config-only checkpoint-export document from a training launch."""
    config = OmegaConf.create(OmegaConf.to_container(training_config, resolve=False))
    OmegaConf.set_struct(config, False)

    strategy = str(config.skyrl.trainer.strategy)
    config.run.mode = RunMode.CHECKPOINT_EXPORT.value
    config.run.export_hf = False
    config.run.submission = SubmissionMode.DETACH.value if spec.no_wait else SubmissionMode.WAIT.value
    config.run.attempt_id = f"{config.run.attempt_id}-export-{request.step}"
    config.runtime.entrypoint = CHECKPOINT_EXPORT_ENTRYPOINT
    config.runtime.training_type = None
    config.runtime.profile = runtime_profile_for_strategy(strategy, mode=RuntimeMode.CHECKPOINT_EXPORT).value
    config.iris.job_name = spec.job_name or f"{config.iris.job_name}-export-step-{request.step}"
    config.iris.cluster = spec.cluster
    if spec.cluster_config is not None:
        config.iris.cluster_config = spec.cluster_config
    config.iris.priority = spec.priority
    config.iris.max_retries = 0
    config.iris.timeout = spec.timeout
    config.iris.target_cluster = spec.target_cluster
    config.iris.parent_cluster_config = spec.parent_cluster_config
    config.iris.allocation.num_nodes = request.num_nodes
    config.iris.allocation.gpus_per_node = spec.allocated_gpus_per_node
    config.iris.allocation.gpu_variant = spec.gpu_variant
    if spec.cpu is not None:
        config.iris.allocation.cpu = spec.cpu
    if spec.memory is not None:
        config.iris.allocation.memory = spec.memory
    if spec.disk is not None:
        config.iris.allocation.disk = spec.disk
    config.artifacts.checkpoint_root = request.checkpoint_base_path
    config.artifacts.export_root = request.export_path
    export_attempt_root = join_resource_path(spec.attempts_root or str(config.artifacts.attempts_root), f"export-{request.step}")
    config.artifacts.attempts_root = export_attempt_root
    config.artifacts.resolved_config_uri = join_resource_path(export_attempt_root, "resolved.yaml")
    config.artifacts.terminal_manifest_uri = join_resource_path(export_attempt_root, "terminal.json")
    config.ray.rendezvous_dir = join_resource_path(export_attempt_root, "rendezvous")

    # Export is policy-only. Keep the role-plan inputs internally consistent so
    # launch validation derives exactly the saved policy gang, without reserving
    # rollout/reference/teacher bundles that the export entrypoint never uses.
    config.skyrl.trainer.placement.colocate_all = True
    config.skyrl.trainer.placement.colocate_policy_ref = True
    config.skyrl.trainer.offload_optimizer_during_rollouts = False
    algorithm = config.skyrl.trainer.setdefault("algorithm", {})
    algorithm["use_kl_loss"] = False
    algorithm["use_kl_in_reward"] = False
    config.skyrl.pop("teachers", None)
    config.skyrl.pop("teacher_routing", None)
    if config.skyrl.generator.get("speculative_decoding") is not None:
        config.skyrl.generator.speculative_decoding.training = None

    config.skyrl.trainer.placement.policy_num_nodes = request.num_nodes
    config.skyrl.trainer.placement.policy_num_gpus_per_node = request.gpus_per_node
    tensor_parallel_size = int(config.skyrl.generator.get("inference_engine_tensor_parallel_size", 1))
    pipeline_parallel_size = int(config.skyrl.generator.get("inference_engine_pipeline_parallel_size", 1))
    data_parallel_size = int(config.skyrl.generator.get("inference_engine_data_parallel_size", 1))
    engine_width = tensor_parallel_size * pipeline_parallel_size * data_parallel_size
    total_policy_gpus = request.num_nodes * request.gpus_per_node
    if total_policy_gpus % engine_width:
        raise ValueError("checkpoint export policy geometry must divide rollout engine parallelism")
    config.skyrl.generator.run_engines_locally = True
    config.skyrl.generator.num_inference_engines = total_policy_gpus // engine_width
    config.skyrl.trainer.policy.model.path = request.model_path
    if request.model_source_uri is not None:
        config.inputs.model.uri = request.model_source_uri
        config.inputs.model.identity = request.model_source_identity
        config.skyrl.trainer.policy.model.source_uri = request.model_source_uri
    if request.model_source_identity is not None:
        config.skyrl.trainer.policy.model.source_identity = request.model_source_identity
    config.skyrl.checkpoint_export = {
        "step": request.step,
        "checkpoint_path": request.checkpoint_path,
        "export_root": request.export_path,
    }
    return config


def write_checkpoint_export_config(
    training_config: DictConfig,
    request: HFExportRequest,
    spec: ExportJobSpec,
) -> Path:
    """Write one temporary config-only export document for the Iris CLI boundary."""
    config = checkpoint_export_launch_config(training_config, request, spec)
    content = OmegaConf.to_yaml(config, resolve=True).encode()
    digest = hashlib.sha256(content).hexdigest()[:16]
    destination = Path(tempfile.gettempdir()) / "marinskyrl" / f"checkpoint-export-{request.step}-{digest}.yaml"
    io.write_bytes_atomic(str(destination), content)
    return destination


def build_command(spec: ExportJobSpec, *, forward_env: tuple[str, ...] = ()) -> list[str]:
    """Return the config-native command for an export-only run."""
    if spec.launch_config_path is None:
        raise ValueError("checkpoint export requires a generated launch config")
    if spec.strategy == "levanter":
        return [
            "uv", "run", "--frozen", "--package", "marin-core", "--extra", "cpu", "--extra", "dedup",
            "--no-default-groups", "python", "-m", "experiments.post_training.mochi_levanter.checkpoint_export",
        ]
    command = [
        sys.executable,
        "-m",
        "cloud.iris.launch",
        "iris",
        "launch",
        "--config",
        spec.launch_config_path,
    ]

    for name in forward_env:
        command.extend(("--forward-env", name))
    return command


def _with_checkpoint_export_config(
    training_config_path: Path,
    spec: ExportJobSpec,
) -> ExportJobSpec:
    training = load_launch_config(training_config_path)
    strategy = str(training.skyrl.trainer.strategy)
    if strategy == "levanter":
        return replace(spec, launch_config_path=str(training_config_path), strategy=strategy)
    launch_config_path = write_checkpoint_export_config(training, spec.request, spec)
    return replace(spec, launch_config_path=str(launch_config_path))


def argument_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--request", help="global_step_N checkpoint directory containing hf_export_request.json")
    ap.add_argument("--ckpt_path", help="checkpoint root holding global_step_N/")
    ap.add_argument("--step", type=int, help="checkpoint step to export")
    ap.add_argument(
        "--launch-config",
        required=True,
        help="the complete resolved launch document for the training run",
    )
    selection = ap.add_mutually_exclusive_group()
    selection.add_argument("--recover-best", action="store_true", help="export the best checkpoint using --launch-config")
    selection.add_argument("--checkpoint-step", type=int, help="export a retained checkpoint to --export_path")
    ap.add_argument("--model_path", help="base model path, as at training time")
    ap.add_argument("--model-source-uri", help="object-store model source for a task-local --model_path")
    ap.add_argument("--model-source-identity", help="immutable identity for --model-source-uri")
    ap.add_argument("--cluster", default="cw-rno2a")
    ap.add_argument("--cluster-config")
    ap.add_argument("--target-cluster")
    ap.add_argument("--parent-cluster-config")
    ap.add_argument("--cpu", type=float)
    ap.add_argument("--memory")
    ap.add_argument("--disk")
    ap.add_argument("--num-nodes", type=int)
    ap.add_argument("--gpus-per-node", type=int)
    ap.add_argument("--gpu-variant")
    ap.add_argument(
        "--allocation-gpus-per-node",
        type=int,
        help="reserve a whole-node GPU slice while retaining the policy rank count stored in --request",
    )
    ap.add_argument("--priority", default="batch")
    ap.add_argument("--export_path", help="defaults to <ckpt_path parent>/exports")
    ap.add_argument("--job-name", dest="job_name")
    ap.add_argument("--hf-hub-repo-id")
    ap.add_argument("--hf-hub-private", action="store_true", default=None)
    ap.add_argument("--hf-hub-revision")
    ap.add_argument("--hf-upload-mode", choices=tuple(HFUploadMode))
    ap.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_HF_EXPORT_TIMEOUT,
        help=(
            "export-job timeout in seconds, independent of the training process group "
            f"(default: {DEFAULT_HF_EXPORT_TIMEOUT})"
        ),
    )
    ap.add_argument(
        "--no-wait",
        action="store_true",
        help="submit a manual export and return immediately; request-driven exports must record completion",
    )
    ap.add_argument("--dry-run", action="store_true", help="print the command and exit")
    return ap


def request_spec(args: argparse.Namespace, parser: argparse.ArgumentParser) -> ExportJobSpec:
    hydrated_options = {
        "--ckpt_path": args.ckpt_path,
        "--step": args.step,
        "--export_path": args.export_path,
        "--model_path": args.model_path,
        "--model-source-uri": args.model_source_uri,
        "--model-source-identity": args.model_source_identity,
        "--num-nodes": args.num_nodes,
        "--gpus-per-node": args.gpus_per_node,
        "--hf-hub-repo-id": args.hf_hub_repo_id,
        "--hf-hub-private": args.hf_hub_private,
        "--hf-hub-revision": args.hf_hub_revision,
        "--hf-upload-mode": args.hf_upload_mode,
    }
    conflicts = [name for name, value in hydrated_options.items() if value is not None]
    if conflicts:
        parser.error(f"--request cannot be combined with request-owned options: {', '.join(conflicts)}")
    if args.no_wait:
        parser.error("--no-wait cannot be used with --request because completion must be recorded")
    try:
        request = _read_hf_export_request(args.request)
    except ValueError as error:
        parser.error(f"invalid HF export request: {error}")
    if request is None:
        parser.error(f"no hf_export_request.json found under {args.request}")
    spec = operational_spec(args, request, no_wait=False)
    return _with_checkpoint_export_config(Path(args.launch_config), spec)


def operational_spec(args: argparse.Namespace, request: HFExportRequest, *, no_wait: bool) -> ExportJobSpec:
    return ExportJobSpec(
        request=request,
        cluster=args.cluster,
        priority=args.priority,
        gpu_variant=args.gpu_variant,
        job_name=args.job_name,
        timeout=args.timeout,
        no_wait=no_wait,
        cluster_config=args.cluster_config,
        target_cluster=args.target_cluster,
        parent_cluster_config=args.parent_cluster_config,
        cpu=args.cpu,
        memory=args.memory,
        disk=args.disk,
        allocation_gpus_per_node=args.allocation_gpus_per_node,
    )


def manual_spec(args: argparse.Namespace, parser: argparse.ArgumentParser) -> ExportJobSpec:
    required = {
        "--ckpt_path": args.ckpt_path,
        "--step": args.step,
        "--model_path": args.model_path,
        "--num-nodes": args.num_nodes,
        "--gpus-per-node": args.gpus_per_node,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        parser.error(f"provide --request or all manual export options; missing {', '.join(missing)}")
    checkpoint_base_path = args.ckpt_path.rstrip("/")
    export_path = args.export_path or os.path.join(os.path.dirname(checkpoint_base_path), "exports")
    try:
        request = HFExportRequest(
            step=args.step,
            checkpoint_base_path=checkpoint_base_path,
            checkpoint_path=os.path.join(checkpoint_base_path, f"{GLOBAL_STEP_PREFIX}{args.step}"),
            export_path=export_path,
            model_path=args.model_path,
            num_nodes=args.num_nodes,
            gpus_per_node=args.gpus_per_node,
            model_source_uri=args.model_source_uri,
            model_source_identity=args.model_source_identity,
            hf_hub_repo_id=args.hf_hub_repo_id,
            hf_hub_private=bool(args.hf_hub_private),
            hf_hub_revision=args.hf_hub_revision or DEFAULT_HF_HUB_REVISION,
            hf_upload_mode=HFUploadMode(args.hf_upload_mode or DEFAULT_HF_UPLOAD_MODE),
        )
    except ModelLocatorError as error:
        parser.error(str(error))
    spec = operational_spec(args, request, no_wait=args.no_wait)
    return _with_checkpoint_export_config(Path(args.launch_config), spec)


def _run_export(spec: ExportJobSpec, command: list[str]) -> None:
    if spec.strategy == "levanter":
        _run_levanter_export(spec, command)
        return
    print(
        f"[export-hf] policy geometry {spec.request.num_nodes}x{spec.request.gpus_per_node} GPU ranks, "
        f"allocation {spec.request.num_nodes}x{spec.allocated_gpus_per_node} GPUs"
    )
    # The parent launcher's stdout is a single JSON response. A nested export
    # launcher has the same response format, so keep its output with the live
    # diagnostics instead of corrupting the parent's machine-readable stream.
    # Relative cluster paths must retain the parent launch's working directory.
    exit_code = subprocess.call(command, stdout=sys.stderr)
    if exit_code != 0:
        raise subprocess.CalledProcessError(exit_code, command)


def _run_levanter_export(spec: ExportJobSpec, command: list[str]) -> None:
    import torch  # noqa: PLC0415 - keep launcher imports Torch-free

    assert spec.launch_config_path is not None and spec.cluster_config is not None
    training = load_launch_config(Path(spec.launch_config_path))
    request = spec.request
    with io.open_file(join_resource_path(request.checkpoint_path, TRAINER_STATE_FILENAME), "rb") as source:
        saved = torch.load(source, map_location="cpu", weights_only=False)
    if saved["global_step"] != request.step or saved["config"]["trainer"]["strategy"] != "levanter":
        raise ValueError(f"Trainer checkpoint does not describe Levanter step {request.step}")
    policy = join_resource_path(request.checkpoint_path, POLICY_CHECKPOINT_SUBDIRECTORY)
    writer = learner_attempt_root(policy, saved["config"]["runtime"]["attempt_id"])
    model = training.inputs.model
    revision = _levanter_export_revision(training)
    argv = [
        *command,
        "--checkpoint", join_resource_path(writer, f"step-{request.step}"),
        "--destination", policy_export_path(request.export_path, request.step),
        "--step", str(request.step),
        "--revision", revision,
        "--tokenizer-uri", str(model.tokenizer_uri),
        "--tokenizer-revision", str(model.tokenizer_revision),
    ]
    workspace = find_project_root(PROJECT_ROOT)
    if workspace is None:
        raise RuntimeError("Levanter export requires a Marin checkout")
    with submission_client(
        spec.cluster_config, spec.target_cluster, spec.parent_cluster_config, workspace
    ) as (client, cluster_pin):
        job = client.submit(
            name=spec.job_name or f"levanter-export-{request.step}",
            entrypoint=Entrypoint.from_command(*argv),
            task_image=IRIS_TASK_IMAGE,
            resources=ResourceSpec(cpu=16, memory="192GiB", disk="64GiB"),
            environment=EnvironmentSpec(env_vars={"JAX_PLATFORMS": "cpu"}, setup_scripts=[]),
            constraints=[cluster_pin] if cluster_pin is not None else [],
            max_retries_failure=1,
            max_task_failures=1,
            priority_band=job_pb2.PriorityBand.Value(f"PRIORITY_BAND_{spec.priority.upper()}"),
            timeout=Duration.from_seconds(spec.timeout),
        )
        print(f"[export-hf] CPU Levanter export: {job.job_id}", flush=True)
        if spec.no_wait:
            return
        try:
            status = job.wait(timeout=spec.timeout, raise_on_failure=False)
        except BaseException:
            job.cancel()
            raise
        if status.state is not JobState.SUCCEEDED:
            raise ExportFailed(f"Levanter export job {job.job_id} ended in {status.state.name}")


def _run_hub_upload(spec: ExportJobSpec) -> None:
    """Publish only after conversion has released its Iris GPU allocation."""
    export_path = policy_export_path(spec.request.export_path, spec.request.step)
    with io.open_file(join_resource_path(export_path, MODEL_MANIFEST_FILENAME), "r") as source:
        manifest = ModelManifest.from_mapping(json.load(source), export_path)
    # The publisher stages a local copy; reserve space for it and the CPU environment.
    disk_bytes = max(64 * 1024**3, 2 * sum(entry.size for entry in manifest.files) + 8 * 1024**3)
    cluster_path = (
        Path(spec.cluster_config)
        if spec.cluster_config
        else resolve_cluster_config(spec.target_cluster or spec.cluster, dirs=IRIS_CLUSTER_CONFIG_DIRS)
    )
    cluster = load_config(str(cluster_path))
    scheme = urlsplit(export_path).scheme
    if cluster.platform.coreweave is not None and scheme in ("s3", "gs"):
        # CoreWeave is single-region and its CPU nodes do not satisfy the Iris region selector.
        constraints = []
    elif scheme == "gs":
        constraints = [region_constraint([get_bucket_location(export_path)])]
    else:
        raise ValueError("CPU Hub publication requires a GCS export or an S3 export on its CoreWeave cluster")
    workspace = find_project_root(PROJECT_ROOT)
    if workspace is None:
        raise RuntimeError("Hub publication requires a Marin checkout")
    with submission_client(
        str(cluster_path), spec.target_cluster, spec.parent_cluster_config, workspace
    ) as (client, cluster_pin):
        if cluster_pin is not None:
            constraints.append(cluster_pin)
        job = client.submit(
            name=f"{spec.job_name or 'hf-export'}-hub-step-{spec.request.step}",
            entrypoint=Entrypoint.from_callable(publish_verified_hf_export, spec.request, SCRATCH_CACHE_PATH),
            task_image=IRIS_TASK_IMAGE,
            resources=ResourceSpec(cpu=4, memory="8GB", disk=disk_bytes),
            environment=EnvironmentSpec(setup_scripts=[task_setup_command(RuntimeProfile.HUB_PUBLISH)]),
            constraints=constraints,
            max_retries_failure=1,
            max_task_failures=1,
            priority_band=job_pb2.PriorityBand.Value(f"PRIORITY_BAND_{spec.priority.upper()}"),
            timeout=Duration.from_seconds(spec.timeout),
        )
        print(f"[export-hf] CPU Hub upload: {job.job_id}", flush=True)
        try:
            status = job.wait(timeout=spec.timeout, raise_on_failure=False)
        except BaseException:
            job.cancel()
            raise
        if status.state is not JobState.SUCCEEDED:
            raise ExportFailed(f"Hub publication job {job.job_id} ended in {status.state.name}")


def submit_requested_export(spec: ExportJobSpec, command: list[str]) -> None:
    """Submit one export job, verify synchronous output, and persist request state."""
    export_path = policy_export_path(spec.request.export_path, spec.request.step)
    completed = _has_completed_hf_model_export(export_path)
    if spec.request.hf_hub_repo_id is None and completed:
        _write_hf_export_request(spec.request.with_status(HFExportStatus.COMPLETE, last_exit_code=0))
        print(f"[export-hf] reused verified global_step_{spec.request.step} export")
        return
    request = spec.request.with_status(HFExportStatus.IN_PROGRESS, timeout=spec.timeout, increment_attempts=True)
    _write_hf_export_request(request)
    try:
        if not completed:
            _run_export(spec, command)
        if not _has_completed_hf_model_export(export_path):
            raise ExportFailed(f"Export job returned without a completed HF model at {export_path}")
        if request.hf_hub_repo_id is not None:
            _run_hub_upload(spec)
    except BaseException as error:
        exit_code = error.returncode if isinstance(error, subprocess.CalledProcessError) else 1
        _write_hf_export_request(request.with_status(HFExportStatus.PENDING, last_exit_code=exit_code))
        if isinstance(error, ConnectError):
            raise ExportFailed(f"Could not connect to Iris for checkpoint export at step {request.step}") from error
        raise
    _write_hf_export_request(request.with_status(HFExportStatus.COMPLETE, last_exit_code=0))


def _export_job_spec(training_config: DictConfig, request: HFExportRequest) -> ExportJobSpec:
    allocation = training_config.iris.allocation
    return ExportJobSpec(
        request=request,
        cluster=str(training_config.iris.cluster),
        priority=str(training_config.iris.priority),
        gpu_variant=str(allocation.gpu_variant),
        job_name=f"{training_config.iris.job_name}-export-{request.step}",
        timeout=DEFAULT_HF_EXPORT_TIMEOUT,
        no_wait=False,
        cluster_config=str(training_config.iris.cluster_config),
        target_cluster=training_config.iris.target_cluster,
        parent_cluster_config=training_config.iris.parent_cluster_config,
        cpu=float(allocation.cpu),
        memory=str(allocation.memory),
        disk=str(allocation.disk),
        allocation_gpus_per_node=int(allocation.gpus_per_node),
    )


def _training_export_request(training_config: DictConfig, step: int) -> HFExportRequest:
    return HFExportRequest.from_trainer(
        training_config.skyrl.trainer,
        step=step,
        checkpoint_root=str(training_config.artifacts.checkpoint_root),
        export_root=str(training_config.artifacts.export_root),
    )


def validate_checkpoint_export(training_config: DictConfig) -> None:
    """Validate the derived policy export without reading a checkpoint or submitting a job."""
    if training_config.skyrl.trainer.strategy == "levanter":
        model = training_config.inputs.model
        if not model.tokenizer_uri or not model.tokenizer_revision:
            raise ValueError("Levanter checkpoint export requires a pinned tokenizer")
        if training_config.run.get("index") is not None:
            _levanter_export_revision(training_config)
        return
    step = training_config.skyrl.trainer.max_steps
    request = _training_export_request(training_config, step if step is not None else 0)
    export = checkpoint_export_launch_config(training_config, request, _export_job_spec(training_config, request))
    validate_launch_config(export)


def _levanter_export_revision(training_config: DictConfig) -> str:
    revision = str(OmegaConf.select(training_config, "run.index.source_revision", default=""))
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("Levanter export requires the full source revision in the training launch")
    return revision


def _print_export_command(spec: ExportJobSpec, command: list[str]) -> None:
    print("[export-hf] converting checkpoint step", spec.request.step)
    print("[export-hf]", " ".join(command))


def export_terminal_policy(
    training_config_path: Path,
    *,
    forward_env: tuple[str, ...] = (),
    recover_best: bool = False,
    dry_run: bool = False,
) -> None:
    """Derive and run the terminal policy export from one training launch document."""
    from cloud.iris.artifacts import terminal_checkpoint_step  # noqa: PLC0415 - artifact IO belongs to execution

    training_config = load_launch_config(training_config_path)
    checkpoint_root = str(training_config.artifacts.checkpoint_root)
    selected = selected_export_checkpoint(
        checkpoint_root,
        "best" if recover_best else str(training_config.skyrl.trainer.hf_export_checkpoint),
        0 if recover_best else terminal_checkpoint_step(checkpoint_root),
    )
    if selected is None:
        if recover_best:
            raise ValueError(f"No best checkpoint record at {checkpoint_root}")
        return
    if selected.initializer_uri is not None:
        if recover_best:
            print(f"[export-hf] best step-zero checkpoint is the initializer {selected.initializer_uri}")
        return
    checkpoint_path = join_resource_path(checkpoint_root, f"{GLOBAL_STEP_PREFIX}{selected.step}")
    request = _read_hf_export_request(checkpoint_path)
    if request is not None and StoragePath(request.export_path) != StoragePath(training_config.artifacts.export_root):
        request = None
    if request is None and recover_best and (StoragePath(checkpoint_path) / TRAINER_STATE_FILENAME).exists():
        request = _training_export_request(training_config, selected.step)
    if request is None:
        raise ValueError(f"checkpoint {checkpoint_path} has no hf_export_request.json")
    if request.status is HFExportStatus.COMPLETE:
        if recover_best and not dry_run:
            export_path = policy_export_path(request.export_path, request.step)
            if not _has_completed_hf_model_export(export_path):
                raise ValueError(f"completed request has no verified policy export at {export_path}")
        return
    spec = _export_job_spec(training_config, request)
    resolved_spec = _with_checkpoint_export_config(training_config_path, spec)
    command = build_command(resolved_spec, forward_env=forward_env)
    if dry_run:
        _print_export_command(resolved_spec, command)
        return
    submit_requested_export(resolved_spec, command)


def export_checkpoint_step(training_config_path: Path, step: int, output: str) -> str:
    """Export one retained checkpoint using its saved training geometry."""
    training = load_launch_config(training_config_path)
    stock_root = str(training.artifacts.export_root)
    stock = policy_export_path(stock_root, step)
    if _has_completed_hf_model_export(stock):
        return stock
    request = replace(_training_export_request(training, step), export_path=output, hf_hub_repo_id=None)
    export = policy_export_path(output, step)
    if _has_completed_hf_model_export(export):
        return export
    spec = replace(
        _export_job_spec(training, request),
        priority="batch",
        job_name=f"{training.iris.job_name}-score-export-{step}",
        attempts_root=str(StoragePath(output).parent / "export-attempts"),
    )
    resolved = _with_checkpoint_export_config(training_config_path, spec)
    command = build_command(resolved)
    lease = create_lock(score_export_lease_path(request.checkpoint_path), worker_id=uuid4().hex)
    if not lease.try_acquire():
        raise ExportFailed(f"Checkpoint score export for step {step} is already in progress")
    try:
        with lease_refresh(lease):
            try:
                latest = read_latest_checkpoint_step(request.checkpoint_base_path)
            except FileNotFoundError:
                latest = 0
            checkpoint = StoragePath(request.checkpoint_path)
            if not 0 < step <= latest or not all(
                (checkpoint / name).exists() for name in (TRAINER_STATE_FILENAME, ROLLOUT_STATE_FILENAME)
            ):
                raise ValueError(f"No committed checkpoint at {request.checkpoint_path}")
            _run_export(resolved, command)
            _verify_hf_model_export(export)
    finally:
        lease.release()
    return export


def main() -> None:
    parser = argument_parser()
    args = parser.parse_args()
    if args.recover_best:
        export_terminal_policy(Path(args.launch_config), recover_best=True, dry_run=args.dry_run)
        return
    if args.checkpoint_step is not None:
        if args.dry_run:
            parser.error("--checkpoint-step cannot be used with --dry-run")
        if args.export_path is None:
            parser.error("--checkpoint-step requires --export_path")
        with redirect_stdout(sys.stderr):
            export = export_checkpoint_step(Path(args.launch_config), args.checkpoint_step, args.export_path)
        print(export)
        return
    if args.gpu_variant is None:
        parser.error("--gpu-variant is required")
    if args.timeout <= 0:
        parser.error("--timeout must be positive for an export job")
    if args.request:
        spec = request_spec(args, parser)
        request = spec.request
    else:
        request = None
        spec = manual_spec(args, parser)
    if spec.no_wait and spec.request.hf_hub_repo_id is not None:
        parser.error("--no-wait cannot publish to the Hub: CPU publication must wait for GPU conversion to finish")

    if request is not None and request.status is HFExportStatus.COMPLETE:
        print(f"[export-hf] global_step_{request.step} is already complete")
        return

    cmd = build_command(spec)

    _print_export_command(spec, cmd)
    if args.dry_run:
        return
    if request is None:
        _run_export(spec, cmd)
        if not spec.no_wait:
            export_path = policy_export_path(spec.request.export_path, spec.request.step)
            _verify_hf_model_export(export_path)
        if spec.request.hf_hub_repo_id is not None:
            _run_hub_upload(spec)
    else:
        submit_requested_export(spec, cmd)


if __name__ == "__main__":
    main()
