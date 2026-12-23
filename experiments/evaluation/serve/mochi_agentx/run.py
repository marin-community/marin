# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one fixed-cohort Mochi configuration on a 16-tray GB200 Iris gang."""

import argparse
import asyncio
import gzip
import json
import logging
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote, urlsplit

import httpx
from iris.client.client import iris_ctx
from iris.cluster.client.job_info import get_job_info
from marin.evaluation.model_config import load_model_config, serve_config_vllm_args
from marin.inference.backend import ModelSpec
from marin.inference.config import ServingGeometry, VllmEngineConfig, VllmLauncherType, VllmSource
from marin.inference.iris_vllm import (
    IrisGangCoordinator,
    iris_gang_coordinator,
    iris_vllm_followers,
    iris_vllm_launch,
    notify_iris_vllm_stopped,
    wait_for_iris_vllm_shutdown,
)
from marin.inference.vllm_backend import VllmBackend
from marin.inference.vllm_release_schema import VllmGpuRelease, VllmGpuWheel, gpu_release_url_prefix
from marin.inference.vllm_server import VllmEnvironment
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.timing import Duration, ExponentialBackoff

from experiments.evaluation.serve.mochi_agentx.inputs import COHORT_SHA256, CONTEXT_WINDOW, MODEL_CATALOG
from experiments.evaluation.serve.mochi_agentx.replay import Cohort, ReplayResult, replay
from vendor.skyrl.marinskyrl.model_manifest import MODEL_MANIFEST_FILENAME, ModelManifest, sha256_file

logger = logging.getLogger(__name__)

_RACK_GPUS = 64
_GPUS_PER_TRAY = 4
_MAX_BATCHED_TOKENS = 2048
_STARTUP_TIMEOUT = 4200
_DRAFT_URI = "s3://marin-us-east-08a/marin/checkpoints/dspark/mochi/ablation-interleaved-two-layer/2026.11.25-skyrl"
_DRAFT_IDENTITY = "sha256:e163ef4fb50cbdfd578f1d26a27adf35b7c22e5a597a8da63b4591a2190aa468"

_COREWEAVE_S3_ENDPOINT = "https://cwobject.com"
_VLLM_ENV = {
    "VLLM_USE_NCCL_SYMM_MEM": "1",
    "AWS_ENDPOINT_URL": _COREWEAVE_S3_ENDPOINT,
    "AWS_ENDPOINT_URL_S3": _COREWEAVE_S3_ENDPOINT,
    "AWS_EC2_METADATA_DISABLED": "true",
    "RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING": "1",
    "RUNAI_STREAMER_NO_BOTO3_SESSION": "0",
}


def _gb200_release(date: str, commit: str, sha256: str) -> VllmGpuRelease:
    tag = f"marin-vllm-gpu-{date}-{commit[:12]}"
    version = f"0.0.0.dev{date}+marin.{commit[:12]}.cu132"
    filename = f"vllm-{version}-cp38-abi3-manylinux_2_28_aarch64.whl"
    wheel = VllmGpuWheel("aarch64", ("10.0",), gpu_release_url_prefix(tag) + quote(filename, safe=""), sha256)
    return VllmGpuRelease(tag, commit, version, "cu132", "2.14.1+cu132", (wheel,))


_PLAIN_RELEASE = _gb200_release(
    "20261118",
    "47a8e415bff17b9376f02d9b92edcc67e962eaee",
    "d013b4815e17d0e642ec5965c09f73fc8703f068010240c9e0457d989768db17",
)
_DSPARK_RELEASE = _gb200_release(
    "20261124",
    "36cef9c0caf35b959fa261fdce99babdba6754fb",
    "cb6d912d4f84ebf0e085b121041ac321d445cc052a8d20f538dfbee86c3a29c7",
)


@dataclass(frozen=True)
class Preset:
    expert_parallel: int
    gpu_memory_utilization: float
    proposals: int = 0
    expert_args: tuple[str, ...] = ()


_PRESETS = {
    "ep64": Preset(64, 0.90),
    "ep16": Preset(16, 0.90),
    "ep16-dspark": Preset(16, 0.90, proposals=4),
    "ep8-dspark": Preset(8, 0.94, proposals=2),
    "ep8-dspark-cutlass": Preset(
        8,
        0.94,
        proposals=2,
        expert_args=("--all2all-backend=flashinfer_nvlink_one_sided", "--moe-backend=flashinfer_cutlass"),
    ),
}


def _stage_draft(source: str, identity: str, destination: Path) -> None:
    """Stage the pinned SkyRL export so vLLM reads exactly the verified files."""
    # The CoreWeave bucket needs its configured endpoint and virtual-host addressing.
    fs, root = filesystem_for(source)
    manifest = ModelManifest.model_validate_json(fs.cat_file(prefix_join(root, MODEL_MANIFEST_FILENAME)))
    if manifest.identity != identity:
        raise ValueError("Mochi draft manifest differs from the benchmark pin")
    for entry in manifest.files:
        target = destination / entry.path
        target.parent.mkdir(parents=True, exist_ok=True)
        fs.get_file(prefix_join(root, entry.path), str(target))
        if target.stat().st_size != entry.size or sha256_file(target) != entry.sha256:
            raise ValueError(f"Mochi draft file differs from the manifest: {entry.path}")


def _serving_configs(geometry: ServingGeometry, preset: Preset, stack: ExitStack) -> tuple[ModelSpec, VllmEngineConfig]:
    model = load_model_config(MODEL_CATALOG)
    serve = replace(
        model.serve,
        data_parallel_size=geometry.data_parallel_size,
        max_model_len=CONTEXT_WINDOW,
        gpu_memory_utilization=preset.gpu_memory_utilization,
    )
    spec = ModelSpec(
        weights=model.location,
        api_model=model.name,
        num_chips=geometry.gpus_per_task,
        tensor_parallel_size=None,
        chat_template_content=None,
        dtype="bfloat16",
        max_model_len=serve.max_model_len,
        tokenizer=model.tokenizer,
        tokenizer_revision=model.tokenizer_revision,
    )
    release = _PLAIN_RELEASE
    extra_args = preset.expert_args
    if preset.proposals:
        release = _DSPARK_RELEASE
        draft = stack.enter_context(TemporaryDirectory(prefix="mochi-draft-"))
        _stage_draft(_DRAFT_URI, _DRAFT_IDENTITY, Path(draft))
        speculation = {
            "method": "dspark",
            "model": draft,
            "draft_load_config": {"load_format": "runai_streamer"},
            "num_speculative_tokens": preset.proposals,
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "standard",
        }
        extra_args = (*extra_args, "--speculative-config", json.dumps(speculation))
    engine = VllmEngineConfig(
        launcher=VllmLauncherType.CUDA,
        source=VllmSource.MARIN_FORK,
        release=release,
        startup_timeout_seconds=_STARTUP_TIMEOUT,
        max_num_seqs=serve.max_num_seqs,
        max_num_batched_tokens=_MAX_BATCHED_TOKENS,
        extra_args=(*serve_config_vllm_args(serve, geometry=geometry), "--attention-backend=FLASHINFER", *extra_args),
    )
    return spec, engine


def _replica_endpoint_name(index: int) -> str:
    return f"mochi-replica-{index}"


def _replica_endpoints(replicas: int, check_alive: Callable[[], None]) -> list[str]:
    resolver = iris_ctx().resolver
    endpoints: dict[int, str] = {}

    def all_replicas_registered() -> bool:
        check_alive()
        for replica in range(replicas):
            if replica in endpoints:
                continue
            result = resolver.resolve(_replica_endpoint_name(replica))
            if not result.is_empty:
                endpoints[replica] = result.first().url.rstrip("/")
        return len(endpoints) == replicas

    ExponentialBackoff(initial=1.0, maximum=5.0).wait_until_or_raise(
        all_replicas_registered,
        timeout=Duration.from_seconds(_STARTUP_TIMEOUT),
        error_message="Timed out discovering the Mochi replicas",
    )
    return [endpoints[replica] for replica in range(replicas)]


async def _run_replay(
    cohort: Cohort, endpoints: list[str], ranks_per_replica: int, model: str, output: StoragePath
) -> ReplayResult:
    async with httpx.AsyncClient(timeout=httpx.Timeout(10, connect=3), trust_env=False) as metrics:
        await _snapshot_metrics(metrics, endpoints, output, "before")
        connections = len(cohort.sessions)
        limits = httpx.Limits(max_connections=connections, max_keepalive_connections=connections, keepalive_expiry=3)
        timeout = httpx.Timeout(1800, connect=20, pool=20)
        async with httpx.AsyncClient(limits=limits, timeout=timeout, trust_env=False) as client:
            result = await replay(cohort, endpoints, ranks_per_replica, model, client)
        await _snapshot_metrics(metrics, endpoints, output, "after")
    return result


async def _snapshot_metrics(client: httpx.AsyncClient, endpoints: list[str], output: StoragePath, moment: str) -> None:
    for replica, endpoint in enumerate(endpoints):
        try:
            response = await client.get(f"{endpoint}/metrics")
            response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("Mochi %s metrics for replica %d unavailable: %s", moment, replica, exc)
            continue
        (output / f"{moment}-r{replica}.prom.gz").write_bytes(gzip.compress(response.content))


def _publish_replay(
    cohort: Cohort,
    metadata: dict,
    replicas: int,
    ranks_per_replica: int,
    model: str,
    server: VllmEnvironment,
    output: StoragePath,
) -> ReplayResult:
    endpoints = _replica_endpoints(replicas, server.check_alive)
    output.mkdirs()
    (output / "run.json").write_text(json.dumps(metadata, indent=2))
    result = asyncio.run(_run_replay(cohort, endpoints, ranks_per_replica, model, output))
    summary = {
        "makespan_seconds": result.makespan_seconds,
        "completed_turns": len(result.requests),
        "completed_output_tokens": sum(request.output_tokens for request in result.requests),
        "transient_request_errors": sum(len(request.retried) for request in (*result.requests, *result.failed_requests)),
    }
    logger.info("Mochi replay result %s", summary)
    (output / "cohort_result.json").write_text(json.dumps(asdict(result) | summary, indent=2))
    return result


def _serve_rack(preset_name: str, cohort_path: StoragePath, output: StoragePath) -> None:
    preset = _PRESETS[preset_name]
    replicas = _RACK_GPUS // preset.expert_parallel
    geometry = ServingGeometry(
        tensor_parallel_size=1,
        data_parallel_size=preset.expert_parallel,
        pipeline_parallel_size=1,
        gpus_per_task=_GPUS_PER_TRAY,
    )
    info = get_job_info()
    if info is None or info.num_tasks != replicas * geometry.task_count:
        raise ValueError("Launch the benchmark as one 16-task single-rack Iris gang")

    rack = IrisGangCoordinator("mochi-benchmark", info.task_index, info.num_tasks)
    cohort = Cohort.load(cohort_path, COHORT_SHA256) if rack.task_index == 0 else None

    with (
        iris_gang_coordinator(rack, info.advertise_host, info.advertise_host),
        iris_vllm_launch(geometry, replicas=replicas) as launch,
        ExitStack() as stack,
    ):
        spec, engine = _serving_configs(geometry, preset, stack)
        backend = VllmBackend(engine, host=info.advertise_host)
        server = stack.enter_context(
            backend.start(
                spec,
                extra_args=(*launch.extra_cli_args, *(("--api-server-count=1",) if launch.is_leader else ())),
                subprocess_env=launch.subprocess_env | _VLLM_ENV,
            )
        )
        if launch.is_leader:
            server.wait_until_ready()
            if server.model_id != spec.api_model:
                raise RuntimeError(f"Unexpected Mochi model identity: {server.model_id}")
            endpoint = server.server_url.removesuffix("/v1")
            stack.enter_context(iris_ctx().registry.registered(_replica_endpoint_name(launch.replica_index), endpoint))
        if rack.task_index != 0:
            wait_for_iris_vllm_shutdown(rack, server.check_alive)
            server.publish_compilation_cache()
            stack.close()
            notify_iris_vllm_stopped(rack)
            return

        with iris_vllm_followers(rack):
            assert cohort is not None
            metadata = {
                "preset": preset_name,
                "job": str(info.job_id),
                "gpu_count": _RACK_GPUS,
                "replicas": replicas,
                "geometry": geometry.label,
                "checkpoint": spec.weights,
                "model": spec.api_model,
                "tokenizer_revision": spec.tokenizer_revision,
                "cohort_sha256": cohort.sha256,
                "draft_identity": _DRAFT_IDENTITY if preset.proposals else None,
                "vllm_release": engine.release.release_tag if engine.release else None,
                "command": server.command,
            }
            result = _publish_replay(cohort, metadata, replicas, preset.expert_parallel, spec.api_model, server, output)

    result.validate()


def main(argv: list[str] | None = None) -> None:
    """Run one measured preset and publish the request timings and server metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=tuple(_PRESETS), required=True)
    parser.add_argument("--cohort", required=True, help="Location of the pinned cohort")
    parser.add_argument("--output", required=True, help="Unique output directory for the trial")
    args = parser.parse_args(argv)
    for uri in (args.cohort, args.output):
        location = urlsplit(uri)
        if location.username is not None or location.query or location.fragment:
            parser.error("Use credential-free locations for --cohort and --output")
    logging.basicConfig(level=logging.INFO)
    _serve_rack(args.preset, StoragePath(args.cohort), StoragePath(args.output))


if __name__ == "__main__":
    main()
