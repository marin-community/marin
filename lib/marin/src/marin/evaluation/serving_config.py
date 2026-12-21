# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Lower evaluation model policy into remote-inference configuration."""

import hashlib
import json
import logging
import math
from collections.abc import Mapping
from dataclasses import asdict, replace
from functools import cache
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

from fray.types import ResourceConfig, create_environment
from huggingface_hub import HfApi, hf_hub_download
from iris.cluster.setup_scripts import default_setup_script
from iris.cluster.tpu_topology import get_tpu_topology
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.storage_path import StoragePath

from marin.evaluation.hardware import AcceleratorChoice, Platform, serving_geometry
from marin.evaluation.model_config import ModelConfig, ServeBackend, ServeConfig, has_vllm_option, serve_config_vllm_args
from marin.inference.config import (
    BrokerConfig,
    InferenceProxyConfig,
    InferenceWorkerConfig,
    IrisConfig,
    LevanterEngineConfig,
    RemoteInferenceConfig,
    ServedModelConfig,
    VllmEngineConfig,
    VllmLauncherType,
    VllmRouterConfig,
    VllmSource,
)
from marin.inference.vllm_backend import vllm_launcher
from marin.inference.vllm_router import VLLM_ROUTER_VERSION
from marin.inference.vllm_server import IsolatedCudaVllm, IsolatedTpuVllm, VllmType

logger = logging.getLogger(__name__)

ENDPOINT_READY_TIMEOUT_SECONDS = 2400
_BROKER_DEADLINE_MARGIN_SECONDS = 60
EVAL_SERVE_MAX_NUM_BATCHED_TOKENS = MappingProxyType({Platform.GPU: 4096, Platform.TPU: 512})
_EVAL_WORKER_MAX_IN_FLIGHT = 64
_EVAL_PROXY_MIN_PENDING_REQUESTS = 256
DEFAULT_SERVE_CPU = 8.0
_HF_CONFIG_FILENAME = "config.json"
_MAX_POSITION_EMBEDDINGS_KEY = "max_position_embeddings"
_QWEN_NEXT_MODEL_MARKERS = ("qwen3.5", "qwen3-next")
DEFAULT_SERVE_DISK = "100g"
_QUIET_VLLM_ARGS = ("--uvicorn-log-level", "warning")
_VLLM_BATCH_INVARIANT_ENV = "VLLM_BATCH_INVARIANT"
_VLLM_FLASHINFER_SAMPLER_ENV = "VLLM_USE_FLASHINFER_SAMPLER"
_VLLM_NCCL_SYMM_MEM_ENV = "VLLM_USE_NCCL_SYMM_MEM"
_VLLM_PP_LAYER_PARTITION_ENV = "VLLM_PP_LAYER_PARTITION"
_RUNAI_STREAMER_CONCURRENCY_ENV = "RUNAI_STREAMER_CONCURRENCY"
_RUNAI_STREAMER_S3_REQUEST_TIMEOUT_ENV = "RUNAI_STREAMER_S3_REQUEST_TIMEOUT_MS"
_SPECULATIVE_METRIC_FAMILIES = frozenset(
    {
        "vllm:spec_decode_num_accepted_tokens",
        "vllm:spec_decode_num_draft_tokens",
        "vllm:spec_decode_num_drafts",
    }
)

# vLLM loads a checkpoint through host memory: the weight files land in the page cache and the
# loader stages shard buffers on the way to device memory. Both are charged to the serve child's
# cgroup, so its host-memory request has to cover the checkpoint plus per-rank runtime.
_WEIGHT_FILE_SUFFIXES = (".safetensors", ".bin")
_BYTES_PER_GIB = 1024**3
# Loader buffers and not-yet-reclaimed page cache on top of the checkpoint's own bytes.
_CHECKPOINT_MEMORY_FACTOR = 1.5
# CUDA context, torch runtime, and compile workers for one model-parallel rank on the host.
_HOST_MEMORY_PER_RANK_GB = 12
# Small models are dominated by the runtime rather than the weights; do not request less than this.
_MIN_SERVE_MEMORY_GB = 32


def _auto_serve_overrides_from_config(
    model: str,
    config: dict,
    max_model_len: int | None,
    existing_extra_args: tuple[str, ...],
) -> tuple[tuple[str, ...], int | None]:
    """Derive portable text-eval vLLM flags without overriding explicit choices."""
    serialized_config = json.dumps(config).lower()
    architectures = " ".join(config.get("architectures") or ()).lower()
    model_lower = model.lower()
    is_qwen_next = any(marker in model_lower for marker in _QWEN_NEXT_MODEL_MARKERS)
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        text_config = config

    derived: tuple[tuple[str, str], ...] = ()
    if (
        "gated_delta_net" in serialized_config
        or "linear_attn" in serialized_config
        or "qwen3next" in architectures
        or "qwen3_5" in architectures
        or is_qwen_next
    ):
        derived += (("--gdn-prefill-backend", "triton"),)
    if config.get("vision_config") or "forconditionalgeneration" in architectures:
        derived += (("--limit-mm-per-prompt", '{"image":0,"video":0}'),)
    if "qwen" in model_lower and ("thinking" in model_lower or is_qwen_next):
        derived += (("--reasoning-parser", "qwen3"),)

    merged = list(existing_extra_args)
    for option, value in derived:
        if not has_vllm_option(existing_extra_args, option):
            merged.extend((option, value))

    native_max_model_len = text_config.get(_MAX_POSITION_EMBEDDINGS_KEY) or config.get(_MAX_POSITION_EMBEDDINGS_KEY)
    if max_model_len is not None and isinstance(native_max_model_len, int | float):
        max_model_len = min(max_model_len, int(native_max_model_len))
    return tuple(merged), max_model_len


def auto_serve_overrides(
    model: str,
    max_model_len: int | None,
    existing_extra_args: tuple[str, ...] = (),
    *,
    revision: str | None = None,
) -> tuple[tuple[str, ...], int | None]:
    """Inspect a model's config.json and fill portable vLLM defaults."""
    if "://" in model:
        config_path = StoragePath(model) / _HF_CONFIG_FILENAME
    elif Path(model).is_dir():
        config_path = StoragePath(str(Path(model) / _HF_CONFIG_FILENAME))
    else:
        config_path = StoragePath(hf_hub_download(model, _HF_CONFIG_FILENAME, revision=revision))
    config = json.loads(config_path.read_text())
    return _auto_serve_overrides_from_config(model, config, max_model_len, existing_extra_args)


def resolved_serve_config(model: ModelConfig) -> ServeConfig:
    """Resolve checkpoint-derived vLLM settings and retain them for serving."""
    serve = model.serve
    if serve.backend is not ServeBackend.VLLM or not serve.auto_overrides:
        return serve
    # Only the flags auto overrides add are kept, so the rendering's geometry does not matter.
    rendered_args = serve_config_vllm_args(serve, geometry=None)
    resolved_args, max_model_len = auto_serve_overrides(
        model.location, serve.max_model_len, rendered_args, revision=model.revision
    )
    extra_args = (*serve.vllm_extra_args, *resolved_args[len(rendered_args) :])
    return replace(serve, max_model_len=max_model_len, vllm_extra_args=extra_args, auto_overrides=False)


def _is_weight_file(name: str) -> bool:
    """Whether a checkpoint entry, named relative to its root, is a weight file the server loads.

    Only top-level entries count. A Hugging Face repo often ships a second copy of the same weights
    in a subdirectory (``original/`` on the Llama repos) that vLLM never reads; counting it would
    roughly double the measured size of the checkpoint.
    """
    return "/" not in name and name.endswith(_WEIGHT_FILE_SUFFIXES)


_CHECKSUM_KEYS = ("ETag", "etag", "md5Hash", "crc32c", "checksum")


def checkpoint_digest(location: str) -> str:
    """Digest an object-store checkpoint's files from listing checksums, falling back to size and mtime."""
    fs, root = url_to_fs(location)
    root_path = PurePosixPath(root.lstrip("/"))
    files = []
    for name, entry in fs.find(root, detail=True).items():
        if entry.get("type") == "directory":
            continue
        checksum = next((str(entry[key]) for key in _CHECKSUM_KEYS if entry.get(key)), None)
        if checksum is None:
            checksum = f"{entry.get('size')}:{entry.get('mtime') or entry.get('LastModified') or entry.get('updated')}"
        relative = str(PurePosixPath(name.lstrip("/")).relative_to(root_path))
        files.append((relative, checksum))
    if not files:
        raise ValueError(f"{location}: no checkpoint files to identify")
    return "sha256:" + hashlib.sha256(json.dumps(sorted(files)).encode()).hexdigest()


def inference_build_spec(serve: ServeConfig, platform: Platform) -> dict[str, Any]:
    """Return a JSON-serializable descriptor of the inference server build and its pins."""
    if serve.backend is not ServeBackend.VLLM:
        return {"backend": serve.backend.value}
    launcher = vllm_launcher(_vllm_engine_config(serve, platform, ()))
    if isinstance(launcher, IsolatedCudaVllm):
        spec: dict[str, Any] = {
            "backend": serve.backend.value,
            "launcher": "cuda",
            "source": launcher.source.value,
            "python_version": launcher.python_version,
            "extra_requirements": list(launcher.extra_requirements),
        }
        if launcher.source is VllmType.MARIN_FORK:
            spec["release"] = asdict(launcher.release)
        else:
            spec["version"] = launcher.version
            spec["nightly"] = asdict(launcher.nightly) if launcher.nightly is not None else None
    elif isinstance(launcher, IsolatedTpuVllm):
        spec = {
            "backend": serve.backend.value,
            "launcher": "tpu",
            "vllm_ref": launcher.vllm_ref,
            "tpu_inference_ref": launcher.tpu_inference_ref,
            "python_version": launcher.python_version,
            "torch_backend": launcher.torch_backend,
        }
    else:
        spec = {"backend": serve.backend.value, "launcher": type(launcher).__name__}
    if serve.vllm_session_router:
        spec["vllm_router_version"] = VLLM_ROUTER_VERSION
    return spec


@cache
def _checkpoint_file_sizes(location: str, revision: str | None) -> dict[str, int]:
    """Byte size of every file at ``location``, keyed by name relative to the checkpoint root.

    ``location`` is an object-store export directory, a local directory, or a Hugging Face repo id,
    matching :func:`auto_serve_overrides`. Reads metadata only: a directory listing or the Hub's
    file-metadata API, never the weights themselves. The two directory listings are shallow; the Hub
    reports a repo's whole tree, so its names can carry a subdirectory prefix.
    """
    if "://" in location:
        fs, path = filesystem_for(location)
        return {PurePosixPath(entry["name"]).name: entry.get("size") or 0 for entry in fs.ls(path, detail=True)}
    directory = Path(location)
    if directory.is_dir():
        return {child.name: child.stat().st_size for child in directory.iterdir() if child.is_file()}
    info = HfApi().model_info(location, revision=revision, files_metadata=True)
    return {sibling.rfilename: sibling.size or 0 for sibling in info.siblings or ()}


def _serve_host_memory(files: Mapping[str, int], ranks: int) -> str:
    """Host memory an inference worker needs to load the checkpoint described by ``files``.

    The weights count once per host, not once per rank: page cache is charged to the cgroup once no
    matter how many ranks map the same shards.
    """
    weight_bytes = sum(size for name, size in files.items() if _is_weight_file(name))
    if not weight_bytes:
        raise ValueError(
            f"no {' or '.join(_WEIGHT_FILE_SUFFIXES)} weight files among {sorted(files)}, so the serve child's "
            "host memory cannot be sized from the checkpoint; set resource_hint.memory for this model"
        )
    weight_gb = weight_bytes / _BYTES_PER_GIB
    required_gb = _CHECKPOINT_MEMORY_FACTOR * weight_gb + _HOST_MEMORY_PER_RANK_GB * ranks
    return f"{max(_MIN_SERVE_MEMORY_GB, math.ceil(required_gb))}g"


def _serve_memory(model: ModelConfig, accelerator: AcceleratorChoice) -> str:
    """The inference worker's host-memory request, from the model's own hint or its checkpoint."""
    if model.resource_hint.memory is not None:
        return model.resource_hint.memory
    # A TPU slice serves one host process for the whole slice; a GPU slice runs one rank per device.
    ranks = accelerator.gpu_count if accelerator.platform is Platform.GPU else 1
    memory = _serve_host_memory(_checkpoint_file_sizes(model.location, model.revision), ranks)
    logger.info("Sized %s serve host memory at %s from its checkpoint (%d ranks)", model.name, memory, ranks)
    return memory


def _vllm_engine_config(
    serve: ServeConfig,
    platform: Platform,
    extra_args: tuple[str, ...],
    *,
    request_timeout_seconds: float | None = None,
) -> VllmEngineConfig:
    """Build the evaluation engine settings shared by GPU and TPU workers."""
    launcher = VllmLauncherType.CUDA if platform is Platform.GPU else VllmLauncherType.TPU
    if platform is Platform.TPU and (serve.vllm_source is not None or serve.vllm_plugin_requirements):
        raise ValueError("model-specific vLLM source and plugins require GPU serving")
    source = serve.vllm_source or (VllmSource.MARIN_FORK if platform is Platform.GPU else VllmSource.UPSTREAM)
    router = (
        VllmRouterConfig(
            request_timeout_seconds=max(
                VllmRouterConfig.request_timeout_seconds,
                math.ceil(request_timeout_seconds) if request_timeout_seconds is not None else 0,
            )
        )
        if serve.vllm_session_router
        else None
    )
    return VllmEngineConfig(
        launcher=launcher,
        source=source,
        version=serve.vllm_version,
        nightly=serve.vllm_nightly,
        extra_requirements=serve.vllm_plugin_requirements,
        startup_timeout_seconds=ENDPOINT_READY_TIMEOUT_SECONDS,
        max_num_batched_tokens=(
            serve.max_num_batched_tokens
            if serve.max_num_batched_tokens is not None
            else EVAL_SERVE_MAX_NUM_BATCHED_TOKENS[platform]
        ),
        max_num_seqs=serve.max_num_seqs,
        extra_args=(*extra_args, *_QUIET_VLLM_ARGS),
        extra_metric_families=_SPECULATIVE_METRIC_FAMILIES if serve.speculative is not None else frozenset(),
        speculative=serve.speculative,
        router=router,
    )


def _vllm_environment_variables(serve: ServeConfig, platform: Platform) -> dict[str, str]:
    """Validate and render catalog-owned vLLM process settings."""
    has_process_setting = any(
        setting is not None
        for setting in (
            serve.vllm_batch_invariant,
            serve.vllm_use_flashinfer_sampler,
            serve.vllm_use_nccl_symm_mem,
            serve.pipeline_layer_partition or None,
            serve.runai_streamer_concurrency,
            serve.runai_streamer_s3_request_timeout_ms,
        )
    )
    if has_process_setting and (serve.backend is not ServeBackend.VLLM or platform is not Platform.GPU):
        raise ValueError("vLLM process settings require the vLLM backend on GPU")

    environment: dict[str, str] = {}
    if serve.vllm_batch_invariant is not None:
        environment[_VLLM_BATCH_INVARIANT_ENV] = str(int(serve.vllm_batch_invariant))
    if serve.vllm_use_flashinfer_sampler is not None:
        environment[_VLLM_FLASHINFER_SAMPLER_ENV] = str(int(serve.vllm_use_flashinfer_sampler))
    if serve.vllm_use_nccl_symm_mem is not None:
        environment[_VLLM_NCCL_SYMM_MEM_ENV] = str(int(serve.vllm_use_nccl_symm_mem))
    if serve.pipeline_layer_partition:
        environment[_VLLM_PP_LAYER_PARTITION_ENV] = ",".join(str(layers) for layers in serve.pipeline_layer_partition)
    if serve.runai_streamer_concurrency is not None:
        environment[_RUNAI_STREAMER_CONCURRENCY_ENV] = str(serve.runai_streamer_concurrency)
    if serve.runai_streamer_s3_request_timeout_ms is not None:
        environment[_RUNAI_STREAMER_S3_REQUEST_TIMEOUT_ENV] = str(serve.runai_streamer_s3_request_timeout_ms)
    return environment


def inference_config_for_model(
    model: ModelConfig,
    accelerator: AcceleratorChoice,
    *,
    env_vars: Mapping[str, str],
    priority: int,
    capability_origin: str | None = None,
    api_model: str | None = None,
    instances: int | None = None,
    broker: BrokerConfig | None = None,
    request_timeout_seconds: float | None = None,
    secret_refs: tuple[str, ...] = (),
) -> RemoteInferenceConfig:
    """Lower one model and selected accelerator into remote inference configuration."""
    if request_timeout_seconds is None:
        request_timeout_seconds = model.evaluation_request_timeout
    serve = resolved_serve_config(model)
    resolved_instances = serve.instances if instances is None else instances
    geometry = serving_geometry(serve, accelerator, model.resource_hint)
    # Multi-host TPU and multi-node GPU servers are one Iris job with one task per host,
    # while a broker worker runs one single-task server. Serve those directly; a failed
    # host stops the whole server, and the evaluator's retries are the recovery.
    multihost_tpu = accelerator.tpu_type is not None and get_tpu_topology(accelerator.tpu_type).vm_count > 1
    if (
        broker is None
        and not multihost_tpu
        and not serve.vllm_session_router
        and (geometry is None or geometry.task_count == 1)
    ):
        # Keep downstream deadlines beyond the evaluator budget, with time to relay the response.
        broker = BrokerConfig(
            worker=InferenceWorkerConfig(
                max_in_flight=_EVAL_WORKER_MAX_IN_FLIGHT,
                request_timeout_seconds=request_timeout_seconds + _BROKER_DEADLINE_MARGIN_SECONDS,
            ),
            proxy=InferenceProxyConfig(
                max_pending_requests=max(
                    _EVAL_PROXY_MIN_PENDING_REQUESTS, resolved_instances * _EVAL_WORKER_MAX_IN_FLIGHT
                ),
                request_timeout_seconds=request_timeout_seconds + 3 * _BROKER_DEADLINE_MARGIN_SECONDS,
                readiness_timeout_seconds=ENDPOINT_READY_TIMEOUT_SECONDS,
            ),
            request_lease_timeout_seconds=request_timeout_seconds + 2 * _BROKER_DEADLINE_MARGIN_SECONDS,
        )
    if serve.speculative is not None and accelerator.platform is not Platform.GPU:
        raise ValueError("speculative serving requires the GPU vLLM backend")
    vllm_environment_variables = _vllm_environment_variables(serve, accelerator.platform)
    worker_env = dict(env_vars)
    if serve.hf_hub_disable_xet:
        worker_env["HF_HUB_DISABLE_XET"] = "1"
    extra_args = serve_config_vllm_args(serve, geometry=geometry)
    max_model_len = serve.max_model_len

    hint = model.resource_hint
    cpu = hint.cpu or DEFAULT_SERVE_CPU
    memory = _serve_memory(model, accelerator)
    disk = hint.disk or DEFAULT_SERVE_DISK
    regions = [accelerator.region] if accelerator.region else None

    if accelerator.platform is Platform.GPU:
        resources = ResourceConfig.with_gpu(
            accelerator.gpu_type or "H100",
            count=accelerator.gpu_count,
            replicas=geometry.task_count if geometry is not None else 1,
            cpu=cpu,
            ram=memory,
            disk=disk,
            regions=regions,
        )
        if serve.backend is ServeBackend.VLLM:
            engine: VllmEngineConfig | LevanterEngineConfig = _vllm_engine_config(
                serve, accelerator.platform, extra_args, request_timeout_seconds=request_timeout_seconds
            )
            environment = create_environment(
                setup_scripts=[default_setup_script(packages=["marin-core"])],
                env_vars={**worker_env, **vllm_environment_variables},
                secret_refs=list(secret_refs),
            )
        else:
            engine = LevanterEngineConfig()
            environment = create_environment(extras=["gpu"], env_vars=worker_env, secret_refs=list(secret_refs))
    else:
        if accelerator.tpu_type is None:
            raise ValueError("TPU accelerator choice requires tpu_type")
        resources = ResourceConfig.with_tpu(
            accelerator.tpu_type,
            cpu=cpu,
            ram=memory,
            disk=disk,
            regions=regions,
        )
        if serve.backend is ServeBackend.VLLM:
            engine = _vllm_engine_config(
                serve, accelerator.platform, extra_args, request_timeout_seconds=request_timeout_seconds
            )
            environment = create_environment(extras=["tpu"], env_vars=worker_env, secret_refs=list(secret_refs))
        else:
            engine = LevanterEngineConfig()
            environment = create_environment(extras=["tpu"], env_vars=worker_env, secret_refs=list(secret_refs))

    return RemoteInferenceConfig(
        model=ServedModelConfig(
            weights=model.location,
            revision=model.revision,
            api_model=api_model,
            tokenizer=model.tokenizer or model.location,
            tokenizer_revision=model.effective_tokenizer_revision,
            max_model_len=max_model_len,
            tensor_parallel_size=serve.tensor_parallel_size,
            chat_template_content=serve.chat_template,
            object_store_load_mode=serve.object_store_load_mode,
        ),
        engine=engine,
        iris=IrisConfig(
            serving_geometry=geometry,
            worker_resources=resources,
            worker_environment=environment,
            endpoint_ready_timeout_seconds=ENDPOINT_READY_TIMEOUT_SECONDS,
            priority=priority,
        ),
        instances=resolved_instances,
        broker=broker,
        capability_origin=capability_origin,
    )
