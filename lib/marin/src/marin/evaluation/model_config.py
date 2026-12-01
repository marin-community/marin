# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validated model, serving, generation, and agent configuration."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import draccus
from rigging.filesystem.storage_path import StoragePath

from marin.evaluation.eval_env import EVALUATION_REQUEST_TIMEOUT_SECONDS
from marin.inference.config import (
    ObjectStoreLoadMode,
    SpeculativeServingConfig,
    VllmSource,
    resolve_tokenizer_revision,
    validate_serving_geometry_args,
)

_VLLM_ENV_NAME = re.compile(r"VLLM_[A-Z0-9_]+")
_TYPED_PROCESS_ENV = {
    "RUNAI_STREAMER_CONCURRENCY": "runai_streamer_concurrency",
    "RUNAI_STREAMER_S3_REQUEST_TIMEOUT_MS": "runai_streamer_s3_request_timeout_ms",
    "VLLM_BATCH_INVARIANT": "vllm_batch_invariant",
    "VLLM_USE_FLASHINFER_SAMPLER": "vllm_use_flashinfer_sampler",
    "VLLM_USE_NCCL_SYMM_MEM": "vllm_use_nccl_symm_mem",
}
# These settings belong to the launcher, Iris topology, or the managed compilation cache.
_LAUNCHER_VLLM_ENV = frozenset(
    {
        "VLLM_CACHE_ROOT",
        "VLLM_COMPILE_CACHE_SAVE_FORMAT",
        "VLLM_DP_MASTER_IP",
        "VLLM_DP_MASTER_PORT",
        "VLLM_DP_RANK",
        "VLLM_DP_RANK_LOCAL",
        "VLLM_DP_SIZE",
        "VLLM_ENGINE_READY_TIMEOUT_S",
        "VLLM_HOST_IP",
        "VLLM_PORT",
        "VLLM_TARGET_DEVICE",
        "VLLM_XLA_CACHE_PATH",
    }
)


class ServeBackend(StrEnum):
    """Inference backend used for evaluation."""

    VLLM = "vllm"
    LEVANTER = "levanter"


@dataclass(frozen=True)
class ResourceHint:
    """Serving resources required by a model.

    Set ``hbm_gb`` for a model that can run on either TPU or GPU; the experiment fleet chooses a
    slice with enough usable HBM. Set ``gpu`` instead for a GPU-required model. Its keys are canonical
    uppercase GPU types and its values are acceptable exact device counts, for example
    ``{"H100": 8}``. A CLI accelerator override may change the GPU shape but cannot move a
    GPU-required model onto TPU.

    ``cpu``, ``memory``, and ``disk`` override the inference worker's host-resource defaults. Leave
    ``memory`` unset unless the model needs more than its checkpoint implies: the lowering path
    otherwise sizes host memory from the checkpoint's weight files and the slice's rank count.
    """

    hbm_gb: int | None = None
    gpu: Mapping[str, int] = field(default_factory=dict)
    cpu: float | None = None
    memory: str | None = None
    disk: str | None = None

    def __post_init__(self) -> None:
        if self.hbm_gb is not None and self.gpu:
            raise ValueError("resource_hint requires at most one of hbm_gb or gpu")
        if self.hbm_gb is not None and self.hbm_gb <= 0:
            raise ValueError("resource_hint.hbm_gb must be positive")
        normalized_gpu: dict[str, int] = {}
        for gpu_type, count in self.gpu.items():
            canonical_type = gpu_type.upper()
            if canonical_type in normalized_gpu:
                raise ValueError(f"duplicate resource_hint.gpu type after normalization: {canonical_type}")
            if count <= 0 or count & (count - 1):
                raise ValueError(f"resource_hint.gpu[{gpu_type!r}] must be a positive power of two")
            normalized_gpu[canonical_type] = count
        object.__setattr__(self, "gpu", normalized_gpu)
        if self.cpu is not None and self.cpu <= 0:
            raise ValueError("resource_hint.cpu must be positive")


@dataclass(frozen=True)
class ServeConfig:
    """Model-server behavior independent of scheduler placement.

    ``backend`` selects vLLM or Levanter. Parallelism, context, and engine limits become first-class
    inference settings. ``instances`` starts independent servers behind Marin's inference broker;
    it is distinct from pipeline parallelism, which splits one server across multiple Iris tasks.
    The remaining typed vLLM fields map onto command-line flags or process settings.
    ``hf_hub_disable_xet`` selects regular HTTP for the worker's Hugging Face weight mirror when Xet
    is rate-limited. ``vllm_extra_args`` is the escape hatch for flags without a typed field.
    ``vllm_env`` sets non-secret vLLM environment variables on each GPU serving worker.
    Multi-node topology flags are owned by the launcher; a typed GPU memory limit cannot also appear
    in the escape hatch.

    When ``auto_overrides`` is true, the lowering path inspects the Hugging Face ``config.json`` to
    fill portable architecture-specific vLLM flags and clamp an explicit context length to the
    checkpoint's native limit. ``chat_template`` is literal Jinja content passed to the server.
    """

    backend: ServeBackend = ServeBackend.VLLM
    tensor_parallel_size: int | None = None
    data_parallel_size: int | None = None
    pipeline_parallel_size: int = 1
    instances: int = 1
    gpu_memory_utilization: float | None = None
    max_model_len: int | None = None
    max_num_batched_tokens: int | None = None
    max_num_seqs: int | None = None
    hf_overrides: str | None = None
    limit_mm_per_prompt: str | None = None
    tool_call_parser: str | None = None
    reasoning_parser: str | None = None
    vllm_batch_invariant: bool | None = None
    vllm_use_flashinfer_sampler: bool | None = None
    vllm_use_nccl_symm_mem: bool | None = None
    runai_streamer_concurrency: int | None = None
    runai_streamer_s3_request_timeout_ms: int | None = None
    hf_hub_disable_xet: bool = False
    vllm_source: VllmSource | None = None
    vllm_version: str | None = None
    vllm_plugin_requirements: tuple[str, ...] = ()
    object_store_load_mode: ObjectStoreLoadMode = ObjectStoreLoadMode.STREAM
    vllm_extra_args: tuple[str, ...] = ()
    vllm_env: Mapping[str, str] = field(default_factory=dict, metadata={"fingerprint_omit_value": {}})
    speculative: SpeculativeServingConfig | None = None
    chat_template: str | None = None
    auto_overrides: bool = True

    def __post_init__(self) -> None:
        if self.vllm_source is VllmSource.UPSTREAM and not self.vllm_version:
            raise ValueError("upstream vLLM serving requires an exact vllm_version")
        if self.vllm_version is not None and self.vllm_source is not VllmSource.UPSTREAM:
            raise ValueError("vllm_version requires vllm_source=upstream")
        if self.backend is not ServeBackend.VLLM and (self.vllm_source is not None or self.vllm_plugin_requirements):
            raise ValueError("vLLM source and plugins require the vLLM backend")
        if self.vllm_env and self.backend is not ServeBackend.VLLM:
            raise ValueError("vllm_env requires the vLLM backend")
        for key, value in self.vllm_env.items():
            if (field_name := _TYPED_PROCESS_ENV.get(key)) is not None:
                raise ValueError(f"Set {key} through serve.{field_name}.")
            if key in _LAUNCHER_VLLM_ENV:
                raise ValueError(f"The launcher manages {key}. Remove it from vllm_env.")
            if key == "VLLM_API_KEY":
                raise ValueError("vllm_env cannot contain credentials such as VLLM_API_KEY")
            if not isinstance(key, str) or _VLLM_ENV_NAME.fullmatch(key) is None:
                raise ValueError(f"vllm_env keys must be VLLM_ environment variable names, got {key!r}")
            if not isinstance(value, str) or "\x00" in value:
                raise ValueError(f"vllm_env[{key!r}] must be a string without null bytes")
        if self.pipeline_parallel_size < 1:
            raise ValueError("pipeline_parallel_size must be >= 1")
        if self.instances < 1:
            raise ValueError("instances must be >= 1")
        for name in ("tensor_parallel_size", "data_parallel_size"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name} must be positive")
        if self.pipeline_parallel_size > 1:
            if self.backend is not ServeBackend.VLLM:
                raise ValueError("pipeline parallelism requires the vLLM backend")
            if self.tensor_parallel_size is None:
                raise ValueError("pipeline parallelism requires an explicit tensor_parallel_size")
            if self.instances > 1:
                raise ValueError("pipeline parallelism requires instances=1")
            validate_serving_geometry_args(self.vllm_extra_args)
        if self.gpu_memory_utilization is not None:
            if not 0 < self.gpu_memory_utilization <= 1:
                raise ValueError("gpu_memory_utilization must be in (0, 1]")
            if self.backend is not ServeBackend.VLLM:
                raise ValueError("gpu_memory_utilization requires the vLLM backend")
            if has_vllm_option(self.vllm_extra_args, "--gpu-memory-utilization"):
                raise ValueError("gpu_memory_utilization conflicts with --gpu-memory-utilization in extra args")
        if self.speculative is not None:
            if self.backend is not ServeBackend.VLLM:
                raise ValueError("speculative serving requires the vLLM backend")
            if has_vllm_option(self.vllm_extra_args, "--speculative-config"):
                raise ValueError("speculative serving conflicts with --speculative-config in extra args")
        if self.runai_streamer_s3_request_timeout_ms is not None:
            if self.runai_streamer_s3_request_timeout_ms <= 0:
                raise ValueError("runai_streamer_s3_request_timeout_ms must be positive")
            if self.backend is not ServeBackend.VLLM:
                raise ValueError("runai_streamer_s3_request_timeout_ms requires the vLLM backend")
        if self.runai_streamer_concurrency is not None:
            if self.runai_streamer_concurrency <= 0:
                raise ValueError("runai_streamer_concurrency must be positive")
            if self.backend is not ServeBackend.VLLM:
                raise ValueError("runai_streamer_concurrency requires the vLLM backend")


@dataclass(frozen=True)
class GenerationConfig:
    """Per-model generation settings for evaluation clients.

    ``max_gen_toks`` sets the Evalchemy generation limit and Harbor agent output budget.
    ``extra_gen_kwargs`` apply only to Evalchemy. ``chat_template_kwargs`` are render-time template
    arguments forwarded on the Evalchemy chat route; an Evalchemy launch file overrides these per
    key. ``thinking_off_template_kwargs`` translates a benchmark's ``enable_thinking=false`` into
    the model's lowest supported reasoning setting when its template cannot disable reasoning.
    """

    max_gen_toks: int | None = None
    extra_gen_kwargs: Mapping[str, str] = field(default_factory=dict)
    chat_template_kwargs: Mapping[str, bool | str] = field(default_factory=dict)
    thinking_off_template_kwargs: Mapping[str, bool | str] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentConfig:
    """Harbor agent arguments applied when an experiment resolves an agentic definition."""

    agent_kwargs: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelConfig:
    """A model the launcher can serve and evaluate: where its weights live and how to serve/query it.

    ``name`` is the slash-free launch identity used in Iris job names and record paths. ``location``
    is an HF repo id or an object-store (``gs://``/``s3://``) HF-format export directory, while
    ``identity`` pins the producer of a resolved artifact. An object-store location requires
    ``tokenizer`` because the eval client loads its tokenizer through HF. ``revision`` pins an
    immutable checkpoint for a base HF model. ``tokenizer_revision`` pins the tokenizer repository.
    When ``tokenizer`` is omitted, it defaults to ``location`` and its revision defaults to
    ``revision``. ``apply_chat_template`` selects curated chat or completion protocols.
    ``resource_hint`` states where the model is compatible; ``serve``
    states how its inference server behaves. ``generation`` and ``agent`` are experiment-definition
    inputs and never affect inference placement. ``evaluation_num_concurrent`` limits the number of
    in-flight curated requests to this model's endpoint without changing benchmark semantics.
    """

    name: str
    location: str
    identity: str | None = None
    revision: str | None = None
    tokenizer: str | None = None
    tokenizer_revision: str | None = None
    apply_chat_template: bool = True
    resource_hint: ResourceHint = field(default_factory=ResourceHint)
    serve: ServeConfig = field(default_factory=ServeConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    evaluation_num_concurrent: int | None = None
    evaluation_request_timeout: float = field(
        default=EVALUATION_REQUEST_TIMEOUT_SECONDS,
        metadata={"fingerprint_omit_value": EVALUATION_REQUEST_TIMEOUT_SECONDS},
    )

    def __post_init__(self) -> None:
        if "/" in self.name:
            raise ValueError("model name cannot contain '/'")
        if self.evaluation_num_concurrent is not None and self.evaluation_num_concurrent <= 0:
            raise ValueError("evaluation_num_concurrent must be positive")
        if self.evaluation_request_timeout <= 0:
            raise ValueError("evaluation_request_timeout must be positive")
        if self.serve.pipeline_parallel_size > 1 and not self.resource_hint.gpu:
            raise ValueError("pipeline parallelism requires resource_hint.gpu")

    @property
    def effective_tokenizer_revision(self) -> str | None:
        """Revision owned by the configured or default tokenizer repository."""
        return resolve_tokenizer_revision(self.revision, self.tokenizer, self.tokenizer_revision)


def has_vllm_option(args: tuple[str, ...], option: str) -> bool:
    """Whether ``args`` already specifies a vLLM option in either CLI spelling."""
    return any(arg == option or arg.startswith(f"{option}=") for arg in args)


def serve_config_vllm_env(serve: ServeConfig) -> dict[str, str]:
    """Render explicit vLLM process settings for an Iris GPU worker."""
    environment = dict(serve.vllm_env)
    for key, name in _TYPED_PROCESS_ENV.items():
        if (value := getattr(serve, name)) is not None:
            environment[key] = str(int(value))
    return environment


def serve_config_vllm_args(serve: ServeConfig) -> tuple[str, ...]:
    """Render a :class:`ServeConfig`'s typed serve knobs into ``vllm serve`` flags.

    The typed knobs (``hf_overrides``, ``limit_mm_per_prompt``, ``tool_call_parser``,
    ``reasoning_parser``, ``data_parallel_size``) come first, then the explicit ``vllm_extra_args``
    escape hatch. An explicit ``vllm_extra_args`` entry wins: a typed knob is skipped when its flag is
    already present there, so a hand-tuned value is never duplicated. ``tensor_parallel_size``,
    ``max_model_len``, ``max_num_batched_tokens``, ``max_num_seqs``, ``chat_template``, and
    ``auto_overrides`` are consumed by serving configuration or lowering rather than rendered as
    extra flags. ``vllm_batch_invariant``, ``vllm_use_flashinfer_sampler`` and ``vllm_use_nccl_symm_mem``
    become GPU-worker process settings. ``--trust-remote-code`` is not rendered here: the native
    server forces it on for every evaluated model.
    """
    explicit = tuple(serve.vllm_extra_args)
    derived: list[str] = []

    def add(option: str, *values: str) -> None:
        if not has_vllm_option(explicit, option):
            derived.extend((option, *values))

    if serve.data_parallel_size is not None and serve.pipeline_parallel_size == 1:
        add("--data-parallel-size", str(serve.data_parallel_size))
    if serve.gpu_memory_utilization is not None:
        add("--gpu-memory-utilization", str(serve.gpu_memory_utilization))
    if serve.hf_overrides is not None:
        add("--hf-overrides", serve.hf_overrides)
    if serve.limit_mm_per_prompt is not None:
        add("--limit-mm-per-prompt", serve.limit_mm_per_prompt)
    if serve.reasoning_parser is not None:
        add("--reasoning-parser", serve.reasoning_parser)
    if serve.tool_call_parser is not None:
        # vLLM only honors a tool-call parser when auto tool choice is enabled.
        add("--enable-auto-tool-choice")
        add("--tool-call-parser", serve.tool_call_parser)
    return (*derived, *explicit)


def load_model_config(path: Path) -> ModelConfig:
    """Load one model catalog file, rejecting fields outside the configuration schema."""
    with StoragePath(str(path)).open("r") as handle:
        return draccus.load(ModelConfig, handle)


def scan_model_configs(root: Path) -> dict[str, ModelConfig]:
    """Load every ``*.yaml`` under ``root`` into a ``{name: ModelConfig}`` registry.

    Files and directories whose names start with ``_`` or ``.`` are skipped (``_patterns.yaml``,
    ``README``-adjacent scratch). A ``name`` collision across two files is an error: the catalog keys
    by ``ModelConfig.name``, so a duplicate would silently shadow one entry.
    """
    configs: dict[str, ModelConfig] = {}
    for path in sorted(root.rglob("*.yaml")):
        if any(part.startswith(("_", ".")) for part in path.relative_to(root).parts):
            continue
        config = load_model_config(path)
        if config.name in configs:
            raise ValueError(f"duplicate model name {config.name!r} in catalog: {path} and an earlier file")
        configs[config.name] = config
    return configs
