# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Start inference workers through Iris."""

import argparse
import contextlib
import functools
import logging
import math
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import requests
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from fray.client import JobHandle
from fray.current_client import current_client
from fray.types import ActorConfig, Entrypoint, EnvironmentConfig, JobRequest, JobStatus, TpuConfig, create_environment
from iris.client.client import iris_ctx
from iris.client.workload import TaskStatus
from iris.cluster.client.job_info import get_job_info
from iris.cluster.setup_scripts import default_setup_script
from iris.cluster.types import PROXY_TIMEOUT_METADATA_KEY, EndpointAccess, JobName
from iris.resources.state import TaskState, is_job_finished
from rigging import telemetry
from rigging.connect import capability_path, proxy_path
from rigging.filesystem.storage_path import StoragePath
from rigging.log_setup import configure_logging
from rigging.secrets import SecretBehavior, forwarded_secrets
from rigging.timing import Deadline, Duration

from marin.inference.audio_sidecar import run_audio_sidecar
from marin.inference.auxiliary import build_auxiliary_app
from marin.inference.backend import OPENAI_API_SUFFIX, ModelSpec
from marin.inference.broker import InferenceBroker
from marin.inference.chat_template_protocol import protocol_for_chat_template
from marin.inference.config import (
    INFERENCE_JOB_TAGS,
    VLLM_DATA_PARALLEL_SIZE_FLAGS,
    AudioSidecarConfig,
    BrokerConfig,
    EffectiveServing,
    IrisConfig,
    LevanterEngineConfig,
    ObjectStoreLoadMode,
    RemoteInferenceConfig,
    ServedModelConfig,
    VllmEngineConfig,
    levanter_data_parallel_size,
    resolve_audio_device,
    uses_native_vllm_group,
)
from marin.inference.dashboard_server import (
    BackgroundServer,
    ServingInfo,
    bind_serving_socket,
    build_dashboard_app,
    serve_app_background,
)
from marin.inference.iris_tpu_vllm import RAY_PORTS, TpuRayGang, tpu_ray_gang
from marin.inference.iris_vllm import (
    iris_vllm_followers,
    iris_vllm_launch,
    notify_iris_vllm_stopped,
    restore_iris_vllm_compilation_cache,
    share_iris_vllm_compilation_cache,
    wait_for_iris_vllm_shutdown,
)
from marin.inference.model_cache import ModelPreparationError, prepare_hf_models
from marin.inference.model_feedback import model_feedback_prefix
from marin.inference.proxy import serve_inference_proxy
from marin.inference.serve import LocalInferenceSession, local_inference
from marin.inference.types import (
    WORKER_HEARTBEAT_SECONDS,
    InferenceBackendState,
    InferenceRequestProvider,
    InferenceResponseProvider,
    InferenceWorkerMetadata,
    OpenAIEndpoint,
    RunningModel,
)
from marin.inference.vllm_cache import VllmCompilationCache
from marin.inference.web_search import PARALLEL_API_KEY_SECRET, parallel_web_search_from_secret
from marin.inference.worker import InferenceWorker, run_inference_worker

logger = logging.getLogger(__name__)
_WORKER_LIFECYCLE_POLL_FAILURES = telemetry.counter("marin_inference_worker_lifecycle_poll_failures", unit="{failure}")

_TIMEOUT_POLL_SECONDS = 30
_ENDPOINT_READY_POLL_SECONDS = 2.0
# TPU followers poll the leader at most this often, so they notice shutdown quickly.
_TPU_FOLLOWER_MAX_POLL_SECONDS = 1.0
# Bound on time spent queued (pending/building) before the server job is placed.
# Distinct from the readiness timeout, which budgets server startup and only
# counts while the job is actually running.
_SECONDS_PER_HOUR = Duration.from_hours(1).to_seconds()
_ENDPOINT_PLACEMENT_TIMEOUT_SECONDS = 4 * _SECONDS_PER_HOUR
_ENDPOINT_PROBE_TIMEOUT_SECONDS = 5.0
_METADATA_MODEL = "model"
_METADATA_KIND = "kind"
_METADATA_BACKEND = "backend"
_METADATA_TENSOR_PARALLEL_SIZE = "tensor_parallel_size"
_METADATA_DATA_PARALLEL_SIZE = "data_parallel_size"
_METADATA_EXPERT_PARALLEL_SIZE = "expert_parallel_size"
_METADATA_PIPELINE_PARALLEL_SIZE = "pipeline_parallel_size"
_METADATA_TASK_COUNT = "task_count"
_METADATA_MAX_MODEL_LEN = "max_model_len"
_METADATA_STREAMING = "streaming"
_MARIN_SERVE_KIND = "marin-serve"
_CAPABILITY_TTL = Duration.from_hours(24 * 7)
_BROKER_ACTOR_MAX_CONCURRENCY = 32


class InferenceStartupPhase(StrEnum):
    PREPARATION = "preparation"
    SERVING = "serving"


class RemoteInferenceStartupError(RuntimeError):
    """Remote inference failed before yielding a usable endpoint."""

    def __init__(
        self, message: str, jobs: tuple[JobHandle, ...], *, phase: InferenceStartupPhase = InferenceStartupPhase.SERVING
    ):
        super().__init__(message)
        self.jobs = jobs
        self.phase = phase


@dataclass(frozen=True)
class RemoteInferenceSession:
    model: RunningModel
    jobs: tuple[JobHandle, ...]
    endpoint_name: str
    endpoint_health_timeout_seconds: float
    streaming: bool
    tensor_parallel_size: int
    backend_name: str
    effective_serving: EffectiveServing | None = None
    metrics_url: str | None = None
    broker: InferenceResponseProvider | None = None

    def check_alive(self) -> None:
        """Raise if managed inference has finished."""
        if self.broker is not None:
            if self.broker.status().readiness is InferenceBackendState.FINISHED:
                raise RuntimeError("Inference workers finished")
            return
        for job in self.jobs:
            status = job.status()
            if JobStatus.finished(status):
                raise RuntimeError(f"Inference job {job.job_id} finished unexpectedly with status {status}")

    def preemption_count(self) -> int:
        """Return a recovery counter, including worker interruptions that have recovered."""
        if self.broker is not None:
            return self.broker.status().recovery_count
        if not self.jobs:
            return 0
        client = iris_ctx().client
        return sum(client.job_status(JobName.from_string(str(job.job_id))).preemption_count for job in self.jobs)

    def backend_state(self) -> InferenceBackendState:
        """Return broker readiness or the direct serving jobs' aggregate lifecycle state."""
        if self.broker is not None:
            return self.broker.status().readiness
        if not self.jobs:
            return InferenceBackendState.READY

        state = InferenceBackendState.READY
        client = iris_ctx().client
        for job in self.jobs:
            job_id = JobName.from_string(str(job.job_id))
            status = client.job_status(job_id)
            if is_job_finished(status.state):
                return InferenceBackendState.FINISHED
            if not status.task_count or status.task_state_counts.get(TaskState.RUNNING, 0) != status.task_count:
                state = InferenceBackendState.RECOVERING
        if state is InferenceBackendState.READY and not client.list_endpoint_instances(self.endpoint_name):
            state = InferenceBackendState.RECOVERING
        return state

    def wait_until_ready(self, *, check_dependencies: Callable[[], None] | None = None) -> None:
        """Wait for serving tasks and the routed OpenAI endpoint to become ready."""
        endpoint_deadline: Deadline | None = None
        while True:
            if check_dependencies is not None:
                check_dependencies()
            state = self.backend_state()
            if state is InferenceBackendState.FINISHED:
                raise RuntimeError("Inference backend finished before becoming ready")
            if state is InferenceBackendState.RECOVERING:
                endpoint_deadline = None
                time.sleep(_ENDPOINT_READY_POLL_SECONDS)
                continue

            if endpoint_deadline is None:
                endpoint_deadline = Deadline.from_seconds(self.endpoint_health_timeout_seconds)
                logger.info(
                    "Inference tasks are running; probing endpoint %s for up to %.0fs",
                    self.endpoint_name,
                    self.endpoint_health_timeout_seconds,
                )
            timeout_message = (
                f"Inference endpoint {self.endpoint_name!r} did not become healthy within "
                f"{self.endpoint_health_timeout_seconds}s"
            )
            endpoint_deadline.raise_if_expired(timeout_message)
            try:
                address = iris_ctx().client.resolve_endpoint(self.endpoint_name).rstrip("/")
                response = requests.get(
                    f"{address}{OPENAI_API_SUFFIX}/models",
                    timeout=max(
                        0.001,
                        min(_ENDPOINT_PROBE_TIMEOUT_SECONDS, endpoint_deadline.remaining_seconds()),
                    ),
                )
                if response.status_code == 200:
                    return
            except requests.RequestException:
                pass
            except ConnectError as exc:
                if exc.code != Code.NOT_FOUND:
                    raise
            endpoint_deadline.raise_if_expired(timeout_message)
            time.sleep(_ENDPOINT_READY_POLL_SECONDS)


@dataclass(frozen=True)
class IrisServiceConfig:
    model: ServedModelConfig
    engine: VllmEngineConfig | LevanterEngineConfig
    iris: IrisConfig
    endpoint_name: str
    instances: int = 1
    broker: BrokerConfig | None = None
    # None removes the wall-clock deadline; the server still stops if its health check fails.
    timeout_hours: float | None = 24.0
    # Covers both the Iris proxy and dashboard upstream client for long generations.
    controller_proxy_timeout_seconds: float = 12 * 60 * 60
    port_name: str | None = "http"
    audio: AudioSidecarConfig | None = None
    default_system_prompt: str | None = None
    display_name: str | None = None

    def __post_init__(self) -> None:
        RemoteInferenceConfig(
            model=self.model,
            engine=self.engine,
            iris=self.iris,
            instances=self.instances,
            broker=self.broker,
            audio=self.audio,
        )


def _broker_config(instances: int, broker: BrokerConfig | None) -> BrokerConfig | None:
    if instances <= 0:
        raise ValueError("instances must be positive")
    if broker is not None:
        return broker
    if instances > 1:
        return BrokerConfig()
    return None


def _resolved_model(
    model: ServedModelConfig, iris: IrisConfig, *, expert_parallel_size: int | None = None
) -> tuple[ServedModelConfig, int]:
    # Resolve serving geometry inside accelerator workers.
    from marin.inference.model_preparation import (  # noqa: PLC0415
        levanter_tensor_parallel_limit,
        read_attention_heads,
        resolve_model_path,
        select_tensor_parallel_size,
    )

    # Pin the requested id as the served name before weights is overwritten with the
    # resolved cache path; otherwise model_id collapses to the path and vLLM advertises
    # (and only answers to) that path instead of the id the caller asked to serve.
    api_model = model.model_id
    weights = resolve_model_path(model.weights, iris.cache_ttl_days, model.revision)
    num_chips = iris.worker_resources.device.chip_count()
    if isinstance(iris.worker_resources.device, TpuConfig):
        num_chips *= iris.worker_resources.device.vm_count()
    geometry = iris.serving_geometry
    tp_limit = (
        num_chips if expert_parallel_size is None else levanter_tensor_parallel_limit(num_chips, expert_parallel_size)
    )
    tensor_parallel_size = geometry.tensor_parallel_size if geometry is not None else model.tensor_parallel_size
    if tensor_parallel_size is None and isinstance(iris.worker_resources.device, TpuConfig):
        if iris.worker_resources.device.vm_count() > 1:
            tensor_parallel_size = num_chips
    revision = model.revision if weights == model.weights else None
    tokenizer = model.tokenizer or model.weights
    tokenizer_revision = model.effective_tokenizer_revision
    if tensor_parallel_size is None:
        num_attention_heads, num_key_value_heads = read_attention_heads(weights, revision)
        tensor_parallel_size = select_tensor_parallel_size(num_attention_heads, tp_limit, num_key_value_heads)
    return (
        replace(
            model,
            weights=weights,
            api_model=api_model,
            tokenizer=tokenizer,
            revision=revision,
            tokenizer_revision=tokenizer_revision,
            tensor_parallel_size=tensor_parallel_size,
        ),
        num_chips,
    )


def _resolved_engine(
    engine: VllmEngineConfig | LevanterEngineConfig,
    iris: IrisConfig,
) -> VllmEngineConfig | LevanterEngineConfig:
    """Resolve the speculative vLLM model URI inside its worker."""
    if not isinstance(engine, VllmEngineConfig) or engine.speculative is None:
        return engine

    from marin.inference.model_preparation import resolve_model_path  # noqa: PLC0415

    speculative = engine.speculative
    resolved_uri = resolve_model_path(speculative.model.uri, iris.cache_ttl_days)
    return replace(
        engine,
        speculative=replace(
            speculative,
            model=replace(speculative.model, uri=resolved_uri),
        ),
    )


@contextlib.contextmanager
def _prepared_local_inference(
    model: ServedModelConfig,
    engine: VllmEngineConfig | LevanterEngineConfig,
    iris: IrisConfig,
) -> Iterator[LocalInferenceSession]:
    expert_parallel_size = engine.expert_parallel_size if isinstance(engine, LevanterEngineConfig) else None
    resolved_model, num_chips = _resolved_model(model, iris, expert_parallel_size=expert_parallel_size)
    resolved_engine = _resolved_engine(engine, iris)
    geometry = iris.serving_geometry
    if geometry is not None and isinstance(resolved_engine, VllmEngineConfig):
        # Supply geometry defaults before native arguments so existing overrides win.
        resolved_engine = replace(
            resolved_engine,
            extra_args=("--data-parallel-size", str(geometry.data_parallel_size), *resolved_engine.extra_args),
        )
    with _staged_model(resolved_model) as prepared_model:
        with local_inference(prepared_model, resolved_engine, num_chips=num_chips) as session:
            yield session


@contextlib.contextmanager
def _staged_model(model: ServedModelConfig) -> Iterator[ServedModelConfig]:
    """Yield a local copy for remote STAGE_LOCAL weights; delete it on exit. Otherwise keep the model unchanged."""
    source = StoragePath(model.weights)
    if model.object_store_load_mode is ObjectStoreLoadMode.STREAM or not source.is_remote:
        yield model
        return

    with TemporaryDirectory(prefix="marin-model-") as temporary_directory:
        local_weights = Path(temporary_directory) / "model"
        started = time.monotonic()
        logger.info("Staging model weights from %s to worker-local disk", source)
        source.download_to(str(local_weights), recursive=True, batch_size=16)
        if not local_weights.is_dir():
            raise FileNotFoundError(f"staged model directory was not created: {local_weights}")
        logger.info("Staged model weights from %s in %.1f seconds", source, time.monotonic() - started)
        yield replace(model, weights=str(local_weights))


def _server_root(model: RunningModel) -> str:
    return model.endpoint.base_url.removesuffix(OPENAI_API_SUFFIX)


def _endpoint_metadata(
    *,
    model: str,
    backend: str,
    tensor_parallel_size: int,
    streaming: bool,
    proxy_timeout_seconds: float,
    effective_serving: EffectiveServing | None = None,
) -> dict[str, str]:
    metadata = {
        _METADATA_MODEL: model,
        _METADATA_KIND: _MARIN_SERVE_KIND,
        _METADATA_BACKEND: backend,
        _METADATA_TENSOR_PARALLEL_SIZE: str(tensor_parallel_size),
        _METADATA_STREAMING: str(streaming).lower(),
        PROXY_TIMEOUT_METADATA_KEY: str(proxy_timeout_seconds),
    }
    if effective_serving is not None:
        metadata.update(
            {
                _METADATA_PIPELINE_PARALLEL_SIZE: str(effective_serving.pipeline_parallel_size),
                _METADATA_DATA_PARALLEL_SIZE: str(effective_serving.data_parallel_size or 1),
                _METADATA_TASK_COUNT: str(effective_serving.task_count),
                _METADATA_MAX_MODEL_LEN: (
                    str(effective_serving.max_model_len) if effective_serving.max_model_len is not None else ""
                ),
            }
        )
        metadata[_METADATA_TENSOR_PARALLEL_SIZE] = str(effective_serving.tensor_parallel_size)
        if effective_serving.expert_parallel_size is not None:
            metadata[_METADATA_EXPERT_PARALLEL_SIZE] = str(effective_serving.expert_parallel_size)
    return metadata


def _effective_serving(
    model: ServedModelConfig,
    engine: VllmEngineConfig | LevanterEngineConfig,
    iris: IrisConfig,
    tensor_parallel_size: int,
    instances: int = 1,
) -> EffectiveServing:
    task_count = iris.worker_resources.replicas * instances
    if isinstance(engine, LevanterEngineConfig):
        return EffectiveServing(
            tensor_parallel_size=tensor_parallel_size,
            data_parallel_size=levanter_data_parallel_size(
                iris.worker_resources.device.chip_count(), tensor_parallel_size, engine.expert_parallel_size
            ),
            pipeline_parallel_size=1,
            task_count=task_count,
            max_model_len=model.max_model_len,
            expert_parallel_size=engine.expert_parallel_size,
        )

    geometry = iris.serving_geometry
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--tensor-parallel-size", type=int, default=tensor_parallel_size)
    parser.add_argument(*VLLM_DATA_PARALLEL_SIZE_FLAGS, type=int, default=geometry.data_parallel_size if geometry else 1)
    parser.add_argument("--max-model-len", default=model.max_model_len)
    options, _ = parser.parse_known_args(engine.extra_args)
    context = options.max_model_len
    return EffectiveServing(
        tensor_parallel_size=options.tensor_parallel_size,
        data_parallel_size=options.data_parallel_size,
        pipeline_parallel_size=geometry.pipeline_parallel_size if geometry else 1,
        task_count=task_count,
        max_model_len=int(context) if context is not None and str(context).isdigit() else None,
    )


def _new_endpoint_identity() -> tuple[str, str]:
    run_id = uuid.uuid4().hex
    return run_id, f"/serve/inference-{run_id}"


def _capability_model(model: RunningModel, endpoint_name: str, capability_origin: str) -> RunningModel:
    response = iris_ctx().client.mint_endpoint_token(endpoint_name, ttl=_CAPABILITY_TTL)
    capability_url = response.capability_url or (
        f"{capability_origin.rstrip('/')}{capability_path(endpoint_name, response.token)}"
    )
    endpoint = replace(
        model.endpoint,
        base_url=f"{capability_url}{OPENAI_API_SUFFIX}",
    )
    return replace(model, endpoint=endpoint)


def _detect_chat_support(model: RunningModel) -> bool:
    try:
        response = requests.post(
            model.endpoint.url("chat/completions"),
            json={"model": model.endpoint.model, "messages": [{"role": "user", "content": "ping"}], "max_tokens": 1},
            timeout=60,
        )
    except requests.RequestException as exc:
        logger.warning("Chat-support probe failed (%s); defaulting to completion mode", exc)
        return False
    return response.status_code == 200


def _model_tool_chat_template(model: ServedModelConfig) -> str | None:
    if model.chat_template_content is not None:
        return model.chat_template_content
    # Keep tokenizer and Transformers imports inside the serving worker.
    from marin.inference.model_preparation import read_tool_chat_template  # noqa: PLC0415

    return read_tool_chat_template(model.tokenizer or model.weights, model.effective_tokenizer_revision)


def _gpus_per_task_for_iris(iris: IrisConfig) -> int:
    if iris.serving_geometry is not None:
        return iris.serving_geometry.gpus_per_task
    return iris.worker_resources.chip_count() if iris.worker_resources.device.kind == "gpu" else 0


def _dedicated_audio_endpoint_name() -> str:
    job_info = get_job_info()
    if job_info is None:
        raise RuntimeError("Dedicated audio task requires an Iris job")
    endpoint_namespace = str(job_info.job_id).strip("/").replace("/", "-")
    return f"/serve/{endpoint_namespace}-audio"


def _wait_for_dedicated_audio_endpoint(
    audio: AudioSidecarConfig,
    check_alive: Callable[[], None],
) -> str:
    """Resolve and health-check the dedicated audio task registered inside the same Iris job."""
    audio_endpoint = _dedicated_audio_endpoint_name()
    deadline = Deadline.from_seconds(audio.startup_timeout_seconds)
    while True:
        check_alive()
        deadline.raise_if_expired(
            f"Dedicated audio task endpoint {audio_endpoint!r} did not become healthy within "
            f"{audio.startup_timeout_seconds}s"
        )
        try:
            address = iris_ctx().client.resolve_endpoint(audio_endpoint).rstrip("/")
            response = requests.get(f"{address}/health", timeout=5.0)
            if response.status_code == 200:
                logger.info("Connected to dedicated audio host at %s: %s", address, response.json())
                return address
        except (requests.RequestException, ConnectError):
            pass
        time.sleep(1.0)


def _run_dedicated_audio_task(service: IrisServiceConfig) -> None:
    """Run the audio sidecar on its own dedicated GPU host inside a multi-host Iris job."""
    assert service.audio is not None
    job_info = get_job_info()
    if job_info is None:
        raise RuntimeError("Dedicated audio task requires an Iris job")
    audio_port = job_info.ports.get("http")
    # Dedicated host owns its GPUs exclusively: run unthrottled with generous pending queue
    # and dedicated GPUs for TTS (cuda:0) and STT (cuda:1 when available).
    dedicated_cfg = replace(
        service.audio,
        device="cuda:0" if service.audio.device == "auto" else service.audio.device,
        tts_target_rtf=None,
        max_pending_tts=max(service.audio.max_pending_tts, 16),
        cpu_threads=max(service.audio.cpu_threads, 8),
    )
    audio_endpoint = _dedicated_audio_endpoint_name()
    with run_audio_sidecar(dedicated_cfg, host="0.0.0.0", port=audio_port) as sidecar:
        listen_port = int(sidecar.base_url.rsplit(":", 1)[1])
        advertise_url = f"http://{job_info.advertise_host}:{listen_port}"
        with iris_ctx().registry.registered(audio_endpoint, advertise_url):
            logger.info("Registered dedicated audio host %s -> %s", audio_endpoint, advertise_url)
            _block_until_timeout(sidecar.check_alive, service.timeout_hours)


@contextlib.contextmanager
def _audio_sidecar_context(
    audio: AudioSidecarConfig | None,
    check_alive: Callable[[], None],
    *,
    iris: IrisConfig | None = None,
) -> Iterator[tuple[str | None, Callable[[], None]]]:
    """Start or connect to the optional audio sidecar and compose its liveness check."""
    if audio is None:
        yield None, check_alive
        return
    if audio.dedicated_task:
        audio_url = _wait_for_dedicated_audio_endpoint(audio, check_alive)
        yield audio_url, check_alive
        return
    resolved_audio = audio
    if audio.device == "auto" and iris is not None:
        resolved_audio = replace(
            audio, device=resolve_audio_device(audio.device, gpus_per_task=_gpus_per_task_for_iris(iris))
        )
    with run_audio_sidecar(resolved_audio) as sidecar:

        def combined_check_alive() -> None:
            check_alive()
            sidecar.check_alive()

        yield sidecar.base_url, combined_check_alive


@contextlib.contextmanager
def _register_dashboard(
    service: IrisServiceConfig,
    model: RunningModel,
    *,
    tensor_parallel_size: int,
    backend_name: str,
    streaming: bool,
    chat_template_content: str | None,
    worker_metrics_url: str | None = None,
    audio_base_url: str | None = None,
) -> Iterator[None]:
    job_info = get_job_info()
    if job_info is None:
        raise RuntimeError("Iris service must run inside an Iris job")
    ctx = iris_ctx()
    has_chat_template = service.model.chat_template_content is not None or _detect_chat_support(model)
    info = ServingInfo(
        model=model.endpoint.model,
        backend=backend_name,
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=service.model.max_model_len,
        dtype=service.model.dtype,
        has_chat_template=has_chat_template,
        endpoint=service.endpoint_name,
        streaming=streaming,
        default_system_prompt=service.default_system_prompt,
        display_name=service.display_name,
        chat_template_protocol=protocol_for_chat_template(chat_template_content),
    )
    app = build_dashboard_app(
        upstream_base_url=_server_root(model),
        model_id=model.endpoint.model,
        info=info,
        request_timeout_seconds=service.controller_proxy_timeout_seconds,
        worker_metrics_url=worker_metrics_url,
        audio_base_url=audio_base_url,
        web_search=parallel_web_search_from_secret(),
        feedback_prefix=model_feedback_prefix(),
    )
    port = job_info.ports[service.port_name.lower()] if service.port_name is not None else 0
    with bind_serving_socket(job_info.advertise_host, port) as serving_socket, serve_app_background(app, serving_socket):
        address = f"http://{job_info.advertise_host}:{serving_socket.getsockname()[1]}"
        metadata = _endpoint_metadata(
            model=model.endpoint.model,
            backend=backend_name,
            tensor_parallel_size=tensor_parallel_size,
            streaming=streaming,
            proxy_timeout_seconds=service.controller_proxy_timeout_seconds,
            effective_serving=_effective_serving(service.model, service.engine, service.iris, tensor_parallel_size),
        )
        with ctx.registry.registered(
            service.endpoint_name,
            address,
            metadata,
            access=EndpointAccess.ENDPOINT_ACCESS_LINK,
        ):
            logger.info(
                "Registered inference endpoint name=%s address=%s proxy_path=%s",
                service.endpoint_name,
                address,
                proxy_path(service.endpoint_name),
            )
            yield


def _block_until_timeout(check_alive: Callable[[], None], timeout_hours: float | None) -> None:
    deadline = math.inf if timeout_hours is None else time.monotonic() + timeout_hours * _SECONDS_PER_HOUR
    while time.monotonic() < deadline:
        check_alive()
        time.sleep(_TIMEOUT_POLL_SECONDS)


def run_iris_service(service: IrisServiceConfig) -> None:
    """Run a long-lived direct or brokered Iris endpoint."""

    configure_logging()
    job_info = get_job_info()
    if job_info is None:
        raise RuntimeError("Iris service must run inside an Iris job")
    if job_info.num_tasks != service.iris.worker_resources.replicas:
        raise ValueError("Iris task count must match the serving resource replicas")
    device = service.iris.worker_resources.device
    if isinstance(device, TpuConfig) and device.vm_count() > 1:
        _run_tpu_service(service)
        return
    if uses_native_vllm_group(service.iris.serving_geometry):
        _run_native_gpu_service(service)
        return
    broker = _broker_config(service.instances, service.broker)
    if broker is None:
        with _prepared_local_inference(service.model, service.engine, service.iris) as local_session:
            tensor_parallel_size = cast(int, local_session.tensor_parallel_size)
            # Start the co-located audio sidecar after vLLM/Levanter claims its GPU memory.
            with _audio_sidecar_context(service.audio, local_session.check_alive, iris=service.iris) as (
                audio_base_url,
                check_alive,
            ):
                with _register_dashboard(
                    service,
                    local_session.model,
                    tensor_parallel_size=tensor_parallel_size,
                    backend_name=local_session.backend_name,
                    streaming=True,
                    chat_template_content=local_session.chat_template_content,
                    worker_metrics_url=local_session.metrics_url,
                    audio_base_url=audio_base_url,
                ):
                    _block_until_timeout(check_alive, service.timeout_hours)
        return

    with remote_inference(
        RemoteInferenceConfig(
            model=service.model,
            engine=service.engine,
            iris=service.iris,
            instances=service.instances,
            broker=broker,
            audio=service.audio,
        )
    ) as session:
        with _register_dashboard(
            service,
            session.model,
            tensor_parallel_size=session.tensor_parallel_size,
            backend_name=session.backend_name,
            streaming=session.streaming,
            chat_template_content=_model_tool_chat_template(service.model),
            audio_base_url=_server_root(session.model) if service.audio is not None else None,
        ):
            _block_until_timeout(session.check_alive, service.timeout_hours)


def _vllm_model_spec(model: ServedModelConfig, num_chips: int, tensor_parallel_size: int | None) -> ModelSpec:
    return ModelSpec(
        weights=model.weights,
        api_model=model.model_id,
        num_chips=num_chips,
        tensor_parallel_size=tensor_parallel_size,
        dtype=model.dtype,
        max_model_len=model.max_model_len,
        chat_template_content=model.chat_template_content,
        tokenizer=model.tokenizer,
        revision=model.revision,
        tokenizer_revision=model.effective_tokenizer_revision,
    )


@contextlib.contextmanager
def _ready_vllm_dashboard(
    service, model, environment, *, tensor_parallel_size, backend_name, check_alive: Callable[[], None]
) -> Iterator[Callable[[], None]]:
    """Wait for vLLM and its router, start optional audio sidecar, then publish the endpoint."""
    environment.wait_until_ready()
    running_model = RunningModel(
        endpoint=OpenAIEndpoint(base_url=environment.server_url, model=model.model_id),
        tokenizer=model.tokenizer,
    )
    # Start the co-located audio sidecar only after vLLM finishes KV-cache and CUDA-graph setup.
    with _audio_sidecar_context(service.audio, check_alive, iris=service.iris) as (audio_base_url, combined_check_alive):
        with _register_dashboard(
            service,
            running_model,
            tensor_parallel_size=tensor_parallel_size,
            backend_name=backend_name,
            streaming=True,
            chat_template_content=_model_tool_chat_template(model),
            worker_metrics_url=environment.metrics_url,
            audio_base_url=audio_base_url,
        ):
            yield combined_check_alive


def _run_tpu_service(service: IrisServiceConfig) -> None:
    from marin.inference.vllm_backend import vllm_launcher  # noqa: PLC0415
    from marin.inference.vllm_server import IsolatedTpuVllm  # noqa: PLC0415

    assert isinstance(service.engine, VllmEngineConfig)
    device = service.iris.worker_resources.device
    assert isinstance(device, TpuConfig)
    launcher = vllm_launcher(service.engine)
    assert isinstance(launcher, IsolatedTpuVllm)
    follower_cache: VllmCompilationCache | None = None
    try:
        with tpu_ray_gang(
            launcher,
            # Ray's --num-cpus is an integer: round the Iris request down, minimum 1.
            cpus_per_host=max(1, math.floor(service.iris.worker_resources.cpu)),
            chips_per_host=device.chip_count(),
            timeout_seconds=service.engine.startup_timeout_seconds,
        ) as gang:
            if gang.leader:
                _serve_tpu_leader(service, gang)
            else:
                # Ray workers on this host compile into the leader's deterministic cache path.
                follower_cache = restore_iris_vllm_compilation_cache(
                    gang.identity, gang.check_alive, maximum_poll_seconds=_TPU_FOLLOWER_MAX_POLL_SECONDS
                )
                wait_for_iris_vllm_shutdown(
                    gang.identity, gang.check_alive, maximum_poll_seconds=_TPU_FOLLOWER_MAX_POLL_SECONDS
                )
    finally:
        # Remove the follower cache only after the gang stopped this host's Ray workers.
        if follower_cache is not None:
            follower_cache.close()
    if not gang.leader:
        notify_iris_vllm_stopped(gang.identity)


def _serve_tpu_leader(service: IrisServiceConfig, gang: TpuRayGang) -> None:
    from marin.inference.vllm_backend import VllmBackend  # noqa: PLC0415

    with iris_vllm_followers(gang.identity):
        model, num_chips = _resolved_model(service.model, service.iris)
        backend = VllmBackend(cast(VllmEngineConfig, _resolved_engine(service.engine, service.iris)))
        with _staged_model(model) as model:
            spec = _vllm_model_spec(model, num_chips, model.tensor_parallel_size)
            with backend.start(
                spec,
                extra_args=("--distributed-executor-backend", "ray"),
                subprocess_env=gang.subprocess_env,
                on_compilation_cache_ready=functools.partial(share_iris_vllm_compilation_cache, gang.identity),
            ) as environment:

                def base_check_alive() -> None:
                    gang.check_alive()
                    environment.check_alive()

                with _ready_vllm_dashboard(
                    service,
                    model,
                    environment,
                    tensor_parallel_size=cast(int, model.tensor_parallel_size),
                    backend_name=backend.name,
                    check_alive=base_check_alive,
                ) as check_alive:
                    _block_until_timeout(check_alive, service.timeout_hours)


def _run_native_gpu_service(service: IrisServiceConfig) -> None:
    from marin.inference.vllm_backend import VllmBackend  # noqa: PLC0415

    geometry = service.iris.serving_geometry
    assert geometry is not None
    assert isinstance(service.engine, VllmEngineConfig)
    job_info = get_job_info()
    if (
        service.audio is not None
        and service.audio.dedicated_task
        and job_info is not None
        and job_info.task_index == geometry.task_count
    ):
        _run_dedicated_audio_task(service)
        return
    model, num_chips = _resolved_model(service.model, service.iris)
    backend = VllmBackend(cast(VllmEngineConfig, _resolved_engine(service.engine, service.iris)))
    # Followers that finish staging before the leader wait for its coordinator. The leader's
    # vLLM startup waits for any followers still staging.
    with _staged_model(model) as model, iris_vllm_launch(geometry) as launch:
        spec = _vllm_model_spec(model, num_chips, None)
        with backend.start(spec, extra_args=launch.extra_cli_args, subprocess_env=launch.subprocess_env) as environment:
            if launch.is_leader:
                with iris_vllm_followers(launch):
                    with _ready_vllm_dashboard(
                        service,
                        model,
                        environment,
                        tensor_parallel_size=geometry.tensor_parallel_size,
                        backend_name=backend.name,
                        check_alive=environment.check_alive,
                    ) as check_alive:
                        _block_until_timeout(check_alive, service.timeout_hours)
            else:
                wait_for_iris_vllm_shutdown(launch, environment.check_alive)
                environment.publish_compilation_cache()
        if not launch.is_leader:
            notify_iris_vllm_stopped(launch)


_PLACED_TASK_STATES = frozenset({TaskState.ASSIGNED, TaskState.BUILDING, TaskState.RUNNING})


def _task_is_placed(task: TaskStatus) -> bool:
    if task.state not in _PLACED_TASK_STATES:
        return False
    if task.state is TaskState.RUNNING:
        return True
    # Task worker_id can be a peer label, and earlier attempts retain placement details.
    return any(
        attempt.attempt_number == task.current_attempt_number and bool(attempt.worker_id or attempt.node_name)
        for attempt in task.attempts
    )


def _wait_for_endpoint(job: JobHandle, endpoint_name: str, timeout_seconds: float) -> tuple[str, dict[str, str]]:
    """Wait for the serving job to register its endpoint.

    ``timeout_seconds`` budgets server startup after placement. Queue time is
    bounded separately, and requeue resets the startup clock.
    """

    def registered_endpoint() -> tuple[str, dict[str, str]] | None:
        endpoints = iris_ctx().client.list_endpoint_instances(endpoint_name)
        return (endpoints[0].address, dict(endpoints[0].metadata)) if endpoints else None

    return _wait_for_serving((job,), timeout_seconds, registered_endpoint)


def _wait_for_serving[T](jobs: tuple[JobHandle, ...], timeout_seconds: float, ready: Callable[[], T | None]) -> T:
    ctx = iris_ctx()
    placement_deadline = Deadline.from_seconds(_ENDPOINT_PLACEMENT_TIMEOUT_SECONDS)
    ready_deadline: Deadline | None = None
    while True:
        result = ready()
        if result is not None:
            return result
        live = [(job, state) for job in jobs if not JobStatus.finished(state := job.status())]
        if not live:
            raise RuntimeError("Inference jobs finished before becoming ready")
        placed = False
        # Iris keeps the job RUNNING after a task requeues.
        for job, state in live:
            if state is JobStatus.RUNNING:
                placed |= any(
                    _task_is_placed(task) for task in ctx.client.list_tasks(JobName.from_string(str(job.job_id)))
                )
        if placed:
            if ready_deadline is None:
                ready_deadline = Deadline.from_seconds(timeout_seconds)
            if ready_deadline.expired():
                raise TimeoutError("Timed out waiting for inference startup")
        else:
            ready_deadline = None
            if placement_deadline.expired():
                raise TimeoutError(
                    "Timed out waiting for inference jobs to be placed "
                    f"(queued for {_ENDPOINT_PLACEMENT_TIMEOUT_SECONDS:.0f}s)"
                )
        time.sleep(_ENDPOINT_READY_POLL_SECONDS)


@dataclass(frozen=True)
class PreparedInference:
    """A remote inference config after ``prepare_inference``: its Hugging Face revisions are pinned."""

    config: RemoteInferenceConfig


def prepare_inference(config: RemoteInferenceConfig) -> PreparedInference:
    """Pin Hugging Face revisions and mirror uncached weights from CPU jobs; submit no accelerator job.

    The CPU mirror runs only where its cache matches the serving placement (see ``prepare_hf_models``).

    Prepare every model a caller will serve before serving any of them, so accelerators are not
    reserved while another model downloads.

    Raises:
        RemoteInferenceStartupError: with phase PREPARATION when a revision, submission or prepare job fails.
    """
    environment = create_environment(
        setup_scripts=[default_setup_script(packages=["marin-core"])],
        env_vars=dict(config.iris.worker_environment.env_vars),
        secrets=dict(config.iris.worker_environment.secrets),
        secret_refs=list(config.iris.worker_environment.secret_refs),
        secret_behavior=config.iris.worker_environment.secret_behavior,
    )
    try:
        model, engine = prepare_hf_models(
            config.model, config.engine, config.iris, client=current_client(), environment=environment
        )
    except ModelPreparationError as exc:
        raise RemoteInferenceStartupError(str(exc), jobs=exc.jobs, phase=InferenceStartupPhase.PREPARATION) from exc
    return PreparedInference(replace(config, model=model, engine=engine))


@contextlib.contextmanager
def serve_inference(prepared: PreparedInference) -> Iterator[RemoteInferenceSession]:
    """Start accelerator inference on Iris for a prepared config and optionally expose its link URL."""
    if get_job_info() is None:
        raise RuntimeError("serve_inference must run inside an Iris job")
    config = prepared.config
    resolved_broker = _broker_config(config.instances, config.broker)
    if resolved_broker is None:
        with _start_direct_inference(config) as session:
            yield session
        return
    with _start_brokered_inference(config, resolved_broker) as session:
        yield session


@contextlib.contextmanager
def remote_inference(config: RemoteInferenceConfig) -> Iterator[RemoteInferenceSession]:
    """Prepare and serve one model.

    Callers serving several models prepare them all first instead. Preparing an already-cached model is
    a cache check, so this is also the call for a model whose weights a caller prepared earlier.
    """
    with serve_inference(prepare_inference(config)) as session:
        yield session


@contextlib.contextmanager
def _start_direct_inference(
    config: RemoteInferenceConfig,
) -> Iterator[RemoteInferenceSession]:
    model = config.model
    iris = config.iris
    run_id, endpoint_name = _new_endpoint_identity()
    service = IrisServiceConfig(
        model=model,
        engine=config.engine,
        iris=iris,
        endpoint_name=endpoint_name,
        timeout_hours=iris.task_timeout.to_seconds() / _SECONDS_PER_HOUR if iris.task_timeout is not None else None,
        port_name=None,
    )
    device = iris.worker_resources.device
    ports = RAY_PORTS if isinstance(device, TpuConfig) and device.vm_count() > 1 else ()
    job = current_client().submit(
        JobRequest(
            name=f"inference-{run_id}",
            timeout=iris.task_timeout,
            entrypoint=Entrypoint.from_callable(run_iris_service, args=(service,)),
            ports=ports,
            resources=iris.worker_resources,
            environment=_child_worker_environment(iris.worker_environment),
            max_retries_failure=iris.max_retries_failure,
            max_retries_preemption=iris.max_retries_preemption,
            max_task_failures=iris.max_retries_failure,
            priority=iris.priority,
            tags=INFERENCE_JOB_TAGS,
        )
    )
    try:
        try:
            address, metadata = _wait_for_endpoint(
                job,
                endpoint_name,
                timeout_seconds=iris.endpoint_ready_timeout_seconds,
            )
            tensor_parallel_size = int(metadata[_METADATA_TENSOR_PARALLEL_SIZE])
            backend_name = metadata[_METADATA_BACKEND]
            expert_parallel_size = metadata.get(_METADATA_EXPERT_PARALLEL_SIZE)
            effective_serving = EffectiveServing(
                tensor_parallel_size=tensor_parallel_size,
                data_parallel_size=int(metadata[_METADATA_DATA_PARALLEL_SIZE]),
                pipeline_parallel_size=int(metadata[_METADATA_PIPELINE_PARALLEL_SIZE]),
                task_count=int(metadata[_METADATA_TASK_COUNT]),
                max_model_len=int(metadata[_METADATA_MAX_MODEL_LEN]) if metadata[_METADATA_MAX_MODEL_LEN] else None,
                expert_parallel_size=int(expert_parallel_size) if expert_parallel_size is not None else None,
            )
        except Exception as exc:
            raise RemoteInferenceStartupError(
                f"Inference job {job.job_id} failed to register a usable endpoint: {exc}",
                jobs=(job,),
            ) from exc
        running_model = RunningModel(
            endpoint=OpenAIEndpoint(base_url=f"{address.rstrip('/')}{OPENAI_API_SUFFIX}", model=model.model_id),
            tokenizer=model.tokenizer,
        )
        exposed_model = (
            _capability_model(running_model, endpoint_name, config.capability_origin)
            if config.capability_origin is not None
            else running_model
        )
        yield RemoteInferenceSession(
            model=exposed_model,
            jobs=(job,),
            endpoint_name=endpoint_name,
            endpoint_health_timeout_seconds=iris.endpoint_health_timeout_seconds,
            streaming=True,
            tensor_parallel_size=tensor_parallel_size,
            backend_name=backend_name,
            effective_serving=effective_serving,
            metrics_url=f"{_server_root(exposed_model)}/metrics" if backend_name == "vllm" else None,
        )
    finally:
        _terminate_job(job)


@contextlib.contextmanager
def _worker_auxiliary_endpoint(
    worker_id: str,
    model: RunningModel,
    request_timeout_seconds: float,
    *,
    audio_base_url: str | None = None,
) -> Iterator[tuple[str, BackgroundServer]]:
    job_info = get_job_info()
    assert job_info is not None
    app = build_auxiliary_app(
        upstream_base_url=_server_root(model),
        request_timeout_seconds=request_timeout_seconds,
        audio_base_url=audio_base_url,
    )
    with bind_serving_socket(job_info.advertise_host, 0) as sock:
        address = f"http://{job_info.advertise_host}:{sock.getsockname()[1]}"
        with (
            serve_app_background(app, sock, name="inference-auxiliary") as server,
            iris_ctx().registry.registered(
                f"/serve/{worker_id}-auxiliary", address, {}, access=EndpointAccess.ENDPOINT_ACCESS_LINK
            ),
        ):
            yield address, server


def _run_broker_worker(
    worker_id: str,
    model: ServedModelConfig,
    engine: VllmEngineConfig | LevanterEngineConfig,
    iris: IrisConfig,
    broker_config: BrokerConfig,
    broker: InferenceRequestProvider,
    audio: AudioSidecarConfig | None = None,
) -> None:
    configure_logging()
    with (
        _prepared_local_inference(model, engine, iris) as local_session,
        _audio_sidecar_context(audio, local_session.check_alive, iris=iris) as (audio_base_url, check_alive),
        _worker_auxiliary_endpoint(
            worker_id,
            local_session.model,
            broker_config.worker.request_timeout_seconds,
            audio_base_url=audio_base_url,
        ) as (
            auxiliary_url,
            auxiliary_server,
        ),
    ):
        tensor_parallel_size = cast(int, local_session.tensor_parallel_size)
        broker.register_worker(
            worker_id, InferenceWorkerMetadata(tensor_parallel_size, local_session.backend_name, auxiliary_url)
        )
        worker = InferenceWorker(
            broker=broker,
            upstream=local_session.model,
            request_timeout_seconds=broker_config.worker.request_timeout_seconds,
            worker_id=worker_id,
        )
        with run_inference_worker(worker, max_in_flight=broker_config.worker.max_in_flight):
            while True:
                check_alive()
                if not auxiliary_server.is_alive():
                    raise RuntimeError("Inference auxiliary server stopped")
                time.sleep(_TIMEOUT_POLL_SECONDS)


def _child_worker_environment(environment: EnvironmentConfig) -> EnvironmentConfig:
    """Return the environment for an inference job submitted from this task.

    Inherited plaintext secrets become an explicit map without ``PARALLEL_API_KEY``,
    and ``secret_behavior`` is forced to ``ISOLATE`` so model-serving workers never
    inherit ambient OpenBao refs (such as a parent's web-search credentials). Explicit
    ``environment.secret_refs`` (for example an ``HF_TOKEN`` ref for gated weights)
    are preserved.
    """
    if environment.secret_behavior is SecretBehavior.ISOLATE:
        return environment
    supplied = {*environment.secrets, *environment.env_vars}
    inherited = forwarded_secrets(exclude={*supplied, PARALLEL_API_KEY_SECRET})
    return replace(
        environment,
        secrets={**inherited, **environment.secrets},
        secret_behavior=SecretBehavior.ISOLATE,
    )


def _submit_broker_workers(
    run_id: str,
    config: RemoteInferenceConfig,
    broker: BrokerConfig,
    request_provider: InferenceRequestProvider,
) -> list[JobHandle]:
    iris = config.iris
    client = current_client()
    jobs: list[JobHandle] = []
    with contextlib.ExitStack() as cleanup:
        for worker_index in range(config.instances):
            worker_id = f"inference-worker-{run_id}-{worker_index}"
            job = client.submit(
                JobRequest(
                    name=worker_id,
                    timeout=iris.task_timeout,
                    entrypoint=Entrypoint.from_callable(
                        _run_broker_worker,
                        args=(worker_id, config.model, config.engine, iris, broker, request_provider, config.audio),
                    ),
                    resources=iris.worker_resources,
                    environment=_child_worker_environment(iris.worker_environment),
                    max_retries_failure=broker.max_retries_failure,
                    max_retries_preemption=broker.max_retries_preemption,
                    max_task_failures=broker.max_retries_failure,
                    priority=iris.priority,
                    tags=INFERENCE_JOB_TAGS,
                )
            )
            cleanup.callback(_terminate_job, job)
            jobs.append(job)
        cleanup.pop_all()
    return jobs


def _registered_worker_metadata(request_provider: InferenceRequestProvider) -> InferenceWorkerMetadata:
    metadata_by_worker = request_provider.worker_metadata()
    if not metadata_by_worker:
        raise RuntimeError("Brokered inference became ready before a worker registered metadata")
    return next(iter(metadata_by_worker.values()))


@contextlib.contextmanager
def _expose_brokered_inference(
    config: RemoteInferenceConfig,
    broker: BrokerConfig,
    endpoint_name: str,
    request_provider: InferenceRequestProvider,
    response_provider: InferenceResponseProvider,
    worker_jobs: list[JobHandle],
    advertise_host: str,
) -> Iterator[RemoteInferenceSession]:
    model = config.model
    iris = config.iris
    proxy = broker.proxy
    _wait_for_serving(
        tuple(worker_jobs),
        iris.endpoint_ready_timeout_seconds,
        lambda: True if response_provider.status().readiness is InferenceBackendState.READY else None,
    )
    with serve_inference_proxy(
        broker=response_provider,
        model=model.model_id,
        host=advertise_host,
        port=proxy.port,
        request_timeout_seconds=proxy.request_timeout_seconds,
        readiness_timeout_seconds=proxy.readiness_timeout_seconds,
        max_pending_requests=proxy.max_pending_requests,
        response_fetch_batch_size=proxy.response_fetch_batch_size,
        server_start_timeout_seconds=proxy.server_start_timeout_seconds,
        ignored_request_fields=proxy.ignored_request_fields,
    ) as running_model:
        response = requests.get(running_model.endpoint.url("models"), timeout=proxy.readiness_timeout_seconds)
        response.raise_for_status()
        worker_metadata = _registered_worker_metadata(request_provider)
        effective_serving = _effective_serving(
            model,
            config.engine,
            iris,
            worker_metadata.tensor_parallel_size,
            instances=config.instances,
        )
        with iris_ctx().registry.registered(
            endpoint_name,
            _server_root(running_model),
            _endpoint_metadata(
                model=model.model_id,
                backend=worker_metadata.backend_name,
                tensor_parallel_size=worker_metadata.tensor_parallel_size,
                streaming=True,
                proxy_timeout_seconds=proxy.request_timeout_seconds,
                effective_serving=effective_serving,
            ),
            access=EndpointAccess.ENDPOINT_ACCESS_LINK,
        ):
            internal_model = replace(running_model, tokenizer=model.tokenizer)
            exposed_model = (
                _capability_model(internal_model, endpoint_name, config.capability_origin)
                if config.capability_origin is not None
                else internal_model
            )
            yield RemoteInferenceSession(
                model=exposed_model,
                jobs=tuple(worker_jobs),
                endpoint_name=endpoint_name,
                endpoint_health_timeout_seconds=iris.endpoint_health_timeout_seconds,
                streaming=True,
                tensor_parallel_size=worker_metadata.tensor_parallel_size,
                backend_name=worker_metadata.backend_name,
                effective_serving=effective_serving,
                broker=response_provider,
                metrics_url=(
                    f"{_server_root(internal_model)}/metrics"
                    if config.instances == 1 and worker_metadata.backend_name == "vllm"
                    else None
                ),
            )


@contextlib.contextmanager
def _start_brokered_inference(
    config: RemoteInferenceConfig,
    broker: BrokerConfig,
) -> Iterator[RemoteInferenceSession]:
    iris = config.iris
    client = current_client()
    job_info = get_job_info()
    assert job_info is not None
    run_id, endpoint_name = _new_endpoint_identity()
    broker_group = None
    worker_jobs: list[JobHandle] = []
    started = False
    try:
        broker_group = client.create_actor_group(
            InferenceBroker,
            name=f"inference-broker-{run_id}",
            count=1,
            request_lease_timeout_seconds=broker.request_lease_timeout_seconds,
            resources=broker.broker_resources,
            actor_config=ActorConfig(
                max_concurrency=_BROKER_ACTOR_MAX_CONCURRENCY,
                max_task_retries=0,
                priority=iris.priority,
                tags=INFERENCE_JOB_TAGS,
            ),
        )
        broker_handle = broker_group.wait_ready(count=1, timeout=broker.broker_ready_timeout_seconds)[0]
        request_provider = cast(InferenceRequestProvider, broker_handle)
        response_provider = cast(InferenceResponseProvider, broker_handle)
        worker_jobs = _submit_broker_workers(run_id, config, broker, request_provider)
        with (
            _watch_broker_workers(worker_jobs, request_provider),
            _expose_brokered_inference(
                config,
                broker,
                endpoint_name,
                request_provider,
                response_provider,
                worker_jobs,
                job_info.advertise_host,
            ) as session,
        ):
            started = True
            yield session
    except Exception as exc:
        if not started:
            raise RemoteInferenceStartupError(
                f"Brokered inference failed to start: {exc}",
                jobs=tuple(worker_jobs),
            ) from exc
        raise
    finally:
        with contextlib.ExitStack() as cleanup:
            if broker_group is not None:
                cleanup.callback(broker_group.shutdown)
            for job in worker_jobs:
                cleanup.callback(_terminate_job, job)


@contextlib.contextmanager
def _watch_broker_workers(jobs: list[JobHandle], broker: InferenceRequestProvider) -> Iterator[None]:
    stopped = threading.Event()

    def watch() -> None:
        while not stopped.wait(WORKER_HEARTBEAT_SECONDS):
            try:
                if all(JobStatus.finished(job.status()) for job in jobs):
                    broker.finish()
                    return
            except Exception as error:
                _WORKER_LIFECYCLE_POLL_FAILURES.add(1, attributes={"failure_kind": type(error).__name__})
                logger.warning("Could not refresh inference worker lifecycle", exc_info=True)

    thread = threading.Thread(target=watch, name="inference-worker-lifecycle", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join()


def _terminate_job(job: JobHandle) -> None:
    try:
        job.terminate()
    except Exception as exc:
        # Cancellation timeouts must not be mistaken for retryable startup timeouts.
        raise RuntimeError(f"Failed to terminate inference job job_id={job.job_id}") from exc
