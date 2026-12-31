# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Iris subcommand for ``marin-serve``.

Submits a single Iris job that boots a serving backend on a TPU slice or GPU allocation and
registers a browser dashboard + OpenAI-compatible endpoint through the controller proxy. The job
stops itself after ``--timeout-hours`` so a forgotten server frees its slice; ``--no-timeout``
keeps a persistent endpoint up until the job is cancelled.

Examples::

    marin-serve iris Qwen/Qwen3-0.6B --cluster marin --tpu v6e-8
    marin-serve iris Qwen/Qwen3-0.6B --cluster marin --tpu v6e-8 --backend levanter
    marin-serve iris gs://my-bucket/ckpt --tpu v5litepod-8 --chat-template delphi_v0.jinja2
    marin-serve iris Qwen/Qwen3-0.6B --cluster marin --gpu H100x8 --target-cluster cw-rno2a

``--backend`` picks the stack that answers requests: ``vllm`` (default) runs vLLM as a
subprocess, ``levanter`` runs Levanter's inference engine in-process on the slice's chips. Both
expose the same OpenAI API through the same dashboard, so serving one model under each and
pointing one client at both endpoints compares them directly.

``--gpu`` and ``--tpu`` are mutually exclusive (the default is TPU ``v6e-8``). On the vLLM GPU
path CUDA vLLM is provisioned in an isolated ``uv`` tool env — stock PyPI vLLM at ``--vllm-version``,
or Marin's vLLM fork with ``--vllm-source marin-fork`` (needed for Marin-custom architectures like
grug_moe); on the vLLM TPU path, vLLM always runs from an isolated ``uv`` tool env holding Marin's
forked TPU vLLM, so the worker venv only needs the ``tpu`` extra for the serving glue's JAX/libtpu.
The Levanter backend needs no vLLM at all: it serves from the worker venv's JAX.

``--cluster`` selects the controller to submit to; ``--target-cluster`` federates the job to a
named peer. The slice's tensor-parallel size and (for clamped-RoPE models) max sequence length are
inferred automatically; override with ``--tensor-parallel-size`` / ``--max-model-len``. Once the
endpoint is ready, the command always mints and prints an endpoint-scoped capability URL.
"""

import contextlib
import importlib.metadata
import logging
import math
import re
import shlex
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path

import click
import requests
from click.core import ParameterSource
from fray.iris_backend import FrayIrisClient, convert_constraints, convert_resources, resolve_coscheduling
from fray.types import ANY_REGION, GpuConfig, JobTags, ResourceConfig, create_environment
from iris.cli.connect import connect_controller, format_cluster_flag
from iris.cli.job import build_tpu_alternatives, parse_gpu_spec
from iris.cli.tracking import description_option, tracking_options
from iris.client.client import IrisClient, Job
from iris.cluster.controller.auth import MAX_ENDPOINT_TOKEN_TTL_SECONDS
from iris.cluster.secrets import (
    InsecureSecretError,
    format_insecure_secret_error,
    insecure_secret_enabled,
)
from iris.cluster.tpu_topology import get_tpu_topology
from iris.cluster.types import (
    Entrypoint,
    EnvironmentSpec,
    JobCategory,
    is_job_finished,
)
from iris.rpc import job_pb2
from iris.rpc.proto_display import priority_band_value
from rigging.config_discovery import find_project_root
from rigging.connect import capability_path, proxy_path
from rigging.secrets import SecretBehavior, resolve_secret_spec
from rigging.timing import Duration

from marin.inference.config import (
    DEFAULT_AUDIO_DEVICE,
    DEFAULT_AUDIO_MAX_PENDING_TTS,
    DEFAULT_AUDIO_TTS_TARGET_RTF,
    DEFAULT_CUDA_VLLM_VERSION,
    DEFAULT_LEVANTER_EXPERT_PARALLEL_SIZE,
    DEFAULT_TTS_MODEL,
    VLLM_DATA_PARALLEL_SIZE_FLAGS,
    WORKER_PYTHON_VERSION,
    AudioSidecarConfig,
    BrokerConfig,
    InferenceProxyConfig,
    InferenceWorkerConfig,
    IrisConfig,
    LevanterEngineConfig,
    ServedModelConfig,
    ServingGeometry,
    VllmEngineConfig,
    VllmLauncherType,
    VllmRouterConfig,
    VllmSource,
    load_vllm_metric_family_additions,
    normalize_vllm_option,
    parse_tokenizer_spec,
)
from marin.inference.iris import IrisServiceConfig, run_iris_service
from marin.inference.iris_tpu_vllm import RAY_PORTS
from marin.inference.model_cache import ModelPreparationError, prepare_hf_models
from marin.inference.vllm_release import load_vllm_gpu_release

# The GPU serve worker only runs the dashboard/registry glue plus a `vllm serve`
# subprocess; CUDA vLLM is provisioned in an isolated uv-tool env (not the workspace
# lock), so the worker venv needs no accelerator extra at all — base Marin suffices.
_GPU_WORKER_EXTRAS: tuple[str, ...] = ()
# Levanter serves in-process, so the worker venv needs the accelerator's JAX and nothing else:
# marin-core already depends on marin-levanter[serve] for the FastAPI/uvicorn surface.
_LEVANTER_TPU_EXTRAS = ("tpu",)
_LEVANTER_GPU_EXTRAS = ("gpu",)
_ENDPOINT_READY_POLL_SECONDS = 5.0
_BROKER_WORKER_TIMEOUT_FRACTION = 0.9
_BROKER_LEASE_TIMEOUT_FRACTION = 0.95
_MAX_CAPABILITY_TTL_HOURS = MAX_ENDPOINT_TOKEN_TTL_SECONDS / 3600

# vLLM flags whose values belong to a top-level serving option. Passing one through
# --vllm-arg leaves the matching ServedModelConfig field unset, so vLLM and the serving
# worker disagree about the model name or tokenizer.
_VLLM_ARG_OWNED_OPTIONS = {
    "--served-model-name": "Use --served-model-name, not --vllm-arg=--served-model-name.",
    "--tokenizer": "Use --tokenizer, not --vllm-arg=--tokenizer.",
    "--tokenizer-revision": "Use --tokenizer, not --vllm-arg=--tokenizer-revision.",
}

# Options that only mean something to one backend, by Click parameter name. Passing one to the
# other backend is a mistake worth failing on, but several carry non-None defaults, so only a
# value the user actually typed counts (hence the ParameterSource check in reject_backend_options).
_VLLM_ONLY_OPTIONS = {
    "vllm_version": "--vllm-version",
    "vllm_source": "--vllm-source",
    "vllm_release": "--vllm-release",
    "session_router": "--session-router",
    "data_parallel_size": "--data-parallel-size",
    "vllm_args": "--vllm-arg",
    "vllm_metrics_config": "--vllm-metrics-config",
    "max_num_batched_tokens": "--max-num-batched-tokens",
}
LEVANTER_EXPERT_PARALLEL_SIZE_FLAG = "--levanter-expert-parallel-size"
levanter_expert_parallel_option = click.option(
    LEVANTER_EXPERT_PARALLEL_SIZE_FLAG,
    type=click.IntRange(min=1),
    default=DEFAULT_LEVANTER_EXPERT_PARALLEL_SIZE,
    help="Number of expert shards for the Levanter backend.",
)


def audio_sidecar_options(command):
    """Attach the shared co-located TTS/STT sidecar options to a Click command."""
    options = (
        click.option(
            "--audio-dedicated-host",
            is_flag=True,
            default=False,
            help="Run the audio sidecar on its own dedicated host task in the same Iris job (zero LLM contention).",
        ),
        click.option(
            "--tts-target-rtf",
            type=float,
            default=DEFAULT_AUDIO_TTS_TARGET_RTF,
            help=(
                "Steady-state real-time factor cap after the initial 1 s burst (0 disables pacing). "
                "Reduces GPU contention with co-located LLM serving."
            ),
        ),
        click.option(
            "--max-pending-tts",
            type=int,
            default=DEFAULT_AUDIO_MAX_PENDING_TTS,
            help="Maximum concurrent plus queued TTS requests before returning HTTP 429.",
        ),
        click.option(
            "--audio-device",
            default=DEFAULT_AUDIO_DEVICE,
            help=(
                "Device for the co-located audio sidecar ('auto' picks the last local GPU off DP rank 0, "
                "or cuda:N/cpu)."
            ),
        ),
        click.option(
            "--stt-model",
            default=None,
            help=(
                "Optional hosted Whisper STT model served at /v1/audio/transcriptions "
                "(browser WebGPU Whisper is always available)."
            ),
        ),
        click.option(
            "--tts-voice",
            default=None,
            help="Default voice ID for /v1/audio/speech (default: Ryan).",
        ),
        click.option(
            "--tts-model",
            default=None,
            help=(
                "Co-located Qwen3-TTS model served at /v1/audio/speech on the leader's GPU headroom "
                f"(default when --tts is set: {DEFAULT_TTS_MODEL})."
            ),
        ),
        click.option(
            "--tts",
            is_flag=True,
            default=False,
            help=f"Enable the co-located hosted TTS sidecar ({DEFAULT_TTS_MODEL}).",
        ),
    )
    for opt in options:
        command = opt(command)
    return command


def build_audio_sidecar_config(
    *,
    tts: bool = False,
    tts_model: str | None = None,
    tts_voice: str | None = None,
    stt_model: str | None = None,
    audio_device: str = DEFAULT_AUDIO_DEVICE,
    max_pending_tts: int = DEFAULT_AUDIO_MAX_PENDING_TTS,
    tts_target_rtf: float | None = DEFAULT_AUDIO_TTS_TARGET_RTF,
    audio_dedicated_host: bool = False,
) -> AudioSidecarConfig | None:
    """Validate CLI audio flags into an ``AudioSidecarConfig``, or None when audio is off."""
    resolved_tts_model = tts_model or (DEFAULT_TTS_MODEL if tts else None)
    if not resolved_tts_model and not stt_model:
        return None
    normalized_rtf = tts_target_rtf if tts_target_rtf and tts_target_rtf > 0 else None
    try:
        return AudioSidecarConfig(
            tts_model=resolved_tts_model,
            tts_voice=tts_voice,
            stt_model=stt_model,
            device=audio_device,
            max_pending_tts=max_pending_tts,
            tts_target_rtf=normalized_rtf,
            dedicated_task=audio_dedicated_host,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


_LEVANTER_ONLY_OPTIONS = {
    "max_seqs": "--max-seqs",
    "page_size": "--page-size",
    "hbm_utilization": "--hbm-utilization",
    "levanter_expert_parallel_size": LEVANTER_EXPERT_PARALLEL_SIZE_FLAG,
}


def reject_backend_options(backend: str, options: dict[str, str]) -> None:
    """Fail if the user typed an option belonging to a backend they did not select."""
    ctx = click.get_current_context()
    typed = [flag for name, flag in options.items() if ctx.get_parameter_source(name) == ParameterSource.COMMANDLINE]
    if typed:
        raise click.ClickException(f"{', '.join(typed)} cannot be used with --backend {backend}.")


def parse_tokenizer_option(spec: str | None) -> tuple[str | None, str | None]:
    """Parse a ``--tokenizer`` value, reporting an invalid spec as a CLI error."""
    try:
        return parse_tokenizer_spec(spec)
    except ValueError as error:
        raise click.ClickException(str(error)) from error


@dataclass(frozen=True)
class ServingPlan:
    """How to serve on this slice: which backend, on what device, in which worker environment."""

    engine: VllmEngineConfig | LevanterEngineConfig
    worker_extras: tuple[str, ...]
    tpu_types: tuple[str, ...] = ()
    gpu_type: str | None = None
    gpu_count: int | None = None


def _resolve_serving_plan(
    *,
    backend: str,
    tpu: str,
    gpu: str | None,
    in_checkout: bool,
    task_image: str | None,
    cuda_vllm_version: str,
    vllm_source: VllmSource,
    vllm: VllmEngineConfig,
    levanter: LevanterEngineConfig,
    extras: tuple[str, ...],
) -> ServingPlan:
    """Pick the backend, the slice's device, and the extras the worker venv needs to run it.

    ``vllm`` and ``levanter`` arrive carrying the knobs the user set; what is decided here is which
    of them serves, and where its runtime comes from. Levanter computes in the worker venv, so that
    venv carries the accelerator's JAX and nothing else; vLLM runs as a subprocess, either from the
    vllm on the worker's PATH (a GPU task image) or from an isolated uv-tool env (the TPU forks or
    the CUDA fork/upstream release).
    """
    if vllm_source is VllmSource.MARIN_FORK and (gpu is None or backend != "vllm"):
        raise click.ClickException("--vllm-source marin-fork requires --gpu with the vLLM backend.")
    if vllm.router is not None and backend != "vllm":
        raise click.ClickException("--session-router requires the vLLM backend")
    if gpu is not None:
        if not in_checkout:
            raise click.ClickException(
                "marin-serve iris --gpu serves from a marin checkout (the worker runs marin-core from "
                "it); none was found. Run marin-serve from inside a marin checkout."
            )
        try:
            gpu_type, gpu_count = parse_gpu_spec(gpu)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        if backend == "levanter":
            return ServingPlan(levanter, (*_LEVANTER_GPU_EXTRAS, *extras), gpu_type=gpu_type, gpu_count=gpu_count)
        # Provision CUDA vLLM in an isolated uv-tool env unless the operator brought a prebuilt
        # --task-image, which is expected to ship its own vLLM on PATH.
        if task_image is None:
            source = vllm_source
            version = cuda_vllm_version if source is VllmSource.UPSTREAM else None
            vllm = replace(vllm, launcher=VllmLauncherType.CUDA, source=source, version=version)
        return ServingPlan(vllm, (*_GPU_WORKER_EXTRAS, *extras), gpu_type=gpu_type, gpu_count=gpu_count)

    tpu_types = tuple(build_tpu_alternatives(tpu))
    if not tpu_types:
        raise click.ClickException("--tpu must specify at least one TPU variant.")
    try:
        ResourceConfig.with_tpu(tpu_types)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    for tpu_type in tpu_types:
        topology = get_tpu_topology(tpu_type)
        if topology.vm_count != 1 and backend != "vllm":
            raise click.ClickException(
                f"{tpu_type!r} is a multi-host slice (vm_count={topology.vm_count}); the Levanter backend supports "
                f"single-host slices only (e.g. v6e-8, v5litepod-8)."
            )
    if backend == "levanter":
        return ServingPlan(
            levanter,
            (*_LEVANTER_TPU_EXTRAS, *extras),
            tpu_types=tpu_types,
        )
    # The forked TPU vLLM always runs from an isolated uvx env (it is not in the workspace lock),
    # so the worker venv only needs the `tpu` extra for the serving glue's jax/libtpu.
    vllm = replace(vllm, launcher=VllmLauncherType.TPU)
    return ServingPlan(vllm, ("tpu", *extras), tpu_types=tpu_types)


def _apply_data_parallel_size(
    plan: ServingPlan,
    *,
    backend: str,
    tensor_parallel_size: int | None,
    data_parallel_size: int | None,
) -> tuple[ServingPlan, ServingGeometry | None]:
    if data_parallel_size is None:
        return plan, None
    if backend != "vllm" or tensor_parallel_size is None:
        raise click.ClickException("--data-parallel-size requires --backend vllm and --tensor-parallel-size")
    if tensor_parallel_size < 1:
        raise click.ClickException("--tensor-parallel-size must be positive")
    if plan.gpu_count is not None:
        return (
            plan,
            ServingGeometry(
                tensor_parallel_size=tensor_parallel_size,
                data_parallel_size=data_parallel_size,
                pipeline_parallel_size=1,
                gpus_per_task=plan.gpu_count,
            ),
        )
    if data_parallel_size > 1 and any(get_tpu_topology(tpu_type).vm_count > 1 for tpu_type in plan.tpu_types):
        raise click.ClickException("multi-host TPU serving does not support --data-parallel-size > 1")
    chips_needed = tensor_parallel_size * data_parallel_size
    for tpu_type in plan.tpu_types:
        chips = get_tpu_topology(tpu_type).chip_count
        if chips_needed > chips:
            raise click.ClickException(
                f"--tensor-parallel-size x --data-parallel-size needs {chips_needed} chips, but {tpu_type} has {chips}"
            )
    assert isinstance(plan.engine, VllmEngineConfig)
    dp_flag = VLLM_DATA_PARALLEL_SIZE_FLAGS[0]
    if any(normalize_vllm_option(arg.partition("=")[0]) == dp_flag for arg in plan.engine.extra_args):
        raise click.ClickException("pass --data-parallel-size directly, not also in --vllm-arg")
    updated = replace(
        plan,
        engine=replace(plan.engine, extra_args=(dp_flag, str(data_parallel_size), *plan.engine.extra_args)),
    )
    return updated, None


def _default_job_name(model: str) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", model.rsplit("/", 1)[-1].lower()).strip("-")[:24]
    suffix = uuid.uuid4().hex[:6]
    return f"serve-{slug}-{suffix}" if slug else f"serve-{suffix}"


def _marin_core_version() -> str:
    """Installed ``marin-core`` version, used to pin the checkout-free worker install."""
    return importlib.metadata.version("marin-core")


def _checkout_free_setup_script(marin_version: str, extras: tuple[str, ...]) -> str:
    """Build a fresh venv and install ``marin-core`` from PyPI at ``marin_version``.

    The worker installs the launching CLI's exact ``marin-core`` version so cloudpickled
    entrypoints stay compatible. ``--torch-backend cpu`` routes torch/torchvision to the
    CPU PyTorch index (jax and libtpu do TPU compute; torch is only a dependency).
    """
    extras_suffix = f"[{','.join(extras)}]" if extras else ""
    spec = f"marin-core{extras_suffix}=={marin_version}"
    return (
        "set -e\n"
        f'uv venv "$IRIS_VENV" --python {WORKER_PYTHON_VERSION}\n'
        f'uv pip install --python "$IRIS_VENV" --link-mode symlink --torch-backend cpu {shlex.quote(spec)}\n'
    )


def _prepared_direct_service(
    service: IrisServiceConfig,
    placement: ResourceConfig,
    workspace_dir: Path | None,
    client: IrisClient,
    secrets: dict[str, str],
    tags: JobTags,
    *,
    secret_behavior: SecretBehavior = SecretBehavior.INHERIT,
) -> IrisServiceConfig:
    regions = placement.regions
    if not placement.target_cluster and (
        isinstance(placement.device, GpuConfig) or not regions or len(regions) != 1 or ANY_REGION in regions
    ):
        click.echo(
            "Warning: skipping CPU model preparation because the serving cache location is not pinned; "
            "weights will download on the serving worker. Set --target-cluster for GPUs, or a single --region for TPUs.",
            err=True,
        )
        return service
    setup_scripts = None if workspace_dir is not None else [_checkout_free_setup_script(_marin_core_version(), ())]
    environment = create_environment(
        workspace=str(workspace_dir or Path.cwd()),
        setup_scripts=setup_scripts,
        # Xet transfers can hang indefinitely on TPU-host CPU workers; plain HTTP downloads do not.
        env_vars={"HF_HUB_DISABLE_XET": "1"},
        secrets={name: value for name, value in secrets.items() if name == "HF_TOKEN"},
        secret_behavior=secret_behavior,
        secret_refs=list(service.iris.worker_environment.secret_refs),
    )
    click.echo("Preparing Hugging Face weights on CPU before reserving accelerators...")
    try:
        model, engine = prepare_hf_models(
            service.model,
            service.engine,
            replace(service.iris, worker_resources=placement),
            client=FrayIrisClient.from_iris_client(client),
            environment=environment,
            tags=tags,
        )
    except ModelPreparationError as exc:
        raise click.ClickException(str(exc)) from exc
    return replace(service, model=model, engine=engine)


def _resolve_chat_template(spec: str | None) -> str | None:
    if spec is None:
        return None
    if spec.startswith(("http://", "https://")):
        response = requests.get(spec, timeout=30)
        response.raise_for_status()
        return response.text
    path = Path(spec)
    if not path.is_file():
        raise click.ClickException(f"--chat-template {spec!r} is not a readable file or a http(s) URL.")
    return path.read_text()


def _wait_for_endpoint(client: IrisClient, job: Job, endpoint_name: str, timeout_seconds: float) -> str:
    """Poll the controller registry until the endpoint registers; return its address."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if is_job_finished(job.state):
            raise click.ClickException(
                f"Job {job} finished before registering an endpoint. Inspect logs with `iris job logs {job}`."
            )
        # The registry probe is the authenticated path to readiness; the controller
        # proxy itself is auth-gated and not pollable with a plain HTTP client.
        endpoints = client.list_endpoint_instances(endpoint_name)
        if endpoints:
            return endpoints[0].address
        time.sleep(_ENDPOINT_READY_POLL_SECONDS)
    raise click.ClickException(
        f"Timed out after {timeout_seconds:.0f}s waiting for {endpoint_name!r}. "
        "The job is still booting the model; re-check later via the Iris dashboard."
    )


def _mint_and_print_capability_url(
    client: IrisClient, endpoint: str, dashboard_url: str | None, ttl_hours: float
) -> None:
    """Mint a scoped endpoint token and print the off-cluster capability URL.

    Runs CLI-side under the launching user's identity, so the controller's owner
    check passes. The URL embeds the scoped token in its path (gist-style):
    possession of the URL is the credential, so no auth header is needed. It
    authorizes only this endpoint and expires after ``ttl_hours`` (clamped to the
    controller's maximum).
    """
    resp = client.mint_endpoint_token(endpoint, ttl=Duration.from_hours(ttl_hours))
    hours_left = max(0.0, (resp.expires_at.epoch_ms - int(time.time() * 1000)) / 3_600_000)
    # The controller assembles the origin (a cluster-tagged parent URL when it has a
    # public parent, else its local origin); fall back to a passed dashboard origin.
    origin_url = resp.capability_url or (
        f"{dashboard_url.rstrip('/')}{capability_path(endpoint, resp.token)}" if dashboard_url else ""
    )
    click.echo("  Shared capability URL (token in the path — anyone with the URL can call it):")
    if origin_url:
        click.echo(f"    base_url   {origin_url}/v1")
        click.echo("    api_key    <any non-empty string>   (the URL already carries the credential)")
        click.echo(f"    expires    in {hours_left:.1f}h")
        click.echo(f"    example    curl {origin_url}/v1/models")
    else:
        # No public origin known (bare --controller); front the controller's
        # /proxy/t route for this to be reachable off-cluster.
        click.echo(f"    path       {capability_path(endpoint, resp.token)}/v1  (front the controller /proxy/t route)")
        click.echo(f"    expires    in {hours_left:.1f}h")
    click.echo("")


def _wait_and_report_endpoint(
    client: IrisClient,
    job: Job,
    endpoint: str,
    wait_timeout: float,
    proxy_url: str,
    dashboard_url: str | None,
    timeout_hours: float | None,
) -> None:
    """Wait, mint the scoped URL, and hold the tunnel independently of submission planning."""
    click.echo("Waiting for the model to load and register (Ctrl-C to detach; the job keeps running) …")
    _wait_for_endpoint(client, job, endpoint, wait_timeout)
    click.echo("")
    click.echo(f"READY — dashboard: {proxy_url}/")
    click.echo(f"        OpenAI:    {proxy_url}/v1")
    if dashboard_url:
        click.echo(f"        share:     {dashboard_url.rstrip('/')}{proxy_path(endpoint)}/")
    click.echo("")
    # Mint after the endpoint registers (the controller resolves the row for owner authz),
    # so the token is bound to a live endpoint.
    # A persistent server outlives any token; ask for the longest one the controller allows.
    ttl_hours = _MAX_CAPABILITY_TTL_HOURS if timeout_hours is None else timeout_hours
    _mint_and_print_capability_url(client, endpoint, dashboard_url, ttl_hours)
    click.echo("Tunnel held open; press Ctrl-C to detach (the server stays up on Iris).")
    with contextlib.suppress(KeyboardInterrupt):
        while True:
            time.sleep(3600)
    click.echo("\nDetached. The server remains available until its timeout or explicit stop.")


@click.command(context_settings={"show_default": True})
@click.argument("model")
@click.option(
    "--backend",
    type=click.Choice(["vllm", "levanter"]),
    default="vllm",
    help="Serving stack: vllm (subprocess) or levanter (in-process JAX inference engine).",
)
@click.option("--cluster", default="marin", envvar="IRIS_CLUSTER", help="Named iris cluster to submit to.")
@click.option(
    "--controller", default=None, envvar="IRIS_CONTROLLER", help="Pre-tunneled controller URL (overrides --cluster)."
)
@click.option(
    "--tpu",
    default="v6e-8",
    help=(
        "Single-host TPU slice type. Pass compatible comma-separated variants "
        "(e.g. v6e-8,v5litepod-8) to use whichever has capacity."
    ),
)
@click.option(
    "--gpu",
    default=None,
    help="GPU slice (e.g. H100x8); mutually exclusive with --tpu. Selects the GPU serving path.",
)
@click.option(
    "--target-cluster",
    default=None,
    help="Federate the job to this peer cluster (e.g. cw-rno2a). --cluster still selects the controller.",
)
@click.option("--name", default=None, help="Iris job name (default: derived from the model).")
@click.option("--endpoint-name", default=None, help="Endpoint name to register (default: /serve/<job-name>).")
@click.option("--chat-template", default=None, help="Jinja chat template: local file path or http(s) URL.")
@click.option(
    "--tokenizer",
    default=None,
    metavar="ORG/TOKENIZER[@REVISION]",
    help="Tokenizer to load instead of the weights directory: an HF repo id or workspace-relative directory, "
    "optionally pinned with @revision. Use for exports that ship without tokenizer files; it also supplies "
    "the tool chat template.",
)
@click.option(
    "--max-model-len",
    type=int,
    default=None,
    help="Max sequence length (vLLM derives it from the model when unset; levanter serves a 4k window).",
)
@click.option(
    "--max-num-batched-tokens",
    type=int,
    default=512,
    help="vLLM backend: prefill batch size; small values avoid TPU VMEM overflow.",
)
@click.option("--max-seqs", type=int, default=16, help="Levanter backend: concurrent sequence slots.")
@click.option("--page-size", type=int, default=128, help="Levanter backend: tokens per KV-cache page.")
@levanter_expert_parallel_option
@click.option(
    "--hbm-utilization",
    type=float,
    default=0.8,
    help="Levanter backend: fraction of device HBM the KV cache may claim.",
)
@click.option("--tensor-parallel-size", type=int, default=None, help="TP size (default: auto from heads + chips).")
@click.option(
    "--data-parallel-size",
    type=click.IntRange(min=1),
    default=None,
    help="Total native DP ranks (GPU ServingGeometry or single-host TPU multiprocess DP).",
)
@click.option("--session-router", is_flag=True, help="Route stable X-Session-ID values to native DP ranks.")
@click.option(
    "--vllm-release",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Published vLLM GPU release manifest for this deployment.",
)
@click.option("--dtype", default="bfloat16", help="Weight/compute dtype.")
@click.option("--cache-ttl-days", type=int, default=14, help="Mirror HF models to a TTL'd GCS cache (0 disables).")
@click.option(
    "--no-cache", is_flag=True, default=False, help="Skip the GCS model cache; always download from HuggingFace."
)
@click.option("--timeout-hours", type=float, default=24.0, help="Wall-clock lifetime before the server self-stops.")
@click.option(
    "--no-timeout",
    is_flag=True,
    default=False,
    help="Keep the server up until the job is cancelled (for a persistent endpoint); overrides --timeout-hours.",
)
@click.option(
    "--proxy-timeout",
    type=float,
    default=600.0,
    help="Seconds allowed for a completion through the controller proxy. Brokered worker and "
    "request-lease timeouts scale with this value; raise it for long generations.",
)
@click.option(
    "--region",
    default=None,
    help="Direct mode only: comma-separated region(s) to pin the accelerator slice to. "
    "Broker workers schedule in any region with matching capacity.",
)
@click.option("--cpu", type=float, default=8.0)
@click.option("--memory", default="64g")
@click.option("--disk", default="100g")
@click.option("--max-retries-preemption", type=int, default=10)
@click.option(
    "--priority",
    type=click.Choice(["production", "interactive", "batch"]),
    default=None,
    help="Iris priority band for the serve job (default: inherit, normally interactive). production needs admin rights.",
)
@click.option(
    "--preemptible/--no-preemptible",
    default=True,
    help="--no-preemptible requires non-preemptible capacity (on marin, the reserved v4 pool) for the serving workers.",
)
@click.option("--instances", type=click.IntRange(min=1), default=1, help="Number of Iris inference instances.")
@click.option(
    "--broker",
    is_flag=True,
    default=False,
    help="Use the request broker for one instance; multiple instances always use it.",
)
@click.option(
    "--served-model-name",
    default=None,
    help="Model name clients send to the OpenAI API and the dashboard uses (default: the model path).",
)
@click.option("--vllm-arg", "vllm_args", multiple=True, help="Extra raw flag forwarded to `vllm serve` (repeatable).")
@click.option(
    "--vllm-metrics-config",
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
    help="TOML file of additional vLLM metric families to forward.",
)
@click.option(
    "--vllm-version",
    default=DEFAULT_CUDA_VLLM_VERSION,
    help="CUDA vLLM version to provision in the isolated uv-tool env on the GPU path "
    "(ignored on the TPU path and when --task-image is set).",
)
@click.option(
    "--vllm-source",
    "vllm_source",
    type=click.Choice(["upstream", "marin-fork"]),
    default="upstream",
    show_default=True,
    help="GPU vLLM source: 'upstream' (stock PyPI vLLM at --vllm-version) or 'marin-fork' "
    "(Marin's vLLM fork; required for Marin-custom architectures like grug_moe).",
)
@click.option(
    "--extra",
    "extras",
    multiple=True,
    help="Extra dependency-group/extra to add to the worker environment (repeatable).",
)
@click.option(
    "--task-image",
    default=None,
    help="Override the task container image. On the GPU path this bypasses the isolated "
    "uv-tool vLLM and serves from the image's own `vllm` on PATH.",
)
@click.option(
    "--secret",
    "secret_sources",
    multiple=True,
    type=(str, str),
    help="Deliver a named secret to the serving job as a file (NAME SOURCE), e.g. "
    "--secret PARALLEL_API_KEY env:PARALLEL_API_KEY. Can be repeated.",
)
@click.option(
    "--secret-ref",
    "secret_refs",
    multiple=True,
    help="Deliver an OpenBao KV v2 secret ref to the serving job and workers "
    "(for example --secret-ref secret/tasks/users/me/hf). Can be repeated.",
)
@click.option(
    "--system-prompt",
    default=None,
    help="Default system prompt pre-filled for new chats in the serve dashboard.",
)
@audio_sidecar_options
@click.option("--dry-run", is_flag=True, help="Print resources, gang placement and named ports without submitting.")
@click.option("--wait/--no-wait", default=True, help="Wait for readiness and mint a capability URL before blocking.")
@click.option(
    "--wait-timeout",
    type=float,
    default=1800.0,
    help="Seconds the client waits for the endpoint to register; on --backend vllm it also bounds "
    "the in-job server boot.",
)
@tracking_options
@description_option
def main(
    model: str,
    backend: str,
    cluster: str | None,
    controller: str | None,
    tpu: str,
    gpu: str | None,
    target_cluster: str | None,
    name: str | None,
    endpoint_name: str | None,
    chat_template: str | None,
    tokenizer: str | None,
    max_model_len: int | None,
    max_num_batched_tokens: int,
    max_seqs: int,
    page_size: int,
    hbm_utilization: float,
    levanter_expert_parallel_size: int,
    tensor_parallel_size: int | None,
    data_parallel_size: int | None,
    session_router: bool,
    vllm_release: Path | None,
    dtype: str,
    cache_ttl_days: int,
    no_cache: bool,
    timeout_hours: float,
    no_timeout: bool,
    proxy_timeout: float,
    region: str | None,
    cpu: float,
    memory: str,
    disk: str,
    max_retries_preemption: int,
    preemptible: bool,
    priority: str | None,
    instances: int,
    broker: bool,
    served_model_name: str | None,
    vllm_args: tuple[str, ...],
    vllm_metrics_config: Path | None,
    vllm_version: str,
    vllm_source: str,
    extras: tuple[str, ...],
    task_image: str | None,
    secret_sources: tuple[tuple[str, str], ...],
    secret_refs: tuple[str, ...],
    system_prompt: str | None,
    tts: bool,
    tts_model: str | None,
    tts_voice: str | None,
    stt_model: str | None,
    audio_device: str,
    max_pending_tts: int,
    tts_target_rtf: float,
    audio_dedicated_host: bool,
    dry_run: bool,
    wait: bool,
    wait_timeout: float,
    tracking_category: str | None,
    tracking_gh_issue: str | None,
    description: str | None,
) -> None:
    """Serve MODEL (an HF id or gs:// path) on an Iris TPU or GPU slice."""
    logging.basicConfig(level=logging.INFO, format="[marin-serve] %(message)s")

    # None outside a marin checkout: the TPU path then serves checkout-free.
    workspace_dir = find_project_root()

    tpu_from_cli = click.get_current_context().get_parameter_source("tpu") == ParameterSource.COMMANDLINE
    if gpu is not None and tpu_from_cli:
        raise click.ClickException("--gpu and --tpu are mutually exclusive; pass only one.")
    reject_backend_options(backend, _VLLM_ONLY_OPTIONS if backend == "levanter" else _LEVANTER_ONLY_OPTIONS)

    job_name = name or _default_job_name(model)
    if "/" in job_name:
        raise click.ClickException("--name cannot contain '/'.")
    endpoint = endpoint_name or f"/serve/{job_name}"
    if not endpoint.startswith("/"):
        # The in-job registry prefixes a relative name with the job namespace, which
        # the client cannot then resolve; require an absolute name so the printed
        # proxy URL matches what actually registers.
        raise click.ClickException("--endpoint-name must be absolute (start with '/'), e.g. /serve/my-model.")
    if "." in endpoint:
        raise click.ClickException("--endpoint-name cannot contain '.' (it breaks controller proxy routing).")
    if proxy_timeout <= 0:
        raise click.ClickException("--proxy-timeout must be positive.")
    if not no_timeout and timeout_hours <= 0:
        raise click.ClickException("--timeout-hours must be positive; use --no-timeout for a persistent endpoint.")
    server_timeout_hours = None if no_timeout else timeout_hours
    for arg in vllm_args:
        guidance = _VLLM_ARG_OWNED_OPTIONS.get(normalize_vllm_option(arg.partition("=")[0]))
        if guidance is not None:
            raise click.ClickException(guidance)

    extra_metric_families = load_vllm_metric_family_additions(vllm_metrics_config)
    tokenizer_source, tokenizer_revision = parse_tokenizer_option(tokenizer)

    vllm_source_enum = VllmSource.MARIN_FORK if vllm_source == "marin-fork" else VllmSource.UPSTREAM
    plan = _resolve_serving_plan(
        backend=backend,
        tpu=tpu,
        gpu=gpu,
        in_checkout=workspace_dir is not None,
        task_image=task_image,
        cuda_vllm_version=vllm_version,
        vllm_source=vllm_source_enum,
        vllm=VllmEngineConfig(
            max_num_batched_tokens=max_num_batched_tokens,
            # The in-job vLLM boot budget must cover the same window the client waits, so raising
            # --wait-timeout for a slow-booting model actually takes effect.
            startup_timeout_seconds=int(wait_timeout),
            extra_args=tuple(vllm_args),
            extra_metric_families=extra_metric_families,
            router=(
                VllmRouterConfig(
                    request_timeout_seconds=max(VllmRouterConfig.request_timeout_seconds, math.ceil(proxy_timeout))
                )
                if session_router
                else None
            ),
        ),
        levanter=LevanterEngineConfig(
            max_seqs=max_seqs,
            page_size=page_size,
            hbm_utilization=hbm_utilization,
            expert_parallel_size=levanter_expert_parallel_size,
        ),
        extras=extras,
    )
    if vllm_release is not None:
        if task_image is not None or vllm_source_enum is not VllmSource.MARIN_FORK:
            raise click.ClickException("--vllm-release requires --vllm-source marin-fork and no --task-image")
        assert isinstance(plan.engine, VllmEngineConfig)
        plan = replace(plan, engine=replace(plan.engine, release=load_vllm_gpu_release(vllm_release)))

    plan, geometry = _apply_data_parallel_size(
        plan,
        backend=backend,
        tensor_parallel_size=tensor_parallel_size,
        data_parallel_size=data_parallel_size,
    )

    brokered = broker or instances > 1
    if brokered and any(get_tpu_topology(tpu_type).vm_count > 1 for tpu_type in plan.tpu_types):
        raise click.ClickException("multi-host TPU serving requires one instance and no broker")
    broker_config = (
        BrokerConfig(
            worker=InferenceWorkerConfig(
                request_timeout_seconds=proxy_timeout * _BROKER_WORKER_TIMEOUT_FRACTION,
            ),
            proxy=InferenceProxyConfig(
                request_timeout_seconds=proxy_timeout,
                readiness_timeout_seconds=wait_timeout,
            ),
            request_lease_timeout_seconds=proxy_timeout * _BROKER_LEASE_TIMEOUT_FRACTION,
            max_retries_preemption=max_retries_preemption,
        )
        if brokered
        else None
    )
    worker_regions = [ANY_REGION] if brokered else None
    if plan.gpu_count is not None:
        base_replicas = geometry.task_count if geometry is not None else 1
        extra_audio_host = (
            1 if (audio_dedicated_host and (tts or tts_model or stt_model) and geometry is not None) else 0
        )
        worker_resources = ResourceConfig.with_gpu(
            plan.gpu_type or "H100",
            count=plan.gpu_count,
            cpu=cpu,
            ram=memory,
            disk=disk,
            image=task_image,
            regions=worker_regions,
            replicas=base_replicas + extra_audio_host,
            preemptible=preemptible,
        )
    else:
        worker_resources = ResourceConfig.with_tpu(
            plan.tpu_types,
            cpu=cpu,
            ram=memory,
            disk=disk,
            image=task_image,
            regions=worker_regions,
            preemptible=preemptible,
        )

    setup_scripts = None
    if workspace_dir is None:
        setup_scripts = [_checkout_free_setup_script(_marin_core_version(), plan.worker_extras)]
    worker_environment = create_environment(
        workspace=str(workspace_dir or Path.cwd()),
        extras=plan.worker_extras,
        setup_scripts=setup_scripts,
        secret_refs=secret_refs,
    )
    model_config = ServedModelConfig(
        weights=model,
        api_model=served_model_name,
        tokenizer=tokenizer_source,
        tokenizer_revision=tokenizer_revision,
        dtype=dtype,
        max_model_len=max_model_len,
        tensor_parallel_size=tensor_parallel_size,
        chat_template_content=_resolve_chat_template(chat_template),
    )
    iris_config = IrisConfig(
        worker_resources=worker_resources,
        worker_environment=worker_environment,
        cache_ttl_days=0 if no_cache else cache_ttl_days,
        endpoint_ready_timeout_seconds=wait_timeout,
        max_retries_preemption=max_retries_preemption,
        serving_geometry=geometry,
        priority=job_pb2.PRIORITY_BAND_INHERIT if priority is None else priority_band_value(priority),
    )
    audio_config = build_audio_sidecar_config(
        tts=tts,
        tts_model=tts_model,
        tts_voice=tts_voice,
        stt_model=stt_model,
        audio_device=audio_device,
        max_pending_tts=max_pending_tts,
        tts_target_rtf=tts_target_rtf,
        audio_dedicated_host=audio_dedicated_host,
    )

    service = IrisServiceConfig(
        model=model_config,
        engine=plan.engine,
        iris=iris_config,
        endpoint_name=endpoint,
        instances=instances,
        broker=broker_config,
        timeout_hours=server_timeout_hours,
        controller_proxy_timeout_seconds=proxy_timeout,
        audio=audio_config,
        default_system_prompt=system_prompt,
    )

    cluster_flag = format_cluster_flag(cluster if controller is None else None)
    if secret_sources and not insecure_secret_enabled():
        raise click.ClickException(
            format_insecure_secret_error(
                secret_names=[name for name, _ in secret_sources],
                cluster_flag=cluster_flag,
            )
        )
    secrets = {name: resolve_secret_spec(source).value for name, source in secret_sources}
    secret_behavior = SecretBehavior.ISOLATE if (secret_refs and not secret_sources) else SecretBehavior.INHERIT
    if workspace_dir is None:
        outer_extras = () if brokered else plan.worker_extras
        environment = EnvironmentSpec(
            setup_scripts=[_checkout_free_setup_script(_marin_core_version(), outer_extras)],
            secrets=secrets,
            secret_behavior=secret_behavior,
            secret_refs=secret_refs,
        )
    else:
        environment = EnvironmentSpec(
            extras=() if brokered else plan.worker_extras,
            secrets=secrets,
            secret_behavior=secret_behavior,
            secret_refs=secret_refs,
        )

    # Broker workers carry their own device constraints. Leaving the lightweight broker job
    # region-free prevents Iris from implicitly pinning its child workers to a region that may not
    # have the requested accelerator slice. Direct serves still place the server in --region.
    submission_regions = None
    if region and not brokered:
        submission_regions = [r.strip() for r in region.split(",") if r.strip()] or None
    if brokered:
        submission_resources = ResourceConfig.with_cpu(
            cpu=2,
            ram="8g",
            disk="20g",
            preemptible=False,
            target_cluster=target_cluster,
        )
    else:
        submission_resources = replace(
            worker_resources,
            regions=submission_regions,
            target_cluster=target_cluster,
        )
    constraints = convert_constraints(submission_resources)
    replicas = submission_resources.replicas
    coscheduling = resolve_coscheduling(submission_resources, replicas)
    ports = ["http", *RAY_PORTS] if plan.tpu_types and not brokered and replicas > 1 else ["http"]
    if dry_run:
        click.echo(f"resources: {submission_resources}")
        click.echo(f"replicas: {replicas}; coscheduling: {coscheduling}")
        click.echo(f"ports (Iris allocates values per host): {ports}")
        return

    # The preparation jobs and the service job are all root jobs, so each is given the launch's tags.
    tags = JobTags(category=tracking_category or JobCategory.INFERENCE, gh_issue=tracking_gh_issue)
    endpoint_cluster = cluster if controller is None else None
    with connect_controller(cluster_name=endpoint_cluster, controller_url=controller) as endpoint_info:
        controller_url = endpoint_info.url
        dashboard_url = endpoint_info.config.dashboard_url if endpoint_info.config else None
        click.echo(f"Using controller {controller_url}")
        with IrisClient.remote(controller_url, workspace=workspace_dir, credentials=endpoint_info.credentials) as client:
            try:
                if not brokered:
                    service = _prepared_direct_service(
                        service,
                        submission_resources,
                        workspace_dir,
                        client,
                        secrets,
                        tags,
                        secret_behavior=secret_behavior,
                    )
                job = client.submit(
                    entrypoint=Entrypoint.from_callable(run_iris_service, service),
                    name=job_name,
                    resources=convert_resources(submission_resources),
                    environment=environment,
                    ports=ports,
                    replicas=replicas,
                    coscheduling=coscheduling,
                    constraints=constraints or None,
                    max_retries_failure=0,
                    max_retries_preemption=max_retries_preemption,
                    task_image=None if brokered else task_image,
                    priority_band=iris_config.priority,
                    tags=job_pb2.JobTags(category=tags.category, gh_issue=tags.gh_issue),
                    description=description,
                )
            except InsecureSecretError as exc:
                raise click.ClickException(
                    format_insecure_secret_error(secret_names=exc.secret_names, cluster_flag=cluster_flag)
                ) from None
            proxy_url = client.resolve_endpoint(endpoint)
            click.echo("")
            click.echo(f"  job          {job}")
            click.echo(f"  model        {model}")
            click.echo(f"  backend      {backend}")
            click.echo(f"  mode         {'brokered' if brokered else 'direct'}")
            click.echo(f"  instances    {instances}")
            click.echo(f"  streaming    {'no' if brokered else 'yes'}")
            if gpu is not None:
                click.echo(f"  gpu          {plan.gpu_type}x{plan.gpu_count}")
            else:
                click.echo(f"  tpu          {','.join(plan.tpu_types)}")
            if target_cluster:
                click.echo(f"  target       {target_cluster}")
            click.echo(f"  endpoint     {endpoint}")
            if dashboard_url:
                click.echo(f"  share url    {dashboard_url.rstrip('/')}{proxy_path(endpoint)}/")
            else:
                click.echo(f"  proxy path   {proxy_path(endpoint)}/")
            click.echo(f"  timeout      {'none (runs until cancelled)' if no_timeout else f'{timeout_hours:g}h'}")
            click.echo(f"  req timeout  {proxy_timeout:g}s  (per-request proxy budget)")
            if controller is None and cluster:
                click.echo(f"  cancel with  iris --cluster {cluster} job cancel {job}")
            else:
                click.echo(f"  cancel with  iris --controller-url {controller_url} job cancel {job}")
            click.echo("")

            if not wait:
                click.echo("Submitted without waiting; no capability URL was minted.")
                return

            _wait_and_report_endpoint(
                client,
                job,
                endpoint,
                wait_timeout,
                proxy_url,
                dashboard_url,
                server_timeout_hours,
            )


if __name__ == "__main__":
    main()
