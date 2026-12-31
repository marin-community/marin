# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Command-line entrypoint for local and Iris inference serving."""

import contextlib
import logging
import time
from pathlib import Path

import click

from marin.external_dependencies import VLLM_FORK_REQUIREMENT
from marin.inference.audio_sidecar import run_audio_sidecar
from marin.inference.config import (
    DEFAULT_CUDA_VLLM_VERSION,
    AudioSidecarConfig,
    AudioTtsBackend,
    LevanterEngineConfig,
    ServedModelConfig,
    VllmEngineConfig,
    VllmLauncherType,
    VllmRouterConfig,
    VllmSource,
    load_vllm_metric_family_additions,
)
from marin.inference.iris_cli import (
    LEVANTER_EXPERT_PARALLEL_SIZE_FLAG,
    levanter_expert_parallel_option,
    parse_tokenizer_option,
    reject_backend_options,
)
from marin.inference.iris_cli import main as iris
from marin.inference.serve import local_inference
from marin.inference.vllm_release import load_vllm_gpu_release

_LOCAL_VLLM_OPTIONS = {
    "launcher": "--launcher",
    "vllm_source": "--vllm-source",
    "vllm_version": "--vllm-version",
    "vllm_release": "--vllm-release",
    "session_router": "--session-router",
    "data_parallel_size": "--data-parallel-size",
    "max_num_batched_tokens": "--max-num-batched-tokens",
    "vllm_args": "--vllm-arg",
    "vllm_metrics_config": "--vllm-metrics-config",
    "startup_timeout": "--startup-timeout",
}
_LOCAL_LEVANTER_OPTIONS = {
    "max_seqs": "--max-seqs",
    "page_size": "--page-size",
    "hbm_utilization": "--hbm-utilization",
    "levanter_expert_parallel_size": LEVANTER_EXPERT_PARALLEL_SIZE_FLAG,
}


@click.group(context_settings={"show_default": True})
def main() -> None:
    """Start inference locally or on Iris."""


@main.command("local")
@click.argument("model")
@click.option("--backend", type=click.Choice(["vllm", "levanter"]), default="vllm")
@click.option(
    "--launcher",
    type=click.Choice([item.value for item in VllmLauncherType]),
    default=VllmLauncherType.PREINSTALLED.value,
)
@click.option("--vllm-source", type=click.Choice(["upstream", "marin-fork"]), default="upstream")
@click.option("--vllm-version", default=DEFAULT_CUDA_VLLM_VERSION)
@click.option(
    "--vllm-release",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Published vLLM GPU release manifest for this deployment.",
)
@click.option("--session-router", is_flag=True, help="Route stable X-Session-ID values to native DP ranks.")
@click.option("--data-parallel-size", type=click.IntRange(min=1), default=None, help="Native DP ranks (default: 1).")
@click.option(
    "--tokenizer",
    default=None,
    metavar="ORG/TOKENIZER[@REVISION]",
    help="Tokenizer to load instead of the weights directory; optionally pinned with @revision.",
)
@click.option("--host", default="127.0.0.1")
@click.option("--port", type=int, default=None)
@click.option("--dtype", default="bfloat16")
@click.option("--max-model-len", type=int, default=None)
@click.option("--tensor-parallel-size", type=int, default=None)
@click.option("--max-num-batched-tokens", type=int, default=None)
@click.option("--chat-template", type=click.Path(exists=True, dir_okay=False), default=None)
@click.option("--vllm-arg", "vllm_args", multiple=True)
@click.option(
    "--vllm-metrics-config",
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
    help="TOML file of additional vLLM metric families to forward.",
)
@click.option("--startup-timeout", type=int, default=1800)
@click.option("--max-seqs", type=int, default=16)
@click.option("--page-size", type=int, default=128)
@click.option("--hbm-utilization", type=float, default=0.8)
@click.option("--tts-model", default=None, help="Optional co-located TTS model for /v1/audio/speech.")
@click.option(
    "--tts-backend",
    type=click.Choice([item.value for item in AudioTtsBackend]),
    default=AudioTtsBackend.AUTO.value,
)
@click.option("--tts-voice", default=None, help="Default voice ID for /v1/audio/speech.")
@click.option("--stt-model", default=None, help="Optional hosted Whisper STT model.")
@click.option("--audio-device", default="cuda:0", help="Device for the audio sidecar.")
@levanter_expert_parallel_option
def local(
    model: str,
    backend: str,
    launcher: str,
    vllm_source: str,
    vllm_version: str,
    vllm_release: Path | None,
    session_router: bool,
    data_parallel_size: int | None,
    tokenizer: str | None,
    host: str,
    port: int | None,
    dtype: str,
    max_model_len: int | None,
    tensor_parallel_size: int | None,
    max_num_batched_tokens: int | None,
    chat_template: str | None,
    vllm_args: tuple[str, ...],
    vllm_metrics_config: Path | None,
    startup_timeout: int,
    max_seqs: int,
    page_size: int,
    hbm_utilization: float,
    tts_model: str | None,
    tts_backend: str,
    tts_voice: str | None,
    stt_model: str | None,
    audio_device: str,
    levanter_expert_parallel_size: int,
) -> None:
    """Start one inference server on the current host."""

    logging.basicConfig(level=logging.INFO, format="[marin-serve] %(message)s")
    ctx = click.get_current_context()
    if backend == "levanter":
        reject_backend_options(backend, _LOCAL_VLLM_OPTIONS)
    else:
        reject_backend_options(backend, _LOCAL_LEVANTER_OPTIONS)

    launcher_type = VllmLauncherType(launcher)
    source = VllmSource.MARIN_FORK if vllm_source == "marin-fork" else VllmSource.UPSTREAM
    if launcher_type is not VllmLauncherType.CUDA:
        if ctx.get_parameter_source("vllm_source") is click.core.ParameterSource.COMMANDLINE:
            raise click.ClickException("--vllm-source requires --launcher cuda")
        if ctx.get_parameter_source("vllm_version") is click.core.ParameterSource.COMMANDLINE:
            raise click.ClickException("--vllm-version requires --launcher cuda")
    if source is VllmSource.MARIN_FORK and launcher_type is not VllmLauncherType.CUDA:
        raise click.ClickException("--vllm-source marin-fork requires --launcher cuda")

    tokenizer_source, tokenizer_revision = parse_tokenizer_option(tokenizer)

    model_config = ServedModelConfig(
        weights=model,
        tokenizer=tokenizer_source,
        tokenizer_revision=tokenizer_revision,
        dtype=dtype,
        max_model_len=max_model_len,
        tensor_parallel_size=tensor_parallel_size,
        chat_template_content=Path(chat_template).read_text() if chat_template else None,
    )
    if backend == "vllm":
        extra_metric_families = load_vllm_metric_family_additions(vllm_metrics_config)
        engine = VllmEngineConfig(
            launcher=launcher_type,
            source=source,
            version=vllm_version,
            release=load_vllm_gpu_release(vllm_release),
            router=VllmRouterConfig() if session_router else None,
            startup_timeout_seconds=startup_timeout,
            max_num_batched_tokens=max_num_batched_tokens,
            extra_args=(
                *vllm_args,
                *(("--data-parallel-size", str(data_parallel_size)) if data_parallel_size is not None else ()),
            ),
            extra_metric_families=extra_metric_families,
        )
    else:
        engine = LevanterEngineConfig(
            max_seqs=max_seqs,
            page_size=page_size,
            hbm_utilization=hbm_utilization,
            expert_parallel_size=levanter_expert_parallel_size,
        )
    audio_config: AudioSidecarConfig | None = None
    if tts_model or stt_model:
        try:
            audio_config = AudioSidecarConfig(
                tts_model=tts_model,
                tts_backend=AudioTtsBackend(tts_backend),
                tts_voice=tts_voice,
                stt_model=stt_model,
                device=audio_device,
            )
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc

    if backend == "vllm" and launcher_type is VllmLauncherType.TPU:
        click.echo(f"Using pinned TPU vLLM {VLLM_FORK_REQUIREMENT}")
    with contextlib.ExitStack() as stack:
        session = stack.enter_context(local_inference(model_config, engine, host=host, port=port))
        audio_sidecar = stack.enter_context(run_audio_sidecar(audio_config, host=host)) if audio_config else None
        click.echo(f"OpenAI endpoint: {session.model.endpoint.base_url}")
        if audio_sidecar is not None:
            click.echo(f"Audio sidecar:   {audio_sidecar.base_url}/v1/audio/speech")
        click.echo("Press Ctrl-C to stop.")
        with contextlib.suppress(KeyboardInterrupt):
            while True:
                session.check_alive()
                if audio_sidecar is not None:
                    audio_sidecar.check_alive()
                time.sleep(30)


main.add_command(iris, name="iris")
