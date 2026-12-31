# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Lifecycle manager for the isolated co-located audio sidecar subprocess.

Runs :mod:`marin.inference.audio_server` in an isolated ``uv run --no-project``
environment on the leader serving host so TTS/STT dependencies stay separate
from Marin and vLLM while piggybacking on existing GPU memory headroom.
"""

from __future__ import annotations

import contextlib
import logging
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import requests
from rigging.timing import Deadline

from marin.inference.config import (
    DEFAULT_AUDIO_CPU_THREADS,
    WORKER_PYTHON_VERSION,
    AudioSidecarConfig,
    resolve_audio_device,
)

logger = logging.getLogger(__name__)

_BASE_AUDIO_REQUIREMENTS: tuple[str, ...] = (
    "starlette>=0.40",
    "uvicorn>=0.32",
    "python-multipart>=0.0.12",
    "numpy>=1.26",
    "soundfile>=0.12",
)

# Pin faster-qwen3-tts==0.3.2 (<0.4): 0.4+ pulls transformers>=5.15, which breaks
# Qwen3TTSTokenizerV2Encoder.upsample.
_TTS_REQUIREMENTS: tuple[str, ...] = ("faster-qwen3-tts==0.3.2", "torch")

_CUDA_PYTORCH_INDEX = "https://download.pytorch.org/whl/cu130"

_STT_REQUIREMENTS: tuple[str, ...] = ("transformers>=4.48", "accelerate", "av>=12.0", "torch")
_HEALTH_POLL_SECONDS = 1.0
_STOP_TIMEOUT_SECONDS = 15.0


@dataclass(frozen=True)
class RunningAudioSidecar:
    """Handle to a running audio sidecar process."""

    base_url: str
    process: subprocess.Popen[bytes]
    config: AudioSidecarConfig

    def check_alive(self) -> None:
        """Raise if the audio sidecar subprocess has exited."""
        returncode = self.process.poll()
        if returncode is not None:
            raise RuntimeError(f"Audio sidecar exited unexpectedly with code {returncode}")

    def health(self, timeout: float = 5.0) -> dict[str, object]:
        """Fetch live health and CUDA memory telemetry from the sidecar."""
        response = requests.get(f"{self.base_url}/health", timeout=timeout)
        response.raise_for_status()
        return response.json()


def _pick_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _sidecar_requirements(config: AudioSidecarConfig) -> tuple[str, ...]:
    reqs: list[str] = list(_BASE_AUDIO_REQUIREMENTS)
    if config.tts_model:
        reqs.extend(_TTS_REQUIREMENTS)
    if config.stt_model:
        reqs.extend(_STT_REQUIREMENTS)
    reqs.extend(config.extra_requirements)
    # Preserve order while removing exact duplicates.
    return tuple(dict.fromkeys(reqs))


def _audio_server_script() -> Path:
    return Path(__file__).with_name("audio_server.py").resolve()


def _detect_visible_gpu_count(env: dict[str, str]) -> int:
    existing = env.get("CUDA_VISIBLE_DEVICES", "").strip()
    if existing:
        return len([item.strip() for item in existing.split(",") if item.strip()])
    try:
        out = subprocess.check_output(["nvidia-smi", "--list-gpus"], text=True, stderr=subprocess.DEVNULL, timeout=5)
        return len([line for line in out.splitlines() if line.strip()])
    except (FileNotFoundError, subprocess.SubprocessError):
        return 0


def _subprocess_env_for_device(
    device: str,
    *,
    cpu_threads: int = DEFAULT_AUDIO_CPU_THREADS,
    dedicated_split_stt: bool = False,
) -> tuple[dict[str, str], str, str | None]:
    """Pin CUDA_VISIBLE_DEVICES and cap CPU threads for the audio sidecar.

    In co-located mode, pinning to one GPU guarantees the sidecar only touches
    its assigned GPU (remapped to ``cuda:0``). On a dedicated multi-GPU audio
    host with both TTS and STT enabled, expose two GPUs so TTS owns ``cuda:0``
    exclusively and STT runs concurrently on ``cuda:1``.
    """
    env = dict(os.environ)
    thread_str = str(cpu_threads)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[var] = thread_str

    visible_count = _detect_visible_gpu_count(env)
    if dedicated_split_stt and visible_count >= 3 and device in ("auto", "cuda:0"):
        existing = env.get("CUDA_VISIBLE_DEVICES", "").strip()
        if existing:
            visible = [item.strip() for item in existing.split(",") if item.strip()]
            env["CUDA_VISIBLE_DEVICES"] = ",".join(visible[:3])
        else:
            env["CUDA_VISIBLE_DEVICES"] = "0,1,2"
        # Two dedicated TTS GPUs (cuda:0,cuda:1) handle pipelined chunks with zero lock wait,
        # while Whisper STT runs independently on cuda:2.
        return env, "cuda:0,cuda:1", "cuda:2"
    if dedicated_split_stt and visible_count == 2 and device in ("auto", "cuda:0"):
        existing = env.get("CUDA_VISIBLE_DEVICES", "").strip()
        if existing:
            visible = [item.strip() for item in existing.split(",") if item.strip()]
            env["CUDA_VISIBLE_DEVICES"] = ",".join(visible[:2])
        else:
            env["CUDA_VISIBLE_DEVICES"] = "0,1"
        return env, "cuda:0", "cuda:1"

    resolved = resolve_audio_device(device, gpus_per_task=visible_count) if device == "auto" else device
    if resolved.startswith("cuda:"):
        index = resolved.split(":", 1)[1].strip()
        if index.isdigit():
            existing = env.get("CUDA_VISIBLE_DEVICES", "").strip()
            if existing:
                visible = [item.strip() for item in existing.split(",") if item.strip()]
                idx_int = int(index)
                if idx_int < len(visible):
                    env["CUDA_VISIBLE_DEVICES"] = visible[idx_int]
                else:
                    env["CUDA_VISIBLE_DEVICES"] = index
            else:
                env["CUDA_VISIBLE_DEVICES"] = index
            return env, "cuda:0", None
    return env, resolved, None


def build_audio_sidecar_command(
    config: AudioSidecarConfig,
    *,
    host: str,
    port: int,
    effective_device: str,
    effective_stt_device: str | None = None,
) -> list[str]:
    """Construct the isolated ``uv run`` command for the audio sidecar."""
    cmd = ["uv", "run", "--no-project", "--python", WORKER_PYTHON_VERSION]
    if sys.platform == "linux" and effective_device.startswith("cuda"):
        # Resolve torch/torchaudio from the CUDA 13 PyTorch index first on Linux GPU hosts
        # (including aarch64 GB200) before falling back to PyPI for audio packages.
        cmd.extend(["--index", _CUDA_PYTORCH_INDEX, "--index-strategy", "first-index"])
    for req in _sidecar_requirements(config):
        cmd.extend(["--with", req])
    # -P prevents Python from prepending audio_server.py's directory (which contains
    # marin/inference/types.py) to sys.path and shadowing stdlib `types`.
    cmd.extend(["--", "python", "-P", str(_audio_server_script()), "--host", host, "--port", str(port)])
    cmd.extend(
        [
            "--device",
            effective_device,
            "--max-pending-tts",
            str(config.max_pending_tts),
            "--tts-chunk-size",
            str(config.tts_chunk_size),
            "--cpu-threads",
            str(config.cpu_threads),
        ]
    )
    if effective_stt_device:
        cmd.extend(["--stt-device", effective_stt_device])
    if config.tts_target_rtf is not None:
        cmd.extend(["--tts-target-rtf", str(config.tts_target_rtf)])
    if config.tts_model:
        cmd.extend(["--tts-model", config.tts_model])
    if config.tts_voice:
        cmd.extend(["--tts-voice", config.tts_voice])
    if config.stt_model:
        cmd.extend(["--stt-model", config.stt_model])
    return cmd


def _terminate_process_group(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=_STOP_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        process.wait(timeout=5.0)


@contextlib.contextmanager
def run_audio_sidecar(
    config: AudioSidecarConfig,
    *,
    host: str = "127.0.0.1",
    port: int | None = None,
) -> Iterator[RunningAudioSidecar]:
    """Start the co-located audio sidecar, wait until healthy, and clean up on exit."""
    listen_port = port if port else _pick_free_port(host)
    split_stt = config.dedicated_task and bool(config.tts_model) and bool(config.stt_model)
    env, effective_device, effective_stt_device = _subprocess_env_for_device(
        config.device,
        cpu_threads=config.cpu_threads,
        dedicated_split_stt=split_stt,
    )
    cmd = build_audio_sidecar_command(
        config,
        host=host,
        port=listen_port,
        effective_device=effective_device,
        effective_stt_device=effective_stt_device,
    )
    base_url = f"http://{host}:{listen_port}"
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    probe_url = f"http://{probe_host}:{listen_port}"
    logger.info(
        "Starting audio sidecar on %s (tts=%s stt=%s device=%s stt_device=%s cuda_visible=%s "
        "max_pending=%d chunk_size=%d target_rtf=%s cpu_threads=%d)",
        base_url,
        config.tts_model,
        config.stt_model,
        effective_device,
        effective_stt_device or effective_device,
        env.get("CUDA_VISIBLE_DEVICES", "unset"),
        config.max_pending_tts,
        config.tts_chunk_size,
        config.tts_target_rtf,
        config.cpu_threads,
    )
    process = subprocess.Popen(cmd, env=env, start_new_session=True)
    sidecar = RunningAudioSidecar(base_url=probe_url, process=process, config=config)
    try:
        deadline = Deadline.from_seconds(config.startup_timeout_seconds)
        while True:
            sidecar.check_alive()
            try:
                resp = requests.get(f"{probe_url}/health", timeout=2.0)
                if resp.status_code == 200:
                    logger.info("Audio sidecar ready at %s: %s", base_url, resp.json())
                    break
            except requests.RequestException:
                pass
            deadline.raise_if_expired(
                f"Audio sidecar at {base_url} did not become healthy within {config.startup_timeout_seconds}s"
            )
            time.sleep(_HEALTH_POLL_SECONDS)
        yield sidecar
    finally:
        logger.info("Stopping audio sidecar on %s", base_url)
        _terminate_process_group(process)
