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

from marin.inference.config import WORKER_PYTHON_VERSION, AudioSidecarConfig, AudioTtsBackend

logger = logging.getLogger(__name__)

_BASE_AUDIO_REQUIREMENTS: tuple[str, ...] = (
    "starlette>=0.40",
    "uvicorn>=0.32",
    "python-multipart>=0.0.12",
    "numpy>=1.26",
    "soundfile>=0.12",
)

_BACKEND_REQUIREMENTS: dict[AudioTtsBackend, tuple[str, ...]] = {
    # Pin 0.3.2 (<0.4): 0.4+ requires transformers>=5.15 which breaks Qwen3TTSTokenizerV2Encoder.upsample.
    AudioTtsBackend.QWEN3_TTS: ("faster-qwen3-tts==0.3.2", "torch"),
    AudioTtsBackend.VOXCPM2: ("voxcpm", "torch"),
    AudioTtsBackend.ZONOS3_MINI: (
        "transformers @ git+https://github.com/huggingface/transformers.git",
        "zyphra-textnorm",
        "safetensors",
        "accelerate",
        "huggingface-hub",
        "torch",
        "torchaudio",
    ),
    AudioTtsBackend.KOKORO: ("kokoro>=0.9.4", "pip", "torch"),
}

_CUDA_PYTORCH_INDEX = "https://download.pytorch.org/whl/cu130"

_STT_REQUIREMENTS: tuple[str, ...] = ("transformers>=4.48", "accelerate", "torch")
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
    backend = config.resolved_tts_backend()
    if backend is not None:
        reqs.extend(_BACKEND_REQUIREMENTS[backend])
    if config.stt_model:
        reqs.extend(_STT_REQUIREMENTS)
    reqs.extend(config.extra_requirements)
    # Preserve order while removing exact duplicates.
    return tuple(dict.fromkeys(reqs))


def _audio_server_script() -> Path:
    return Path(__file__).with_name("audio_server.py").resolve()


def _subprocess_env_for_device(device: str) -> tuple[dict[str, str], str]:
    """Pin CUDA_VISIBLE_DEVICES when a specific CUDA index is requested.

    Pinning at the process boundary guarantees the sidecar only ever touches
    the single GPU assigned to it, remapped internally to ``cuda:0``.
    """
    env = dict(os.environ)
    if device.startswith("cuda:"):
        index = device.split(":", 1)[1].strip()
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
            return env, "cuda:0"
    return env, device


def build_audio_sidecar_command(
    config: AudioSidecarConfig,
    *,
    host: str,
    port: int,
    effective_device: str,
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
    cmd.extend(["--device", effective_device])
    backend = config.resolved_tts_backend()
    if config.tts_model and backend is not None:
        cmd.extend(["--tts-model", config.tts_model, "--tts-backend", backend.value])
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
    listen_port = port if port is not None else _pick_free_port(host)
    env, effective_device = _subprocess_env_for_device(config.device)
    cmd = build_audio_sidecar_command(config, host=host, port=listen_port, effective_device=effective_device)
    base_url = f"http://{host}:{listen_port}"
    logger.info(
        "Starting audio sidecar on %s (tts=%s backend=%s stt=%s device=%s)",
        base_url,
        config.tts_model,
        config.resolved_tts_backend(),
        config.stt_model,
        config.device,
    )
    process = subprocess.Popen(cmd, env=env, start_new_session=True)
    sidecar = RunningAudioSidecar(base_url=base_url, process=process, config=config)
    try:
        deadline = Deadline.from_seconds(config.startup_timeout_seconds)
        while True:
            sidecar.check_alive()
            try:
                resp = requests.get(f"{base_url}/health", timeout=2.0)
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
