# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Standalone OpenAI-compatible TTS and optional STT sidecar server.

Launched in an isolated ``uv run --no-project`` environment by
:mod:`marin.inference.audio_sidecar` so model-specific audio libraries never
conflict with Marin's worker environment or vLLM.

Supports two execution modes:
- **Worker mode (``--worker-mode``):** hosts a single isolated TTS engine on
  one GPU (``CUDA_VISIBLE_DEVICES`` pinned to a single physical GPU so
  ``FasterQwen3TTS`` always captures CUDA graphs on local ``cuda:0``).
- **Supervisor/router mode (default when ``--tts-worker-gpus`` is given):**
  supervises one isolated TTS worker subprocess per GPU with a periodic
  synthetic-synthesis watchdog, per-request TTFA/stall timeouts, automatic
  worker restart + CUDA-graph re-capture with no job restart, and instant
  request failover to healthy GPU workers.

Endpoints:
    GET  /health                   Readiness, per-worker state, and CUDA memory stats.
    GET  /v1/audio/voices          Available voices and default voice metadata.
    POST /v1/audio/speech          OpenAI-compatible TTS (WAV or streamed PCM16).
    POST /v1/audio/transcriptions  Optional OpenAI-compatible Whisper STT.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib
import io
import logging
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import httpx
import numpy as np
import requests
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

logger = logging.getLogger("marin.audio_server")

_MAX_TTS_INPUT_CHARS = 4096
_DEFAULT_WAV_CHANNELS = 1
_PCM16_MAX = 32767.0
_BURST_AUDIO_SECONDS = 1.0
_DEFAULT_WATCHDOG_INTERVAL_S = 30.0
_DEFAULT_PROBE_TIMEOUT_S = 15.0
_DEFAULT_REQUEST_TTFA_TIMEOUT_S = 15.0
_DEFAULT_STREAM_CHUNK_TIMEOUT_S = 15.0
_DEFAULT_WORKER_STARTUP_TIMEOUT_S = 300.0
_WORKER_STOP_GRACE_S = 2.0

_FATAL_CUDA_MARKERS = (
    "cuda",
    "acceleratorerror",
    "cublas",
    "cudnn",
    "device-side assert",
    "illegal memory access",
    "out of memory",
)


def _is_cuda_fatal_error(exc: BaseException) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in msg for marker in _FATAL_CUDA_MARKERS)


@dataclass(frozen=True)
class VoiceDescriptor:
    id: str
    name: str
    language: str
    description: str


@dataclass(frozen=True)
class SpeechChunk:
    pcm16: bytes
    sample_rate: int


@dataclass(frozen=True)
class SpeechRequest:
    text: str
    voice: str | None
    speed: float
    instruct: str | None
    response_format: str


@dataclass(frozen=True)
class SynthesizedWav:
    wav_bytes: bytes
    sample_rate: int
    ttfa_ms: float
    gen_ms: float
    audio_ms: float


class TtsEngine(Protocol):
    model_id: str
    backend_name: str
    sample_rate: int
    default_voice: str
    supports_streaming: bool

    def voices(self) -> list[VoiceDescriptor]: ...

    def synthesize_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float = 1.0,
        instruct: str | None = None,
    ) -> Iterator[SpeechChunk]: ...


class SttEngine(Protocol):
    model_id: str

    def transcribe(self, audio_bytes: bytes, *, filename: str, language: str | None = None) -> str: ...


def _float_audio_to_pcm16(audio: np.ndarray) -> bytes:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    clipped = np.clip(arr, -1.0, 1.0)
    return (clipped * _PCM16_MAX).astype("<i2").tobytes()


def _pcm16_to_wav(pcm16: bytes, sample_rate: int) -> bytes:
    num_channels = _DEFAULT_WAV_CHANNELS
    bits_per_sample = 16
    byte_rate = sample_rate * num_channels * (bits_per_sample // 8)
    block_align = num_channels * (bits_per_sample // 8)
    data_size = len(pcm16)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        num_channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_size,
    )
    return header + pcm16


def _import_torch() -> Any:
    return importlib.import_module("torch")


def _cuda_memory_stats() -> dict[str, float] | None:
    try:
        torch = _import_torch()
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    try:
        allocated = torch.cuda.memory_allocated() / (1024 * 1024)
        reserved = torch.cuda.memory_reserved() / (1024 * 1024)
        peak = torch.cuda.max_memory_allocated() / (1024 * 1024)
        free_bytes, total_bytes = torch.cuda.mem_get_info()
    except RuntimeError:
        logger.warning("Failed to query CUDA memory stats", exc_info=True)
        return None
    return {
        "allocated_mb": round(allocated, 1),
        "reserved_mb": round(reserved, 1),
        "peak_allocated_mb": round(peak, 1),
        "device_free_mb": round(free_bytes / (1024 * 1024), 1),
        "device_total_mb": round(total_bytes / (1024 * 1024), 1),
    }


def _resolve_torch_device(requested: str) -> str:
    torch = _import_torch()
    if requested.startswith("cuda") and torch.cuda.is_available():
        return requested
    if requested == "mps" and torch.backends.mps.is_available():
        return "mps"
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda:0"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return "cpu"


def _pick_local_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _terminate_child_group(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=_WORKER_STOP_GRACE_S)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=3.0)


_QWEN3_VOICES = [
    VoiceDescriptor("Ryan", "Ryan", "English", "Dynamic American male voice with strong rhythmic drive"),
    VoiceDescriptor("Aiden", "Aiden", "English", "Sunny American male voice with a clear midrange"),
    VoiceDescriptor("Vivian", "Vivian", "Chinese/English", "Bright, slightly edgy young female voice"),
    VoiceDescriptor("Serena", "Serena", "Chinese/English", "Warm, gentle young female voice"),
    VoiceDescriptor("Uncle_Fu", "Uncle Fu", "Chinese/English", "Seasoned male voice with a low, mellow timbre"),
    VoiceDescriptor("Dylan", "Dylan", "Chinese/English", "Youthful male voice with a clear, natural timbre"),
    VoiceDescriptor("Eric", "Eric", "Chinese/English", "Lively male voice with slightly husky brightness"),
    VoiceDescriptor("Ono_Anna", "Ono Anna", "Japanese/English", "Playful female voice with a light, nimble timbre"),
    VoiceDescriptor("Sohee", "Sohee", "Korean/English", "Warm female voice with rich emotion"),
]


class Qwen3TtsEngine:
    """Qwen3-TTS CustomVoice engine with optional CUDA-graph streaming acceleration."""

    backend_name = "qwen3_tts"

    def __init__(self, model_id: str, *, device: str, default_voice: str | None, chunk_size: int = 4) -> None:
        torch = _import_torch()
        self.model_id = model_id
        self._device = _resolve_torch_device(device)
        self.default_voice = default_voice or "Ryan"
        self._chunk_size = max(1, chunk_size)
        dtype = (
            torch.bfloat16
            if self._device.startswith("cuda")
            else (torch.float16 if self._device == "mps" else torch.float32)
        )
        self._faster_model: Any | None = None
        self._model: Any | None = None
        self.supports_streaming = False

        if self._device.startswith("cuda"):
            try:
                faster_mod = importlib.import_module("faster_qwen3_tts")
            except ImportError:
                logger.info("faster_qwen3_tts not installed; using qwen_tts.Qwen3TTSModel")
            else:
                with torch.cuda.device(self._device):
                    self._faster_model = faster_mod.FasterQwen3TTS.from_pretrained(
                        model_id, device=self._device, dtype=dtype
                    )
                    if hasattr(self._faster_model, "warmup"):
                        self._faster_model.warmup(prefill_len=100)
                self.supports_streaming = hasattr(self._faster_model, "generate_custom_voice_streaming")
                logger.info(
                    "Loaded FasterQwen3TTS (%s) on %s (streaming=%s, chunk_size=%d)",
                    model_id,
                    self._device,
                    self.supports_streaming,
                    self._chunk_size,
                )

        if self._faster_model is None:
            qwen_mod = importlib.import_module("qwen_tts")
            kwargs: dict[str, Any] = {"device_map": self._device, "dtype": dtype}
            if self._device.startswith("cuda"):
                try:
                    importlib.import_module("flash_attn")
                    kwargs["attn_implementation"] = "flash_attention_2"
                except ImportError:
                    kwargs["attn_implementation"] = "sdpa"
            self._model = qwen_mod.Qwen3TTSModel.from_pretrained(model_id, **kwargs)
            logger.info("Loaded Qwen3TTSModel (%s) on %s (%s)", model_id, self._device, dtype)

        self.sample_rate = 24000
        # Warmup once so CUDA kernels / graphs compile before serving the first user sentence.
        for chunk in self.synthesize_stream("Ready.", voice=self.default_voice):
            self.sample_rate = chunk.sample_rate
            break

    def voices(self) -> list[VoiceDescriptor]:
        return list(_QWEN3_VOICES)

    def synthesize_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float = 1.0,
        instruct: str | None = None,
    ) -> Iterator[SpeechChunk]:
        del speed
        speaker = voice or self.default_voice
        valid_ids = {v.id for v in _QWEN3_VOICES}
        if speaker not in valid_ids:
            speaker = self.default_voice

        if self._faster_model is not None:
            torch = _import_torch()
            ctx = torch.cuda.device(self._device) if self._device.startswith("cuda") else contextlib.nullcontext()
            with ctx:
                if self.supports_streaming:
                    for audio_chunk, sr, _timing in self._faster_model.generate_custom_voice_streaming(
                        text=text,
                        language="English",
                        speaker=speaker,
                        instruct=instruct or "",
                        chunk_size=self._chunk_size,
                    ):
                        self.sample_rate = int(sr)
                        pcm = _float_audio_to_pcm16(audio_chunk)
                        if pcm:
                            yield SpeechChunk(pcm16=pcm, sample_rate=self.sample_rate)
                    return
                wavs, sr = self._faster_model.generate_custom_voice(
                    text=text,
                    language="English",
                    speaker=speaker,
                    instruct=instruct or "",
                )
            self.sample_rate = int(sr)
            yield SpeechChunk(pcm16=_float_audio_to_pcm16(wavs[0]), sample_rate=self.sample_rate)
            return

        assert self._model is not None
        kwargs: dict[str, Any] = {"text": text, "language": "English", "speaker": speaker}
        if instruct:
            kwargs["instruct"] = instruct
        wavs, sr = self._model.generate_custom_voice(**kwargs)
        self.sample_rate = int(sr)
        yield SpeechChunk(pcm16=_float_audio_to_pcm16(wavs[0]), sample_rate=self.sample_rate)


def _decode_audio_to_16k_mono(audio_bytes: bytes) -> np.ndarray:
    """Decode uploaded audio (mp4/aac, webm/opus, ogg, wav) into 16 kHz mono float32 PCM."""
    try:
        av = importlib.import_module("av")
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
        chunks: list[np.ndarray] = []
        with av.open(io.BytesIO(audio_bytes)) as container:
            stream = next((s for s in container.streams if s.type == "audio"), None)
            if stream is None:
                raise ValueError("Uploaded file contains no audio stream")
            for frame in container.decode(stream):
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray()
                    chunks.append(np.asarray(arr, dtype=np.float32).reshape(-1))
            for resampled in resampler.resample(None):
                arr = resampled.to_ndarray()
                chunks.append(np.asarray(arr, dtype=np.float32).reshape(-1))
        if chunks:
            return np.concatenate(chunks)
        return np.zeros(0, dtype=np.float32)
    except ImportError:
        sf = importlib.import_module("soundfile")
        data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if sr != 16000 and arr.size > 0:
            new_len = max(1, round(arr.size * 16000 / sr))
            arr = np.interp(np.linspace(0, arr.size - 1, new_len), np.arange(arr.size), arr).astype(np.float32)
        return np.asarray(arr, dtype=np.float32)


class WhisperSttEngine:
    """Optional hosted Whisper transcription engine using transformers + PyAV decoding."""

    def __init__(self, model_id: str, *, device: str) -> None:
        torch = _import_torch()
        tf_mod = importlib.import_module("transformers")
        self.model_id = model_id
        resolved = _resolve_torch_device(device)
        dtype = (
            torch.bfloat16 if resolved.startswith("cuda") else (torch.float16 if resolved == "mps" else torch.float32)
        )
        self._pipe = tf_mod.pipeline(
            "automatic-speech-recognition",
            model=model_id,
            device=resolved,
            torch_dtype=dtype,
        )
        logger.info("Loaded hosted Whisper STT (%s) on %s (%s)", model_id, resolved, dtype)
        # Warm up once on short silence so the first mobile tap transcribes promptly.
        self._pipe({"array": np.zeros(4000, dtype=np.float32), "sampling_rate": 16000})

    def transcribe(self, audio_bytes: bytes, *, filename: str, language: str | None = None) -> str:
        del filename
        samples = _decode_audio_to_16k_mono(audio_bytes)
        if samples.size < 1600:
            return ""
        gen_kwargs = {"language": language} if language else {}
        result = self._pipe({"array": samples, "sampling_rate": 16000}, generate_kwargs=gen_kwargs)
        if isinstance(result, dict):
            return str(result.get("text", "")).strip()
        return str(result).strip()


async def _parse_speech_request(request: Request) -> SpeechRequest | Response:
    try:
        payload = await request.json()
    except (ValueError, UnicodeDecodeError):
        return JSONResponse({"error": "request body must be valid JSON"}, status_code=400)
    if not isinstance(payload, dict):
        return JSONResponse({"error": "request body must be a JSON object"}, status_code=400)

    text = str(payload.get("input", "")).strip()
    if not text:
        return JSONResponse({"error": "input text must not be empty"}, status_code=400)
    if len(text) > _MAX_TTS_INPUT_CHARS:
        return JSONResponse({"error": f"input exceeds {_MAX_TTS_INPUT_CHARS} characters"}, status_code=413)

    voice = payload.get("voice")
    instruct = payload.get("instruct")
    response_format = str(payload.get("response_format", "wav")).lower()
    if response_format not in ("wav", "pcm"):
        return JSONResponse(
            {"error": f"unsupported response_format {response_format!r}; use 'wav' or 'pcm'"},
            status_code=400,
        )
    return SpeechRequest(
        text=text,
        voice=str(voice) if voice is not None else None,
        speed=float(payload.get("speed", 1.0)),
        instruct=str(instruct) if instruct is not None else None,
        response_format=response_format,
    )


def _pace_after_chunk(
    *,
    emitted_audio_s: float,
    burst_wall_s: float | None,
    started: float,
    target_rtf: float | None,
    cancel_event: threading.Event | None = None,
) -> float | None:
    """Pace steady-state TTS chunks after an initial full-speed burst."""
    if target_rtf is None or target_rtf <= 0:
        return burst_wall_s
    elapsed_s = time.perf_counter() - started
    if emitted_audio_s <= _BURST_AUDIO_SECONDS:
        return elapsed_s
    base_wall_s = burst_wall_s if burst_wall_s is not None else elapsed_s
    target_elapsed_s = base_wall_s + (emitted_audio_s - _BURST_AUDIO_SECONDS) * target_rtf
    sleep_s = target_elapsed_s - elapsed_s
    if sleep_s > 0.002:
        if cancel_event is not None:
            cancel_event.wait(timeout=sleep_s)
        else:
            time.sleep(sleep_s)
    return base_wall_s


async def _stream_pcm_response(
    tts: TtsEngine,
    synth_lock: threading.Lock,
    req: SpeechRequest,
    *,
    target_rtf: float | None,
    on_done: Callable[[], None],
) -> Response:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[bytes | Exception | None] = asyncio.Queue(maxsize=32)
    first_chunk_ready = asyncio.Event()
    cancelled = threading.Event()
    meta: dict[str, str] = {"sample_rate": str(tts.sample_rate)}
    first_error: dict[str, Exception | None] = {"exc": None}
    started = time.perf_counter()
    done_called = False

    def _finish_once() -> None:
        nonlocal done_called
        if not done_called:
            done_called = True
            on_done()

    def _enqueue(item: bytes | Exception | None) -> bool:
        while not cancelled.is_set():
            try:
                asyncio.run_coroutine_threadsafe(asyncio.wait_for(queue.put(item), timeout=0.1), loop).result()
                return True
            except TimeoutError:
                continue
            except RuntimeError:
                return False
        return False

    def _produce() -> None:
        got_first = False
        emitted_audio_s = 0.0
        burst_wall_s: float | None = None
        try:
            with synth_lock:
                synth_started = time.perf_counter()
                for chunk in tts.synthesize_stream(req.text, voice=req.voice, speed=req.speed, instruct=req.instruct):
                    if cancelled.is_set():
                        return
                    if not got_first:
                        got_first = True
                        meta["sample_rate"] = str(chunk.sample_rate)
                        meta["ttfa_ms"] = f"{(time.perf_counter() - started) * 1000:.1f}"
                        loop.call_soon_threadsafe(first_chunk_ready.set)
                    if not _enqueue(chunk.pcm16):
                        return
                    if chunk.sample_rate > 0:
                        emitted_audio_s += len(chunk.pcm16) / (2.0 * chunk.sample_rate)
                        burst_wall_s = _pace_after_chunk(
                            emitted_audio_s=emitted_audio_s,
                            burst_wall_s=burst_wall_s,
                            started=synth_started,
                            target_rtf=target_rtf,
                            cancel_event=cancelled,
                        )
        except Exception as exc:
            logger.exception("TTS streaming synthesis failed")
            if not got_first:
                first_error["exc"] = exc
                loop.call_soon_threadsafe(first_chunk_ready.set)
            else:
                _enqueue(exc)
        finally:
            if not got_first:
                loop.call_soon_threadsafe(first_chunk_ready.set)
            _enqueue(None)
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(_finish_once)

    threading.Thread(target=_produce, name="tts-stream-worker", daemon=True).start()
    await first_chunk_ready.wait()

    if first_error["exc"] is not None:
        err = first_error["exc"]
        headers = {"X-TTS-Fatal-Error": "cuda"} if _is_cuda_fatal_error(err) else {}
        return JSONResponse({"error": f"TTS synthesis failed: {err}"}, status_code=500, headers=headers)

    async def _iter_pcm():
        try:
            while True:
                item = await queue.get()
                if item is None:
                    return
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            cancelled.set()
            while not queue.empty():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    break

    headers = {
        "X-Audio-Sample-Rate": meta["sample_rate"],
        "X-Audio-Channels": "1",
        "X-Audio-Format": "pcm_s16le",
        "Cache-Control": "no-store",
    }
    if "ttfa_ms" in meta:
        headers["X-TTS-TTFA-Ms"] = meta["ttfa_ms"]
    return StreamingResponse(_iter_pcm(), media_type="audio/pcm", headers=headers)


def _synthesize_wav(
    tts: TtsEngine,
    synth_lock: threading.Lock,
    req: SpeechRequest,
    *,
    target_rtf: float | None,
) -> SynthesizedWav:
    t0 = time.perf_counter()
    ttfa_ms = 0.0
    chunks: list[bytes] = []
    sr = tts.sample_rate
    emitted_audio_s = 0.0
    burst_wall_s: float | None = None
    with synth_lock:
        synth_started = time.perf_counter()
        for chunk in tts.synthesize_stream(req.text, voice=req.voice, speed=req.speed, instruct=req.instruct):
            if not chunks:
                ttfa_ms = (time.perf_counter() - t0) * 1000.0
            sr = chunk.sample_rate
            chunks.append(chunk.pcm16)
            if sr > 0:
                emitted_audio_s += len(chunk.pcm16) / (2.0 * sr)
                burst_wall_s = _pace_after_chunk(
                    emitted_audio_s=emitted_audio_s,
                    burst_wall_s=burst_wall_s,
                    started=synth_started,
                    target_rtf=target_rtf,
                )
    gen_ms = (time.perf_counter() - t0) * 1000.0
    pcm = b"".join(chunks)
    audio_ms = (len(pcm) / (2.0 * sr)) * 1000.0 if sr > 0 else 0.0
    return SynthesizedWav(
        wav_bytes=_pcm16_to_wav(pcm, sr),
        sample_rate=sr,
        ttfa_ms=ttfa_ms,
        gen_ms=gen_ms,
        audio_ms=audio_ms,
    )


@dataclass
class _SupervisedWorkerSlot:
    worker_id: str
    gpu: str | None
    port: int = 0
    process: subprocess.Popen[bytes] | None = None
    state: str = "starting"
    restarts: int = 0
    last_probe_ok_at: float | None = None
    last_probe_ms: float | None = None
    last_error: str | None = None
    gpu_memory: dict[str, float] | None = None
    busy_requests: int = 0
    restart_lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def snapshot(self) -> dict[str, object]:
        return {
            "id": self.worker_id,
            "gpu": self.gpu,
            "pid": self.process.pid if self.process is not None else None,
            "state": self.state,
            "restarts": self.restarts,
            "busy_requests": self.busy_requests,
            "last_probe_ok_at": round(self.last_probe_ok_at, 1) if self.last_probe_ok_at is not None else None,
            "last_probe_ms": round(self.last_probe_ms, 1) if self.last_probe_ms is not None else None,
            "last_error": self.last_error,
            "gpu_memory": self.gpu_memory,
        }


WorkerCmdBuilder = Callable[[str, int, str | None], tuple[list[str], dict[str, str]]]


class SupervisedTtsPool:
    """Supervises one or more isolated TTS worker subprocesses (one per GPU).

    Provides:
    - Independent CUDA contexts + CUDA graph capture per worker subprocess.
    - Background watchdog running a synthetic synthesis probe every ~30 s.
    - Automatic kill + restart + CUDA-graph re-capture on process exit, hang,
      probe failure, or CUDA error — with zero Iris job restart.
    - Automatic per-request failover across healthy GPU workers while a failed
      worker restarts.
    """

    def __init__(
        self,
        *,
        worker_gpus: list[str | None],
        cmd_builder: WorkerCmdBuilder,
        watchdog_interval_s: float = _DEFAULT_WATCHDOG_INTERVAL_S,
        probe_timeout_s: float = _DEFAULT_PROBE_TIMEOUT_S,
        request_ttfa_timeout_s: float = _DEFAULT_REQUEST_TTFA_TIMEOUT_S,
        stream_chunk_timeout_s: float = _DEFAULT_STREAM_CHUNK_TIMEOUT_S,
        startup_timeout_s: float = _DEFAULT_WORKER_STARTUP_TIMEOUT_S,
    ) -> None:
        if not worker_gpus:
            raise ValueError("SupervisedTtsPool requires at least one worker slot")
        self._cmd_builder = cmd_builder
        self._watchdog_interval_s = max(1.0, watchdog_interval_s)
        self._probe_timeout_s = max(1.0, probe_timeout_s)
        self._request_ttfa_timeout_s = max(1.0, request_ttfa_timeout_s)
        self._stream_chunk_timeout_s = max(1.0, stream_chunk_timeout_s)
        self._startup_timeout_s = max(5.0, startup_timeout_s)
        self._slots = [_SupervisedWorkerSlot(worker_id=f"tts-{idx}", gpu=gpu) for idx, gpu in enumerate(worker_gpus)]
        self._rr_lock = threading.Lock()
        self._next_idx = 0
        self._stop_event = threading.Event()
        self._watchdog_thread: threading.Thread | None = None
        self.model_id: str | None = None
        self.backend_name: str | None = None
        self.sample_rate: int = 24000
        self.default_voice: str | None = None
        self.supports_streaming: bool = True
        self._cached_voices: list[dict[str, object]] = []

    def start(self) -> None:
        """Spawn all TTS workers in parallel, wait until healthy, and start the watchdog."""
        threads = [
            threading.Thread(target=self._launch_worker, args=(slot, False), name=f"start-{slot.worker_id}", daemon=True)
            for slot in self._slots
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        ready_slots = [s for s in self._slots if s.state == "ready"]
        if not ready_slots:
            errors = [f"{s.worker_id}: {s.last_error}" for s in self._slots]
            self.stop()
            raise RuntimeError(f"All supervised TTS workers failed to start: {'; '.join(errors)}")

        self._refresh_metadata(ready_slots[0])
        self._watchdog_thread = threading.Thread(target=self._watchdog_loop, name="tts-watchdog", daemon=True)
        self._watchdog_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        for slot in self._slots:
            _terminate_child_group(slot.process)
            slot.process = None
            slot.state = "stopped"

    def _refresh_metadata(self, slot: _SupervisedWorkerSlot) -> None:
        try:
            health = requests.get(f"{slot.base_url}/health", timeout=5.0).json()
            tts_info = health.get("tts") or {}
            self.model_id = tts_info.get("model") or self.model_id
            self.backend_name = tts_info.get("backend") or self.backend_name
            self.sample_rate = int(tts_info.get("sample_rate") or self.sample_rate)
            self.default_voice = tts_info.get("default_voice") or self.default_voice
            self.supports_streaming = bool(tts_info.get("streaming", True))
            slot.gpu_memory = health.get("gpu_memory")
            voices_resp = requests.get(f"{slot.base_url}/v1/audio/voices", timeout=5.0)
            if voices_resp.status_code == 200:
                self._cached_voices = list(voices_resp.json().get("voices") or [])
        except requests.RequestException:
            logger.warning("Failed to refresh metadata from %s", slot.worker_id, exc_info=True)

    def _launch_worker(self, slot: _SupervisedWorkerSlot, is_restart: bool) -> None:
        with slot.restart_lock:
            if self._stop_event.is_set():
                return
            _terminate_child_group(slot.process)
            slot.process = None
            slot.state = "restarting" if is_restart else "starting"
            if is_restart:
                slot.restarts += 1
            slot.port = _pick_local_free_port()
            cmd, env = self._cmd_builder(slot.worker_id, slot.port, slot.gpu)
            logger.info(
                "%s TTS worker %s (gpu=%s port=%d restart=%d)",
                "Restarting" if is_restart else "Starting",
                slot.worker_id,
                slot.gpu,
                slot.port,
                slot.restarts,
            )
            proc = subprocess.Popen(cmd, env=env, start_new_session=True)
            slot.process = proc

            deadline = time.monotonic() + self._startup_timeout_s
            while not self._stop_event.is_set():
                rc = proc.poll()
                if rc is not None:
                    slot.state = "unhealthy"
                    slot.last_error = f"worker exited during startup with code {rc}"
                    logger.error("TTS worker %s failed startup: %s", slot.worker_id, slot.last_error)
                    return
                try:
                    t0 = time.perf_counter()
                    resp = requests.get(f"{slot.base_url}/health", timeout=2.0)
                    if resp.status_code == 200:
                        data = resp.json()
                        slot.gpu_memory = data.get("gpu_memory")
                        slot.last_probe_ok_at = time.time()
                        slot.last_probe_ms = (time.perf_counter() - t0) * 1000.0
                        slot.last_error = None
                        slot.state = "ready"
                        logger.info(
                            "TTS worker %s ready (pid=%d gpu=%s restarts=%d)",
                            slot.worker_id,
                            proc.pid,
                            slot.gpu,
                            slot.restarts,
                        )
                        return
                except requests.RequestException:
                    pass
                if time.monotonic() >= deadline:
                    slot.state = "unhealthy"
                    slot.last_error = f"startup timed out after {self._startup_timeout_s:.0f}s"
                    logger.error("TTS worker %s startup timed out; killing pid=%d", slot.worker_id, proc.pid)
                    _terminate_child_group(proc)
                    return
                time.sleep(0.5)

    def trigger_restart(self, slot: _SupervisedWorkerSlot, reason: str) -> None:
        """Mark a worker unhealthy and restart it asynchronously in the background."""
        if self._stop_event.is_set():
            return
        if slot.restart_lock.locked():
            return
        slot.last_error = reason
        slot.state = "restarting"
        logger.warning("Triggering restart for TTS worker %s: %s", slot.worker_id, reason)
        threading.Thread(
            target=self._launch_worker,
            args=(slot, True),
            name=f"restart-{slot.worker_id}",
            daemon=True,
        ).start()

    def _probe_worker(self, slot: _SupervisedWorkerSlot) -> None:
        proc = slot.process
        if proc is None or proc.poll() is not None:
            code = proc.poll() if proc is not None else "missing"
            self.trigger_restart(slot, f"worker process exited (code={code})")
            return
        try:
            t0 = time.perf_counter()
            resp = requests.post(
                f"{slot.base_url}/v1/audio/speech",
                json={"input": "ok", "response_format": "wav"},
                timeout=self._probe_timeout_s,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code != 200 or len(resp.content) < 44:
                self.trigger_restart(
                    slot, f"synthetic probe failed: HTTP {resp.status_code} ({len(resp.content)} bytes)"
                )
                return
            health_resp = requests.get(f"{slot.base_url}/health", timeout=3.0)
            if health_resp.status_code == 200:
                slot.gpu_memory = health_resp.json().get("gpu_memory")
            slot.last_probe_ok_at = time.time()
            slot.last_probe_ms = elapsed_ms
            slot.last_error = None
        except requests.RequestException as exc:
            self.trigger_restart(slot, f"synthetic probe error: {exc}")

    def _watchdog_loop(self) -> None:
        poll_tick_s = min(2.0, self._watchdog_interval_s / 3.0)
        while not self._stop_event.wait(timeout=poll_tick_s):
            now = time.time()
            for slot in self._slots:
                if self._stop_event.is_set():
                    return
                if slot.state == "unhealthy" and not slot.restart_lock.locked():
                    self.trigger_restart(slot, slot.last_error or "worker unhealthy")
                    continue
                if slot.state != "ready":
                    continue
                proc = slot.process
                if proc is None or proc.poll() is not None:
                    code = proc.poll() if proc is not None else "missing"
                    self.trigger_restart(slot, f"worker process died (code={code})")
                    continue
                last_ok = slot.last_probe_ok_at or 0.0
                if now - last_ok >= self._watchdog_interval_s and slot.busy_requests == 0:
                    self._probe_worker(slot)

    def pick_worker(self, exclude_ids: set[str] | None = None) -> _SupervisedWorkerSlot | None:
        excluded = exclude_ids or set()
        candidates = [
            s
            for s in self._slots
            if s.worker_id not in excluded and s.state == "ready" and s.process is not None and s.process.poll() is None
        ]
        if not candidates:
            return None
        with self._rr_lock:
            start = self._next_idx
            self._next_idx = (self._next_idx + 1) % len(self._slots)
        ordered = [self._slots[(start + offset) % len(self._slots)] for offset in range(len(self._slots))]
        ready_ordered = [s for s in ordered if s in candidates]
        # Prefer least-busy ready worker so pipelined requests spread across GPUs with zero lock wait.
        ready_ordered.sort(key=lambda s: s.busy_requests)
        return ready_ordered[0]

    async def wait_for_ready_worker(
        self,
        *,
        exclude_ids: set[str] | None = None,
        timeout_s: float = 25.0,
    ) -> _SupervisedWorkerSlot | None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            slot = self.pick_worker(exclude_ids=exclude_ids)
            if slot is not None:
                return slot
            # If every excluded worker was the only one, allow retrying it once it restarts.
            if exclude_ids and len(exclude_ids) >= len(self._slots):
                slot = self.pick_worker(exclude_ids=None)
                if slot is not None:
                    return slot
            await asyncio.sleep(0.2)
        return None

    def health_payload(self) -> dict[str, object]:
        healthy = sum(
            1 for s in self._slots if s.state == "ready" and s.process is not None and s.process.poll() is None
        )
        primary_mem = next((s.gpu_memory for s in self._slots if s.gpu_memory is not None), None)
        return {
            "enabled": True,
            "model": self.model_id,
            "backend": self.backend_name,
            "sample_rate": self.sample_rate,
            "default_voice": self.default_voice,
            "streaming": self.supports_streaming,
            "workers": len(self._slots),
            "healthy_workers": healthy,
            "worker_states": [s.snapshot() for s in self._slots],
            "gpu_memory": primary_mem,
        }

    def voices_payload(self) -> dict[str, object]:
        return {
            "model": self.model_id,
            "backend": self.backend_name,
            "sample_rate": self.sample_rate,
            "default_voice": self.default_voice,
            "streaming": self.supports_streaming,
            "voices": list(self._cached_voices),
        }

    async def forward_speech(
        self,
        client: httpx.AsyncClient,
        payload_bytes: bytes,
        req: SpeechRequest,
        *,
        on_done: Callable[[], None],
    ) -> Response:
        """Forward /v1/audio/speech with per-request TTFA timeout and automatic failover across GPU workers."""
        tried: set[str] = set()
        max_attempts = max(2, len(self._slots) + 1)
        last_error = "no healthy TTS worker available"

        for _attempt in range(max_attempts):
            slot = self.pick_worker(exclude_ids=tried)
            if slot is None:
                slot = await self.wait_for_ready_worker(exclude_ids=tried, timeout_s=20.0)
            if slot is None:
                break
            tried.add(slot.worker_id)
            slot.busy_requests += 1
            try:
                upstream_req = client.build_request(
                    "POST",
                    f"{slot.base_url}/v1/audio/speech",
                    content=payload_bytes,
                    headers={"content-type": "application/json"},
                )
                upstream_resp = await asyncio.wait_for(
                    client.send(upstream_req, stream=True),
                    timeout=self._request_ttfa_timeout_s,
                )
            except (httpx.HTTPError, TimeoutError, OSError) as exc:
                slot.busy_requests = max(0, slot.busy_requests - 1)
                last_error = f"{slot.worker_id} request failed: {exc}"
                self.trigger_restart(slot, last_error)
                continue

            if upstream_resp.status_code >= 500 or upstream_resp.headers.get("x-tts-fatal-error"):
                err_body = (await upstream_resp.aread()).decode("utf-8", errors="replace")[:300]
                await upstream_resp.aclose()
                slot.busy_requests = max(0, slot.busy_requests - 1)
                last_error = f"{slot.worker_id} returned HTTP {upstream_resp.status_code}: {err_body}"
                self.trigger_restart(slot, last_error)
                continue

            if upstream_resp.status_code >= 400:
                body = await upstream_resp.aread()
                await upstream_resp.aclose()
                slot.busy_requests = max(0, slot.busy_requests - 1)
                on_done()
                return Response(
                    content=body,
                    status_code=upstream_resp.status_code,
                    media_type=upstream_resp.headers.get("content-type"),
                )

            # Read the first chunk under the TTFA deadline so a worker dying right after headers
            # still fails over transparently to another GPU worker before the client sees any error!
            raw_iter = upstream_resp.aiter_raw()
            try:
                first_chunk = await asyncio.wait_for(raw_iter.__anext__(), timeout=self._request_ttfa_timeout_s)
            except StopAsyncIteration:
                await upstream_resp.aclose()
                slot.busy_requests = max(0, slot.busy_requests - 1)
                last_error = f"{slot.worker_id} closed stream with zero bytes"
                self.trigger_restart(slot, last_error)
                continue
            except (httpx.HTTPError, TimeoutError, OSError) as exc:
                await upstream_resp.aclose()
                slot.busy_requests = max(0, slot.busy_requests - 1)
                last_error = f"{slot.worker_id} failed before first audio chunk: {exc}"
                self.trigger_restart(slot, last_error)
                continue

            fwd_headers = {
                k: v
                for k, v in upstream_resp.headers.items()
                if k.lower()
                in (
                    "x-audio-sample-rate",
                    "x-audio-channels",
                    "x-audio-format",
                    "x-tts-ttfa-ms",
                    "x-tts-gen-ms",
                    "x-tts-audio-ms",
                    "x-tts-rtf",
                    "cache-control",
                )
            }
            fwd_headers["X-TTS-Worker-Id"] = slot.worker_id

            if req.response_format == "wav":
                chunks = [first_chunk]
                stream_ok = True
                try:
                    while True:
                        nxt = await asyncio.wait_for(raw_iter.__anext__(), timeout=self._stream_chunk_timeout_s)
                        chunks.append(nxt)
                except StopAsyncIteration:
                    pass
                except (httpx.HTTPError, TimeoutError, OSError) as exc:
                    stream_ok = False
                    last_error = f"{slot.worker_id} WAV stream interrupted: {exc}"
                    self.trigger_restart(slot, last_error)
                finally:
                    await upstream_resp.aclose()
                    slot.busy_requests = max(0, slot.busy_requests - 1)
                if not stream_ok:
                    continue
                on_done()
                return Response(
                    content=b"".join(chunks),
                    status_code=upstream_resp.status_code,
                    headers=fwd_headers,
                    media_type=upstream_resp.headers.get("content-type", "audio/wav"),
                )

            # Streaming PCM: yield first chunk immediately, enforce per-chunk stall timeout on remainder.
            async def _stream_rest(
                bound_slot: _SupervisedWorkerSlot = slot,
                bound_resp: httpx.Response = upstream_resp,
                bound_iter: Any = raw_iter,
                bound_first: bytes = first_chunk,
            ):
                try:
                    yield bound_first
                    while True:
                        nxt = await asyncio.wait_for(bound_iter.__anext__(), timeout=self._stream_chunk_timeout_s)
                        yield nxt
                except StopAsyncIteration:
                    return
                except (httpx.HTTPError, TimeoutError, OSError) as exc:
                    self.trigger_restart(bound_slot, f"PCM stream failed mid-chunk: {exc}")
                    raise
                finally:
                    await bound_resp.aclose()
                    bound_slot.busy_requests = max(0, bound_slot.busy_requests - 1)
                    on_done()

            return StreamingResponse(
                _stream_rest(),
                status_code=upstream_resp.status_code,
                headers=fwd_headers,
                media_type=upstream_resp.headers.get("content-type", "audio/pcm"),
            )

        on_done()
        return JSONResponse(
            {"error": f"TTS synthesis unavailable after failover attempts: {last_error}"},
            status_code=503,
            headers={"Retry-After": "1"},
        )


def build_audio_app(
    *,
    tts: TtsEngine | None,
    stt: SttEngine | None,
    device: str,
    stt_device: str | None = None,
    tts_pool: SupervisedTtsPool | None = None,
    max_pending_tts: int = 2,
    tts_target_rtf: float | None = None,
) -> Starlette:
    """Create the OpenAI-compatible Starlette application for hosted audio."""
    effective_stt_device = stt_device or device
    tts_lock = threading.Lock()
    stt_lock = threading.Lock() if (tts_pool is not None or effective_stt_device != device) else tts_lock
    pending_tts = 0
    http_client_holder: dict[str, httpx.AsyncClient] = {}

    @contextlib.asynccontextmanager
    async def lifespan(_app: Starlette):
        if tts_pool is not None:
            http_client_holder["client"] = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=5.0))
        try:
            yield
        finally:
            client = http_client_holder.pop("client", None)
            if client is not None:
                await client.aclose()

    def _release_tts_slot() -> None:
        nonlocal pending_tts
        pending_tts = max(0, pending_tts - 1)

    async def health(_request: Request) -> Response:
        if tts_pool is not None:
            pool_health = tts_pool.health_payload()
            healthy_workers = int(pool_health.get("healthy_workers") or 0)
            gpu_mem = pool_health.pop("gpu_memory", None)
            pool_health.update(
                {
                    "max_pending": max_pending_tts,
                    "pending": pending_tts,
                    "target_rtf": tts_target_rtf,
                }
            )
            status_label = "ok" if healthy_workers > 0 else "degraded"
            return JSONResponse(
                {
                    "status": status_label,
                    "tts": pool_health,
                    "stt": {
                        "enabled": stt is not None,
                        "model": stt.model_id if stt else None,
                        "device": effective_stt_device if stt else None,
                    },
                    "device": device,
                    "gpu_memory": gpu_mem,
                },
                status_code=200 if healthy_workers > 0 else 503,
            )

        return JSONResponse(
            {
                "status": "ok",
                "tts": {
                    "enabled": tts is not None,
                    "model": tts.model_id if tts else None,
                    "backend": tts.backend_name if tts else None,
                    "sample_rate": tts.sample_rate if tts else None,
                    "default_voice": tts.default_voice if tts else None,
                    "streaming": tts.supports_streaming if tts else False,
                    "workers": 1 if tts is not None else 0,
                    "healthy_workers": 1 if tts is not None else 0,
                    "max_pending": max_pending_tts,
                    "pending": pending_tts,
                    "target_rtf": tts_target_rtf,
                },
                "stt": {
                    "enabled": stt is not None,
                    "model": stt.model_id if stt else None,
                    "device": effective_stt_device if stt else None,
                },
                "device": device,
                "gpu_memory": _cuda_memory_stats(),
            }
        )

    async def voices(_request: Request) -> Response:
        if tts_pool is not None:
            return JSONResponse(tts_pool.voices_payload())
        if tts is None:
            return JSONResponse({"error": "TTS is not enabled"}, status_code=501)
        return JSONResponse(
            {
                "model": tts.model_id,
                "backend": tts.backend_name,
                "sample_rate": tts.sample_rate,
                "default_voice": tts.default_voice,
                "streaming": tts.supports_streaming,
                "voices": [asdict(v) for v in tts.voices()],
            }
        )

    async def speech(request: Request) -> Response:
        nonlocal pending_tts
        if tts_pool is None and tts is None:
            return JSONResponse({"error": "TTS is not enabled"}, status_code=501)
        raw_body = await request.body()
        parsed = await _parse_speech_request(request)
        if isinstance(parsed, Response):
            return parsed
        if pending_tts >= max_pending_tts:
            return JSONResponse(
                {"error": f"TTS sidecar busy ({pending_tts}/{max_pending_tts} pending); retry shortly"},
                status_code=429,
                headers={"Retry-After": "1"},
            )
        pending_tts += 1

        if tts_pool is not None:
            try:
                return await tts_pool.forward_speech(
                    http_client_holder["client"],
                    raw_body,
                    parsed,
                    on_done=_release_tts_slot,
                )
            except Exception:
                _release_tts_slot()
                raise

        assert tts is not None
        if parsed.response_format == "pcm":
            try:
                return await _stream_pcm_response(
                    tts,
                    tts_lock,
                    parsed,
                    target_rtf=tts_target_rtf,
                    on_done=_release_tts_slot,
                )
            except Exception:
                _release_tts_slot()
                raise
        try:
            result = await asyncio.to_thread(_synthesize_wav, tts, tts_lock, parsed, target_rtf=tts_target_rtf)
        except Exception as exc:
            logger.exception("TTS WAV synthesis failed")
            headers = {"X-TTS-Fatal-Error": "cuda"} if _is_cuda_fatal_error(exc) else {}
            return JSONResponse({"error": f"TTS synthesis failed: {exc}"}, status_code=500, headers=headers)
        finally:
            _release_tts_slot()
        rtf = (result.gen_ms / result.audio_ms) if result.audio_ms > 0 else 0.0
        return Response(
            content=result.wav_bytes,
            media_type="audio/wav",
            headers={
                "X-Audio-Sample-Rate": str(result.sample_rate),
                "X-TTS-TTFA-Ms": f"{result.ttfa_ms:.1f}",
                "X-TTS-Gen-Ms": f"{result.gen_ms:.1f}",
                "X-TTS-Audio-Ms": f"{result.audio_ms:.1f}",
                "X-TTS-RTF": f"{rtf:.3f}",
                "Cache-Control": "no-store",
            },
        )

    async def transcriptions(request: Request) -> Response:
        if stt is None:
            return JSONResponse({"error": "Hosted STT is not enabled"}, status_code=501)
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            return JSONResponse({"error": "multipart form must include a 'file' upload"}, status_code=400)
        audio_bytes = await upload.read()  # type: ignore[union-attr]
        filename = str(getattr(upload, "filename", "audio.wav") or "audio.wav")
        language_raw = form.get("language")
        language = str(language_raw).strip() if language_raw else None
        t0 = time.perf_counter()

        def _transcribe_locked() -> str:
            with stt_lock:
                return stt.transcribe(audio_bytes, filename=filename, language=language)

        text = await asyncio.to_thread(_transcribe_locked)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return JSONResponse({"text": text}, headers={"X-STT-Ms": f"{elapsed_ms:.1f}"})

    return Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/v1/audio/health", health, methods=["GET"]),
            Route("/v1/audio/voices", voices, methods=["GET"]),
            Route("/v1/audio/speech", speech, methods=["POST"]),
            Route("/v1/audio/transcriptions", transcriptions, methods=["POST"]),
        ],
        lifespan=lifespan,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OpenAI-compatible Qwen3-TTS / Whisper audio sidecar")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--tts-model", default=None)
    parser.add_argument("--tts-voice", default=None)
    parser.add_argument("--stt-model", default=None)
    parser.add_argument("--device", required=True)
    parser.add_argument("--stt-device", default=None)
    parser.add_argument("--tts-worker-gpus", default=None)
    parser.add_argument("--worker-mode", action="store_true", default=False)
    parser.add_argument("--watchdog-interval", type=float, default=_DEFAULT_WATCHDOG_INTERVAL_S)
    parser.add_argument("--max-pending-tts", type=int, default=2)
    parser.add_argument("--tts-target-rtf", type=float, default=None)
    parser.add_argument("--tts-chunk-size", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=2)
    return parser


def _default_worker_cmd_builder(args: argparse.Namespace) -> WorkerCmdBuilder:
    def _build(_worker_id: str, port: int, gpu: str | None) -> tuple[list[str], dict[str, str]]:
        env = dict(os.environ)
        worker_device = "cuda:0" if gpu is not None else args.device
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu
        cmd = [
            sys.executable,
            "-P",
            os.path.abspath(__file__),
            "--worker-mode",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--device",
            worker_device,
            "--max-pending-tts",
            str(max(1, args.max_pending_tts)),
            "--tts-chunk-size",
            str(args.tts_chunk_size),
            "--cpu-threads",
            str(args.cpu_threads),
        ]
        if args.tts_model:
            cmd.extend(["--tts-model", args.tts_model])
        if args.tts_voice:
            cmd.extend(["--tts-voice", args.tts_voice])
        if args.tts_target_rtf is not None and args.tts_target_rtf > 0:
            cmd.extend(["--tts-target-rtf", str(args.tts_target_rtf)])
        return cmd, env

    return _build


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[marin-audio] %(asctime)s %(levelname)s %(message)s")
    args = build_arg_parser().parse_args()
    if args.cpu_threads > 0:
        try:
            torch_mod = importlib.import_module("torch")
            torch_mod.set_num_threads(args.cpu_threads)
        except ImportError:
            pass

    target_rtf = args.tts_target_rtf if args.tts_target_rtf and args.tts_target_rtf > 0 else None

    if args.worker_mode or not args.tts_worker_gpus:
        tts_engine: TtsEngine | None = None
        if args.tts_model:
            tts_engine = Qwen3TtsEngine(
                args.tts_model,
                device=args.device,
                default_voice=args.tts_voice,
                chunk_size=args.tts_chunk_size,
            )
        stt_device = args.stt_device or args.device
        stt_engine: SttEngine | None = None
        if args.stt_model and not args.worker_mode:
            stt_engine = WhisperSttEngine(args.stt_model, device=stt_device)
        app = build_audio_app(
            tts=tts_engine,
            stt=stt_engine,
            device=args.device,
            stt_device=stt_device,
            max_pending_tts=max(1, args.max_pending_tts),
            tts_target_rtf=target_rtf,
        )
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
        return

    worker_gpus: list[str | None] = [g.strip() for g in args.tts_worker_gpus.split(",") if g.strip()]
    tts_pool: SupervisedTtsPool | None = None
    if args.tts_model and worker_gpus:
        tts_pool = SupervisedTtsPool(
            worker_gpus=worker_gpus,
            cmd_builder=_default_worker_cmd_builder(args),
            watchdog_interval_s=args.watchdog_interval,
        )
        tts_pool.start()

    stt_engine = None
    stt_device = args.stt_device or args.device
    if args.stt_model:
        stt_engine = WhisperSttEngine(args.stt_model, device=stt_device)

    app = build_audio_app(
        tts=None,
        tts_pool=tts_pool,
        stt=stt_engine,
        device=args.device,
        stt_device=stt_device,
        max_pending_tts=max(1, args.max_pending_tts),
        tts_target_rtf=target_rtf,
    )
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        if tts_pool is not None:
            tts_pool.stop()


if __name__ == "__main__":
    main()
