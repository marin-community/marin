# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Standalone OpenAI-compatible TTS and optional STT sidecar server.

Launched in an isolated ``uv run --no-project`` environment by
:mod:`marin.inference.audio_sidecar` so model-specific audio libraries never
conflict with Marin's worker environment or vLLM.

Endpoints:
    GET  /health                   Readiness, active models, and CUDA memory stats.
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
import struct
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from typing import Any, Protocol

import numpy as np
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

logger = logging.getLogger("marin.audio_server")

_MAX_TTS_INPUT_CHARS = 4096
_DEFAULT_WAV_CHANNELS = 1
_PCM16_MAX = 32767.0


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

    def __init__(self, model_id: str, *, device: str, default_voice: str | None, chunk_size: int = 2) -> None:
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
                    "Loaded FasterQwen3TTS (%s) on %s (streaming=%s)",
                    model_id,
                    self._device,
                    self.supports_streaming,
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


_BURST_AUDIO_SECONDS = 1.0


def _pace_after_chunk(
    *,
    emitted_audio_s: float,
    burst_wall_s: float | None,
    started: float,
    target_rtf: float | None,
    cancel_event: threading.Event | None = None,
) -> float | None:
    """Pace steady-state TTS chunks after an initial full-speed burst.

    The first ``_BURST_AUDIO_SECONDS`` of audio emit at full speed so TTFA stays
    low and the client fills its playback buffer. Subsequent chunks yield to
    keep GPU duty cycle bounded for the co-located LLM while staying ahead of
    real-time playback.
    """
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
) -> StreamingResponse:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[bytes | Exception | None] = asyncio.Queue(maxsize=32)
    first_chunk_ready = asyncio.Event()
    cancelled = threading.Event()
    meta: dict[str, str] = {"sample_rate": str(tts.sample_rate)}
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
            if not got_first:
                loop.call_soon_threadsafe(first_chunk_ready.set)
            _enqueue(exc)
        finally:
            if not got_first:
                loop.call_soon_threadsafe(first_chunk_ready.set)
            _enqueue(None)
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(_finish_once)

    threading.Thread(target=_produce, name="tts-stream-worker", daemon=True).start()
    await first_chunk_ready.wait()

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


class _TtsWorkerPool:
    """Thread-safe pool of one or more TTS engine slots (one per dedicated GPU)."""

    def __init__(self, engines: list[TtsEngine]) -> None:
        self._slots: list[tuple[TtsEngine, threading.Lock]] = [(e, threading.Lock()) for e in engines]
        self._rr_lock = threading.Lock()
        self._next_idx = 0

    @property
    def primary(self) -> TtsEngine:
        return self._slots[0][0]

    @property
    def size(self) -> int:
        return len(self._slots)

    def acquire_slot(self) -> tuple[TtsEngine, threading.Lock]:
        """Prefer an idle TTS worker slot; round-robin when all slots are busy."""
        with self._rr_lock:
            start = self._next_idx
            self._next_idx = (self._next_idx + 1) % len(self._slots)
        for offset in range(len(self._slots)):
            slot = self._slots[(start + offset) % len(self._slots)]
            if not slot[1].locked():
                return slot
        return self._slots[start]


def build_audio_app(
    *,
    tts: TtsEngine | None,
    stt: SttEngine | None,
    device: str,
    stt_device: str | None = None,
    tts_workers: list[TtsEngine] | None = None,
    max_pending_tts: int = 2,
    tts_target_rtf: float | None = None,
) -> Starlette:
    """Create the OpenAI-compatible Starlette application for hosted audio."""
    engines = list(tts_workers) if tts_workers else ([tts] if tts is not None else [])
    tts_pool = _TtsWorkerPool(engines) if engines else None
    tts_devices = {d.strip() for d in device.split(",") if d.strip()}
    effective_stt_device = stt_device or next(iter(tts_devices), device)
    # When STT lives on a dedicated GPU distinct from TTS GPUs, use an independent lock.
    stt_lock = (
        threading.Lock() if (tts_pool is None or effective_stt_device not in tts_devices) else tts_pool._slots[0][1]
    )
    pending_tts = 0

    def _release_tts_slot() -> None:
        nonlocal pending_tts
        pending_tts = max(0, pending_tts - 1)

    async def health(_request: Request) -> Response:
        primary_tts = tts_pool.primary if tts_pool is not None else None
        return JSONResponse(
            {
                "status": "ok",
                "tts": {
                    "enabled": primary_tts is not None,
                    "model": primary_tts.model_id if primary_tts else None,
                    "backend": primary_tts.backend_name if primary_tts else None,
                    "sample_rate": primary_tts.sample_rate if primary_tts else None,
                    "default_voice": primary_tts.default_voice if primary_tts else None,
                    "streaming": primary_tts.supports_streaming if primary_tts else False,
                    "workers": tts_pool.size if tts_pool is not None else 0,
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
        if tts_pool is None:
            return JSONResponse({"error": "TTS is not enabled"}, status_code=501)
        primary_tts = tts_pool.primary
        return JSONResponse(
            {
                "model": primary_tts.model_id,
                "backend": primary_tts.backend_name,
                "sample_rate": primary_tts.sample_rate,
                "default_voice": primary_tts.default_voice,
                "streaming": primary_tts.supports_streaming,
                "voices": [asdict(v) for v in primary_tts.voices()],
            }
        )

    async def speech(request: Request) -> Response:
        nonlocal pending_tts
        if tts_pool is None:
            return JSONResponse({"error": "TTS is not enabled"}, status_code=501)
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
        worker_tts, worker_lock = tts_pool.acquire_slot()
        if parsed.response_format == "pcm":
            try:
                return await _stream_pcm_response(
                    worker_tts,
                    worker_lock,
                    parsed,
                    target_rtf=tts_target_rtf,
                    on_done=_release_tts_slot,
                )
            except Exception:
                _release_tts_slot()
                raise
        try:
            result = await asyncio.to_thread(_synthesize_wav, worker_tts, worker_lock, parsed, target_rtf=tts_target_rtf)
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
            Route("/v1/audio/voices", voices, methods=["GET"]),
            Route("/v1/audio/speech", speech, methods=["POST"]),
            Route("/v1/audio/transcriptions", transcriptions, methods=["POST"]),
        ]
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
    parser.add_argument("--max-pending-tts", type=int, default=2)
    parser.add_argument("--tts-target-rtf", type=float, default=None)
    parser.add_argument("--tts-chunk-size", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=2)
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[marin-audio] %(asctime)s %(levelname)s %(message)s")
    args = build_arg_parser().parse_args()
    if args.cpu_threads > 0:
        try:
            torch_mod = importlib.import_module("torch")
            torch_mod.set_num_threads(args.cpu_threads)
        except ImportError:
            pass

    tts_devices = [d.strip() for d in args.device.split(",") if d.strip()] or [args.device]
    tts_workers: list[TtsEngine] = []
    if args.tts_model:
        for dev in tts_devices:
            tts_workers.append(
                Qwen3TtsEngine(
                    args.tts_model,
                    device=dev,
                    default_voice=args.tts_voice,
                    chunk_size=args.tts_chunk_size,
                )
            )

    stt_device = args.stt_device or tts_devices[0]
    stt_engine: SttEngine | None = None
    if args.stt_model:
        stt_engine = WhisperSttEngine(args.stt_model, device=stt_device)

    target_rtf = args.tts_target_rtf if args.tts_target_rtf and args.tts_target_rtf > 0 else None
    app = build_audio_app(
        tts=tts_workers[0] if tts_workers else None,
        tts_workers=tts_workers,
        stt=stt_engine,
        device=args.device,
        stt_device=stt_device,
        max_pending_tts=max(1, args.max_pending_tts),
        tts_target_rtf=target_rtf,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
