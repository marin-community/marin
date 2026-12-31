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
import importlib
import json
import logging
import os
import struct
import tempfile
import threading
import time
from collections.abc import Iterator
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

    def __init__(self, model_id: str, *, device: str, default_voice: str | None) -> None:
        torch = _import_torch()
        self.model_id = model_id
        self._device = _resolve_torch_device(device)
        self.default_voice = default_voice or "Ryan"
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
            if self.supports_streaming:
                for audio_chunk, sr, _timing in self._faster_model.generate_custom_voice_streaming(
                    text=text,
                    language="English",
                    speaker=speaker,
                    instruct=instruct or "",
                    chunk_size=4,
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


_VOXCPM2_VOICE_PROMPTS: dict[str, tuple[str, str]] = {
    "nova": ("Nova", "A clear, articulate young American woman with a warm, natural conversational tone"),
    "atlas": ("Atlas", "A calm, confident American male voice with clear midrange and steady pacing"),
    "echo": ("Echo", "A crisp British male voice with expressive, intelligent delivery"),
    "sage": ("Sage", "A gentle, thoughtful female voice with studio-quality clarity"),
    "ember": ("Ember", "An energetic, enthusiastic voice with bright natural inflection"),
}


class VoxCpm2Engine:
    """OpenBMB VoxCPM2 (48 kHz native AudioVAE V2) with native streaming diffusion decode."""

    backend_name = "voxcpm2"
    supports_streaming = True

    def __init__(self, model_id: str, *, device: str, default_voice: str | None) -> None:
        voxcpm_mod = importlib.import_module("voxcpm")
        self.model_id = model_id
        self._device = _resolve_torch_device(device)
        self.default_voice = default_voice or "nova"
        self._model = voxcpm_mod.VoxCPM.from_pretrained(model_id, load_denoiser=False)
        self.sample_rate = int(self._model.tts_model.sample_rate)
        logger.info("Loaded VoxCPM2 (%s) on %s (sr=%d)", model_id, self._device, self.sample_rate)
        # Warm up diffusion + VAE decode path once at boot.
        for _ in self.synthesize_stream("Ready.", voice=self.default_voice):
            break

    def voices(self) -> list[VoiceDescriptor]:
        return [
            VoiceDescriptor(vid, label, "Multilingual", prompt)
            for vid, (label, prompt) in _VOXCPM2_VOICE_PROMPTS.items()
        ]

    def synthesize_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float = 1.0,
        instruct: str | None = None,
    ) -> Iterator[SpeechChunk]:
        del speed
        voice_key = (voice or self.default_voice).lower()
        style = instruct or _VOXCPM2_VOICE_PROMPTS.get(voice_key, _VOXCPM2_VOICE_PROMPTS["nova"])[1]
        prompted_text = f"({style}){text}"
        for chunk in self._model.generate_streaming(
            text=prompted_text,
            cfg_value=2.0,
            inference_timesteps=10,
        ):
            pcm = _float_audio_to_pcm16(chunk)
            if pcm:
                yield SpeechChunk(pcm16=pcm, sample_rate=self.sample_rate)


class Zonos3MiniEngine:
    """Zyphra ZONOS3-Mini (100M active sparse MoE) with single-token speaker embeddings."""

    backend_name = "zonos3_mini"
    supports_streaming = False

    def __init__(self, model_id: str, *, device: str, default_voice: str | None) -> None:
        torch = _import_torch()
        hub_mod = importlib.import_module("huggingface_hub")
        st_mod = importlib.import_module("safetensors.torch")
        tf_mod = importlib.import_module("transformers")

        self.model_id = model_id
        self._device = _resolve_torch_device(device)
        dtype = torch.bfloat16 if self._device != "cpu" else torch.float32
        self._processor = tf_mod.AutoProcessor.from_pretrained(model_id)
        self._model = tf_mod.Zonos3MiniForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype).to(
            self._device
        )
        self._model.eval()

        voices_json_path = hub_mod.hf_hub_download(model_id, "voices/voices.json")
        with open(voices_json_path, encoding="utf-8") as handle:
            self._voice_catalog: dict[str, dict[str, Any]] = json.load(handle)
        self._loaded_voices: dict[str, dict[str, Any]] = {}
        self._load_file = st_mod.load_file
        self._hf_hub_download = hub_mod.hf_hub_download
        self.default_voice = default_voice or (
            "Savannah" if "Savannah" in self._voice_catalog else next(iter(self._voice_catalog))
        )
        self.sample_rate = int(getattr(self._processor, "sampling_rate", 44100))
        logger.info("Loaded ZONOS3-Mini (%s) on %s (%d voices)", model_id, self._device, len(self._voice_catalog))
        for _ in self.synthesize_stream("Ready.", voice=self.default_voice):
            break

    def _voice_tensor(self, voice_id: str) -> dict[str, Any]:
        if voice_id not in self._voice_catalog:
            voice_id = self.default_voice
        if voice_id not in self._loaded_voices:
            path = self._hf_hub_download(self.model_id, f"voices/{voice_id}.safetensors")
            self._loaded_voices[voice_id] = self._load_file(path)
        return self._loaded_voices[voice_id]

    def voices(self) -> list[VoiceDescriptor]:
        result: list[VoiceDescriptor] = []
        for vid, meta in self._voice_catalog.items():
            lang = str(meta.get("language") or "English")
            style = meta.get("style")
            gender = meta.get("gender")
            desc = " ".join(part for part in (style, gender, lang) if part)
            result.append(VoiceDescriptor(vid, vid, lang, desc))
        return result

    def synthesize_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float = 1.0,
        instruct: str | None = None,
    ) -> Iterator[SpeechChunk]:
        torch = _import_torch()
        del speed, instruct
        vdata = self._voice_tensor(voice or self.default_voice)
        conversation = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": text}]}]
        proc_kwargs: dict[str, Any] = {"language": "en"}
        if "embedding" in vdata:
            emb = vdata["embedding"]
            proc_kwargs["speaker_embeddings"] = emb.unsqueeze(0) if emb.ndim == 1 else emb
        else:
            proc_kwargs["speaker_audio_codes"] = [vdata["codes"]]
        inputs = self._processor.apply_chat_template(
            conversation,
            tokenize=True,
            return_dict=True,
            processor_kwargs=proc_kwargs,
        ).to(self._device)
        with torch.no_grad():
            outputs = self._model.generate(**inputs, return_dict_in_generate=True)
        audio = self._processor.decode(outputs.audio_sequences, outputs.sequences)
        if isinstance(audio, (list, tuple)):
            audio = audio[0]
        if hasattr(audio, "detach"):
            audio = audio.detach().cpu().float().numpy()
        pcm = _float_audio_to_pcm16(np.asarray(audio))
        yield SpeechChunk(pcm16=pcm, sample_rate=self.sample_rate)


_KOKORO_VOICES = [
    VoiceDescriptor("af_heart", "Heart (US F)", "English (US)", "Warm expressive American female"),
    VoiceDescriptor("af_bella", "Bella (US F)", "English (US)", "Clear conversational American female"),
    VoiceDescriptor("af_nova", "Nova (US F)", "English (US)", "Bright articulate American female"),
    VoiceDescriptor("am_adam", "Adam (US M)", "English (US)", "Calm natural American male"),
    VoiceDescriptor("am_michael", "Michael (US M)", "English (US)", "Deep steady American male"),
    VoiceDescriptor("bf_emma", "Emma (UK F)", "English (UK)", "Clear British female"),
    VoiceDescriptor("bm_george", "George (UK M)", "English (UK)", "Warm British male"),
]


class KokoroEngine:
    """Lightweight Kokoro-82M baseline TTS engine."""

    backend_name = "kokoro"
    supports_streaming = True
    sample_rate = 24000

    def __init__(self, model_id: str, *, device: str, default_voice: str | None) -> None:
        kokoro_mod = importlib.import_module("kokoro")
        self.model_id = model_id
        self._device = _resolve_torch_device(device)
        self.default_voice = default_voice or "af_heart"
        self._pipeline = kokoro_mod.KPipeline(lang_code="a", device=self._device)
        logger.info("Loaded Kokoro-82M (%s) on %s", model_id, self._device)
        for _ in self.synthesize_stream("Ready.", voice=self.default_voice):
            break

    def voices(self) -> list[VoiceDescriptor]:
        return list(_KOKORO_VOICES)

    def synthesize_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float = 1.0,
        instruct: str | None = None,
    ) -> Iterator[SpeechChunk]:
        del instruct
        selected = voice or self.default_voice
        valid = {v.id for v in _KOKORO_VOICES}
        if selected not in valid:
            selected = self.default_voice
        for _gs, _ps, audio in self._pipeline(text, voice=selected, speed=speed):
            pcm = _float_audio_to_pcm16(audio.cpu().numpy() if hasattr(audio, "cpu") else np.asarray(audio))
            if pcm:
                yield SpeechChunk(pcm16=pcm, sample_rate=self.sample_rate)


class WhisperSttEngine:
    """Optional hosted Whisper transcription engine using transformers."""

    def __init__(self, model_id: str, *, device: str) -> None:
        torch = _import_torch()
        tf_mod = importlib.import_module("transformers")
        self.model_id = model_id
        resolved = _resolve_torch_device(device)
        dtype = torch.float16 if resolved.startswith(("cuda", "mps")) else torch.float32
        self._pipe = tf_mod.pipeline(
            "automatic-speech-recognition",
            model=model_id,
            device=resolved,
            torch_dtype=dtype,
        )
        logger.info("Loaded hosted Whisper STT (%s) on %s", model_id, resolved)

    def transcribe(self, audio_bytes: bytes, *, filename: str, language: str | None = None) -> str:
        suffix = os.path.splitext(filename)[1] or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
            tmp.write(audio_bytes)
            tmp.flush()
            gen_kwargs = {"language": language} if language else {}
            result = self._pipe(tmp.name, generate_kwargs=gen_kwargs)
            if isinstance(result, dict):
                return str(result.get("text", "")).strip()
            return str(result).strip()


def _create_tts_engine(backend: str, model_id: str, *, device: str, default_voice: str | None) -> TtsEngine:
    if backend == "qwen3_tts":
        return Qwen3TtsEngine(model_id, device=device, default_voice=default_voice)
    if backend == "voxcpm2":
        return VoxCpm2Engine(model_id, device=device, default_voice=default_voice)
    if backend == "zonos3_mini":
        return Zonos3MiniEngine(model_id, device=device, default_voice=default_voice)
    if backend == "kokoro":
        return KokoroEngine(model_id, device=device, default_voice=default_voice)
    raise ValueError(f"Unsupported TTS backend: {backend!r}")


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


async def _stream_pcm_response(tts: TtsEngine, synth_lock: threading.Lock, req: SpeechRequest) -> StreamingResponse:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[bytes | Exception | None] = asyncio.Queue(maxsize=32)
    first_chunk_ready = asyncio.Event()
    cancelled = threading.Event()
    meta: dict[str, str] = {"sample_rate": str(tts.sample_rate)}
    started = time.perf_counter()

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
        try:
            with synth_lock:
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
        except Exception as exc:
            if not got_first:
                loop.call_soon_threadsafe(first_chunk_ready.set)
            _enqueue(exc)
        finally:
            if not got_first:
                loop.call_soon_threadsafe(first_chunk_ready.set)
            _enqueue(None)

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


def _synthesize_wav(tts: TtsEngine, synth_lock: threading.Lock, req: SpeechRequest) -> SynthesizedWav:
    t0 = time.perf_counter()
    ttfa_ms = 0.0
    chunks: list[bytes] = []
    sr = tts.sample_rate
    with synth_lock:
        for chunk in tts.synthesize_stream(req.text, voice=req.voice, speed=req.speed, instruct=req.instruct):
            if not chunks:
                ttfa_ms = (time.perf_counter() - t0) * 1000.0
            sr = chunk.sample_rate
            chunks.append(chunk.pcm16)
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


def build_audio_app(*, tts: TtsEngine | None, stt: SttEngine | None, device: str) -> Starlette:
    """Create the OpenAI-compatible Starlette application for hosted audio."""
    synth_lock = threading.Lock()

    async def health(_request: Request) -> Response:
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
                },
                "stt": {
                    "enabled": stt is not None,
                    "model": stt.model_id if stt else None,
                },
                "device": device,
                "gpu_memory": _cuda_memory_stats(),
            }
        )

    async def voices(_request: Request) -> Response:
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
        if tts is None:
            return JSONResponse({"error": "TTS is not enabled"}, status_code=501)
        parsed = await _parse_speech_request(request)
        if isinstance(parsed, Response):
            return parsed
        if parsed.response_format == "pcm":
            return await _stream_pcm_response(tts, synth_lock, parsed)
        result = await asyncio.to_thread(_synthesize_wav, tts, synth_lock, parsed)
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
            with synth_lock:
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
    parser = argparse.ArgumentParser(description="OpenAI-compatible TTS/STT audio sidecar")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--tts-model", default=None)
    parser.add_argument("--tts-backend", default=None)
    parser.add_argument("--tts-voice", default=None)
    parser.add_argument("--stt-model", default=None)
    parser.add_argument("--device", required=True)
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[marin-audio] %(asctime)s %(levelname)s %(message)s")
    args = build_arg_parser().parse_args()

    tts_engine: TtsEngine | None = None
    if args.tts_model:
        if not args.tts_backend:
            raise SystemExit("--tts-backend is required when --tts-model is set")
        tts_engine = _create_tts_engine(
            args.tts_backend, args.tts_model, device=args.device, default_voice=args.tts_voice
        )

    stt_engine: SttEngine | None = None
    if args.stt_model:
        stt_engine = WhisperSttEngine(args.stt_model, device=args.device)

    app = build_audio_app(tts=tts_engine, stt=stt_engine, device=args.device)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
