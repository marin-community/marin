# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the audio sidecar server, dashboard audio proxy, and auxiliary routing."""

import os
import signal
import struct
import sys
import textwrap
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import requests
from marin.inference.audio_server import (
    SpeechChunk,
    SupervisedTtsPool,
    VoiceDescriptor,
    build_arg_parser,
    build_audio_app,
)
from marin.inference.audio_sidecar import _subprocess_env_for_device, build_audio_sidecar_command
from marin.inference.auxiliary import build_auxiliary_app, is_auxiliary_request
from marin.inference.config import DEFAULT_TTS_MODEL, AudioSidecarConfig, resolve_audio_device
from marin.inference.dashboard_server import ServingInfo, bind_serving_socket, build_dashboard_app, serve_app_background
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient


class _FakeTtsEngine:
    model_id = "fake/tts-model"
    backend_name = "fake"
    sample_rate = 24000
    default_voice = "Ryan"
    supports_streaming = True

    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    def voices(self) -> list[VoiceDescriptor]:
        return [
            VoiceDescriptor("Ryan", "Ryan", "English", "Primary voice"),
            VoiceDescriptor("Vivian", "Vivian", "English", "Secondary voice"),
        ]

    def synthesize_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float = 1.0,
        instruct: str | None = None,
    ) -> Iterator[SpeechChunk]:
        del speed, instruct
        self.calls.append((text, voice))
        # Emit two 100 ms chunks of a simple sine tone so streaming and WAV paths are both exercised.
        samples = int(self.sample_rate * 0.1)
        t = np.linspace(0.0, 0.1, samples, endpoint=False, dtype=np.float32)
        pcm = (np.sin(2.0 * np.pi * 440.0 * t) * 16000.0).astype("<i2").tobytes()
        yield SpeechChunk(pcm16=pcm, sample_rate=self.sample_rate)
        yield SpeechChunk(pcm16=pcm, sample_rate=self.sample_rate)


class _FakeSttEngine:
    model_id = "fake/whisper-turbo"

    def transcribe(self, audio_bytes: bytes, *, filename: str, language: str | None = None) -> str:
        return f"transcribed {len(audio_bytes)} bytes from {filename} ({language or 'auto'})"


def test_audio_server_wav_pcm_voices_and_transcriptions():
    tts = _FakeTtsEngine()
    stt = _FakeSttEngine()
    app = build_audio_app(tts=tts, stt=stt, device="cpu")
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["tts"]["enabled"] is True
        assert body["tts"]["model"] == "fake/tts-model"
        assert body["stt"]["enabled"] is True

        voices = client.get("/v1/audio/voices")
        assert voices.status_code == 200
        assert [v["id"] for v in voices.json()["voices"]] == ["Ryan", "Vivian"]

        wav_resp = client.post("/v1/audio/speech", json={"input": "Hello world.", "voice": "Vivian"})
        assert wav_resp.status_code == 200
        assert wav_resp.headers["content-type"].startswith("audio/wav")
        assert wav_resp.content[:4] == b"RIFF"
        assert wav_resp.content[8:12] == b"WAVE"
        (sample_rate,) = struct.unpack("<I", wav_resp.content[24:28])
        assert sample_rate == 24000
        assert float(wav_resp.headers["x-tts-audio-ms"]) == pytest.approx(200.0, abs=1.0)

        pcm_resp = client.post(
            "/v1/audio/speech",
            json={"input": "Stream me.", "voice": "Ryan", "response_format": "pcm"},
        )
        assert pcm_resp.status_code == 200
        assert pcm_resp.headers["content-type"].startswith("audio/pcm")
        assert pcm_resp.headers["x-audio-sample-rate"] == "24000"
        assert len(pcm_resp.content) == 2 * int(24000 * 0.1) * 2

        stt_resp = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("clip.wav", b"RIFF1234", "audio/wav")},
            data={"language": "en"},
        )
        assert stt_resp.status_code == 200
        assert stt_resp.json() == {"text": "transcribed 8 bytes from clip.wav (en)"}

    assert tts.calls == [("Hello world.", "Vivian"), ("Stream me.", "Ryan")]


def test_dashboard_and_auxiliary_proxy_audio_routes_to_sidecar():
    audio_app = build_audio_app(tts=_FakeTtsEngine(), stt=_FakeSttEngine(), device="cpu")
    llm_app = Starlette(
        routes=[
            Route("/health", lambda _req: JSONResponse({"status": "ok"})),
            Route("/v1/models", lambda _req: JSONResponse({"data": [{"id": "mochi"}]})),
        ]
    )

    with (
        bind_serving_socket("127.0.0.1", 0) as llm_sock,
        bind_serving_socket("127.0.0.1", 0) as audio_sock,
        serve_app_background(llm_app, llm_sock, name="test-llm", log_level="error"),
        serve_app_background(audio_app, audio_sock, name="test-audio", log_level="error"),
    ):
        llm_url = f"http://127.0.0.1:{llm_sock.getsockname()[1]}"
        audio_url = f"http://127.0.0.1:{audio_sock.getsockname()[1]}"
        info = ServingInfo(
            model="mochi",
            backend="vllm",
            tensor_parallel_size=1,
            max_model_len=131072,
            dtype="bfloat16",
            has_chat_template=True,
            endpoint="/serve/mochi",
        )
        dashboard = build_dashboard_app(
            upstream_base_url=llm_url,
            model_id="mochi",
            info=info,
            audio_base_url=audio_url,
        )
        with TestClient(dashboard) as client:
            info_resp = client.get("/info")
            assert info_resp.status_code == 200
            audio_meta = info_resp.json()["audio"]
            assert audio_meta["tts"] is True
            assert audio_meta["stt"] is True
            assert audio_meta["default_voice"] == "Ryan"
            assert [v["id"] for v in audio_meta["voices"]] == ["Ryan", "Vivian"]

            speech = client.post("/v1/audio/speech", json={"input": "Testing proxy."})
            assert speech.status_code == 200
            assert speech.content[:4] == b"RIFF"

            models = client.get("/v1/models")
            assert models.status_code == 200
            assert models.json()["data"][0]["id"] == "mochi"

        # Without an audio sidecar, /info reports audio=None and /v1/audio/speech returns 501.
        no_audio_dashboard = build_dashboard_app(upstream_base_url=llm_url, model_id="mochi", info=info)
        with TestClient(no_audio_dashboard) as client:
            assert client.get("/info").json()["audio"] is None
            assert client.post("/v1/audio/speech", json={"input": "hi"}).status_code == 501

        # Broker auxiliary path forwards /v1/audio/* to the sidecar while keeping /v1/models on LLM.
        assert is_auxiliary_request("POST", "/v1/audio/speech")
        assert is_auxiliary_request("GET", "/v1/audio/voices")
        aux_app = build_auxiliary_app(
            upstream_base_url=llm_url,
            request_timeout_seconds=10.0,
            audio_base_url=audio_url,
        )
        with TestClient(aux_app) as client:
            assert client.get("/v1/audio/voices").status_code == 200
            assert client.post("/v1/audio/speech", json={"input": "via aux"}).content[:4] == b"RIFF"
            assert client.get("/v1/models").json()["data"][0]["id"] == "mochi"


def test_audio_sidecar_command_parses_through_server_cli_and_pins_cuda_device(monkeypatch):
    cfg = AudioSidecarConfig(
        tts_voice="Aiden",
        stt_model="openai/whisper-large-v3-turbo",
        device="cuda:2",
    )
    assert cfg.tts_model == DEFAULT_TTS_MODEL

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
    env, effective_device, stt_device, worker_gpus = _subprocess_env_for_device(cfg.device, cpu_threads=3)
    assert env["CUDA_VISIBLE_DEVICES"] == "6"
    assert env["OMP_NUM_THREADS"] == "3"
    assert env["MKL_NUM_THREADS"] == "3"
    assert effective_device == "cuda:0"
    assert stt_device is None
    assert worker_gpus == "6"

    # auto selects the last visible GPU (off DP rank 0) on multi-GPU hosts.
    auto_env, auto_device, auto_stt, auto_workers = _subprocess_env_for_device("auto")
    assert auto_env["CUDA_VISIBLE_DEVICES"] == "7"
    assert auto_device == "cuda:0"
    assert auto_stt is None
    assert auto_workers == "7"
    assert resolve_audio_device("auto", gpus_per_task=4) == "cuda:3"
    assert resolve_audio_device("auto", gpus_per_task=1) == "cuda:0"
    assert resolve_audio_device("auto", gpus_per_task=0) == "cpu"

    # Dedicated 4-GPU host with both TTS and STT supervises 2 isolated TTS GPUs + 1 dedicated STT GPU.
    split_env, split_tts, split_stt, split_workers = _subprocess_env_for_device("auto", dedicated_split_stt=True)
    assert split_env["CUDA_VISIBLE_DEVICES"] == "6"
    assert split_tts == "cuda:0"
    assert split_stt == "cuda:0"
    assert split_workers == "4,5"

    cmd = build_audio_sidecar_command(
        cfg,
        host="127.0.0.1",
        port=9090,
        effective_device=effective_device,
        effective_stt_device="cuda:0",
        tts_worker_gpus="4,5",
    )
    sep = cmd.index("--")
    # Slice off `python -P <script_path>` and parse through the real audio_server CLI parser.
    assert cmd[sep + 1 : sep + 3] == ["python", "-P"]
    parsed = build_arg_parser().parse_args(cmd[sep + 4 :])
    assert parsed.host == "127.0.0.1"
    assert parsed.port == 9090
    assert parsed.tts_model == DEFAULT_TTS_MODEL
    assert parsed.tts_voice == "Aiden"
    assert parsed.stt_model == "openai/whisper-large-v3-turbo"
    assert parsed.device == "cuda:0"
    assert parsed.stt_device == "cuda:0"
    assert parsed.tts_worker_gpus == "4,5"
    assert parsed.max_pending_tts == 2
    assert parsed.tts_chunk_size == 4
    assert parsed.tts_target_rtf == pytest.approx(0.85)
    assert parsed.cpu_threads == 2

    with pytest.raises(ValueError, match="requires at least one"):
        AudioSidecarConfig(tts_model=None, stt_model=None)


def test_streaming_pcm_client_abort_releases_synthesis_lock():
    class _LongStreamTts(_FakeTtsEngine):
        def synthesize_stream(
            self, text: str, *, voice: str | None = None, speed: float = 1.0, instruct: str | None = None
        ):
            del speed, instruct
            self.calls.append((text, voice))
            chunk = b"\x00\x00" * 1024
            # Emit far more chunks than the internal queue capacity (32) so an
            # uncancelled producer would fill the queue and deadlock synth_lock.
            for _ in range(128):
                yield SpeechChunk(pcm16=chunk, sample_rate=self.sample_rate)

    audio_app = build_audio_app(tts=_LongStreamTts(), stt=None, device="cpu")
    with (
        bind_serving_socket("127.0.0.1", 0) as sock,
        serve_app_background(audio_app, sock, name="test-audio-abort", log_level="error"),
    ):
        base = f"http://127.0.0.1:{sock.getsockname()[1]}"
        with requests.post(
            f"{base}/v1/audio/speech",
            json={"input": "Long utterance aborted on barge-in.", "response_format": "pcm"},
            stream=True,
            timeout=5.0,
        ) as resp:
            assert resp.status_code == 200
            first = next(resp.iter_content(chunk_size=1024))
            assert len(first) > 0

        # A follow-up request must not hang waiting on synth_lock.
        followup = requests.post(
            f"{base}/v1/audio/speech",
            json={"input": "Follow-up after barge-in.", "response_format": "wav"},
            timeout=5.0,
        )
        assert followup.status_code == 200
        assert followup.content[:4] == b"RIFF"


def test_tts_concurrency_cap_returns_429_and_steady_state_pacing_throttles():
    gate = threading.Event()
    entered = threading.Event()

    class _BlockingTts(_FakeTtsEngine):
        def synthesize_stream(
            self, text: str, *, voice: str | None = None, speed: float = 1.0, instruct: str | None = None
        ):
            del speed, instruct
            self.calls.append((text, voice))
            entered.set()
            gate.wait(timeout=5.0)
            # Emit 1.5 s of audio across 6 chunks (0.25 s each) so pacing triggers past the 1.0 s burst.
            chunk = b"\x00\x00" * int(self.sample_rate * 0.25)
            for _ in range(6):
                yield SpeechChunk(pcm16=chunk, sample_rate=self.sample_rate)

    audio_app = build_audio_app(
        tts=_BlockingTts(),
        stt=None,
        device="cpu",
        max_pending_tts=1,
        tts_target_rtf=0.5,
    )
    with (
        bind_serving_socket("127.0.0.1", 0) as sock,
        serve_app_background(audio_app, sock, name="test-audio-cap", log_level="error"),
    ):
        base = f"http://127.0.0.1:{sock.getsockname()[1]}"
        first_result: dict[str, object] = {}

        def _run_first() -> None:
            t0 = time.perf_counter()
            r = requests.post(f"{base}/v1/audio/speech", json={"input": "First.", "response_format": "wav"}, timeout=5.0)
            first_result["status"] = r.status_code
            first_result["elapsed"] = time.perf_counter() - t0

        worker = threading.Thread(target=_run_first)
        worker.start()
        assert entered.wait(timeout=3.0)

        # With max_pending_tts=1 and one request active, a second request gets HTTP 429 immediately.
        busy = requests.post(f"{base}/v1/audio/speech", json={"input": "Second.", "response_format": "wav"}, timeout=5.0)
        assert busy.status_code == 429
        assert busy.headers.get("retry-after") == "1"

        gate.set()
        worker.join(timeout=5.0)
        assert first_result["status"] == 200
        # 0.5 s past the 1.0 s burst at target_rtf=0.5 paces by ~0.25 s.
        assert float(first_result["elapsed"]) >= 0.20

        # Once the slot is released, the next request succeeds.
        after = requests.post(f"{base}/v1/audio/speech", json={"input": "Third.", "response_format": "wav"}, timeout=5.0)
        assert after.status_code == 200


_FAKE_WORKER_SCRIPT = textwrap.dedent(
    """
    import argparse, os, pathlib, sys
    import numpy as np, uvicorn
    from marin.inference.audio_server import SpeechChunk, VoiceDescriptor, build_audio_app

    class _FaultableTts:
        model_id = "fake/supervised-tts"
        backend_name = "fake"
        sample_rate = 24000
        default_voice = "Ryan"
        supports_streaming = True

        def __init__(self, fault_flag: str | None) -> None:
            self._fault_flag = pathlib.Path(fault_flag) if fault_flag else None

        def voices(self):
            return [VoiceDescriptor("Ryan", "Ryan", "English", "Primary")]

        def synthesize_stream(self, text, **kw):
            del kw
            if self._fault_flag and self._fault_flag.exists() and "TRIGGER_CUDA_ERR" in text:
                self._fault_flag.unlink(missing_ok=True)
                raise RuntimeError("CUDA error: device-side assert triggered")
            pcm = (np.ones(2400, dtype="<i2") * 1000).tobytes()
            yield SpeechChunk(pcm16=pcm, sample_rate=self.sample_rate)

    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--fault-flag", default=None)
    args = p.parse_args()
    app = build_audio_app(tts=_FaultableTts(args.fault_flag), stt=None, device="cpu", max_pending_tts=8)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="error")
    """
)


def test_supervised_tts_pool_recovers_from_sigkill_and_cuda_error(tmp_path: Path):
    worker_script = tmp_path / "fake_tts_worker.py"
    worker_script.write_text(_FAKE_WORKER_SCRIPT, encoding="utf-8")
    cuda_fault_flag = tmp_path / "cuda_fault_once"

    def _build_cmd(worker_id: str, port: int, gpu: str | None) -> tuple[list[str], dict[str, str]]:
        del gpu
        cmd = [sys.executable, str(worker_script), "--port", str(port)]
        if worker_id == "tts-0":
            cmd.extend(["--fault-flag", str(cuda_fault_flag)])
        return cmd, dict(os.environ)

    pool = SupervisedTtsPool(
        worker_gpus=["0", "1"],
        cmd_builder=_build_cmd,
        watchdog_interval_s=2.0,
        probe_timeout_s=3.0,
        request_ttfa_timeout_s=5.0,
        startup_timeout_s=20.0,
    )
    pool.start()
    try:
        app = build_audio_app(tts=None, tts_pool=pool, stt=None, device="cpu", max_pending_tts=8)
        with (
            bind_serving_socket("127.0.0.1", 0) as sock,
            serve_app_background(app, sock, name="test-supervised-tts", log_level="error"),
        ):
            base = f"http://127.0.0.1:{sock.getsockname()[1]}"
            health = requests.get(f"{base}/v1/audio/health", timeout=5.0).json()
            assert health["status"] == "ok"
            assert health["tts"]["workers"] == 2
            assert health["tts"]["healthy_workers"] == 2
            w0_pid_initial = health["tts"]["worker_states"][0]["pid"]
            assert isinstance(w0_pid_initial, int)

            # 1. SIGKILL worker 0 -> request immediately fails over to worker 1, and worker 0 auto-restarts.
            os.kill(w0_pid_initial, signal.SIGKILL)
            resp = requests.post(
                f"{base}/v1/audio/speech",
                json={"input": "Continue speaking after worker kill.", "response_format": "pcm"},
                timeout=10.0,
            )
            assert resp.status_code == 200
            assert len(resp.content) > 0

            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                h = requests.get(f"{base}/v1/audio/health", timeout=5.0).json()
                w0 = h["tts"]["worker_states"][0]
                if w0["state"] == "ready" and w0["restarts"] >= 1 and w0["pid"] != w0_pid_initial:
                    break
                time.sleep(0.25)
            h_after_kill = requests.get(f"{base}/v1/audio/health", timeout=5.0).json()
            assert h_after_kill["tts"]["healthy_workers"] == 2
            assert h_after_kill["tts"]["worker_states"][0]["restarts"] >= 1
            w0_pid_after_kill = h_after_kill["tts"]["worker_states"][0]["pid"]
            assert w0_pid_after_kill != w0_pid_initial

            # 2. Inject a CUDA error on worker 0 -> request fails over to worker 1, and worker 0 auto-restarts.
            cuda_fault_flag.write_text("1", encoding="utf-8")
            got_ok = False
            for _ in range(4):
                r = requests.post(
                    f"{base}/v1/audio/speech",
                    json={"input": "TRIGGER_CUDA_ERR recover seamlessly.", "response_format": "pcm"},
                    timeout=10.0,
                )
                assert r.status_code == 200
                assert len(r.content) > 0
                if not cuda_fault_flag.exists():
                    got_ok = True
                    break
            assert got_ok, "Expected CUDA fault to trigger on tts-0 and fail over to tts-1"

            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                h = requests.get(f"{base}/v1/audio/health", timeout=5.0).json()
                w0 = h["tts"]["worker_states"][0]
                if w0["state"] == "ready" and w0["restarts"] >= 2 and w0["pid"] != w0_pid_after_kill:
                    break
                time.sleep(0.25)
            h_after_cuda = requests.get(f"{base}/v1/audio/health", timeout=5.0).json()
            assert h_after_cuda["tts"]["healthy_workers"] == 2
            assert h_after_cuda["tts"]["worker_states"][0]["restarts"] >= 2
            assert h_after_cuda["tts"]["worker_states"][0]["pid"] != w0_pid_after_kill
    finally:
        pool.stop()
