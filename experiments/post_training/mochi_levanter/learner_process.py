# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Local process transport between the SkyRL host worker and its JAX learner.

Only trusted processes in the same worker exchange these frames.
The learner runs in its own Python environment and exchanges host arrays with SkyRL.
"""

import argparse
import concurrent.futures
import os
import pickle
import socket
import struct
import subprocess
import sys
import traceback
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, TypedDict

import numpy as np

from experiments.post_training.mochi_levanter.optimizer import MuonHSettings

_HEADER = struct.Struct("!Q")
_PICKLE_PROTOCOL = pickle.HIGHEST_PROTOCOL
GPUS_PER_HOST = 4
TRAINING_HOSTS = (12, 16)
TRAINING_GPUS = tuple(hosts * GPUS_PER_HOST for hosts in TRAINING_HOSTS)


@dataclass(frozen=True)
class LearnerOptions:
    temperature: float
    total_steps: int
    optimizer: MuonHSettings
    provenance: dict[str, str]
    policy_train_spans: bool


class UpdateReport(TypedDict):
    rank: int
    step: int
    metrics: dict[str, float]
    action_log_probs: tuple[np.ndarray, ...]


def native_environment(python_executable: str, device: str) -> dict[str, str]:
    """Keep storage and network settings while isolating the learner's CUDA libraries."""
    env = dict(os.environ)
    for name in (
        "CUDA_HOME",
        "NVRTC_HOME",
        "LIBRARY_PATH",
        "LD_LIBRARY_PATH",
        "LD_PRELOAD",
        "VIRTUAL_ENV",
        "PYTHONHOME",
        "JAX_PLATFORM_NAME",
        "JAX_CUDA_VISIBLE_DEVICES",
        "JAX_ROCM_VISIBLE_DEVICES",
        "JAX_LOCAL_DEVICE_IDS",
        "XLA_CLIENT_MEM_FRACTION",
        "XLA_PYTHON_CLIENT_MEM_FRACTION",
        "XLA_PYTHON_CLIENT_ALLOCATOR",
    ):
        env.pop(name, None)
    root = Path(__file__).resolve().parents[3]
    env.update(
        PATH=f"{Path(python_executable).parent}{os.pathsep}{os.defpath}",
        PYTHONPATH=os.pathsep.join((str(root), str(root / "vendor/skyrl"), str(root / "vendor/skyrl/skyrl-train"))),
        CUDA_VISIBLE_DEVICES=device,
        JAX_PLATFORMS="cuda,cpu",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        TF_FORCE_UNIFIED_MEMORY="false",
    )
    if device and sys.platform == "linux":
        # Match Hero's allocator before exec. Configuring LD_PRELOAD after
        # Python starts leaves glibc in use and suppresses Levanter's heap trim.
        env.update(
            LD_PRELOAD="libjemalloc.so.2",
            MALLOC_CONF="background_thread:true,dirty_decay_ms:0,muzzy_decay_ms:0,narenas:2",
        )
    return env


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    # Both pipes are blocking, buffered streams. Read large route payloads in one allocation.
    chunk = stream.read(size)
    if len(chunk) != size:
        raise EOFError("Levanter learner process closed its pipe")
    return chunk


def read_frame(stream: BinaryIO):
    size = _HEADER.unpack(_read_exact(stream, _HEADER.size))[0]
    return pickle.loads(_read_exact(stream, size))


def _write_frame(stream: BinaryIO, data: bytes) -> None:
    stream.write(_HEADER.pack(len(data)))
    stream.write(data)
    stream.flush()


def serve(handler: Callable[[str, dict], object]) -> None:
    """Run a native learner handler until its coordinated shutdown completes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--response-fd", type=int, required=True)
    args = parser.parse_args()
    with os.fdopen(args.response_fd, "wb") as responses:
        while True:
            request = read_frame(sys.stdin.buffer)
            try:
                result = handler(request["method"], request["payload"])
            except BaseException:
                _write_frame(responses, pickle.dumps({"error": traceback.format_exc()}, protocol=_PICKLE_PROTOCOL))
                raise
            _write_frame(responses, pickle.dumps({"result": result, "error": None}, protocol=_PICKLE_PROTOCOL))
            if request["method"] == "shutdown":
                return


class LearnerProcess:
    """Own a learner subprocess and bound the complete request/response exchange."""

    def __init__(
        self,
        python_executable: str,
        *,
        environment: Mapping[str, str],
        timeout_seconds: float,
        runtime_module: str,
    ):
        self.timeout_seconds = timeout_seconds
        response_read, response_write = os.pipe()
        try:
            self._responses = os.fdopen(response_read, "rb")
        except BaseException:
            os.close(response_read)
            os.close(response_write)
            raise
        try:
            self.process = subprocess.Popen(
                [
                    python_executable,
                    "-u",
                    "-m",
                    runtime_module,
                    "--response-fd",
                    str(response_write),
                ],
                stdin=subprocess.PIPE,
                stdout=None,
                stderr=None,
                pass_fds=(response_write,),
                env=dict(environment),
            )
        except BaseException:
            self._responses.close()
            raise
        finally:
            os.close(response_write)
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="levanter-child")

    def request(self, method: str, payload: dict, *, timeout_seconds: float | None = None):
        timeout = self.timeout_seconds if timeout_seconds is None else timeout_seconds
        future = self.submit(method, pickle.dumps({"method": method, "payload": payload}, protocol=_PICKLE_PROTOCOL))
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError as error:
            self.close()
            raise TimeoutError(f"Levanter learner {method} exceeded {timeout} seconds") from error

    def submit(self, method: str, frame: bytes) -> concurrent.futures.Future:
        return self._executor.submit(self._exchange, method, frame)

    def _exchange(self, method: str, frame: bytes):
        assert self.process.stdin is not None
        try:
            _write_frame(self.process.stdin, frame)
            response = read_frame(self._responses)
        except (EOFError, BrokenPipeError) as error:
            status = self.process.poll()
            self.close()
            raise RuntimeError(
                f"Levanter learner exited during {method}, exit_code={status}; see worker stderr"
            ) from error
        if response["error"] is not None:
            raise RuntimeError(f"Levanter learner {method} failed:\n{response['error']}")
        if method == "shutdown":
            # CUDA and PJRT teardown can continue after the final frame. The
            # caller bounds the entire exchange and reaps the child on timeout.
            status = self.process.wait()
            if status != 0:
                raise RuntimeError(f"Levanter learner acknowledged shutdown but exited with status {status}")
        return response["result"]

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        if self.process.stdin is not None:
            self.process.stdin.close()
        self._responses.close()
        self._executor.shutdown(wait=False, cancel_futures=True)


class LearnerHost:
    """Ray actor owning one native learner process per GPU on a GB200 host."""

    def __init__(self, learner_python: str, *, timeout_seconds: float, runtime_module: str):
        devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        if len(devices) != GPUS_PER_HOST or len(set(devices)) != GPUS_PER_HOST:
            raise ValueError(f"Expected a full GB200 host, got {devices}")
        self.children = []
        self.timeout_seconds = timeout_seconds
        with ExitStack() as stack:
            for device in devices:
                child = LearnerProcess(
                    learner_python,
                    environment=native_environment(learner_python, device),
                    timeout_seconds=timeout_seconds,
                    runtime_module=runtime_module,
                )
                stack.callback(child.close)
                self.children.append(child)
            self.resources = stack.pop_all()

    def coordinator_address(self) -> str:
        import ray  # noqa: PLC0415 - The native learner uses the frame transport without Ray.

        address = ray.util.get_node_ip_address()
        with socket.socket() as sock:
            sock.bind((address, 0))
            return f"{address}:{sock.getsockname()[1]}"

    def request(self, method: str, payload: dict) -> list:
        """Dispatch concurrently so local ranks can rendezvous in collective operations."""

        def encode(options):
            return pickle.dumps({"method": method, "payload": options}, protocol=_PICKLE_PROTOCOL)

        if method == "initialize":
            options = payload.copy()
            first_rank = options.pop("first_rank")
            frames = [encode(dict(options, rank=first_rank + i)) for i in range(GPUS_PER_HOST)]
        elif method == "train_batch":
            frames = [encode({"step": payload["step"], "batch": shard}) for shard in payload["shards"]]
        else:
            frames = [encode(payload)] * GPUS_PER_HOST
        try:
            futures = [child.submit(method, frame) for child, frame in zip(self.children, frames, strict=True)]
            done, pending = concurrent.futures.wait(
                futures, timeout=self.timeout_seconds, return_when=concurrent.futures.FIRST_EXCEPTION
            )
            for future in done:
                future.result()
            if pending:
                raise TimeoutError(f"Levanter {method} exceeded {self.timeout_seconds} seconds")
        except BaseException:
            self.resources.close()
            raise
        if method == "shutdown":
            self.resources.close()
        return [future.result() for future in futures]
