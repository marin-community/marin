# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import argparse
import contextlib
import dataclasses
import functools
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

import requests
from iris.cluster.log_highlights import extract_failure_highlights
from iris.cluster.runtime.env import SCRATCH_CACHE_PATH
from iris.runtime import telemetry as runtime_telemetry
from prometheus_client.core import Metric as PrometheusMetric
from rigging import telemetry
from rigging.filesystem.cluster_config import marin_prefix
from rigging.telemetry.metrics import MetricPublishResult, MetricSnapshot, MetricSnapshotPublisher
from rigging.telemetry.probes import nccl
from rigging.telemetry.probes.runner import PeriodicProbe
from rigging.telemetry.prometheus import PrometheusCollector, PrometheusScraper, prefixed_metric_snapshots

from marin.external_dependencies import (
    CUDA_TOOLCHAIN_VERSION_BY_BACKEND,
    TPU_INFERENCE_FORK_REQUIREMENT,
    VLLM_FORK_REQUIREMENT,
    VLLM_GPU_RELEASE,
    VllmGpuRelease,
)
from marin.inference.backend import OPENAI_API_SUFFIX
from marin.inference.config import (
    STANDARD_VLLM_METRIC_FAMILIES,
    VLLM_DATA_PARALLEL_SIZE_FLAGS,
    VLLM_METRIC_PREFIX,
    WORKER_PYTHON_VERSION,
    InferenceModelConfig,
    UpstreamVllmNightly,
    VllmCompilationCacheMode,
    VllmLogForwarding,
    VllmRouterConfig,
    normalize_vllm_option,
    vllm_option_flags,
)
from marin.inference.vllm_cache import VllmCompilationCache, VllmCompilationCacheReference, VllmCompileIdentity
from marin.inference.vllm_release import (
    current_vllm_gpu_wheel,
    vllm_gpu_wheel_provenance,
    vllm_gpu_wheel_requirement,
)
from marin.inference.vllm_router import RunningVllmRouter, vllm_router

logger = logging.getLogger(__name__)
# Bounded tail for the failure path and diagnostics(); the full stream reaches the job log, so
# this is only a convenience snapshot, capped because vLLM logs can be large.
_NATIVE_LOG_TAIL_LINES = 1000
_DEFAULT_VLLM_PORT = 8000
_VLLM_EAGER_ACKNOWLEDGEMENT = "--i-know-i-am-making-vllm-slow"
_VLLM_EAGER_GUIDE = "experiments/evaluation/serve/models/README.md"
_REMOVED_VLLM_MODE_MESSAGE = (
    "MARIN_VLLM_MODE no longer selects a vLLM backend; the Docker sidecar implementation was removed. "
    "Unset MARIN_VLLM_MODE or set it to 'native'."
)
_UPSTREAM_CUDA_TORCH_BACKEND = "cu130"
_PYTORCH_WHEEL_INDEX_BASE = "https://download.pytorch.org/whl"
_NO_NATIVE_LOG_DIRECTORY = "<no log directory available for native vLLM server>"
_NATIVE_ERROR_SUMMARY_LINES = 40
_NATIVE_STDOUT_LOG = "stdout.log"
_NATIVE_STDERR_LOG = "stderr.log"
_CUDA_NVCC_DISTRIBUTION = "nvidia-cuda-nvcc"
# CoreWeave task images provide the NVIDIA driver but not nvcc. FlashInfer JIT-compiles SM100
# attention, MoE, sampling, and all-reduce kernels even when vLLM itself comes from a native wheel.
# CUDA torch's cuda-toolkit dependency selects NVRTC for both vLLM variants.
_CUDA_TOOLCHAIN_PACKAGES = (_CUDA_NVCC_DISTRIBUTION, "nvidia-cuda-crt", "nvidia-nvvm")
_CUDA_NVCC_BOOTSTRAP = f"""\
import importlib.metadata
import os
from pathlib import Path
import sys

distribution = importlib.metadata.distribution({_CUDA_NVCC_DISTRIBUTION!r})
nvcc_file = next(path for path in distribution.files or () if str(path).endswith("/bin/nvcc"))
nvcc = Path(distribution.locate_file(nvcc_file)).resolve()
cuda_home = nvcc.parent.parent
cuda_lib = cuda_home / "lib"
cuda_lib64 = cuda_home / "lib64"
if cuda_lib.is_dir() and not cuda_lib64.exists():
    cuda_lib64.symlink_to(cuda_lib, target_is_directory=True)
cudart = cuda_lib / "libcudart.so.13"
cudart_link = cuda_lib / "libcudart.so"
if cudart.is_file() and not cudart_link.exists():
    cudart_link.symlink_to(cudart.name)
nvrtc = cuda_lib / "libnvrtc.so.13"
nvrtc_link = cuda_lib / "libnvrtc.so"
if nvrtc.is_file() and not nvrtc_link.exists():
    nvrtc_link.symlink_to(nvrtc.name)
os.environ["CUDA_HOME"] = str(cuda_home)
os.environ["PATH"] = os.pathsep.join((str(nvcc.parent), os.environ["PATH"]))
"""
_CUDA_EXEC = """os.execvp(sys.argv[1], sys.argv[1:])
"""
# A pip-installed vLLM (upstream or the Marin fork wheel) leaves FlashInfer's precompiled kernels to be
# downloaded file by file on first use, and every worker contends for each file's lock (30 s, then startup
# fails). Upstream installs instead add the flashinfer-cubin wheel matching the installed FlashInfer, which
# FlashInfer reads its kernels from. The wheel is installed once per FlashInfer version into a node-cache
# directory and put on PYTHONPATH before vLLM starts.
_FLASHINFER_CUBIN_INDEX = "https://flashinfer.ai/whl/flashinfer-cubin/"
_FLASHINFER_CUBIN_CACHE_SUBDIR = "flashinfer-cubin"


def _flashinfer_cubin_bootstrap(cache_root: str) -> str:
    return f"""\
import shutil
import subprocess
import tempfile

flashinfer_version = importlib.metadata.version("flashinfer-python")
cubin_root = Path({cache_root!r})
cubin_site = cubin_root / flashinfer_version
if not cubin_site.is_dir():
    cubin_root.mkdir(parents=True, exist_ok=True)
    staging = tempfile.mkdtemp(dir=cubin_root)
    try:
        subprocess.run(
            [
                "uv", "pip", "install", "--no-deps", "--python", sys.executable, "--target", staging,
                "--find-links", {_FLASHINFER_CUBIN_INDEX!r}, f"flashinfer-cubin=={{flashinfer_version}}",
            ],
            check=True,
        )
        os.rename(staging, cubin_site)
    except OSError:
        # Another task on this node installed the same version first.
        if not cubin_site.is_dir():
            raise
    finally:
        # A failed install, or a copy that lost the rename to another task, stays out of the node cache.
        shutil.rmtree(staging, ignore_errors=True)
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(cubin_site), os.environ.get("PYTHONPATH"))))
"""


_PYTHON_FILE_BOOTSTRAP = """\
import runpy
import sys

entrypoint = sys.argv.pop(1)
runpy.run_path(entrypoint, run_name="__main__")
"""
_AWS_CONFIG_FILE_ENV_VAR = "AWS_CONFIG_FILE"
_RUNAI_STREAMER_MEMORY_LIMIT_ENV_VAR = "RUNAI_STREAMER_MEMORY_LIMIT"
# RunAI 0.16.1 (the Marin fork's streamer) raises its distributed streamer to an unlimited CPU read
# buffer per loading rank when the variable is unset; a 1.07 TB export filled its 880 GiB container
# at 28% of loading that way. Its non-distributed loader already defaults to a 40 GB buffer and
# rejects tensors larger than the limit, so only distributed loading gets the tighter bound.
_MARIN_FORK_STREAMER_MEMORY_LIMIT = str(16 << 30)
# RunAI loader options. These spellings must match what vLLM's ``serve`` parser accepts, because
# the backend writes the default loader config and the launcher reads the resulting args.
_VLLM_LOAD_FORMAT_OPTION = "--load-format"
_VLLM_LOADER_EXTRA_CONFIG_OPTION = "--model-loader-extra-config"
_RUNAI_STREAMER_LOAD_FORMAT = "runai_streamer"
_DISTRIBUTED_LOADER_KEY = "distributed"
_DISTRIBUTED_LOADER_CONFIG = json.dumps({_DISTRIBUTED_LOADER_KEY: True}, separators=(",", ":"))
# The AWS error is terminal in RunAI Streamer 0.16.1: a failed ranged GET fails the whole read.
# Detect it directly instead of waiting for the Python worker to emit the later libstreamer wrapper error.
_RUNAI_STREAMER_READ_MARKERS = (
    "could not receive runai_response",
    "aws_error_http_channel_throughput_failure",
)
_LINUX_PROC_ROOT = "/proc"
# Captured at import so tests can drive the /proc parser on non-Linux hosts, as they already do for
# _LINUX_PROC_ROOT.
_HOST_PLATFORM = sys.platform
_LINUX_DEAD_PROCESS_STATES = frozenset({"X", "Z"})
_VLLM_METRICS_SERVICE = "vllm"
# The representative eight-engine standard contract contains 1,024 samples. Keep
# optional additions bounded by the same post-selection envelope.
_VLLM_METRIC_SAMPLE_LIMIT = 2048


class _ProcessGroupStatus(StrEnum):
    HAS_LIVE_PROCESSES = "has_live_processes"
    NO_LIVE_PROCESSES = "no_live_processes"
    UNKNOWN = "unknown"


class VllmLauncher(Protocol):
    """Builds the argv and extra environment that run the ``vllm`` CLI.

    vLLM always runs as a subprocess, so a launcher is the command prefix (before its
    ``serve …`` args) plus any environment it needs. Implementations run either the
    ``vllm`` already on ``PATH`` or one provisioned in a throwaway uv-managed env.
    """

    def command(self) -> list[str]: ...

    def env(self) -> dict[str, str]:
        """Extra environment variables to overlay on the vLLM subprocess env."""
        ...

    def default_env(self, extra_cli_args: Sequence[str]) -> dict[str, str]:
        """Environment variables to add only when the child environment does not set them.

        ``extra_cli_args`` is the vLLM serve options this launch will use.
        """
        ...

    def cache_identity(self) -> str:
        """Exact launcher inputs that can affect compilation."""
        ...


@dataclass(frozen=True)
class VllmLauncherWithEnvironment:
    """Overlay node-local settings on an existing vLLM launcher."""

    launcher: VllmLauncher
    environment: Mapping[str, str]

    def command(self) -> list[str]:
        return self.launcher.command()

    def env(self) -> dict[str, str]:
        environment = dict(self.launcher.env())
        environment.update(self.environment)
        return environment

    def default_env(self, extra_cli_args: Sequence[str]) -> dict[str, str]:
        return self.launcher.default_env(extra_cli_args)

    def cache_identity(self) -> str:
        return self.launcher.cache_identity()


@dataclass(frozen=True)
class PreinstalledVllm:
    """Run the ``vllm`` already installed on the active venv PATH (GPU task-image serving).

    Marin provisions nothing here: the vLLM binary is expected to be preinstalled, e.g. baked
    into a ``--task-image``. It is not a workspace dependency.
    """

    def command(self) -> list[str]:
        return [shutil.which("vllm") or "vllm"]

    def env(self) -> dict[str, str]:
        return {}

    def default_env(self, extra_cli_args: Sequence[str]) -> dict[str, str]:
        return {}

    def cache_identity(self) -> str:
        return f"preinstalled:{VLLM_FORK_REQUIREMENT}:{TPU_INFERENCE_FORK_REQUIREMENT}:{WORKER_PYTHON_VERSION}"


class VllmType(StrEnum):
    """Which CUDA vLLM :class:`IsolatedCudaVllm` provisions."""

    UPSTREAM = "upstream"  # stock PyPI vLLM — any architecture upstream vLLM knows
    MARIN_FORK = "marin_fork"  # marin-community/vllm — for Marin-custom archs (e.g. grug_moe)


@dataclass(frozen=True)
class _CudaVllmInstall:
    requirement: str
    streamer_requirement: str
    streamer_memory_limit: str | None
    """``RUNAI_STREAMER_MEMORY_LIMIT`` for distributed loading with this streamer build.

    ``None`` keeps the streamer's own default. RunAI 0.16.1 applies the value to each loading rank
    and raises its distributed buffer to unlimited when unset, so the Marin fork pins a bound.
    RunAI 0.17.1 reads it as a node total divided across the host's ranks and already defaults to
    40 GB, so upstream keeps that default.
    """
    torch_backend: str
    toolchain_version: str
    torch_install_args: tuple[str, ...]
    executable: str
    executable_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class IsolatedCudaVllm:
    """Provide an isolated CUDA vLLM command and environment.

    Both variants stream checkpoints from the CoreWeave object store. The Marin fork additionally
    serves Marin-specific architectures.
    """

    source: VllmType = VllmType.UPSTREAM
    version: str | None = None
    """Exact version pin; required for ``UPSTREAM`` and ignored for ``MARIN_FORK``."""
    nightly: UpstreamVllmNightly | None = None
    """Per-commit wheel index and CUDA build for an unreleased upstream ``version``."""
    extra_requirements: tuple[str, ...] = ()
    """Pinned vLLM plugins installed into the same isolated CUDA environment."""
    # Match the workspace interpreter so cloudpickled entrypoints stay compatible.
    python_version: str = WORKER_PYTHON_VERSION
    release: VllmGpuRelease = VLLM_GPU_RELEASE
    """Verified Marin fork release; callers may pin a profile without changing shared defaults."""

    def __post_init__(self) -> None:
        if self.source is VllmType.UPSTREAM and not self.version:
            raise ValueError("IsolatedCudaVllm(UPSTREAM) requires an explicit vLLM version.")
        if self.nightly is not None and self.source is not VllmType.UPSTREAM:
            raise ValueError("a vLLM nightly pin requires upstream vLLM")

    def _install(self) -> _CudaVllmInstall:
        if self.source is VllmType.MARIN_FORK:
            wheel = current_vllm_gpu_wheel(self.release)
            provenance = json.dumps(dataclasses.asdict(vllm_gpu_wheel_provenance(self.release, wheel)), sort_keys=True)
            return _CudaVllmInstall(
                requirement=vllm_gpu_wheel_requirement(wheel),
                streamer_requirement="runai-model-streamer[s3]==0.16.1",
                streamer_memory_limit=_MARIN_FORK_STREAMER_MEMORY_LIMIT,
                torch_backend=self.release.torch_backend,
                toolchain_version=CUDA_TOOLCHAIN_VERSION_BY_BACKEND[self.release.torch_backend],
                torch_install_args=(
                    "--index",
                    f"{_PYTORCH_WHEEL_INDEX_BASE}/{self.release.torch_backend}",
                    "--index",
                    f"{_PYTORCH_WHEEL_INDEX_BASE}/cpu",
                    "--index-strategy",
                    "unsafe-best-match",
                ),
                executable="python",
                executable_args=(
                    "-c",
                    _PYTHON_FILE_BOOTSTRAP,
                    str(Path(__file__).with_name("vllm_wheel_entrypoint.py")),
                    provenance,
                ),
            )
        torch_backend = _UPSTREAM_CUDA_TORCH_BACKEND if self.nightly is None else self.nightly.torch_backend
        # A nightly's index is consulted before PyPI, so the pinned dev version resolves from it.
        index_args = () if self.nightly is None else ("--extra-index-url", self.nightly.index_url)
        return _CudaVllmInstall(
            requirement=f"vllm[runai]=={self.version}",
            streamer_requirement="runai-model-streamer[s3]==0.17.1",
            streamer_memory_limit=None,
            torch_backend=torch_backend,
            toolchain_version=(
                CUDA_TOOLCHAIN_VERSION_BY_BACKEND[torch_backend]
                if self.nightly is None
                else self.nightly.cuda_toolchain_version
            ),
            torch_install_args=(*index_args, "--torch-backend", torch_backend),
            executable="vllm",
        )

    def command(self) -> list[str]:
        install = self._install()
        command = [
            "uvx",
            "--from",
            install.requirement,
            "--with",
            install.streamer_requirement,
        ]
        if self.source is VllmType.MARIN_FORK:
            # The promoted release records the CUDA torch build; pin it so a conflict cannot select CPU torch.
            command.extend(("--with", f"torch=={self.release.torch_version}"))
        for package in _CUDA_TOOLCHAIN_PACKAGES:
            requirement = f"{package}=={install.toolchain_version}"
            command.extend(("--with", requirement))
        for requirement in self.extra_requirements:
            command.extend(("--with", requirement))
        command.extend(("--python", self.python_version))
        command.extend(install.torch_install_args)
        cache_root = SCRATCH_CACHE_PATH if os.path.isdir(SCRATCH_CACHE_PATH) else tempfile.gettempdir()
        flashinfer_bootstrap = _flashinfer_cubin_bootstrap(f"{cache_root}/{_FLASHINFER_CUBIN_CACHE_SUBDIR}")
        command.extend(
            (
                "python",
                "-c",
                _CUDA_NVCC_BOOTSTRAP + flashinfer_bootstrap + _CUDA_EXEC,
                install.executable,
                *install.executable_args,
            )
        )
        return command

    def env(self) -> dict[str, str]:
        # Both variants install the Run:ai loader and may receive an s3:// path from Marin's regional
        # model cache. CoreWeave rejects the loader's default path-style S3 requests.
        environment = {
            _AWS_CONFIG_FILE_ENV_VAR: _write_virtual_hosted_s3_config(),
        }
        return environment

    def default_env(self, extra_cli_args: Sequence[str]) -> dict[str, str]:
        streamer_memory_limit = self._install().streamer_memory_limit
        if streamer_memory_limit is None or not _runai_streamer_loads_distributed(extra_cli_args):
            return {}
        return {_RUNAI_STREAMER_MEMORY_LIMIT_ENV_VAR: streamer_memory_limit}

    def cache_identity(self) -> str:
        install = self._install()
        toolchain_version = install.toolchain_version
        torch_identity = self.release.torch_version if self.source is VllmType.MARIN_FORK else install.torch_backend
        identity = f"cuda:{install.requirement}:{self.python_version}:{torch_identity}:{toolchain_version}"
        if self.extra_requirements:
            return f"{identity}:{self.extra_requirements}"
        return identity


def _write_virtual_hosted_s3_config() -> str:
    path = os.path.join(tempfile.gettempdir(), "marin-vllm-virtual-hosted-s3.conf")
    with open(path, "w") as handle:
        handle.write("[default]\ns3 =\n    addressing_style = virtual\n")
    return path


@dataclass(frozen=True)
class IsolatedTpuVllm:
    """Run Marin's forked TPU vLLM from a throwaway uv-managed environment via ``uvx``.

    The TPU counterpart to :class:`IsolatedCudaVllm`. ``vllm`` and its ``tpu-inference``
    runtime are two git forks pinned by SHA in ``marin.external_dependencies``; this
    provisions them in an isolated uv-tool env rather than the workspace lock, so
    ``marin-serve iris --tpu`` runs from outside a checkout.
    """

    vllm_ref: str
    """``uvx --from`` spec for the vLLM fork, e.g.
    ``vllm @ git+https://github.com/marin-community/vllm.git@<sha>``."""
    tpu_inference_ref: str
    """``uvx --with`` spec for the tpu-inference fork (vLLM's TPU runtime dependency)."""
    # Match the workspace interpreter so cloudpickled entrypoints stay compatible.
    python_version: str = WORKER_PYTHON_VERSION
    # torch is only a dependency here (jax/libtpu do TPU compute), so resolve it from the
    # CPU index rather than dragging in a CUDA tree.
    torch_backend: str = "cpu"

    def command(self) -> list[str]:
        return [
            "uvx",
            "--from",
            self.vllm_ref,
            "--with",
            self.tpu_inference_ref,
            "--python",
            self.python_version,
            "--torch-backend",
            self.torch_backend,
            "vllm",
        ]

    def env(self) -> dict[str, str]:
        # vLLM targets CUDA unless VLLM_TARGET_DEVICE is set; the uvx build subprocess
        # inherits this from the launch environment.
        return {"VLLM_TARGET_DEVICE": "tpu"}

    def default_env(self, extra_cli_args: Sequence[str]) -> dict[str, str]:
        return {}

    def cache_identity(self) -> str:
        return f"tpu:{self.vllm_ref}:{self.tpu_inference_ref}:{self.python_version}:{self.torch_backend}"


def _starts_nccl_ras_probe(launcher: VllmLauncher) -> bool:
    if isinstance(launcher, VllmLauncherWithEnvironment):
        launcher = launcher.launcher
    return isinstance(launcher, IsolatedCudaVllm)


# Forwarded lines route to the parent's stderr (finelog tags it ERROR) or stdout (INFO) by their
# own level, not by source stream: vLLM writes all levels to its stderr.
_ERROR_LEVEL_MARKERS = ("ERROR", "CRITICAL")


def _looks_like_error(line: str) -> bool:
    """Coarse severity check — a substring, not a format parse; a misroute only mislabels the level."""
    return any(marker in line for marker in _ERROR_LEVEL_MARKERS)


class _LogPump:
    """Drain each vLLM subprocess pipe in its own reader thread.

    While forwarding is enabled, each reader writes to its stream's log file and
    to the parent's stdout or stderr by severity. The log files back placement
    proof, failure tails, and diagnostics. Direct writes to the parent streams
    work without logging configuration.
    """

    def __init__(self, process: subprocess.Popen[str], stdout_path: str, stderr_path: str) -> None:
        self._process = process
        # Open for the server's lifetime (closed by close()); line-buffered so the tail stays current.
        self._stdout_file = open(stdout_path, "w", buffering=1)  # noqa: SIM115
        self._stderr_file = open(stderr_path, "w", buffering=1)  # noqa: SIM115
        # Both readers may write to the parent's stdout; serialize so lines don't interleave.
        self._sink_lock = threading.Lock()
        self._forward_enabled = threading.Event()
        self._forward_enabled.set()
        assert process.stdout is not None and process.stderr is not None
        self._threads = (
            threading.Thread(
                target=self._pump, args=(process.stdout, self._stdout_file), name="vllm-stdout", daemon=True
            ),
            threading.Thread(
                target=self._pump, args=(process.stderr, self._stderr_file), name="vllm-stderr", daemon=True
            ),
        )

    def start(self) -> None:
        for thread in self._threads:
            thread.start()

    def stop_forwarding(self) -> None:
        """Drop subsequent child output from both parent fds and on-disk logs while draining pipes."""
        self._forward_enabled.clear()

    def _pump(self, stream, log_file) -> None:
        # Keep draining after either sink fails. A full pipe blocks the child.
        try:
            for line in iter(stream.readline, ""):
                if not self._forward_enabled.is_set():
                    continue
                try:
                    log_file.write(line)
                except Exception:
                    logger.warning("Failed to persist a vLLM log line to %s", log_file.name, exc_info=True)
                sink = sys.stderr if _looks_like_error(line) else sys.stdout
                try:
                    with self._sink_lock:
                        sink.write(line.rstrip("\r\n") + "\n")
                        sink.flush()
                except Exception:
                    logger.warning("Failed to forward a vLLM log line to the parent process", exc_info=True)
        finally:
            # At EOF: flush so a newline-less final fragment (a crash mid-write) reaches the tail,
            # which reads right after join(); then close the read end so serves don't leak pipe fds.
            try:
                log_file.flush()
            except Exception:
                logger.debug("Failed to flush a vLLM native log file", exc_info=True)
            stream.close()

    def join(self, timeout: float | None = None) -> None:
        """Wait for both readers to drain and exit, bounded by ``timeout``."""
        for thread in self._threads:
            thread.join(timeout=timeout)

    def close(self) -> None:
        for log_file in (self._stdout_file, self._stderr_file):
            try:
                log_file.close()
            except Exception:
                # Best-effort during teardown; a close failure must not mask the caller's shutdown.
                logger.debug("Failed to close a vLLM native log file", exc_info=True)


@dataclass(frozen=True)
class VllmServerHandle:
    """A handle for a running native vLLM server."""

    server_url: str
    port: int
    process: subprocess.Popen[str]
    process_group_id: int | None
    log_dir: str
    # Owns compiler cache files that must remain present until the process group exits.
    compilation_cache: VllmCompilationCache
    # Owns the reader threads and on-disk log files.
    log_pump: _LogPump | None = None
    # Polls the server's /metrics into direct process telemetry; None until ready.
    metrics_collector: PrometheusCollector | None = None
    # Collects communicator-local NCCL RAS evidence; None until telemetry is configured.
    nccl_probe: PeriodicProbe | None = None

    def stop(self, *, timeout_seconds: float = 10) -> None:
        # Stop the metrics poller before the process dies so it does not scrape a dead endpoint.
        if self.metrics_collector is not None:
            self.metrics_collector.stop(timeout=timeout_seconds)
        if self.nccl_probe is not None:
            self.nccl_probe.shutdown(timeout_seconds)

        self._signal(signal.SIGTERM)
        try:
            self.process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            self._signal(signal.SIGKILL)
            self.process.wait(timeout=timeout_seconds)

        if self._process_group_has_live_processes():
            # The API parent can exit before EngineCore does, so check the group after wait().
            self._signal(signal.SIGKILL)
            deadline = time.monotonic() + timeout_seconds
            while self._process_group_has_live_processes() and time.monotonic() < deadline:
                time.sleep(0.05)

        # Child and group are gone, so the pipes are at EOF; join the readers (bounded, so a
        # descendant holding a pipe cannot hang teardown) and close the logs.
        if self.log_pump is not None:
            self.log_pump.join(timeout=timeout_seconds)
            self.log_pump.close()
        if self._process_group_has_live_processes():
            logger.warning(
                "Keeping vLLM compilation cache because process group %s still has live processes",
                self.process_group_id,
            )
        else:
            self.compilation_cache.close()

    def _signal(self, sig: signal.Signals) -> None:
        if self.process_group_id is not None:
            try:
                os.killpg(self.process_group_id, sig)
            except ProcessLookupError:
                pass
            return

        if self.process.poll() is None:
            logger.warning(
                "vLLM process group unavailable; signaling only parent process pid=%s signal=%s",
                self.process.pid,
                sig.name,
            )
            self.process.send_signal(sig)

    def _process_group_has_live_processes(self) -> bool:
        if self.process_group_id is None:
            return False
        linux_status = _linux_process_group_status(self.process_group_id)
        if linux_status is not _ProcessGroupStatus.UNKNOWN:
            return linux_status is _ProcessGroupStatus.HAS_LIVE_PROCESSES
        try:
            os.killpg(self.process_group_id, 0)
            return True
        except ProcessLookupError:
            return False


def _linux_process_group_status(process_group_id: int) -> _ProcessGroupStatus:
    """Return the observable liveness state for a Linux process group."""
    if _HOST_PLATFORM != "linux":
        return _ProcessGroupStatus.UNKNOWN
    try:
        entries = os.scandir(_LINUX_PROC_ROOT)
    except OSError:
        return _ProcessGroupStatus.UNKNOWN

    with entries:
        for entry in entries:
            if not entry.name.isdigit():
                continue
            try:
                with open(os.path.join(entry.path, "stat")) as stat_file:
                    stat_text = stat_file.read()
            except FileNotFoundError:
                continue
            except OSError:
                return _ProcessGroupStatus.UNKNOWN

            _, separator, stat_fields = stat_text.rpartition(")")
            fields = stat_fields.split()
            if not separator or len(fields) < 3:
                return _ProcessGroupStatus.UNKNOWN
            try:
                entry_process_group_id = int(fields[2])
            except ValueError:
                return _ProcessGroupStatus.UNKNOWN
            if entry_process_group_id != process_group_id:
                continue
            if fields[0] not in _LINUX_DEAD_PROCESS_STATES:
                return _ProcessGroupStatus.HAS_LIVE_PROCESSES

            try:
                tasks = os.scandir(os.path.join(entry.path, "task"))
            except FileNotFoundError:
                continue
            except OSError:
                return _ProcessGroupStatus.UNKNOWN
            with tasks:
                for task in tasks:
                    if not task.name.isdigit() or task.name == entry.name:
                        continue
                    try:
                        with open(os.path.join(task.path, "stat")) as stat_file:
                            task_stat_text = stat_file.read()
                    except FileNotFoundError:
                        continue
                    except OSError:
                        return _ProcessGroupStatus.UNKNOWN

                    _, task_separator, task_stat_fields = task_stat_text.rpartition(")")
                    task_fields = task_stat_fields.split()
                    if not task_separator or len(task_fields) < 3:
                        return _ProcessGroupStatus.UNKNOWN
                    try:
                        task_process_group_id = int(task_fields[2])
                    except ValueError:
                        return _ProcessGroupStatus.UNKNOWN
                    if task_process_group_id == process_group_id and task_fields[0] not in _LINUX_DEAD_PROCESS_STATES:
                        return _ProcessGroupStatus.HAS_LIVE_PROCESSES
    return _ProcessGroupStatus.NO_LIVE_PROCESSES


def resolve_model_name_or_path(model: InferenceModelConfig) -> tuple[str, InferenceModelConfig]:
    """Resolve the `model` argument to pass to vLLM."""
    model = _maybe_enable_streaming(model)
    model_name_or_path = model.path if model.path is not None else model.name
    return model_name_or_path, model


def _tail_file(path: str, max_lines: int) -> str:
    try:
        with open(path, "r") as f:
            lines = f.readlines()
        return "".join(lines[-max_lines:])
    except Exception as exc:
        return f"<failed to read {path}: {exc}>"


def _read_file(path: str) -> str:
    with open(path, "r") as f:
        return f.read()


@dataclass(frozen=True)
class _NativeLogPaths:
    stdout: str
    stderr: str


def _native_log_paths(log_dir: str | None) -> _NativeLogPaths | None:
    if not log_dir:
        return None
    return _NativeLogPaths(
        stdout=os.path.join(log_dir, _NATIVE_STDOUT_LOG),
        stderr=os.path.join(log_dir, _NATIVE_STDERR_LOG),
    )


def _native_logs(log_dir: str | None) -> str:
    paths = _native_log_paths(log_dir)
    if paths is None:
        return _NO_NATIVE_LOG_DIRECTORY
    return f"--- stdout ---\n{_read_file(paths.stdout)}\n--- stderr ---\n{_read_file(paths.stderr)}"


def _native_logs_tail(log_dir: str | None, *, max_lines: int = _NATIVE_LOG_TAIL_LINES) -> str:
    paths = _native_log_paths(log_dir)
    if paths is None:
        return _NO_NATIVE_LOG_DIRECTORY
    return (
        "--- stdout (tail) ---\n"
        f"{_tail_file(paths.stdout, max_lines)}\n"
        "--- stderr (tail) ---\n"
        f"{_tail_file(paths.stderr, max_lines)}"
    )


def _native_error_summary(log_dir: str | None) -> str:
    """Return the most useful native server failure lines."""
    paths = _native_log_paths(log_dir)
    if paths is None:
        return _NO_NATIVE_LOG_DIRECTORY
    lines = []
    for path in (paths.stdout, paths.stderr):
        lines.extend(_read_file(path).splitlines())
    return "\n".join(extract_failure_highlights(lines, max_lines=_NATIVE_ERROR_SUMMARY_LINES))


def validate_vllm_mode_env() -> None:
    mode = os.environ.get("MARIN_VLLM_MODE")
    if mode is None or mode.strip().lower() in {"", "native"}:
        return
    raise ValueError(_REMOVED_VLLM_MODE_MESSAGE)


def _native_diagnostics(handle: VllmServerHandle, *, max_lines: int = _NATIVE_LOG_TAIL_LINES) -> dict[str, str]:
    return {
        "vLLM native log dir": handle.log_dir,
        "vLLM native logs (tail)": _native_logs_tail(handle.log_dir, max_lines=max_lines),
    }


def _is_object_store_path(path: str) -> bool:
    parsed = urlparse(path)
    return parsed.scheme in {"gs", "s3"}


def _maybe_enable_streaming(model: InferenceModelConfig) -> InferenceModelConfig:
    if model.path is None:
        return model
    if not _is_object_store_path(model.path):
        return model
    if "load_format" in model.engine_kwargs:
        return model

    engine_kwargs = dict(model.engine_kwargs)
    # Default to the non-sharded streamer for maximum compatibility.
    # `runai_streamer_sharded` only works for checkpoints that are already sharded
    # into `model-rank-*-part-*.safetensors`.
    engine_kwargs["load_format"] = _RUNAI_STREAMER_LOAD_FORMAT
    return dataclasses.replace(model, engine_kwargs=engine_kwargs)


def _last_serve_option_value(extra_cli_args: Sequence[str], option: str) -> str | None:
    """Return the last value vLLM receives for ``option``.

    Accepts both ``--flag value`` and ``--flag=value``, so it matches how vLLM's parser resolves a
    repeated option.
    """
    value = None
    for index, arg in enumerate(extra_cli_args):
        name, equals, inline = arg.partition("=")
        if normalize_vllm_option(name) != option:
            continue
        if equals:
            value = inline
        elif index + 1 < len(extra_cli_args):
            value = extra_cli_args[index + 1]
    return value


def _runai_streamer_loads_distributed(extra_cli_args: Sequence[str]) -> bool:
    """Return whether the vLLM serve args select RunAI's distributed streamer."""
    if _last_serve_option_value(extra_cli_args, _VLLM_LOAD_FORMAT_OPTION) != _RUNAI_STREAMER_LOAD_FORMAT:
        return False
    loader_config = _last_serve_option_value(extra_cli_args, _VLLM_LOADER_EXTRA_CONFIG_OPTION)
    if loader_config is None:
        return False
    try:
        parsed_config = json.loads(loader_config)
    except json.JSONDecodeError:
        # vLLM rejects an unreadable loader config before it streams, so leave this loader unbound.
        return False
    return isinstance(parsed_config, dict) and parsed_config.get(_DISTRIBUTED_LOADER_KEY) is True


def _engine_kwargs_to_cli_args(engine_kwargs: dict) -> list[str]:
    args: list[str] = []
    dtype = engine_kwargs.get("dtype")
    if dtype is not None:
        args.extend(["--dtype", str(dtype)])
    load_format = engine_kwargs.get("load_format")
    if load_format is not None:
        args.extend([_VLLM_LOAD_FORMAT_OPTION, load_format])
    max_model_len = engine_kwargs.get("max_model_len")
    if max_model_len is not None:
        args.extend(["--max-model-len", str(max_model_len)])
    gpu_memory_utilization = engine_kwargs.get("gpu_memory_utilization")
    if gpu_memory_utilization is not None:
        args.extend(["--gpu-memory-utilization", str(gpu_memory_utilization)])
    max_num_batched_tokens = engine_kwargs.get("max_num_batched_tokens")
    if max_num_batched_tokens is not None:
        args.extend(["--max-num-batched-tokens", str(max_num_batched_tokens)])
    max_num_seqs = engine_kwargs.get("max_num_seqs")
    if max_num_seqs is not None:
        args.extend(["--max-num-seqs", str(max_num_seqs)])
    return args


def _poll_until_ready(
    server_url: str,
    *,
    timeout_seconds: float,
    poll_interval_seconds: float = 5,
    check_alive: Callable[[], None] | None = None,
) -> None:
    """Block until ``GET {server_url}/models`` returns 200.

    Args:
        server_url: The vLLM ``/v1`` base URL (e.g. ``http://127.0.0.1:8000/v1``).
        timeout_seconds: Maximum seconds to wait before raising ``TimeoutError``.
        poll_interval_seconds: Seconds between consecutive polls.
        check_alive: Optional callable invoked each iteration *before* the HTTP
            probe. Should raise if the underlying server process is
            no longer alive (the exception propagates directly to the caller).
    """
    models_url = f"{server_url}/models"
    start_time = time.time()

    while True:
        if check_alive is not None:
            check_alive()

        try:
            response = requests.get(models_url, timeout=5)
            if response.status_code == 200:
                return
        except (requests.ConnectionError, requests.Timeout):
            pass  # Server not ready yet.

        elapsed = time.time() - start_time
        if elapsed > timeout_seconds:
            raise TimeoutError(
                f"vLLM server at {models_url} did not become ready within {timeout_seconds}s (elapsed {elapsed:.1f}s)."
            )

        time.sleep(poll_interval_seconds)


def _get_first_model_id(server_url: str) -> str:
    response = requests.get(f"{server_url}/models", timeout=30)
    response.raise_for_status()
    payload = response.json()
    data = payload.get("data", [])
    if not data:
        raise RuntimeError(f"No models returned from {server_url}/models: {str(payload)[:2000]}")
    model_id = data[0].get("id")
    if not model_id:
        raise RuntimeError(f"Missing model id in {server_url}/models response: {str(payload)[:2000]}")
    return str(model_id)


def _router_data_parallel_size(extra_cli_args: Sequence[str]) -> int:
    """Return configured global DP size; reject balancing modes that hide ranks."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(*VLLM_DATA_PARALLEL_SIZE_FLAGS, type=int, default=1)
    parser.add_argument(*vllm_option_flags("--data-parallel-size-local"), type=int)
    parser.add_argument(*vllm_option_flags("--data-parallel-rank"), type=int)
    parser.add_argument(*vllm_option_flags("--data-parallel-start-rank"), type=int)
    parser.add_argument(*vllm_option_flags("--nnodes"), type=int, default=1)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(*vllm_option_flags("--data-parallel-hybrid-lb"), action=argparse.BooleanOptionalAction)
    parser.add_argument(*vllm_option_flags("--data-parallel-external-lb"), action=argparse.BooleanOptionalAction)
    parser.add_argument(
        *vllm_option_flags("--data-parallel-multi-port-external-lb"), action=argparse.BooleanOptionalAction
    )
    native_args = []
    for arg in extra_cli_args:
        option, equals, value = arg.partition("=")
        native_args.append(f"{normalize_vllm_option(option)}{equals}{value}")
    topology, _ = parser.parse_known_args(native_args)
    local_dp = topology.data_parallel_size_local
    if local_dp is None and topology.nnodes > 1:
        local_dp = max(topology.data_parallel_size // topology.nnodes, 1)
    # A rank selects external balancing; a partial local group with a start rank
    # selects hybrid balancing even without an explicit load-balancer flag.
    if (
        topology.data_parallel_hybrid_lb
        or topology.data_parallel_external_lb
        or topology.data_parallel_multi_port_external_lb
        or topology.data_parallel_rank is not None
        or (
            not topology.headless
            and topology.data_parallel_start_rank is not None
            and local_dp is not None
            and local_dp != topology.data_parallel_size
        )
    ):
        raise ValueError("session routing requires vLLM's global internal DP load balancer")
    return topology.data_parallel_size


CompilationCacheReadyHook = Callable[[VllmCompilationCacheReference | None], None]
"""Called after cache restore and before the vLLM process launches."""


class VllmEnvironment:
    """Manage native vLLM and an optional router.

    With ``wait_for_ready=False``, call ``wait_until_ready()`` before using ``server_url``.
    Router rank count comes from the final native arguments.
    """

    def __init__(
        self,
        model: InferenceModelConfig,
        *,
        host: str = "127.0.0.1",
        port: int | None = None,
        timeout_seconds: int = 3600,
        extra_args: list[str] | None = None,
        launcher: VllmLauncher | None = None,
        compilation_cache_mode: VllmCompilationCacheMode = VllmCompilationCacheMode.MANAGED,
        extra_metric_families: frozenset[str] = frozenset(),
        router: VllmRouterConfig | None = None,
        router_port: int | None = None,
        wait_for_ready: bool = True,
        on_compilation_cache_ready: CompilationCacheReadyHook | None = None,
        log_forwarding: VllmLogForwarding = VllmLogForwarding.ALWAYS,
    ) -> None:
        validate_vllm_mode_env()
        self.model_name_or_path, self.model = resolve_model_name_or_path(model)
        self.host = host
        self.port = port if port is not None else _DEFAULT_VLLM_PORT
        self.timeout_seconds = timeout_seconds
        self.extra_cli_args = [*_engine_kwargs_to_cli_args(self.model.engine_kwargs), *(extra_args or [])]
        self._router_data_parallel_size = _router_data_parallel_size(self.extra_cli_args) if router is not None else 1
        # Default to the preinstalled vLLM on PATH (GPU task-image serving); TPU and
        # GPU-fork serving pass an isolated uvx launcher.
        self.launcher: VllmLauncher = launcher or PreinstalledVllm()
        self.compilation_cache_mode = compilation_cache_mode
        self.on_compilation_cache_ready = on_compilation_cache_ready
        self.extra_metric_families = extra_metric_families
        self.router_config = router
        self.router_port = router_port
        self.router: RunningVllmRouter | None = None
        self._router_context = contextlib.ExitStack()
        self._ready_on_enter = wait_for_ready
        self.log_forwarding = log_forwarding

        self.vllm_server: VllmServerHandle | None = None
        self.model_id: str | None = None
        self._command: list[str] | None = None

    def __enter__(self) -> "VllmEnvironment":
        if self.vllm_server is None:
            logger.info(
                "Starting vLLM environment",
                extra={
                    "model_name_or_path": self.model_name_or_path,
                    "host": self.host,
                    "port": self.port,
                },
            )
            try:
                self._start_process()
            except Exception:
                self._report_failure_and_close("Failed to start vLLM environment")
                raise
            if self._ready_on_enter:
                self.wait_until_ready()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        try:
            self._router_context.close()
        finally:
            self.router = None
            if self.vllm_server is not None:
                self.vllm_server.stop()
                self.vllm_server = None
        self.model_id = None
        self._command = None

    def stop_log_forwarding(self) -> None:
        """Stop recording and relaying native vLLM subprocess output."""
        if self.vllm_server is not None and self.vllm_server.log_pump is not None:
            self.vllm_server.log_pump.stop_forwarding()

    def wait_until_ready(
        self,
        *,
        poll_interval_seconds: float = 5,
    ) -> None:
        """Wait for native vLLM and the optional router to become HTTP-ready."""
        if self.model_id is not None:
            return
        if self.vllm_server is None:
            raise RuntimeError("vLLM server is not running in this environment.")

        handle = self.vllm_server
        command = self._command
        assert command is not None
        try:
            _wait_for_vllm_server(
                handle,
                command=command,
                timeout_seconds=self.timeout_seconds,
                poll_interval_seconds=poll_interval_seconds,
            )
            handle.compilation_cache.publish()
            self.vllm_server = _configure_vllm_telemetry(
                handle,
                host=self.host,
                launcher=self.launcher,
                extra_metric_families=self.extra_metric_families,
            )
            self.model_id = _get_first_model_id(self.vllm_server.server_url)
            if self.router_config is not None:
                self.router = self._router_context.enter_context(
                    vllm_router(
                        self.router_config,
                        self.worker_server_url.removesuffix(OPENAI_API_SUFFIX),
                        data_parallel_size=self._router_data_parallel_size,
                        host=self.host,
                        port=self.router_port,
                        startup_timeout_seconds=self.timeout_seconds,
                        check_dependencies=self.check_alive,
                    )
                )
        except Exception:
            self._report_failure_and_close("Failed to make vLLM environment ready")
            raise

        logger.info(
            "vLLM environment ready",
            extra={
                "server_url": self.vllm_server.server_url,
                "model_id": self.model_id,
            },
        )
        if self.log_forwarding is VllmLogForwarding.STARTUP_ONLY:
            self.stop_log_forwarding()

    def _start_process(self) -> None:
        self.vllm_server, self._command = _start_vllm_native_process(
            model_name_or_path=self.model_name_or_path,
            host=self.host,
            port=self.port,
            extra_cli_args=self.extra_cli_args,
            launcher=self.launcher,
            compilation_cache_mode=self.compilation_cache_mode,
            log_prefix="vllm_server_",
            on_compilation_cache_ready=self.on_compilation_cache_ready,
        )

    def _report_failure_and_close(self, message: str) -> None:
        logger.exception(message, extra=self.debug_snapshot())
        if self.vllm_server is not None:
            try:
                for label, value in _native_diagnostics(self.vllm_server).items():
                    logger.error("%s:\n%s", label, value)
            except Exception:
                logger.exception("Failed to collect vLLM diagnostics")
        try:
            self.close()
        except Exception:
            # Preserve the startup error that selected the retry/failure path.
            logger.warning("vLLM teardown failed after a startup failure", exc_info=True)

    @property
    def command(self) -> tuple[str, ...]:
        """Return the effective argv used to launch the native vLLM process."""
        if self._command is None:
            raise RuntimeError("vLLM server is not running in this environment.")
        return tuple(self._command)

    @property
    def server_url(self) -> str:
        """OpenAI URL, including ``/v1``; routed after readiness when enabled."""
        if self.router is not None:
            return self.router.server_url
        return self.worker_server_url

    @property
    def worker_server_url(self) -> str:
        """Direct native OpenAI URL, including ``/v1``."""
        if self.vllm_server is None:
            raise RuntimeError("vLLM server is not running in this environment.")
        return self.vllm_server.server_url

    @property
    def metrics_url(self) -> str:
        """Native worker metrics URL, including ``/metrics``, with or without routing."""
        return f"{self.worker_server_url.removesuffix(OPENAI_API_SUFFIX)}/metrics"

    def debug_snapshot(self) -> dict[str, str | int | None]:
        return {
            "model_name_or_path": self.model_name_or_path,
            "host": self.host,
            "port": self.port,
            "server_url": self.vllm_server.server_url if self.vllm_server else None,
            "log_dir": self.vllm_server.log_dir if self.vllm_server else None,
        }

    def logs_tail(self, *, max_lines: int = _NATIVE_LOG_TAIL_LINES) -> str:
        if self.vllm_server is None:
            raise RuntimeError("vLLM server is not running in this environment.")
        return _native_logs_tail(self.vllm_server.log_dir, max_lines=max_lines)

    def logs(self) -> str:
        """Return complete native-process stdout and stderr logs."""
        if self.vllm_server is None:
            raise RuntimeError("vLLM server is not running in this environment.")
        return _native_logs(self.vllm_server.log_dir)

    def check_alive(self) -> None:
        if self.vllm_server is None:
            raise RuntimeError("vLLM server is not running in this environment.")
        if self.router is not None:
            self.router.check_alive()
        return_code = self.vllm_server.process.poll()
        if return_code is None:
            return
        if self.vllm_server.log_pump is not None:
            self.vllm_server.log_pump.join(timeout=5)
        raise RuntimeError(
            f"vLLM process exited unexpectedly with code {return_code}.\n{_native_logs_tail(self.vllm_server.log_dir)}"
        )

    def publish_compilation_cache(self) -> None:
        if self.vllm_server is None:
            raise RuntimeError("vLLM server is not running in this environment.")
        self.vllm_server.compilation_cache.publish()

    def diagnostics(self, *, max_lines: int = _NATIVE_LOG_TAIL_LINES) -> dict[str, str]:
        if self.vllm_server is None:
            return {}
        return _native_diagnostics(self.vllm_server, max_lines=max_lines)


# Levanter's in-process JAX cache remains separate from vLLM's managed local archive.
JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES = -1
JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECONDS = 2


def default_jax_compilation_cache_dir() -> str:
    """Persistent XLA/JAX compilation cache used by Levanter serving on this slice."""
    return f"{marin_prefix()}/compilation-cache"


# Canonical vLLM environment defaults for the native subprocess.
# Each (key, default) pair is resolved from the current environment at call time.
_VLLM_ENV_DEFAULTS: tuple[tuple[str, str], ...] = (
    # tpu_inference defaults MODEL_IMPL_TYPE=auto, which selects flax_nnx for many
    # architectures. flax_nnx currently fails without an auto mesh context, so
    # default to the vllm implementation unless the user overrides it.
    ("MODEL_IMPL_TYPE", "vllm"),
    ("TPU_MIN_LOG_LEVEL", "3"),
    ("TPU_STDERR_LOG_LEVEL", "3"),
    # The AWS CRT clamps the 0.16.x streamer's 1s default to 3s. Ten seconds tolerates a brief
    # object-store stall while still failing early enough for Marin's whole-server retry.
    ("RUNAI_STREAMER_S3_REQUEST_TIMEOUT_MS", "10000"),
    # RunAI otherwise writes no internal logs. WARNING is its default level, so this exposes the
    # final S3 exception without enabling per-request debug output.
    ("RUNAI_STREAMER_LOG_TO_STDERR", "1"),
    # Iris delivers CoreWeave S3 credentials through an AWS credential_process profile.
    # RunAI's default native C++ credential chain does not execute credential_process, while
    # its boto3 session path resolves the mounted profile cleanly.
    ("RUNAI_STREAMER_NO_BOTO3_SESSION", "0"),
    # Large object-store checkpoints can legitimately take longer than vLLM's 600-second default
    # to stream on a busy cluster. Keep the frontend alive through load and initialization; Marin's
    # outer inference readiness timeout remains the whole-server failure boundary.
    ("VLLM_ENGINE_READY_TIMEOUT_S", "1500"),
    # Stage unquantized MoE weights on each host's devices because Ray workers can load layers in different orders.
    # FP8 MoE staging (MOE_STAGE_WEIGHTS_ON_HOST) stays off: it still stages at the global sharding.
    ("UNQUANTIZED_MOE_STAGE_WEIGHTS_ON_HOST", "1"),
)


def _vllm_env() -> dict[str, str]:
    """Build the vLLM environment for the native (subprocess) backend.

    Starts from ``os.environ`` and applies the canonical defaults.
    """
    env = dict(os.environ)
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    for key, default in _VLLM_ENV_DEFAULTS:
        env.setdefault(key, default)
    return env


def _prepare_vllm_compilation_cache(
    *,
    model_name_or_path: str,
    extra_cli_args: list[str] | None,
    launcher: VllmLauncher,
    mode: VllmCompilationCacheMode,
) -> tuple[VllmCompilationCache, dict[str, str]]:
    native_env = _vllm_env()
    for key, value in launcher.default_env(extra_cli_args or ()).items():
        native_env.setdefault(key, value)
    native_env.update(launcher.env())
    cache = VllmCompilationCache.prepare(
        launcher_identity=launcher.cache_identity(),
        compile_identity=VllmCompileIdentity.from_vllm_args(
            model_name_or_path=model_name_or_path,
            extra_cli_args=tuple(extra_cli_args or ()),
        ),
        environment=native_env,
        mode=mode,
    )
    return cache, cache.environment()


def _launch_vllm_process(
    *,
    command: list[str],
    environment: dict[str, str],
    server_url: str,
    port: int,
    log_dir: str,
    compilation_cache: VllmCompilationCache,
) -> VllmServerHandle:
    log_paths = _native_log_paths(log_dir)
    assert log_paths is not None
    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=environment,
            # vLLM can leave EngineCore children alive after the API parent exits; a process group lets cleanup
            # release the TPU instead of leaving libtpu held by a stale child.
            start_new_session=True,
        )
    except Exception:
        compilation_cache.close()
        raise

    log_pump = _LogPump(process, log_paths.stdout, log_paths.stderr)
    log_pump.start()
    try:
        process_group_id = os.getpgid(process.pid)
    except ProcessLookupError:
        process_group_id = None
    return VllmServerHandle(
        server_url=server_url,
        port=port,
        process=process,
        process_group_id=process_group_id,
        log_dir=log_dir,
        log_pump=log_pump,
        compilation_cache=compilation_cache,
    )


def _wait_for_vllm_server(
    handle: VllmServerHandle,
    *,
    command: list[str],
    timeout_seconds: float,
    poll_interval_seconds: float = 5,
) -> None:
    process = handle.process
    assert handle.log_pump is not None

    def _check_process_alive() -> None:
        # A distributed loader worker can report this fault while the API parent stays alive and
        # waits forever for the other ranks. Fail the task from the complete local logs so Iris
        # can retry it without waiting for the parent to exit or the readiness timeout to expire.
        logs = _native_logs(handle.log_dir).lower()
        has_streamer_fault = any(marker in logs for marker in _RUNAI_STREAMER_READ_MARKERS)
        if process.poll() is None:
            if not has_streamer_fault:
                return
            raise RuntimeError(
                "vLLM server logged a Run:ai streamer read fault before becoming ready.\n"
                f"Command: {command}\n"
                f"Logs: {handle.log_dir}\n"
                f"{_native_logs_tail(handle.log_dir)}"
            )
        # Child has exited; drain the readers before reading the tail so it has the final lines.
        handle.log_pump.join(timeout=5)
        message = (
            "vLLM server process exited before becoming ready.\n"
            f"Command: {command}\n"
            f"Exit code: {process.returncode}\n"
            f"Logs: {handle.log_dir}\n"
            f"{_native_logs_tail(handle.log_dir)}\n"
            "--- exception summary ---\n"
            f"{_native_error_summary(handle.log_dir)}"
        )
        raise RuntimeError(message)

    _poll_until_ready(
        handle.server_url,
        timeout_seconds=timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
        check_alive=_check_process_alive,
    )


def _vllm_serve_command(
    *,
    launcher: VllmLauncher,
    model_name_or_path: str,
    host: str,
    port: int,
    extra_cli_args: list[str] | None,
) -> list[str]:
    return [
        *launcher.command(),
        "serve",
        model_name_or_path,
        # Forced on for every evaluated model so arbitrary HF architectures load; the catalog does not
        # carry a per-model trust-remote-code knob, and duplicating this flag makes vLLM warn.
        "--trust-remote-code",
        "--host",
        host,
        "--port",
        str(port),
        *(extra_cli_args or []),
    ]


def _guard_vllm_eager_args(extra_cli_args: list[str] | None) -> list[str]:
    """Require an explicit acknowledgement before starting vLLM in eager mode."""
    args = list(extra_cli_args or ())
    acknowledged = _VLLM_EAGER_ACKNOWLEDGEMENT in args
    args = [arg for arg in args if arg != _VLLM_EAGER_ACKNOWLEDGEMENT]

    if any(arg == "--config" or arg.startswith("--config=") for arg in args):
        raise ValueError("Pass vLLM options as explicit flags; Marin does not support --config")

    eager = False
    for arg in args:
        if arg.startswith("--enf") and arg != "--enforce-eager":
            raise ValueError("Use the exact --enforce-eager flag with Marin")
        if arg.startswith("--no-enf") and arg != "--no-enforce-eager":
            raise ValueError("Use the exact --no-enforce-eager flag with Marin")
        if arg == "--enforce-eager":
            eager = True
        elif arg == "--no-enforce-eager":
            eager = False

    if eager and not acknowledged:
        raise ValueError(
            "vLLM eager execution requires the separate Marin flag "
            f"{_VLLM_EAGER_ACKNOWLEDGEMENT}. See {_VLLM_EAGER_GUIDE}."
        )
    if eager:
        logger.warning(
            "vLLM eager execution disables torch.compile and CUDA graphs and can materially reduce "
            "steady-state throughput. See https://github.com/marin-community/marin/issues/9339."
        )
    return args


def _start_vllm_native_process(
    *,
    model_name_or_path: str,
    host: str,
    port: int,
    extra_cli_args: list[str] | None = None,
    launcher: VllmLauncher,
    compilation_cache_mode: VllmCompilationCacheMode = VllmCompilationCacheMode.MANAGED,
    log_prefix: str,
    on_compilation_cache_ready: CompilationCacheReadyHook | None = None,
) -> tuple[VllmServerHandle, list[str]]:
    """Start ``vllm serve`` without imposing an HTTP readiness policy."""
    extra_cli_args = _guard_vllm_eager_args(extra_cli_args)
    command = _vllm_serve_command(
        launcher=launcher,
        model_name_or_path=model_name_or_path,
        host=host,
        port=port,
        extra_cli_args=extra_cli_args,
    )
    logger.info("vLLM runtime: %s", launcher.cache_identity())
    log_dir = tempfile.mkdtemp(prefix=log_prefix)
    cache, native_env = _prepare_vllm_compilation_cache(
        model_name_or_path=model_name_or_path,
        extra_cli_args=extra_cli_args,
        launcher=launcher,
        mode=compilation_cache_mode,
    )
    try:
        if on_compilation_cache_ready is not None:
            on_compilation_cache_ready(cache.reference())
    except Exception:
        cache.close()
        shutil.rmtree(log_dir, ignore_errors=True)
        raise
    try:
        return (
            _launch_vllm_process(
                command=command,
                environment=native_env,
                server_url=f"http://{host}:{port}{OPENAI_API_SUFFIX}",
                port=port,
                log_dir=log_dir,
                compilation_cache=cache,
            ),
            command,
        )
    except Exception:
        shutil.rmtree(log_dir, ignore_errors=True)
        raise


def _vllm_metric_snapshots(
    families: tuple[PrometheusMetric, ...],
    *,
    family_names: frozenset[str],
) -> tuple[MetricSnapshot, ...]:
    selected_families = tuple(family for family in families if family.name in family_names)
    return prefixed_metric_snapshots(selected_families, metric_prefix=VLLM_METRIC_PREFIX)


class _VllmMetricSnapshotPublisher(MetricSnapshotPublisher):
    """Reject an over-limit selected vLLM batch instead of publishing a prefix.

    First-N admission makes dashboard data depend on exposition order. Collector
    health reports the dropped batch while serving and later scrapes continue.
    """

    def __init__(
        self,
        *,
        max_records: int,
        attributes: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(max_records=max_records, attributes=attributes)
        self._overflow_active = False

    def publish(self, snapshots: Sequence[MetricSnapshot]) -> MetricPublishResult:
        runtime = telemetry._runtime
        if runtime is None:
            return MetricPublishResult(False, 0, 0, 0)
        if len(snapshots) > self._max_records:
            if not self._overflow_active:
                logger.warning(
                    "Rejecting oversized vLLM metric batch with %d samples; limit is %d",
                    len(snapshots),
                    self._max_records,
                )
            self._overflow_active = True
            return MetricPublishResult(
                configured=True,
                enqueued_records=0,
                sample_limit_dropped_records=len(snapshots),
                telemetry_lost_records=0,
            )
        self._overflow_active = False
        return super().publish(snapshots)


def _configure_vllm_telemetry(
    handle: VllmServerHandle,
    *,
    host: str,
    launcher: VllmLauncher,
    extra_metric_families: frozenset[str],
) -> VllmServerHandle:
    """Attach telemetry collectors after a native vLLM server is ready."""
    # Now that the server answers, forward its /metrics (throughput, TTFT, queue depth) to
    # direct telemetry so it reaches Finelog. The metrics endpoint sits at the root, not under /v1.
    runtime_telemetry.configure(
        _VLLM_METRICS_SERVICE,
        attributes={"role": telemetry.TelemetryRole.INFERENCE.value},
    )
    if not telemetry.runtime_status().configured:
        return handle
    metrics_url = f"http://{host}:{handle.port}/metrics"
    metrics_collector = PrometheusCollector(
        metric_source=_VLLM_METRICS_SERVICE,
        scraper=PrometheusScraper(metrics_url),
        processor=functools.partial(
            _vllm_metric_snapshots,
            family_names=STANDARD_VLLM_METRIC_FAMILIES | extra_metric_families,
        ),
        publisher=_VllmMetricSnapshotPublisher(
            max_records=_VLLM_METRIC_SAMPLE_LIMIT,
            attributes={"metric_source": _VLLM_METRICS_SERVICE},
        ),
    )
    metrics_collector.start()
    logger.info("Forwarding vLLM metrics from %s to Finelog telemetry", metrics_url)
    nccl_probe = nccl.start() if _starts_nccl_ras_probe(launcher) else None
    return dataclasses.replace(
        handle,
        metrics_collector=metrics_collector,
        nccl_probe=nccl_probe,
    )
