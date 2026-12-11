# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the native vLLM server subprocess and explicit readiness boundary.

``_LogPump`` forwards the subprocess's stdout/stderr to the parent's fds and to the on-disk logs,
routing by severity and flushing/draining on teardown. A second group covers starting a headless
process without HTTP readiness and waiting once for an ordinary server.
"""

import json
import logging
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import marin.inference.vllm_server as vllm_server
import pytest
from marin.inference.config import VllmCompilationCacheMode, VllmLogForwarding
from marin.inference.vllm_cache import VllmCompilationCache, VllmCompileIdentity
from marin.inference.vllm_server import (
    IsolatedCudaVllm,
    PreinstalledVllm,
    VllmEnvironment,
    VllmLauncherWithEnvironment,
    VllmServerHandle,
    VllmType,
    _engine_kwargs_to_cli_args,
    _linux_process_group_status,
    _LogPump,
    _native_error_summary,
    _native_logs,
    _native_logs_tail,
    _prepare_vllm_compilation_cache,
    _ProcessGroupStatus,
    _starts_nccl_ras_probe,
)
from marin.testing.inference.fake_vllm_server import FakeVllmLauncher
from prometheus_client.parser import text_string_to_metric_families
from rigging import telemetry
from rigging.telemetry.prometheus import PrometheusCollector, PrometheusScraper
from rigging.testing import RecordingTelemetryTransport, use_telemetry_transport


def test_engine_kwargs_forward_dtype_to_vllm_command() -> None:
    assert _engine_kwargs_to_cli_args({"dtype": "float16"}) == ["--dtype", "float16"]


def test_vllm_env_allows_large_streamed_checkpoints_to_finish_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_ENGINE_READY_TIMEOUT_S", raising=False)
    assert vllm_server._vllm_env()["VLLM_ENGINE_READY_TIMEOUT_S"] == "1500"

    monkeypatch.setenv("VLLM_ENGINE_READY_TIMEOUT_S", "2400")
    assert vllm_server._vllm_env()["VLLM_ENGINE_READY_TIMEOUT_S"] == "2400"


def test_nccl_ras_probe_supports_direct_and_wrapped_cuda_launchers() -> None:
    cuda = IsolatedCudaVllm(version="test")
    preinstalled = PreinstalledVllm()

    assert _starts_nccl_ras_probe(cuda)
    assert _starts_nccl_ras_probe(VllmLauncherWithEnvironment(cuda, {"VLLM_HOST_IP": "10.0.0.2"}))
    assert not _starts_nccl_ras_probe(preinstalled)
    assert not _starts_nccl_ras_probe(VllmLauncherWithEnvironment(preinstalled, {"VLLM_HOST_IP": "10.0.0.2"}))


def test_vllm_family_selection_keeps_late_counter_and_histogram_complete() -> None:
    noise = "\n".join(f'vllm:noise{{index="{index}"}} {index}' for index in range(1050))
    scrape = f"""
# TYPE vllm:noise gauge
{noise}
# TYPE vllm:late_requests_total counter
vllm:late_requests_total{{engine="0"}} 7
# TYPE vllm:late_requests_created gauge
vllm:late_requests_created{{engine="0"}} 1
# TYPE vllm:late_histogram histogram
vllm:late_histogram_bucket{{engine="0",le="0.1"}} 2
vllm:late_histogram_bucket{{engine="0",le="+Inf"}} 3
vllm:late_histogram_count{{engine="0"}} 3
vllm:late_histogram_sum{{engine="0"}} 0.4
# TYPE vllm:late_histogram_created gauge
vllm:late_histogram_created{{engine="0"}} 1
"""

    snapshots = vllm_server._vllm_metric_snapshots(
        tuple(text_string_to_metric_families(scrape)),
        family_names=frozenset({"vllm:late_requests", "vllm:late_histogram"}),
    )

    assert {snapshot.name for snapshot in snapshots} == {
        "late_requests_total",
        "late_histogram_bucket",
        "late_histogram_count",
        "late_histogram_sum",
    }
    assert len(snapshots) == 5


def test_vllm_metric_overflow_rejects_whole_batch_and_recovers(monkeypatch: pytest.MonkeyPatch) -> None:
    telemetry.shutdown(0.01)
    transport = RecordingTelemetryTransport()
    use_telemetry_transport(monkeypatch, transport)
    telemetry.configure(endpoint="http://finelog/v1/telemetry", service="vllm", attributes={"job_id": "/serve"})
    scrapes = iter(
        (
            tuple(
                text_string_to_metric_families(
                    '# TYPE vllm:selected gauge\nvllm:selected{index="0"} 0\n'
                    'vllm:selected{index="1"} 1\nvllm:selected{index="2"} 2\n'
                )
            ),
            tuple(text_string_to_metric_families('# TYPE vllm:selected gauge\nvllm:selected{index="recovered"} 4\n')),
        )
    )
    scraper = PrometheusScraper("http://vllm/metrics")
    monkeypatch.setattr(scraper, "scrape", lambda: next(scrapes))
    collector = PrometheusCollector(
        metric_source="vllm",
        scraper=scraper,
        processor=lambda families: vllm_server._vllm_metric_snapshots(
            families,
            family_names=frozenset({"vllm:selected"}),
        ),
        publisher=vllm_server._VllmMetricSnapshotPublisher(
            max_records=2,
            attributes={"metric_source": "vllm"},
        ),
    )

    try:
        collector.poll_once()
        transport.wait_for_value("prometheus_enqueued_samples", {"metric_source": "vllm"}, 0)
        transport.wait_for_value(
            "prometheus_dropped_samples",
            {"metric_source": "vllm", "drop_reason": "sample_limit"},
            3,
        )
        assert not [record for record in transport.records if record["name"] == "selected"]

        collector.poll_once()
        transport.wait_for_value("prometheus_enqueued_samples", {"metric_source": "vllm"}, 1)
        transport.wait_for_value(
            "prometheus_dropped_samples",
            {"metric_source": "vllm", "drop_reason": "sample_limit"},
            0,
        )
        assert transport.record("selected", {"index": "recovered"})["value"] == 4
    finally:
        telemetry.shutdown(0.1)


def _spawn(script: str, *, start_new_session: bool = False) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        start_new_session=start_new_session,
    )


def test_log_pump_forwards_to_parent_fds_and_persists(tmp_path, capsys):
    # The child writes an INFO line on each of its streams plus an ERROR line. Severity, not the
    # source stream, picks the parent fd: INFO -> parent stdout, ERROR -> parent stderr.
    script = (
        "import sys\n"
        "print('INFO worker throughput: 42 tokens/s')\n"
        "sys.stdout.flush()\n"
        "print('INFO 07-17 gen throughput: 100.0 tokens/s', file=sys.stderr)\n"
        "print('ERROR 07-17 EngineCore boom', file=sys.stderr)\n"
        "sys.stderr.flush()\n"
    )
    proc = _spawn(script)
    stdout_log = tmp_path / "stdout.log"
    stderr_log = tmp_path / "stderr.log"
    pump = _LogPump(proc, str(stdout_log), str(stderr_log))
    pump.start()
    assert proc.wait(timeout=10) == 0
    pump.join(timeout=5)
    pump.close()

    # On-disk logs keep stdout/stderr provenance (they back diagnostics() and the failure tail).
    assert "worker throughput: 42 tokens/s" in stdout_log.read_text()
    stderr_text = stderr_log.read_text()
    assert "gen throughput: 100.0 tokens/s" in stderr_text
    assert "EngineCore boom" in stderr_text

    # Both INFO lines (including the one the child wrote to its stderr) go to the parent's stdout;
    # only the ERROR line goes to stderr.
    captured = capsys.readouterr()
    assert "worker throughput: 42 tokens/s" in captured.out
    assert "gen throughput: 100.0 tokens/s" in captured.out
    assert "EngineCore boom" not in captured.out
    assert "EngineCore boom" in captured.err


def test_native_logs_tail_sees_final_lines_after_join(tmp_path):
    # The startup-failure path joins the pump before building its diagnostic, so the tail must
    # include the child's final lines once join() returns.
    script = "import sys; print('LAST_STDOUT_LINE'); print('LAST_STDERR_LINE', file=sys.stderr)"
    proc = _spawn(script)
    pump = _LogPump(proc, str(tmp_path / "stdout.log"), str(tmp_path / "stderr.log"))
    pump.start()
    proc.wait(timeout=10)
    pump.join(timeout=5)

    tail = _native_logs_tail(str(tmp_path))
    assert "LAST_STDOUT_LINE" in tail
    assert "LAST_STDERR_LINE" in tail
    pump.close()


def test_native_logs_tail_includes_unterminated_final_fragment(tmp_path):
    # A child that crashes mid-line leaves a final fragment with no trailing newline. The pump
    # flushes on EOF so the startup-failure tail — read right after join(), before close() — sees
    # it; without that flush the line-buffered file would hold the newline-less fragment.
    proc = _spawn("import sys; sys.stderr.write('FATAL partial line no newline'); sys.stderr.flush()")
    pump = _LogPump(proc, str(tmp_path / "stdout.log"), str(tmp_path / "stderr.log"))
    pump.start()
    proc.wait(timeout=10)
    pump.join(timeout=5)

    assert "FATAL partial line no newline" in _native_logs_tail(str(tmp_path))
    pump.close()


def test_native_error_summary_preserves_originating_exception(tmp_path):
    (tmp_path / "stdout.log").write_text("ordinary output\nRuntimeError: engine initialization failed\n")
    (tmp_path / "stderr.log").write_text("Ninja build stopped\nCalledProcessError: nvcc exited 1\n")

    summary = _native_error_summary(str(tmp_path))

    assert "RuntimeError: engine initialization failed" in summary
    assert "CalledProcessError: nvcc exited 1" in summary
    assert "ordinary output" not in summary


def test_native_logs_keeps_placement_older_than_diagnostic_tail(tmp_path):
    placement = "Worker placement: process_rank=0"
    (tmp_path / "stdout.log").write_text("\n".join([placement, *(f"later line {index}" for index in range(250))]))
    (tmp_path / "stderr.log").write_text("")

    assert placement not in _native_logs_tail(str(tmp_path), max_lines=200)
    assert placement in _native_logs(str(tmp_path))


def test_handle_stop_terminates_drains_and_is_idempotent(tmp_path, monkeypatch):
    # The child logs a line, then blocks; stop() must terminate it, drain that line to the
    # on-disk log, and be safe to call again.
    proc = _spawn("import sys, time; print('SERVE_READY'); sys.stdout.flush(); time.sleep(30)", start_new_session=True)
    pump = _LogPump(proc, str(tmp_path / "stdout.log"), str(tmp_path / "stderr.log"))
    pump.start()
    try:
        process_group_id = os.getpgid(proc.pid)
    except ProcessLookupError:
        process_group_id = None
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "marin"))
    compilation_cache = VllmCompilationCache.prepare(
        launcher_identity="test",
        compile_identity=VllmCompileIdentity(model_name_or_path="test/model", extra_cli_args=()),
        environment={},
        mode=VllmCompilationCacheMode.MANAGED,
    )
    compilation_cache_root = Path(compilation_cache.environment()["JAX_COMPILATION_CACHE_DIR"]).parent
    handle = VllmServerHandle(
        server_url="http://127.0.0.1:0/v1",
        port=0,
        process=proc,
        process_group_id=process_group_id,
        log_dir=str(tmp_path),
        log_pump=pump,
        compilation_cache=compilation_cache,
    )

    # Wait until the child has started Python and its line is pumped to disk, so teardown below
    # is deterministic rather than racing the child's startup.
    deadline = time.monotonic() + 10
    while "SERVE_READY" not in _native_logs_tail(str(tmp_path)):
        if time.monotonic() > deadline:
            raise AssertionError("child never logged SERVE_READY")
        time.sleep(0.05)

    handle.stop(timeout_seconds=5)
    assert proc.poll() is not None  # terminated
    # Teardown flushed and closed the on-disk logs, so the tail still reads the child's output.
    assert "SERVE_READY" in _native_logs_tail(str(tmp_path))
    assert not compilation_cache_root.exists()

    handle.stop(timeout_seconds=5)  # second call must not raise


@pytest.mark.skipif(
    not hasattr(os, "waitid") or not Path("/proc").is_dir(),
    reason="requires Linux procfs process state",
)
def test_handle_stop_releases_cache_for_zombie_only_process_group(tmp_path, monkeypatch):
    leader = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        process_group=0,
    )
    zombie: subprocess.Popen[str] | None = None
    pump: _LogPump | None = None
    compilation_cache: VllmCompilationCache | None = None
    handle: VllmServerHandle | None = None
    try:
        process_group_id = os.getpgid(leader.pid)
        zombie = subprocess.Popen(
            [sys.executable, "-c", "pass"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            process_group=process_group_id,
        )
        os.waitid(os.P_PID, zombie.pid, os.WEXITED | os.WNOWAIT)
        assert Path(f"/proc/{zombie.pid}/stat").read_text().rpartition(")")[2].split()[0] == "Z"

        pump = _LogPump(leader, str(tmp_path / "stdout.log"), str(tmp_path / "stderr.log"))
        pump.start()
        monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "marin"))
        compilation_cache = VllmCompilationCache.prepare(
            launcher_identity="test-zombie",
            compile_identity=VllmCompileIdentity(model_name_or_path="test/zombie", extra_cli_args=()),
            environment={},
            mode=VllmCompilationCacheMode.MANAGED,
        )
        compilation_cache_root = Path(compilation_cache.environment()["JAX_COMPILATION_CACHE_DIR"]).parent
        handle = VllmServerHandle(
            server_url="http://127.0.0.1:0/v1",
            port=0,
            process=leader,
            process_group_id=process_group_id,
            log_dir=str(tmp_path),
            log_pump=pump,
            compilation_cache=compilation_cache,
        )

        handle.stop(timeout_seconds=0.1)
        assert not compilation_cache_root.exists()
    finally:
        if zombie is not None:
            zombie.wait(timeout=5)
        if leader.poll() is None:
            leader.kill()
            leader.wait(timeout=5)
        if handle is not None:
            handle.stop(timeout_seconds=1)
        else:
            if pump is not None:
                pump.join(timeout=1)
                pump.close()
            if compilation_cache is not None:
                compilation_cache.close()


def test_linux_process_group_status_inspects_threads_of_dead_leader(tmp_path, monkeypatch):
    process_group_id = 900
    proc_root = tmp_path / "proc"
    leader = proc_root / "101"
    tasks = leader / "task"
    tasks.mkdir(parents=True)
    (leader / "stat").write_text(f"101 (leader) Z 1 {process_group_id}\n")
    (tasks / "101").mkdir()
    (tasks / "101" / "stat").write_text(f"101 (leader) Z 1 {process_group_id}\n")
    (tasks / "102").mkdir()
    (tasks / "102" / "stat").write_text(f"102 (worker) S 1 {process_group_id}\n")
    monkeypatch.setattr(vllm_server, "_LINUX_PROC_ROOT", str(proc_root))
    monkeypatch.setattr(vllm_server, "_HOST_PLATFORM", "linux")

    assert _linux_process_group_status(process_group_id) is _ProcessGroupStatus.HAS_LIVE_PROCESSES


# --- explicit start and readiness lifecycle ---


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_subprocess_environment_overrides_reach_vllm():
    cache, environment = _prepare_vllm_compilation_cache(
        model_name_or_path="fake-model",
        extra_cli_args=None,
        launcher=VllmLauncherWithEnvironment(
            FakeVllmLauncher("serve"),
            {
                "VLLM_HOST_IP": "10.0.0.2",
                "GLOO_SOCKET_IFNAME": "eth0",
            },
        ),
        mode=VllmCompilationCacheMode.CALLER_MANAGED,
    )
    try:
        assert environment["VLLM_HOST_IP"] == "10.0.0.2"
        assert environment["GLOO_SOCKET_IFNAME"] == "eth0"
    finally:
        cache.close()


_STREAMER_MEMORY_LIMIT_ENV = vllm_server._RUNAI_STREAMER_MEMORY_LIMIT_ENV_VAR
_LOAD_FORMAT_OPTION = vllm_server._VLLM_LOAD_FORMAT_OPTION
_LOADER_EXTRA_CONFIG_OPTION = vllm_server._VLLM_LOADER_EXTRA_CONFIG_OPTION
_RUNAI_STREAMER = vllm_server._RUNAI_STREAMER_LOAD_FORMAT
_DISTRIBUTED_LOADER_CONFIG = '{"distributed":true}'
_NON_DISTRIBUTED_LOADER_CONFIG = '{"distributed":false}'
_DISTRIBUTED_RUNAI_ARGS = (
    _LOAD_FORMAT_OPTION,
    _RUNAI_STREAMER,
    _LOADER_EXTRA_CONFIG_OPTION,
    _DISTRIBUTED_LOADER_CONFIG,
)
_FORK_STREAMER_LIMIT = str(16 << 30)
_CALLER_STREAMER_LIMIT = str(64 << 30)


def _prepared_environment(launcher, extra_cli_args: tuple[str, ...] = ()) -> dict[str, str]:
    cache, environment = _prepare_vllm_compilation_cache(
        model_name_or_path="fake-model",
        extra_cli_args=list(extra_cli_args),
        launcher=launcher,
        mode=VllmCompilationCacheMode.CALLER_MANAGED,
    )
    cache.close()
    return environment


@pytest.mark.parametrize(
    ("extra_cli_args", "expected_memory_limit"),
    [
        pytest.param(_DISTRIBUTED_RUNAI_ARGS, _FORK_STREAMER_LIMIT, id="distributed"),
        pytest.param(
            ("--load_format", "runai_streamer", "--model_loader_extra_config", '{"distributed": true}'),
            _FORK_STREAMER_LIMIT,
            id="underscore-spellings",
        ),
        pytest.param(
            ("--load-format=runai_streamer", '--model-loader-extra-config={"distributed":true}'),
            _FORK_STREAMER_LIMIT,
            id="equals-form",
        ),
        pytest.param(
            (_LOAD_FORMAT_OPTION, _RUNAI_STREAMER, _LOADER_EXTRA_CONFIG_OPTION, _NON_DISTRIBUTED_LOADER_CONFIG),
            None,
            id="non-distributed",
        ),
        pytest.param((_LOAD_FORMAT_OPTION, _RUNAI_STREAMER), None, id="non-distributed-default"),
        pytest.param(
            (_LOAD_FORMAT_OPTION, _RUNAI_STREAMER, _LOADER_EXTRA_CONFIG_OPTION, "not-json"),
            None,
            id="unreadable-loader-config",
        ),
        pytest.param(
            (_LOAD_FORMAT_OPTION, "runai_streamer_sharded", _LOADER_EXTRA_CONFIG_OPTION, _DISTRIBUTED_LOADER_CONFIG),
            None,
            id="sharded-load-format",
        ),
        pytest.param(
            (_LOAD_FORMAT_OPTION, "safetensors", _LOADER_EXTRA_CONFIG_OPTION, _DISTRIBUTED_LOADER_CONFIG),
            None,
            id="safetensors-load-format",
        ),
        pytest.param((_LOAD_FORMAT_OPTION, "auto"), None, id="auto-load-format"),
    ],
)
def test_fork_streamer_limit_applies_only_to_distributed_loading(
    monkeypatch: pytest.MonkeyPatch, extra_cli_args: tuple[str, ...], expected_memory_limit: str | None
) -> None:
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    monkeypatch.delenv(_STREAMER_MEMORY_LIMIT_ENV, raising=False)

    environment = _prepared_environment(IsolatedCudaVllm(source=VllmType.MARIN_FORK), extra_cli_args)

    assert environment.get(_STREAMER_MEMORY_LIMIT_ENV) == expected_memory_limit


def test_upstream_cuda_launcher_keeps_the_streamer_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    monkeypatch.delenv(_STREAMER_MEMORY_LIMIT_ENV, raising=False)

    environment = _prepared_environment(IsolatedCudaVllm(version="0.34.0"), _DISTRIBUTED_RUNAI_ARGS)

    assert _STREAMER_MEMORY_LIMIT_ENV not in environment


def test_ambient_streamer_memory_limit_wins_over_the_fork_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    monkeypatch.setenv(_STREAMER_MEMORY_LIMIT_ENV, _CALLER_STREAMER_LIMIT)

    environment = _prepared_environment(IsolatedCudaVllm(source=VllmType.MARIN_FORK), _DISTRIBUTED_RUNAI_ARGS)

    assert environment[_STREAMER_MEMORY_LIMIT_ENV] == _CALLER_STREAMER_LIMIT


def test_caller_streamer_memory_limit_wins_over_the_fork_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    monkeypatch.delenv(_STREAMER_MEMORY_LIMIT_ENV, raising=False)
    launcher = VllmLauncherWithEnvironment(
        IsolatedCudaVllm(source=VllmType.MARIN_FORK),
        {_STREAMER_MEMORY_LIMIT_ENV: _CALLER_STREAMER_LIMIT},
    )

    environment = _prepared_environment(launcher, _DISTRIBUTED_RUNAI_ARGS)

    assert environment[_STREAMER_MEMORY_LIMIT_ENV] == _CALLER_STREAMER_LIMIT


def _environment(
    launcher: FakeVllmLauncher,
    *,
    timeout_seconds: float = 30,
    extra_args: list[str] | None = None,
    log_forwarding: VllmLogForwarding = VllmLogForwarding.ALWAYS,
) -> VllmEnvironment:
    return VllmEnvironment(
        vllm_server.InferenceModelConfig(name="fake-model", path=None, engine_kwargs={}),
        port=_free_port(),
        timeout_seconds=timeout_seconds,
        extra_args=extra_args,
        launcher=launcher,
        compilation_cache_mode=VllmCompilationCacheMode.CALLER_MANAGED,
        wait_for_ready=False,
        log_forwarding=log_forwarding,
    )


def _wait_until_ready(environment: VllmEnvironment) -> None:
    environment.wait_until_ready(poll_interval_seconds=0.05)


@pytest.mark.parametrize(
    "args",
    [
        ["--enforce-eager"],
        ["--no-enforce-eager", "--enforce-eager"],
    ],
)
def test_eager_without_acknowledgement_fails_before_spawn(monkeypatch, args):
    monkeypatch.setattr(vllm_server.subprocess, "Popen", lambda *_args, **_kwargs: pytest.fail("vLLM spawned"))

    with pytest.raises(ValueError, match="--i-know-i-am-making-vllm-slow"):
        with _environment(FakeVllmLauncher("exit"), extra_args=args):
            pass


@pytest.mark.parametrize(
    ("args", "expected_eager"),
    [
        ([], False),
        (["--no-enforce-eager"], False),
        (["--enforce-eager", "--no-enforce-eager"], False),
        (["--enforce-eager", "--i-know-i-am-making-vllm-slow"], True),
        (["--no-enforce-eager", "--enforce-eager", "--i-know-i-am-making-vllm-slow"], True),
    ],
)
def test_eager_guard_preserves_vllm_args_and_warns_on_acknowledged_eager(tmp_path, caplog, args, expected_eager):
    argv_path = tmp_path / "argv.json"
    with _environment(FakeVllmLauncher("record-args", str(argv_path)), extra_args=args) as environment:
        _wait_until_ready(environment)
        argv = json.loads(argv_path.read_text())

    assert argv[argv.index("--port") + 2 :] == [arg for arg in args if arg != "--i-know-i-am-making-vllm-slow"]
    assert "--i-know-i-am-making-vllm-slow" not in argv
    assert (
        any(record.name == vllm_server.__name__ and record.levelno == logging.WARNING for record in caplog.records)
        is expected_eager
    )


@pytest.mark.parametrize("arg", ["--enforce_eager", "--enf", "--no-enf", "--enforce-eager=true"])
def test_eager_aliases_rejected_before_spawn(monkeypatch, arg):
    monkeypatch.setattr(vllm_server.subprocess, "Popen", lambda *_args, **_kwargs: pytest.fail("vLLM spawned"))

    with pytest.raises(ValueError, match="Use the exact"):
        with _environment(FakeVllmLauncher("exit"), extra_args=[arg]):
            pass


@pytest.mark.parametrize("args", [["--config", "vllm.yaml"], ["--config=vllm.yaml"]])
def test_vllm_config_file_rejected_before_spawn(monkeypatch, args):
    monkeypatch.setattr(vllm_server.subprocess, "Popen", lambda *_args, **_kwargs: pytest.fail("vLLM spawned"))
    with pytest.raises(ValueError, match="does not support --config"):
        with _environment(FakeVllmLauncher("exit"), extra_args=args):
            pass


def test_environment_starts_without_waiting_for_http_readiness(tmp_path):
    counter = tmp_path / "starts"
    environment = VllmEnvironment(
        vllm_server.InferenceModelConfig(name="fake-model", path=None, engine_kwargs={}),
        port=_free_port(),
        extra_args=["--headless"],
        launcher=FakeVllmLauncher("hang", str(counter)),
        compilation_cache_mode=VllmCompilationCacheMode.CALLER_MANAGED,
        wait_for_ready=False,
    )

    with environment:
        deadline = time.monotonic() + 5
        while not counter.exists():
            if time.monotonic() > deadline:
                raise AssertionError("headless child never started")
            time.sleep(0.01)
        assert environment.vllm_server is not None
        assert environment.vllm_server.process.poll() is None


def test_environment_rejects_a_clean_early_exit():
    environment = VllmEnvironment(
        vllm_server.InferenceModelConfig(name="fake-model", path=None, engine_kwargs={}),
        port=_free_port(),
        extra_args=["--headless"],
        launcher=FakeVllmLauncher("exit"),
        compilation_cache_mode=VllmCompilationCacheMode.CALLER_MANAGED,
        wait_for_ready=False,
    )

    with environment:
        assert environment.vllm_server is not None
        environment.vllm_server.process.wait(timeout=5)
        with pytest.raises(RuntimeError, match="exited unexpectedly with code 0"):
            environment.check_alive()


def test_serves_when_startup_succeeds():
    with _environment(FakeVllmLauncher("serve")) as environment:
        _wait_until_ready(environment)
        assert environment.model_id == "fake-model"


def test_native_launch_forwards_api_key_without_logging_it(tmp_path, caplog):
    api_key = "synthetic-native-api-key"
    argv_path = tmp_path / "native-argv.json"
    caplog.set_level(logging.INFO, logger="marin.inference.vllm_server")
    with _environment(FakeVllmLauncher("record-args", str(argv_path)), extra_args=["--api-key", api_key]) as environment:
        _wait_until_ready(environment)
    argv = json.loads(argv_path.read_text())
    assert argv[argv.index("--api-key") + 1] == api_key
    assert api_key not in caplog.text


@pytest.mark.parametrize(
    "error",
    [
        "Could not receive runai_response from libstreamer due to: File access error",
        "AWS_ERROR_HTTP_CHANNEL_THROUGHPUT_FAILURE",
    ],
)
def test_streamer_fault_fails_while_parent_is_still_running(tmp_path, error):
    counter = tmp_path / "starts"
    with pytest.raises(RuntimeError, match="Run:ai streamer read fault"):
        with _environment(FakeVllmLauncher("stuck-fault", str(counter), error)) as environment:
            _wait_until_ready(environment)
    assert counter.read_text() == "1"


def test_hang_times_out_after_one_start(tmp_path):
    counter = tmp_path / "starts"
    with pytest.raises(TimeoutError):
        with _environment(FakeVllmLauncher("hang", str(counter)), timeout_seconds=0.5) as environment:
            _wait_until_ready(environment)
    assert counter.read_text() == "1"


def test_log_pump_stop_forwarding_silences_subsequent_output_without_blocking(tmp_path, capsys):
    gate = tmp_path / "go"
    ready = tmp_path / "ready"
    script = (
        "import pathlib, sys\n"
        f"ready = pathlib.Path({str(ready)!r})\n"
        f"gate = pathlib.Path({str(gate)!r})\n"
        "print('STARTUP_READY_LINE', flush=True)\n"
        "ready.write_text('ok')\n"
        "while not gate.exists():\n"
        "    pass\n"
        "print('POST_READY_SECRET_PROMPT', flush=True)\n"
        "print('ERROR POST_READY_SECRET_ERR', file=sys.stderr, flush=True)\n"
        "for i in range(4000):\n"
        "    print('x' * 64)\n"
        "sys.stdout.flush()\n"
    )
    proc = _spawn(script)
    stdout_log = tmp_path / "stdout.log"
    stderr_log = tmp_path / "stderr.log"
    pump = _LogPump(proc, str(stdout_log), str(stderr_log))
    pump.start()
    try:
        deadline = time.monotonic() + 10.0
        while not ready.exists() or "STARTUP_READY_LINE" not in stdout_log.read_text():
            assert time.monotonic() < deadline, "timed out waiting for startup line"
        pump.stop_forwarding()
        gate.write_text("go")
        assert proc.wait(timeout=10) == 0
        pump.join(timeout=5)
    finally:
        pump.close()

    captured = capsys.readouterr()
    assert "STARTUP_READY_LINE" in captured.out
    assert "STARTUP_READY_LINE" in stdout_log.read_text()
    assert "POST_READY_SECRET_PROMPT" not in captured.out
    assert "POST_READY_SECRET_ERR" not in captured.err
    assert "POST_READY_SECRET_PROMPT" not in stdout_log.read_text()
    assert "POST_READY_SECRET_ERR" not in stderr_log.read_text()


def test_vllm_environment_startup_only_suppresses_post_ready_output(tmp_path, capsys):
    server_script = tmp_path / "stub_vllm.py"
    server_script.write_text(
        "import http.server, json, sys\n"
        "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
        "print('STUB_STARTUP_BANNER', flush=True)\n"
        "class H(http.server.BaseHTTPRequestHandler):\n"
        "    def log_message(self, *args): pass\n"
        "    def do_GET(self):\n"
        "        self.send_response(200)\n"
        "        self.send_header('Content-Type', 'application/json')\n"
        "        self.end_headers()\n"
        "        if self.path == '/v1/models':\n"
        "            self.wfile.write(json.dumps({'data': [{'id': 'fake-model'}]}).encode())\n"
        "        else:\n"
        "            self.wfile.write(b'ok')\n"
        "    def do_POST(self):\n"
        "        self.rfile.read(int(self.headers.get('Content-Length', 0)))\n"
        "        print('POST_READY_SECRET_PAYLOAD', flush=True)\n"
        "        self.send_response(200)\n"
        "        self.send_header('Content-Length', '2')\n"
        "        self.end_headers()\n"
        "        self.wfile.write(b'{}')\n"
        "http.server.HTTPServer(('127.0.0.1', port), H).serve_forever()\n"
    )

    class _StubLauncher:
        def command(self) -> list[str]:
            return [sys.executable, str(server_script)]

        def env(self) -> dict[str, str]:
            return {}

        def cache_identity(self) -> str:
            return "stub-vllm"

    with _environment(_StubLauncher(), log_forwarding=VllmLogForwarding.STARTUP_ONLY) as environment:
        _wait_until_ready(environment)
        log_dir = environment.vllm_server.log_dir if environment.vllm_server is not None else ""
        response = vllm_server.requests.post(f"{environment.server_url}/chat/completions", json={}, timeout=5)
        assert response.status_code == 200
        stdout_snapshot = _native_logs(log_dir)

    captured = capsys.readouterr()
    assert "STUB_STARTUP_BANNER" in captured.out
    assert "STUB_STARTUP_BANNER" in stdout_snapshot
    assert "POST_READY_SECRET_PAYLOAD" not in captured.out
    assert "POST_READY_SECRET_PAYLOAD" not in captured.err
    assert "POST_READY_SECRET_PAYLOAD" not in stdout_snapshot
