# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import contextlib
import logging
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from iris.actor.resolver import FixedResolver
from iris.cluster.client.job_info import JobInfo
from iris.cluster.types import JobName
from marin.inference import iris_vllm
from marin.inference.config import ServingGeometry
from marin.inference.vllm_cache import VllmCompilationCacheReference


def test_healthy_follower_outlives_rendezvous_deadline(monkeypatch):
    coordinator = iris_vllm.VllmCoordinatorActor("10.0.0.1")
    launch = iris_vllm.IrisVllmLaunch(
        task_index=1,
        num_tasks=2,
        extra_cli_args=(),
        host_ip="10.0.0.2",
        gloo_interface="eth0",
        coordinator_name="test",
        tensor_parallel_size=8,
        data_parallel_size=1,
    )
    clock = SimpleNamespace(now=0.0)

    def advance(seconds):
        clock.now += seconds
        if clock.now > 1800:
            coordinator.request_shutdown()

    monkeypatch.setattr(iris_vllm, "_coordinator_client", lambda _: coordinator)
    monkeypatch.setattr("time.monotonic", lambda: clock.now)
    monkeypatch.setattr("time.sleep", advance)
    iris_vllm.wait_for_iris_vllm_shutdown(launch, lambda: None)
    assert clock.now > 1800
    iris_vllm.notify_iris_vllm_stopped(launch)
    assert coordinator.followers_stopped((1,))


@pytest.mark.parametrize("shutdown", ["before-check", "during-check"])
def test_exited_follower_accepts_coordinated_shutdown(monkeypatch, shutdown):
    coordinator = iris_vllm.VllmCoordinatorActor("127.0.0.1")
    launch = iris_vllm.IrisGangCoordinator("vllm", task_index=1, num_tasks=2)
    monkeypatch.setattr(iris_vllm, "_coordinator_client", lambda _: coordinator)

    def check_alive():
        if shutdown == "during-check":
            coordinator.request_shutdown()
        raise RuntimeError("vLLM exited")

    if shutdown == "before-check":
        coordinator.request_shutdown()
    iris_vllm.wait_for_iris_vllm_shutdown(launch, check_alive)
    assert not coordinator.followers_stopped((1,))
    iris_vllm.notify_iris_vllm_stopped(launch)
    assert coordinator.followers_stopped((1,))


@pytest.mark.parametrize("unreachable", [False, True], ids=["no-request", "unreachable"])
def test_follower_propagates_exit_without_confirmed_shutdown(monkeypatch, unreachable):
    coordinator = iris_vllm.VllmCoordinatorActor("127.0.0.1")
    launch = iris_vllm.IrisGangCoordinator("vllm", task_index=1, num_tasks=2)
    monkeypatch.setattr(iris_vllm, "_coordinator_client", lambda _: coordinator)
    exited = RuntimeError("vLLM exited")

    def check_alive():
        raise exited

    def unavailable():
        raise ConnectError(Code.UNAVAILABLE, "coordinator unavailable")

    if unreachable:
        monkeypatch.setattr(coordinator, "state", unavailable)
    with pytest.raises(RuntimeError) as stopped:
        iris_vllm.wait_for_iris_vllm_shutdown(launch, check_alive)
    assert stopped.value is exited
    assert not coordinator.followers_stopped((1,))


def test_coordinator_tracks_follower_stop_acknowledgements():
    coordinator = iris_vllm.VllmCoordinatorActor("10.0.0.1")
    coordinator.follower_stopped(1)
    assert not coordinator.followers_stopped((1, 2))
    coordinator.follower_stopped(2)
    assert coordinator.followers_stopped((1, 2))


@pytest.mark.parametrize("start", [True, False], ids=["cache-miss", "cache-hit"])
def test_follower_uses_the_leaders_startup_decision(monkeypatch, start):
    coordinator = iris_vllm.VllmCoordinatorActor("10.0.0.1")
    leader = iris_vllm.IrisGangCoordinator("vllm", task_index=0, num_tasks=2)
    follower = replace(leader, task_index=1)
    monkeypatch.setattr(iris_vllm, "_coordinator_client", lambda _: coordinator)

    def publish_startup_decision(_delay):
        if start:
            iris_vllm.start_iris_vllm_followers(leader)
        else:
            with iris_vllm.iris_vllm_followers(leader):
                coordinator.follower_stopped(1)

    monkeypatch.setattr("time.sleep", publish_startup_decision)
    assert iris_vllm.wait_for_iris_vllm_start_decision(follower) is start


def test_leader_failure_leaves_follower_running_for_iris_retry(monkeypatch):
    coordinator = iris_vllm.VllmCoordinatorActor("10.0.0.1")
    coordinator.follower_stopped(1)
    launch = iris_vllm.IrisVllmLaunch(
        task_index=0,
        num_tasks=2,
        extra_cli_args=(),
        host_ip="10.0.0.1",
        gloo_interface="eth0",
        coordinator_name="test-coordinator",
        tensor_parallel_size=1,
        data_parallel_size=8,
    )
    monkeypatch.setattr(iris_vllm, "_coordinator_client", lambda _: coordinator)

    with pytest.raises(RuntimeError, match="leader failed"):
        with iris_vllm.iris_vllm_followers(launch):
            raise RuntimeError("leader failed")

    monkeypatch.setattr("time.sleep", lambda _: iris_vllm.start_iris_vllm_followers(launch))
    assert iris_vllm.wait_for_iris_vllm_start_decision(replace(launch, task_index=1))


@pytest.mark.parametrize(
    "code",
    [Code.UNAVAILABLE, Code.NOT_FOUND, Code.UNIMPLEMENTED, Code.DEADLINE_EXCEEDED],
)
def test_wait_until_retries_transient_actor_errors(monkeypatch, code):
    attempts = 0

    def transient_outage() -> bool:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConnectError(code, "coordinator unavailable")
        return True

    monkeypatch.setattr(iris_vllm, "_POLL_SECONDS", 0.001)
    iris_vllm._wait_until(transient_outage, error_message="did not recover")
    assert attempts == 2


def _cache_reference() -> VllmCompilationCacheReference:
    return VllmCompilationCacheReference(
        cache_key="0" * 64,
        remote_cache_dir="gs://bucket/cache",
        local_cache_dir="/tmp/cache",
        identity={"launcher": "tpu", "compile": {"model_name_or_path": "m", "extra_cli_args": []}},
    )


def test_cache_handshake_shares_restores_and_acknowledges(monkeypatch):
    coordinator = iris_vllm.VllmCoordinatorActor("10.0.0.1")
    leader = iris_vllm.IrisGangCoordinator("vllm", task_index=0, num_tasks=3)
    reference = _cache_reference()
    # Follower 2's restore misses (for example, an identity mismatch); it still acknowledges.
    restored_by_follower = {"follower-1": True, "follower-2": False}
    restore_calls = []

    def restore_reference(received):
        restore_calls.append(received)
        return SimpleNamespace(restored=restored_by_follower[threading.current_thread().name])

    monkeypatch.setattr(iris_vllm, "_coordinator_client", lambda _: coordinator)
    monkeypatch.setattr(iris_vllm, "_POLL_SECONDS", 0.001)
    monkeypatch.setattr(iris_vllm.VllmCompilationCache, "restore_reference", restore_reference)
    results = {}

    def follow(task_index):
        results[task_index] = iris_vllm.restore_iris_vllm_compilation_cache(
            replace(leader, task_index=task_index), lambda: None, maximum_poll_seconds=0.001
        )

    followers = [
        threading.Thread(target=follow, args=(task_index,), name=f"follower-{task_index}") for task_index in (1, 2)
    ]
    for follower in followers:
        follower.start()
    iris_vllm.share_iris_vllm_compilation_cache(leader, reference, timeout_seconds=30)

    # The leader returns only after every follower acknowledged its restore outcome.
    assert coordinator.compilation_cache_restores() == {1: True, 2: False}
    for follower in followers:
        follower.join(timeout=30)
    assert restore_calls == [reference, reference]
    assert {task_index: cache.restored for task_index, cache in results.items()} == {1: True, 2: False}


def test_follower_keeps_its_cache_when_the_acknowledgement_fails(monkeypatch, caplog):
    coordinator = iris_vllm.VllmCoordinatorActor("10.0.0.1")
    follower = iris_vllm.IrisGangCoordinator("vllm", task_index=1, num_tasks=2)
    coordinator.share_compilation_cache(_cache_reference().model_dump_json())
    closed = []
    restored_cache = SimpleNamespace(restored=True, close=lambda: closed.append(True))

    def failing_ack(task_index, restored):
        raise RuntimeError("controller unavailable")

    monkeypatch.setattr(coordinator, "compilation_cache_restored", failing_ack)
    monkeypatch.setattr(iris_vllm, "_coordinator_client", lambda _: coordinator)
    monkeypatch.setattr(iris_vllm, "_POLL_SECONDS", 0.001)
    monkeypatch.setattr(iris_vllm.VllmCompilationCache, "restore_reference", lambda _: restored_cache)

    with caplog.at_level(logging.WARNING, logger=iris_vllm.__name__):
        cache = iris_vllm.restore_iris_vllm_compilation_cache(follower, lambda: None, maximum_poll_seconds=0.001)

    # The leader treats acks as best effort, so the follower keeps serving with its cache.
    assert cache is restored_cache
    assert closed == []
    assert "failed to acknowledge" in caplog.text


def test_leader_proceeds_after_cache_restore_timeout(monkeypatch):
    coordinator = iris_vllm.VllmCoordinatorActor("10.0.0.1")
    leader = iris_vllm.IrisGangCoordinator("vllm", task_index=0, num_tasks=3)
    coordinator.compilation_cache_restored(1, True)
    elapsed = 0.0

    def advance(seconds):
        nonlocal elapsed
        elapsed += seconds

    monkeypatch.setattr(iris_vllm, "_coordinator_client", lambda _: coordinator)
    monkeypatch.setattr("time.monotonic", lambda: elapsed)
    monkeypatch.setattr("time.sleep", advance)
    timeout = 1.0

    iris_vllm.share_iris_vllm_compilation_cache(leader, _cache_reference(), timeout_seconds=timeout)

    assert elapsed == pytest.approx(timeout)


def test_unmanaged_leader_cache_makes_followers_skip_restore(monkeypatch):
    coordinator = iris_vllm.VllmCoordinatorActor("10.0.0.1")
    leader = iris_vllm.IrisGangCoordinator("vllm", task_index=0, num_tasks=2)
    monkeypatch.setattr(iris_vllm, "_coordinator_client", lambda _: coordinator)

    def unexpected_restore(_reference):
        raise AssertionError("follower must not restore without a leader reference")

    monkeypatch.setattr(iris_vllm.VllmCompilationCache, "restore_reference", unexpected_restore)
    # No follower acknowledges, so waiting for one would time out instead of returning.
    iris_vllm.share_iris_vllm_compilation_cache(leader, None, timeout_seconds=0.05)
    assert coordinator.compilation_cache() == (True, None)
    assert iris_vllm.restore_iris_vllm_compilation_cache(replace(leader, task_index=1), lambda: None) is None
    assert coordinator.compilation_cache_restores() == {}


def test_follower_skips_cache_restore_when_leader_stops_first(monkeypatch):
    coordinator = iris_vllm.VllmCoordinatorActor("10.0.0.1")
    coordinator.request_shutdown()
    follower = iris_vllm.IrisGangCoordinator("vllm", task_index=1, num_tasks=2)
    monkeypatch.setattr(iris_vllm, "_coordinator_client", lambda _: coordinator)
    assert iris_vllm.restore_iris_vllm_compilation_cache(follower, lambda: None) is None
    assert coordinator.compilation_cache_restores() == {}


def _cli_option(args: tuple[str, ...], option: str) -> str:
    return args[args.index(option) + 1]


def test_iris_vllm_launch_propagates_dynamic_rendezvous_ports_to_followers(monkeypatch):
    endpoints: dict[str, str] = {}

    class _MemoryRegistry:
        @contextlib.contextmanager
        def registered(self, name: str, address: str):
            endpoints[name] = address
            try:
                yield
            finally:
                endpoints.pop(name, None)

    ctx = SimpleNamespace(registry=_MemoryRegistry(), resolver=FixedResolver(endpoints))
    monkeypatch.setattr(iris_vllm, "iris_ctx", lambda: ctx)
    monkeypatch.setattr(iris_vllm, "_node_network", lambda job_info: (job_info.advertise_host, "lo"))

    geometry = ServingGeometry(
        tensor_parallel_size=1,
        data_parallel_size=8,
        pipeline_parallel_size=1,
        gpus_per_task=4,
    )
    leader_info = JobInfo(
        task_id=JobName.from_string("/user/gang-job").task(0),
        num_tasks=2,
        attempt_id=0,
        advertise_host="127.0.0.1",
    )
    follower_info = JobInfo(
        task_id=JobName.from_string("/user/gang-job").task(1),
        num_tasks=2,
        attempt_id=0,
        advertise_host="127.0.0.1",
    )

    monkeypatch.setattr(iris_vllm, "get_job_info", lambda: leader_info)
    with iris_vllm.iris_vllm_launch(geometry) as leader_launch:
        # Update FixedResolver backing map with the leader's registered ActorServer URL.
        ctx.resolver = FixedResolver(endpoints)
        monkeypatch.setattr(iris_vllm, "get_job_info", lambda: follower_info)
        with iris_vllm.iris_vllm_launch(geometry) as follower_launch:
            leader_master_port = int(_cli_option(leader_launch.extra_cli_args, "--master-port"))
            leader_dp_port = int(_cli_option(leader_launch.extra_cli_args, "--data-parallel-rpc-port"))
            follower_master_port = int(_cli_option(follower_launch.extra_cli_args, "--master-port"))
            follower_dp_port = int(_cli_option(follower_launch.extra_cli_args, "--data-parallel-rpc-port"))

            assert leader_master_port > 0
            assert leader_dp_port > 0
            assert leader_master_port != leader_dp_port
            assert (follower_master_port, follower_dp_port) == (leader_master_port, leader_dp_port)
            assert "--headless" not in leader_launch.extra_cli_args
            assert "--headless" in follower_launch.extra_cli_args
