# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the fray Iris backend.

Tests type conversions and handle serialization without requiring an Iris cluster.
Integration tests that need a running cluster are marked with @pytest.mark.iris.
"""

import logging
import pickle
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

import fray.iris_backend as iris_backend
import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from fray.iris_backend import (
    FrayIrisClient,
    IrisActorHandle,
    IrisJobHandle,
    convert_constraints,
    resolve_coscheduling,
    wrap_multiprocess,
)
from fray.types import (
    ANY_REGION,
    ActorConfig,
    Entrypoint,
    GpuConfig,
    JobRequest,
    JobStatus,
    ResourceConfig,
    TpuConfig,
)
from iris.client.client import IrisClient, IrisContext, iris_ctx_scope
from iris.cluster.constraints import ConstraintOp
from iris.cluster.types import MAX_JOB_DESCRIPTION_CHARS, JobName, ResourceSpec, gpu_device
from iris.cluster.types import Entrypoint as IrisEntrypoint
from iris.resources.state import JobState as IrisJobState
from iris.rpc import job_pb2
from rigging.timing import Duration


class TestConvertConstraints:
    def test_preemptible_true_produces_no_constraints(self):
        resources = ResourceConfig(preemptible=True)
        constraints = convert_constraints(resources)
        assert constraints == []

    def test_preemptible_false_adds_constraint(self):
        resources = ResourceConfig(preemptible=False)
        constraints = convert_constraints(resources)
        assert len(constraints) == 1
        c = constraints[0]
        assert c.key == "preemptible"
        assert c.values[0].value == "false"

    def test_single_region_produces_eq_constraint(self):
        resources = ResourceConfig(regions=["us-central1"])
        constraints = convert_constraints(resources)
        region_constraints = [c for c in constraints if c.key == "region"]
        assert len(region_constraints) == 1
        c = region_constraints[0]

        assert c.op == ConstraintOp.EQ
        assert c.values[0].value == "us-central1"

    def test_multiple_regions_produce_in_constraint(self):
        resources = ResourceConfig(regions=["us-central1", "us-central2"])
        constraints = convert_constraints(resources)
        region_constraints = [c for c in constraints if c.key == "region"]
        assert len(region_constraints) == 1
        c = region_constraints[0]

        assert c.op == ConstraintOp.IN
        assert tuple(v.value for v in c.values) == ("us-central1", "us-central2")

    def test_regions_unset_produces_no_region_constraint(self):
        """UNSET (regions=None, the default) emits no region constraint — the child
        inherits the parent's region at submit time."""
        resources = ResourceConfig(regions=None)
        constraints = convert_constraints(resources)
        assert [c for c in constraints if c.key == "region"] == []

    def test_any_region_produces_single_exists_constraint(self):
        """ANY ([ANY_REGION]) emits exactly one region-EXISTS marker."""
        resources = ResourceConfig(regions=[ANY_REGION])
        constraints = convert_constraints(resources)
        region_constraints = [c for c in constraints if c.key == "region"]
        assert len(region_constraints) == 1
        assert region_constraints[0].op == ConstraintOp.EXISTS
        assert region_constraints[0].values == ()

    def test_any_region_mixed_with_specific_region_raises(self):
        """ANY_REGION alongside a concrete region is contradictory and rejected."""
        resources = ResourceConfig(regions=[ANY_REGION, "us-central1"])
        with pytest.raises(ValueError, match="ANY_REGION cannot be combined"):
            convert_constraints(resources)

    def test_zone_produces_eq_constraint(self):
        resources = ResourceConfig(zone="us-east1-d")
        constraints = convert_constraints(resources)
        zone_constraints = [c for c in constraints if c.key == "zone"]
        assert len(zone_constraints) == 1
        c = zone_constraints[0]

        assert c.op == ConstraintOp.EQ
        assert c.values[0].value == "us-east1-d"

    def test_target_cluster_produces_eq_constraint(self):
        constraints = convert_constraints(ResourceConfig(target_cluster="cw-us-east-02a"))
        cluster_constraints = [constraint for constraint in constraints if constraint.key == "cluster"]
        assert len(cluster_constraints) == 1
        assert cluster_constraints[0].op == ConstraintOp.EQ
        assert cluster_constraints[0].values[0].value == "cw-us-east-02a"


class TestConvertConstraintsDeviceAlternatives:
    def test_no_alternatives_produces_no_device_constraint(self):
        resources = ResourceConfig.with_tpu("v5p-8")
        constraints = convert_constraints(resources)
        device_constraints = [c for c in constraints if c.key == "device-variant"]
        assert device_constraints == []

    def test_alternatives_produce_in_constraint(self):
        resources = ResourceConfig.with_tpu(["v4-8", "v5p-8"])
        constraints = convert_constraints(resources)
        device_constraints = [c for c in constraints if c.key == "device-variant"]
        assert len(device_constraints) == 1
        c = device_constraints[0]

        assert c.op == ConstraintOp.IN
        assert {v.value for v in c.values} == {"v4-8", "v5p-8"}


def test_unpickled_actor_handle_reresolves_endpoint_in_receiver_context(monkeypatch):
    """A pickled handle carries only its endpoint name; the receiver resolves it through its own Iris context."""
    resolved_names = []

    def actor_client(actor_resolver, endpoint_name):
        resolved_names.append(actor_resolver.resolve(endpoint_name).name)
        return SimpleNamespace(ping=lambda: "pong")

    monkeypatch.setattr(iris_backend, "ActorClient", actor_client)

    sender_lookups = []
    sender_resolver = SimpleNamespace(resolve=lambda name: sender_lookups.append(name) or SimpleNamespace(name=name))
    handle = IrisActorHandle("my-actor", resolver=sender_resolver)
    assert handle.ping() == "pong"

    restored = pickle.loads(pickle.dumps(handle))
    receiver_lookups = []
    receiver_cluster = SimpleNamespace(list_endpoint_instances=lambda name: receiver_lookups.append(name) or [])
    receiver_ctx = IrisContext(
        job_id=JobName.from_string("/user/receiver"),
        client=cast(IrisClient, SimpleNamespace(_cluster_client=receiver_cluster)),
    )
    with iris_ctx_scope(receiver_ctx):
        assert restored.ping() == "pong"

    assert resolved_names == ["my-actor", "my-actor"]
    assert sender_lookups == ["my-actor"]
    assert receiver_lookups == [f"{receiver_ctx.namespace}/my-actor"]


def test_actor_group_created_by_driver_uses_creating_client(monkeypatch):
    fake_iris = MagicMock()
    fake_iris.submit.return_value = MagicMock(job_id="/user/job")
    fake_iris.list_endpoints.return_value = [SimpleNamespace(name="/user/job/dummy-0")]
    resolver = MagicMock()
    fake_iris.resolver_for_job.return_value = resolver
    fake_actor = MagicMock()
    fake_actor.ping.return_value = "pong"
    actor_clients = []

    def actor_client(actor_resolver, endpoint_name):
        actor_clients.append((actor_resolver, endpoint_name))
        return fake_actor

    monkeypatch.setattr(iris_backend, "ActorClient", actor_client)

    client = FrayIrisClient.from_iris_client(fake_iris)
    group = client.create_actor_group(object, name="dummy", count=1)
    handle = group.wait_ready(count=1, timeout=0)[0]

    assert handle.ping() == "pong"
    assert actor_clients == [(resolver, "/user/job/dummy-0")]
    group.discover_new()
    fake_iris.resolver_for_job.assert_called_once_with("/user/job")


def test_iris_job_handle_returns_a_globally_bounded_tail():
    job = MagicMock()
    job.job_id = "/user/job"
    job.logs.return_value = [
        MagicMock(data="task-0 earlier\n"),
        MagicMock(data="task-1 latest\n"),
    ]

    lines = IrisJobHandle(job).logs(max_lines=2)

    assert lines == ("task-0 earlier", "task-1 latest")
    job.logs.assert_called_once_with(max_lines=2, tail=True)


def test_iris_job_handle_reports_killed_job_as_stopped():
    job = MagicMock()
    job.state_only.return_value = IrisJobState.KILLED

    assert IrisJobHandle(job).status() is JobStatus.STOPPED


def test_actor_startup_after_task_termination_stops_server_without_error(monkeypatch, caplog):
    def reject_registration(_name, _address):
        raise ConnectError(
            Code.FAILED_PRECONDITION,
            "Task /user/job/0 is already terminal; endpoint not registered",
        )

    stopped = []
    server = SimpleNamespace(
        register=lambda _name, _instance: None,
        serve_background=lambda: 1234,
        stop=lambda: stopped.append(True),
    )
    registry = SimpleNamespace(register=reject_registration)
    ctx = SimpleNamespace(job_id=JobName.from_wire("/user/job"), registry=registry, get_port=lambda _name: 1234)
    job_info = SimpleNamespace(task_index=0, advertise_host="worker")

    monkeypatch.setattr(iris_backend, "ActorServer", lambda **_kwargs: server)
    monkeypatch.setattr(iris_backend, "iris_ctx", lambda: ctx)
    monkeypatch.setattr(iris_backend, "get_job_info", lambda: job_info)

    iris_backend._host_actor(object, (), {}, "actor", 17)

    assert stopped
    assert any(record.levelno == logging.ERROR for record in caplog.records)


class TestResourceConfigScale:
    def test_scale_with_uniform_factor_scales_all_dimensions(self):
        scaled = ResourceConfig(cpu=1, ram="4g", disk="2g").scale(2)
        assert scaled.cpu == 2
        assert scaled.ram == "8g"
        assert scaled.disk == "4g"

    def test_scale_with_fractional_factor_scales_all_dimensions_down(self):
        scaled = ResourceConfig(cpu=2, ram="8g", disk="4g").scale(0.5)
        assert scaled.cpu == 1
        assert scaled.ram == "4g"
        assert scaled.disk == "2g"

    def test_scale_with_individual_factors_scales_specified_dimensions(self):
        base = ResourceConfig(cpu=1, ram="4g", disk="2g")
        scaled = base.scale(cpu=3, ram=3, disk=2.5)
        assert scaled.cpu == 3
        assert scaled.ram == "12g"
        assert scaled.disk == "5g"

    def test_scale_with_omitted_kwargs_leaves_unspecified_dimensions_unchanged(self):
        scaled = ResourceConfig(cpu=1, ram="10g", disk="2g").scale(cpu=2, ram=2.4)
        assert scaled.cpu == 2
        assert scaled.ram == "24g"
        assert scaled.disk == "2g"

    def test_scale_with_factor_preserves_non_size_fields(self):
        base = ResourceConfig(cpu=1, ram="4g", disk="2g", preemptible=False, image="custom")
        scaled = base.scale(2)
        assert scaled.preemptible is False
        assert scaled.image == "custom"

    def test_scale_with_mixed_factor_and_kwargs_raises_value_error(self):
        with pytest.raises(ValueError, match="either a single factor"):
            ResourceConfig(cpu=1, ram="4g").scale(2, cpu=3)


def _recording_iris_client() -> tuple[FrayIrisClient, MagicMock]:
    fake_iris = MagicMock()
    fake_iris.submit.return_value = MagicMock(job_id="/user/job")
    return FrayIrisClient.from_iris_client(fake_iris), fake_iris


def _noop() -> None:
    return None


class _DummyActor:
    pass


def test_a_job_request_without_tracking_fields_sends_no_tags():
    client, fake_iris = _recording_iris_client()
    client.submit(JobRequest(name="job", entrypoint=Entrypoint.from_callable(_noop)))
    client.create_actor_group(_DummyActor, name="group", count=1)
    assert [call.kwargs["tags"] for call in fake_iris.submit.call_args_list] == [None, None]


def test_tracking_fields_reach_iris_as_job_tags_with_the_issue_as_its_lowercase_url():
    client, fake_iris = _recording_iris_client()
    client.submit(
        JobRequest(
            name="job",
            entrypoint=Entrypoint.from_callable(_noop),
            tracking_category="inference",
            tracking_gh_issue="Marin-Community/marin#7",
            tracking_description="Made-up serving note.",
        )
    )
    client.create_actor_group(
        _DummyActor, name="group", count=1, actor_config=ActorConfig(tracking_category="data-processing")
    )
    assert [call.kwargs["tags"] for call in fake_iris.submit.call_args_list] == [
        job_pb2.JobTags(
            category=job_pb2.JOB_CATEGORY_INFERENCE,
            gh_issue="https://github.com/marin-community/marin/issues/7",
            description="Made-up serving note.",
        ),
        job_pb2.JobTags(category=job_pb2.JOB_CATEGORY_DATA_PROCESSING),
    ]


@pytest.mark.parametrize(
    "fields",
    [
        {"tracking_category": "post-training"},
        {"tracking_gh_issue": "#7"},
        {"tracking_description": "x" * (MAX_JOB_DESCRIPTION_CHARS + 1)},
    ],
    ids=["category", "issue", "description"],
)
def test_an_invalid_tracking_value_fails_at_submit(fields):
    client, fake_iris = _recording_iris_client()
    with pytest.raises(ValueError):
        client.submit(JobRequest(name="job", entrypoint=Entrypoint.from_callable(_noop), **fields))
    fake_iris.submit.assert_not_called()


class TestImagePlumbing:
    def test_create_actor_group_passes_task_image_to_iris(self):
        """resources.image must reach the underlying iris.submit() call as task_image."""
        fake_iris = MagicMock()
        fake_iris.submit.return_value = MagicMock(job_id="job-123")
        client = FrayIrisClient.from_iris_client(fake_iris)

        class _DummyActor:
            pass

        client.create_actor_group(
            _DummyActor,
            name="dummy",
            count=2,
            resources=ResourceConfig(cpu=2, ram="4g", image="custom/swetrace:dev"),
        )

        kwargs = fake_iris.submit.call_args.kwargs
        assert kwargs["task_image"] == "custom/swetrace:dev"
        assert kwargs["replicas"] == 2

    def test_create_actor_group_passes_the_container_profile_to_iris(self):
        fake_iris = MagicMock()
        fake_iris.submit.return_value = MagicMock(job_id="job-123")
        client = FrayIrisClient.from_iris_client(fake_iris)

        class _DummyActor:
            pass

        client.create_actor_group(
            _DummyActor,
            name="dummy",
            count=1,
            resources=ResourceConfig(cpu=2, ram="4g", container_profile="CONTAINER_PROFILE_PRIVILEGED"),
        )
        assert fake_iris.submit.call_args.kwargs["container_profile"] == job_pb2.CONTAINER_PROFILE_PRIVILEGED

    def test_create_actor_group_default_image_is_none(self):
        """When ResourceConfig.image is unset, task_image flows through as None."""
        fake_iris = MagicMock()
        fake_iris.submit.return_value = MagicMock(job_id="job-123")
        client = FrayIrisClient.from_iris_client(fake_iris)

        class _DummyActor:
            pass

        client.create_actor_group(_DummyActor, name="dummy", count=1)

        kwargs = fake_iris.submit.call_args.kwargs
        assert kwargs["task_image"] is None

    def test_submit_job_passes_request_options_to_iris(self):
        """Top-level job options reach iris.submit()."""
        fake_iris = MagicMock()
        fake_iris.submit.return_value = MagicMock(job_id="job-456")
        client = FrayIrisClient.from_iris_client(fake_iris)

        def _noop():
            return None

        request = JobRequest(
            name="test-job",
            ports=("ray-gcs", "ray-client"),
            entrypoint=Entrypoint.from_callable(_noop),
            resources=ResourceConfig(cpu=1, ram="2g", image="custom/swetrace:dev"),
            timeout=Duration.from_minutes(30),
            termination_grace=Duration.from_seconds(60),
        )
        client.submit(request)

        kwargs = fake_iris.submit.call_args.kwargs
        assert kwargs["task_image"] == "custom/swetrace:dev"
        assert kwargs["timeout"] == Duration.from_minutes(30)
        assert kwargs["termination_grace"] == Duration.from_seconds(60)
        assert kwargs["ports"] == ["ray-gcs", "ray-client"]


class TestActorGroupEnvironment:
    """Verify create_actor_group passes device-appropriate env vars to Iris."""

    def test_tpu_actor_gets_tpu_env_vars(self):
        """TPU actors must receive JAX_PLATFORMS='' and LIBTPU_INIT_ARGS from device defaults."""
        fake_iris = MagicMock()
        fake_iris.submit.return_value = MagicMock(job_id="job-tpu")
        client = FrayIrisClient.from_iris_client(fake_iris)

        class _DummyActor:
            pass

        resources = ResourceConfig.with_tpu("v5p-8")
        client.create_actor_group(_DummyActor, name="tpu-actor", count=1, resources=resources)

        kwargs = fake_iris.submit.call_args.kwargs
        env = kwargs["environment"]
        assert env is not None
        assert env.env_vars["JAX_PLATFORMS"] == ""
        assert "LIBTPU_INIT_ARGS" in env.env_vars

    def test_cpu_actor_gets_cpu_env_vars(self):
        """CPU actors must receive JAX_PLATFORMS=cpu."""
        fake_iris = MagicMock()
        fake_iris.submit.return_value = MagicMock(job_id="job-cpu")
        client = FrayIrisClient.from_iris_client(fake_iris)

        class _DummyActor:
            pass

        resources = ResourceConfig(cpu=2, ram="4g")
        client.create_actor_group(_DummyActor, name="cpu-actor", count=1, resources=resources)

        kwargs = fake_iris.submit.call_args.kwargs
        env = kwargs["environment"]
        assert env is not None
        assert env.env_vars["JAX_PLATFORMS"] == "cpu"

    def test_gpu_actor_gets_gpu_env_vars(self):
        """GPU actors must receive JAX_PLATFORMS='' from GpuConfig defaults."""
        fake_iris = MagicMock()
        fake_iris.submit.return_value = MagicMock(job_id="job-gpu")
        client = FrayIrisClient.from_iris_client(fake_iris)

        class _DummyActor:
            pass

        resources = ResourceConfig.with_gpu("a100-80g")
        client.create_actor_group(_DummyActor, name="gpu-actor", count=1, resources=resources)

        kwargs = fake_iris.submit.call_args.kwargs
        env = kwargs["environment"]
        assert env is not None
        assert env.env_vars["JAX_PLATFORMS"] == ""


def test_create_gpu_actor_group_uses_leafgroup_topology():
    fake_iris = MagicMock()
    fake_iris.submit.return_value = MagicMock(job_id="job-gpu")
    client = FrayIrisClient.from_iris_client(fake_iris)

    class _DummyActor:
        pass

    resources = ResourceConfig.with_gpu("GB200", count=4)
    client.create_actor_group(_DummyActor, name="gpu-actors", count=32, resources=resources)

    coscheduling = fake_iris.submit.call_args.kwargs["coscheduling"]
    assert coscheduling.group_by == "leafgroup"


class TestWithTpuFlexible:
    def test_single_type_returns_standard_config(self):
        rc = ResourceConfig.with_tpu(["v5p-8"])
        assert isinstance(rc.device, TpuConfig)
        assert rc.device.variant == "v5p-8"
        assert rc.device_alternatives is None

    def test_multiple_types_sets_alternatives(self):
        rc = ResourceConfig.with_tpu(["v4-8", "v5p-8"])
        assert rc.device.variant == "v4-8"
        assert rc.device_alternatives == ["v5p-8"]
        assert rc.replicas == 1  # both v4-8 and v5p-8 have vm_count=1

    def test_mismatched_vm_count_raises(self):
        with pytest.raises(ValueError, match="vm_count and chips_per_vm"):
            ResourceConfig.with_tpu(["v4-8", "v4-16"])

    def test_mismatched_chips_per_vm_raises(self):
        # v6e-4 and v6e-8 both have vm_count=1 but 4 vs 8 chips per VM;
        # the single VM of a v6e-8 is indivisible so these must not mix.
        with pytest.raises(ValueError, match="vm_count and chips_per_vm"):
            ResourceConfig.with_tpu(["v6e-4", "v6e-8"])

    def test_same_chips_per_vm_different_generations_ok(self):
        # v4-8 and v5p-8 both have vm_count=1 and chips_per_vm=4.
        rc = ResourceConfig.with_tpu(["v4-8", "v5p-8"])
        assert rc.device.variant == "v4-8"
        assert rc.device_alternatives == ["v5p-8"]

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="non-empty"):
            ResourceConfig.with_tpu([])

    def test_slice_count_multiplies_replicas(self):
        rc = ResourceConfig.with_tpu(["v5p-16", "v4-16"], slice_count=2)
        # v5p-16 has vm_count=2, so replicas = 2 * 2 = 4
        assert rc.replicas == 4


@pytest.mark.parametrize(
    ("variant", "count", "replicas", "group_by"),
    [
        ("H100", 8, 2, "leafgroup"),
        ("GB200", 4, 16, "nvlink.domain"),
        ("GB200", 4, 32, "nvlink.domain.sliced"),
        ("GB200", 4, 64, "nvlink.domain.sliced"),
    ],
)
def test_resolve_coscheduling_gpu_multinode_uses_variant_topology(variant, count, replicas, group_by):
    resources = ResourceConfig(device=GpuConfig(variant=variant, count=count))
    cosched = resolve_coscheduling(resources, replicas=replicas)
    assert cosched is not None
    assert cosched.group_by == group_by


@pytest.mark.parametrize(
    ("count", "replicas"),
    [
        (1, 32),
        (4, 17),
    ],
)
def test_resolve_coscheduling_gpu_multirack_rejects_unplaceable_gang(count, replicas):
    resources = ResourceConfig(device=GpuConfig(variant="GB200", count=count))
    with pytest.raises(ValueError):
        resolve_coscheduling(resources, replicas=replicas)


def test_resolve_coscheduling_gpu_allows_compatible_alternative_topologies():
    resources = ResourceConfig(
        device=GpuConfig(variant="GB200", count=4),
        device_alternatives=["GB300"],
    )

    cosched = resolve_coscheduling(resources, replicas=32)

    assert cosched is not None
    assert cosched.group_by == "nvlink.domain.sliced"


def test_resolve_coscheduling_gpu_rejects_incompatible_alternative_topologies():
    resources = ResourceConfig(
        device=GpuConfig(variant="GB200", count=4),
        device_alternatives=["H100"],
    )

    with pytest.raises(ValueError, match=r"GB200=nvlink\.domain\.sliced, H100=leafgroup"):
        resolve_coscheduling(resources, replicas=32)


def test_resolve_coscheduling_tpu_multinode_uses_tpu_name():
    resources = ResourceConfig(device=TpuConfig(variant="v5litepod-16"))
    cosched = resolve_coscheduling(resources, replicas=4)
    assert cosched is not None
    assert cosched.group_by == "tpu-name"


def test_resolve_coscheduling_single_replica_is_none():
    assert resolve_coscheduling(ResourceConfig(device=GpuConfig(variant="H100", count=8)), replicas=1) is None
    assert resolve_coscheduling(ResourceConfig(), replicas=4) is None


def _gpu_resources(count: int) -> ResourceSpec:
    return ResourceSpec(cpu=4, memory="8GB", disk="16GB", device=gpu_device("H100", count))


def test_wrap_multiprocess_one_process_per_gpu() -> None:
    # fray composes the multigpu supervisor into the command; iris runs it verbatim.
    wrapped = wrap_multiprocess(
        IrisEntrypoint.from_command("python", "train.py", "--steps", "10"), _gpu_resources(8), processes_per_task=8
    )
    assert wrapped.command == [
        "python",
        "-m",
        "iris.jax.multigpu_main",
        "--nproc",
        "8",
        "--devices-per-proc",
        "1",
        "--",
        "python",
        "train.py",
        "--steps",
        "10",
    ]


def test_wrap_multiprocess_groups_devices_when_fewer_processes() -> None:
    wrapped = wrap_multiprocess(
        IrisEntrypoint.from_command("python", "train.py"), _gpu_resources(8), processes_per_task=4
    )
    assert wrapped.command[:8] == [
        "python",
        "-m",
        "iris.jax.multigpu_main",
        "--nproc",
        "4",
        "--devices-per-proc",
        "2",
        "--",
    ]


def test_wrap_nsys_is_a_noop_without_the_environment_variable(monkeypatch):
    monkeypatch.delenv(iris_backend.NSYS_TASKS_ENV, raising=False)
    entrypoint = IrisEntrypoint(command=["bash", "-c", "exec $IRIS_PYTHON -u run.py"])

    assert iris_backend.wrap_nsys(entrypoint).command == entrypoint.command


def test_wrap_nsys_composes_the_hook_into_a_shell_entrypoint(monkeypatch):
    monkeypatch.setenv(iris_backend.NSYS_TASKS_ENV, "first")
    entrypoint = IrisEntrypoint(
        command=["bash", "-c", "exec $IRIS_PYTHON -u run.py"],
        workdir_files={"run.py": b"print(1)"},
    )

    wrapped = iris_backend.wrap_nsys(entrypoint)

    assert wrapped.command == [
        "bash",
        "-c",
        "exec $IRIS_PYTHON -m iris.hooks.nsys_main --tasks first -- $IRIS_PYTHON -u run.py",
    ]
    assert wrapped.workdir_files == entrypoint.workdir_files


def test_wrap_nsys_composes_the_hook_into_a_binary_entrypoint(monkeypatch):
    monkeypatch.setenv(iris_backend.NSYS_TASKS_ENV, "0,3")
    entrypoint = IrisEntrypoint(command=["python", "train.py", "--steps", "5"])

    wrapped = iris_backend.wrap_nsys(entrypoint)

    assert wrapped.command == [
        "$IRIS_PYTHON",
        "-m",
        "iris.hooks.nsys_main",
        "--tasks",
        "0,3",
        "--",
        "python",
        "train.py",
        "--steps",
        "5",
    ]
