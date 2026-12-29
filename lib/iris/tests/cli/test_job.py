# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for Iris Job submission and operator commands."""

import pytest
from click.testing import CliRunner
from iris.cli.job import (
    build_job_constraints,
    build_resources,
    cancel,
    complete,
    describe,
    run,
    wait,
)
from iris.client.client import IrisClient
from iris.cluster.client.bundle import collect_workspace_files
from iris.cluster.config import AuthConfig, IrisClusterConfig, ScaleGroupConfig, WorkerSettings
from iris.cluster.constraints import (
    CLUSTER_CONSTRAINT_KEY,
    Constraint,
    ConstraintOp,
    WellKnownAttribute,
    infer_preemptible_constraint,
    preemptible_constraint,
    region_constraint,
)
from iris.cluster.secrets import IRIS_ENABLE_INSECURE_SECRET_ENV
from iris.cluster.types import MAX_JOB_DESCRIPTION_CHARS, JobName
from iris.rpc import job_pb2 as _job_pb2
from iris.rpc.controller_connect import ControllerServiceClientSync
from rigging.secrets import SecretBehavior
from rigging.timing import Duration


def _make_config_with_zones(zones: list[str]) -> IrisClusterConfig:
    """Build a minimal IrisClusterConfig with scale groups for the given zones."""
    scale_groups: dict[str, ScaleGroupConfig] = {}
    for zone in zones:
        region = zone.rsplit("-", 1)[0]
        scale_groups[f"sg-{zone}"] = ScaleGroupConfig(worker=WorkerSettings(attributes={"zone": zone, "region": region}))
    return IrisClusterConfig(scale_groups=scale_groups)


def _run_cli(args: list[str], *, config: IrisClusterConfig | None = None):
    return CliRunner().invoke(
        run,
        [*args, "--no-wait", "--", "echo", "ok"],
        obj={"controller_url": "http://controller.test", "config": config, "credentials": None},
    )


def test_job_run_rejects_deprecated_gvisor_choice():
    result = _run_cli(["--container-profile", "CONTAINER_PROFILE_GVISOR"])
    assert result.exit_code == 2
    assert "Invalid value for '--container-profile'" in result.output
    assert "container_profile_sandbox" in result.output


def test_job_run_resolves_secret_reference_and_isolation(recorded_job_submissions, monkeypatch):
    value = "private-application-value"
    monkeypatch.setenv("APPLICATION_CREDENTIAL", value)
    monkeypatch.setenv(IRIS_ENABLE_INSECURE_SECRET_ENV, "1")
    result = _run_cli(["--secret-behavior", "isolate", "--secret", "arbitrary", "env:APPLICATION_CREDENTIAL"])
    assert result.exit_code == 0, result.output
    environment = recorded_job_submissions[0]["environment"]
    assert environment.secrets == {"arbitrary": value}
    assert environment.secret_behavior == SecretBehavior.ISOLATE
    assert "arbitrary" not in environment.env_vars
    assert value not in result.output


def test_job_run_gates_legacy_secret_behind_opt_in_env(recorded_job_submissions, monkeypatch):
    value = "never-leak-legacy-secret"
    monkeypatch.setenv("APPLICATION_CREDENTIAL", value)
    monkeypatch.delenv(IRIS_ENABLE_INSECURE_SECRET_ENV, raising=False)

    blocked = _run_cli(["--secret", "arbitrary", "env:APPLICATION_CREDENTIAL"])
    assert blocked.exit_code != 0
    assert recorded_job_submissions == []
    assert IRIS_ENABLE_INSECURE_SECRET_ENV in blocked.output
    assert value not in blocked.output

    # Passing -e IRIS_ENABLE_INSECURE_SECRET 1 on the job does not unlock the submit-time guard.
    via_env_flag = _run_cli(
        ["-e", IRIS_ENABLE_INSECURE_SECRET_ENV, "1", "--secret", "arbitrary", "env:APPLICATION_CREDENTIAL"]
    )
    assert via_env_flag.exit_code != 0
    assert recorded_job_submissions == []


def test_job_run_formats_ambient_insecure_secret_error_as_click_exception(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path))
    monkeypatch.setenv("HF_TOKEN", "hf_ambient_should_not_leak")
    monkeypatch.delenv(IRIS_ENABLE_INSECURE_SECRET_ENV, raising=False)

    result = CliRunner().invoke(
        run,
        ["--no-wait", "--", "echo", "ok"],
        obj={"controller_url": "http://controller.test", "config": None, "cluster_name": "marin", "credentials": None},
    )
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "--cluster=marin" in result.output
    assert IRIS_ENABLE_INSECURE_SECRET_ENV in result.output
    assert "hf_ambient_should_not_leak" not in result.output


def test_job_run_secret_refs_are_explicit_opt_in(recorded_job_submissions):
    config = IrisClusterConfig(auth=AuthConfig(openbao_api_addr="https://openbao.oa.dev"))

    result = _run_cli([], config=config)
    assert result.exit_code == 0, result.output
    assert recorded_job_submissions[0]["environment"].secret_refs == ()

    explicit = _run_cli(
        [
            "--secret-ref",
            "secret/tasks/users/me/hf",
            "--secret-ref",
            "secret/tasks/teams/research/wandb",
        ],
        config=config,
    )
    assert explicit.exit_code == 0, explicit.output
    env = recorded_job_submissions[1]["environment"]
    assert env.secret_refs == ("secret/tasks/users/me/hf", "secret/tasks/teams/research/wandb")


@pytest.mark.parametrize(
    ("args", "remedy"),
    [
        (["--secret-behavior", "isolate", "-e", "SERVICE_API_KEY", "example-key"], "--secret"),
        ([], "fine-grained"),
    ],
    ids=["explicit-env", "inherited-classic-pat"],
)
def test_job_run_rejects_credentials_before_launch_rpc(tmp_path, monkeypatch, args, remedy):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path))
    monkeypatch.setenv(IRIS_ENABLE_INSECURE_SECRET_ENV, "1")
    (tmp_path / "DEPLOY").write_text("ghp_" + "a" * 36)

    def unexpected_launch(*args, **kwargs):
        pytest.fail("The client sent a prohibited credential to the controller")

    monkeypatch.setattr(ControllerServiceClientSync, "launch_job", unexpected_launch)
    result = _run_cli(args)
    assert isinstance(result.exception, ValueError)
    assert remedy in str(result.exception)


def test_job_run_sends_tags_only_when_given(recorded_job_submissions):
    issue = "https://github.com/marin-community/marin/issues/1"
    assert _run_cli(["--tracking-category", "data-processing"]).exit_code == 0
    assert _run_cli(["--tracking-gh-issue", issue]).exit_code == 0
    assert _run_cli(["--description", "made-up description"]).exit_code == 0
    assert _run_cli([]).exit_code == 0
    assert [(s["tags"], s["description"]) for s in recorded_job_submissions] == [
        (_job_pb2.JobTags(category="data-processing"), None),
        (_job_pb2.JobTags(gh_issue=issue), None),
        (None, "made-up description"),
        (None, None),
    ]


def test_job_run_stores_a_short_github_issue_as_its_url(recorded_job_submissions):
    assert _run_cli(["--tracking-gh-issue", "Marin-Community/marin#7"]).exit_code == 0
    assert _run_cli(["--tracking-gh-issue", "https://github.com/Marin-Community/Marin/issues/7"]).exit_code == 0
    stored = [s["tags"].gh_issue for s in recorded_job_submissions]
    assert stored == ["https://github.com/marin-community/marin/issues/7"] * 2


def test_job_run_refuses_a_github_issue_in_another_form_before_submitting(recorded_job_submissions):
    result = _run_cli(["--tracking-gh-issue", "#7"])
    assert result.exit_code == 2
    assert recorded_job_submissions == []


def test_job_run_refuses_an_over_long_description_before_submitting(recorded_job_submissions):
    result = _run_cli(["--description", "x" * (MAX_JOB_DESCRIPTION_CHARS + 1)])
    assert result.exit_code == 2
    assert "--description" in result.output
    assert recorded_job_submissions == []


def test_job_run_refuses_a_category_outside_the_list_before_submitting(recorded_job_submissions):
    result = _run_cli(["--tracking-category", "post-training"])
    assert result.exit_code == 2
    assert recorded_job_submissions == []


def test_job_run_leaves_everything_after_double_dash_to_the_command(recorded_job_submissions):
    # Iris options may come before or after the command's first word; everything
    # after '--' is the command's, including its own --tracking-category and --memory.
    result = CliRunner().invoke(
        run,
        ["--no-wait", "script.py", "--memory", "2G", "--", "--tracking-category", "rl", "--memory", "3G"],
        obj={"controller_url": "http://controller.test", "config": None, "credentials": None},
    )
    assert result.exit_code == 0, result.output
    [submission] = recorded_job_submissions
    assert submission["entrypoint"].command[-5:] == ["script.py", "--tracking-category", "rl", "--memory", "3G"]
    assert submission["resources"].memory == "2G"
    assert submission["tags"] is None


def test_validate_region_zone_valid_region(recorded_job_submissions):
    config = _make_config_with_zones(["us-central2-b", "europe-west4-a"])
    result = _run_cli(["--region", "us-central2"], config=config)
    assert result.exit_code == 0, result.output
    assert len(recorded_job_submissions) == 1


def test_validate_region_zone_valid_zone(recorded_job_submissions):
    config = _make_config_with_zones(["us-central2-b", "europe-west4-a"])
    result = _run_cli(["--zone", "europe-west4-a"], config=config)
    assert result.exit_code == 0, result.output
    assert len(recorded_job_submissions) == 1


def test_validate_region_zone_invalid_region_raises():
    config = _make_config_with_zones(["us-central2-b", "europe-west4-a"])
    result = _run_cli(["--region", "eu-west4"], config=config)
    assert result.exit_code != 0
    assert "eu-west4" in result.output
    assert "not a known region" in result.output


def test_validate_region_zone_invalid_region_suggests_closest():
    config = _make_config_with_zones(["us-central2-b", "europe-west4-a"])
    result = _run_cli(["--region", "eu-west4"], config=config)
    assert result.exit_code != 0
    assert "Did you mean 'europe-west4'" in result.output


def test_validate_region_zone_invalid_zone_raises():
    config = _make_config_with_zones(["us-central2-b", "europe-west4-a"])
    result = _run_cli(["--zone", "us-central2-a"], config=config)
    assert result.exit_code != 0
    assert "us-central2-a" in result.output
    assert "not a known zone" in result.output


def test_validate_region_zone_invalid_zone_suggests_closest():
    config = _make_config_with_zones(["us-central2-b", "europe-west4-a"])
    result = _run_cli(["--zone", "us-central2-a"], config=config)
    assert result.exit_code != 0
    assert "Did you mean 'us-central2-b'" in result.output


def test_job_run_accepts_unresolved_placement_without_cluster_metadata(recorded_job_submissions):
    # Without cluster metadata, accepting an unresolved placement constraint is the public contract.
    result = _run_cli(["--region", "nonexistent", "--zone", "nonexistent"])
    assert result.exit_code == 0, result.output
    assert len(recorded_job_submissions) == 1


def test_job_run_accepts_unconstrained_placement_with_cluster_metadata(recorded_job_submissions):
    config = _make_config_with_zones(["us-central2-b"])
    # A configured cluster does not require callers to constrain placement.
    result = _run_cli([], config=config)
    assert result.exit_code == 0, result.output
    assert len(recorded_job_submissions) == 1


@pytest.fixture
def recorded_bundle_exclude(monkeypatch):
    """Capture the ``bundle_exclude`` passed to ``IrisClient.remote`` by ``iris job run``."""
    captured: dict[str, object] = {}

    class FakeJob:
        job_id = JobName.from_wire("/test-user/test-job")

    class FakeClient:
        def submit(self, **kwargs):
            return FakeJob()

    def fake_remote(*args, **kwargs):
        captured["bundle_exclude"] = kwargs.get("bundle_exclude")
        return FakeClient()

    monkeypatch.setattr("iris.cli.job.IrisClient.remote", fake_remote)
    return captured


def test_exclude_options_become_one_or_ed_bundle_regex(recorded_bundle_exclude):
    # Each --exclude flag contributes an independent alternative; a path matching any
    # one is dropped, and an unrelated path is kept.
    result = _run_cli(["--exclude", r"^docs/", "--exclude", r"^data/"])
    assert result.exit_code == 0, result.output
    pattern = recorded_bundle_exclude["bundle_exclude"]
    assert pattern.search("docs/guide.md")
    assert pattern.search("data/big.csv")
    assert not pattern.search("src/main.py")


def test_no_exclude_leaves_bundle_exclude_unset(recorded_bundle_exclude):
    result = _run_cli([])
    assert result.exit_code == 0, result.output
    assert recorded_bundle_exclude["bundle_exclude"] is None


def test_bundle_include_with_no_matches_fails_before_submission(recorded_job_submissions, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    result = _run_cli(["--bundle-include", "missing/*.csv"])
    assert result.exit_code == 2
    assert "matched no files" in result.output
    assert recorded_job_submissions == []


def test_job_include_options_bundle_only_selected_validation_files(tmp_path, monkeypatch):
    for relative in ["train.py", "tests/test_model.py", "tests/conftest.py", "tests/test_other.py"]:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# fixture")
    monkeypatch.chdir(tmp_path)
    bundled = set()

    class FakeJob:
        job_id = JobName.from_wire("/test-user/validation")

    class FakeClient:
        def submit(self, **kwargs):
            return FakeJob()

    def fake_remote(controller_url, *, workspace, credentials, bundle_exclude, extra_bundle_includes):
        bundled.update(
            str(path.relative_to(workspace))
            for path in collect_workspace_files(workspace, exclude=bundle_exclude, extra_includes=extra_bundle_includes)
        )
        return FakeClient()

    monkeypatch.setattr("iris.cli.job.IrisClient.remote", fake_remote)
    result = _run_cli(["--include", "tests/test_model.py", "--bundle-include", "tests/conftest.py"])
    assert result.exit_code == 0, result.output
    assert bundled == {"train.py", "tests/test_model.py", "tests/conftest.py"}


# ---------------------------------------------------------------------------
# Executor heuristic tests (mirrors the logic in run_iris_job)
# ---------------------------------------------------------------------------


def test_executor_heuristic_small_cpu_job_gets_non_preemptible():
    resources = build_resources(tpu=None, gpu=None, cpu=0.5, memory="1GB", disk="5GB")
    resources_proto = resources.to_proto()
    replicas = 1
    constraints: list[Constraint] = []

    preemptible = infer_preemptible_constraint(resources_proto, replicas, constraints)
    assert preemptible is not None
    assert preemptible.key == WellKnownAttribute.PREEMPTIBLE
    assert preemptible.values[0].value == "false"


def test_executor_heuristic_skipped_for_gpu_job():
    resources = build_resources(tpu=None, gpu="H100", cpu=0.5, memory="1GB", disk="5GB")
    resources_proto = resources.to_proto()
    replicas = 1
    constraints: list[Constraint] = []

    preemptible = infer_preemptible_constraint(resources_proto, replicas, constraints)
    assert preemptible is None


def test_executor_heuristic_skipped_for_large_cpu_job():
    resources = build_resources(tpu=None, gpu=None, cpu=4.0, memory="16GB", disk="5GB")
    resources_proto = resources.to_proto()
    replicas = 1
    constraints: list[Constraint] = []

    preemptible = infer_preemptible_constraint(resources_proto, replicas, constraints)
    assert preemptible is None


def test_executor_heuristic_skipped_when_user_sets_preemptible():
    resources = build_resources(tpu=None, gpu=None, cpu=0.5, memory="1GB", disk="5GB")
    resources_proto = resources.to_proto()
    replicas = 1
    constraints: list[Constraint] = [preemptible_constraint(True)]

    preemptible = infer_preemptible_constraint(resources_proto, replicas, constraints)
    assert preemptible is None


def test_executor_heuristic_with_region_constraint():
    resources = build_resources(tpu=None, gpu=None, cpu=0.5, memory="1GB", disk="5GB")
    resources_proto = resources.to_proto()
    replicas = 1
    constraints: list[Constraint] = [region_constraint(["us-central2"])]

    preemptible = infer_preemptible_constraint(resources_proto, replicas, constraints)
    assert preemptible is not None
    assert preemptible.values[0].value == "false"


# ---------------------------------------------------------------------------
# build_job_constraints — --preemptible / --no-preemptible wiring (#4540)
# ---------------------------------------------------------------------------


def _preemptible_values(constraints: list[Constraint]) -> list[str]:
    return [c.values[0].value for c in constraints if c.key == WellKnownAttribute.PREEMPTIBLE]


def test_build_job_constraints_preemptible_true_emits_true_constraint():
    resources_proto = build_resources(tpu=None, gpu=None, cpu=0.5, memory="1GB", disk="5GB").to_proto()

    constraints = build_job_constraints(resources_proto, tpu_variants=[], replicas=1, preemptible=True)

    assert _preemptible_values(constraints) == ["true"]


def test_build_job_constraints_preemptible_false_emits_false_constraint():
    resources_proto = build_resources(tpu=None, gpu=None, cpu=4.0, memory="16GB", disk="5GB").to_proto()

    constraints = build_job_constraints(resources_proto, tpu_variants=[], replicas=1, preemptible=False)

    assert _preemptible_values(constraints) == ["false"]


def test_build_job_constraints_preemptible_none_runs_heuristic():
    resources_proto = build_resources(tpu=None, gpu=None, cpu=0.5, memory="1GB", disk="5GB").to_proto()

    constraints = build_job_constraints(resources_proto, tpu_variants=[], replicas=1, preemptible=None)

    assert _preemptible_values(constraints) == ["false"]


def test_build_job_constraints_target_cluster_appends_cluster_pin():
    resources_proto = build_resources(tpu=None, gpu=None, cpu=0.5, memory="1GB", disk="5GB").to_proto()

    constraints = build_job_constraints(resources_proto, tpu_variants=[], replicas=1, target_cluster="peer-cluster")

    cluster_constraints = [c for c in constraints if c.key == CLUSTER_CONSTRAINT_KEY]
    assert len(cluster_constraints) == 1
    pin = cluster_constraints[0]
    assert pin.op == ConstraintOp.EQ
    assert pin.values[0].value == "peer-cluster"


def test_build_job_constraints_no_target_cluster_omits_cluster_pin():
    resources_proto = build_resources(tpu=None, gpu=None, cpu=0.5, memory="1GB", disk="5GB").to_proto()

    constraints = build_job_constraints(resources_proto, tpu_variants=[], replicas=1, target_cluster=None)

    assert [c for c in constraints if c.key == CLUSTER_CONSTRAINT_KEY] == []


def test_job_run_cli_accepts_task_image_and_termination_grace(monkeypatch):
    captured: dict[str, object] = {}

    class FakeJob:
        job_id = "test-job"

    class FakeClient:
        def submit(self, **kwargs):
            captured.update(kwargs)
            return FakeJob()

    def fake_remote(controller_url, *, workspace, credentials=None, bundle_exclude=None, extra_bundle_includes=()):
        captured["controller_url"] = controller_url
        captured["workspace"] = workspace
        captured["credentials"] = credentials
        return FakeClient()

    monkeypatch.setattr("iris.cli.job.IrisClient.remote", fake_remote)

    result = CliRunner().invoke(
        run,
        [
            "--task-image",
            "ghcr.io/marin-community/iris-task-cuda-devel:test",
            "--termination-grace",
            "60",
            "--no-wait",
            "--",
            "python",
            "train.py",
        ],
        obj={"controller_url": "http://controller.test", "config": None, "credentials": None},
    )

    assert result.exit_code == 0, result.output
    assert captured["task_image"] == "ghcr.io/marin-community/iris-task-cuda-devel:test"
    assert captured["termination_grace"] == Duration.from_seconds(60)
    assert captured["controller_url"] == "http://controller.test"
    assert captured["entrypoint"].command == ["python", "train.py"]


@pytest.mark.parametrize(
    ("state", "expected_state", "expected_exit_code"),
    [
        (_job_pb2.JOB_STATE_SUCCEEDED, "succeeded", 0),
        (_job_pb2.JOB_STATE_FAILED, "failed", 1),
    ],
)
def test_job_wait_reports_terminal_state_and_exit_status(
    monkeypatch,
    state: _job_pb2.JobState,
    expected_state: str,
    expected_exit_code: int,
) -> None:
    class WaitClusterClient:
        def wait_for_job(self, job_id, _timeout, _poll_interval):
            return _job_pb2.JobStatus(job_id=job_id.to_wire(), state=state)

    monkeypatch.setattr("iris.cli.job._remote_client", lambda _ctx: IrisClient(WaitClusterClient()))

    result = CliRunner().invoke(
        wait,
        ["/alice/training-run"],
        obj={"controller_url": "http://controller.test", "config": None, "credentials": None},
    )

    assert result.exit_code == expected_exit_code
    assert result.output == f"{expected_state}\n"


# --tpu multi-variant parsing
# ---------------------------------------------------------------------------


def test_tpu_multi_variant_parsing(recorded_job_submissions):
    result = _run_cli(
        ["--enable-extra-resources", "--tpu", " v6e-4 , v5litepod-4 , v5p-8 "],
    )
    assert result.exit_code == 0, result.output
    submission = recorded_job_submissions[0]
    assert submission["resources"].device.tpu.variant == "v6e-4"
    device_constraint = next(c for c in submission["constraints"] if c.key == WellKnownAttribute.DEVICE_VARIANT)
    assert [value.value for value in device_constraint.values] == ["v6e-4", "v5litepod-4", "v5p-8"]

    empty = _run_cli(["--enable-extra-resources", "--tpu", ", ,"])
    assert empty.exit_code != 0
    assert "at least one" in empty.output

    mismatched = _run_cli(["--enable-extra-resources", "--tpu", "v5p-8,v5p-16"])
    assert mismatched.exit_code != 0
    assert "vm_count" in mismatched.output


# ---------------------------------------------------------------------------
# validate_extra_resources tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (["--tpu", "v5litepod-16"], "--tpu requires --enable-extra-resources"),
        (["--gpu", "H100x8"], "--gpu requires --enable-extra-resources"),
        (["--memory", "4GB"], "--memory 4GB"),
        (["--disk", "10GB"], "--disk 10GB"),
    ],
)
def test_validate_extra_resources(args, error):
    result = _run_cli(args)
    assert result.exit_code != 0
    assert error in result.output


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--memory", "3900MB"],
        ["--disk", "9900MB"],
        ["--enable-extra-resources", "--tpu", "v5litepod-16"],
        ["--enable-extra-resources", "--memory", "64GB"],
        ["--enable-extra-resources", "--disk", "100GB"],
    ],
)
def test_validate_extra_resources_accepts_supported_requests(args, recorded_job_submissions):
    result = _run_cli(args)
    assert result.exit_code == 0, result.output
    assert len(recorded_job_submissions) == 1


def _task(index: int, state, *, peak_mb: int, cur_mb: int, exit_code: int, duration_ms: int, error: str = ""):
    t = _job_pb2.TaskStatus(
        task_id=f"/u/j/{index}",
        state=state,
        exit_code=exit_code,
        error=error,
    )
    t.resource_usage.memory_peak_mb = peak_mb
    t.resource_usage.memory_mb = cur_mb
    t.started_at.epoch_ms = 1_000_000
    t.finished_at.epoch_ms = 1_000_000 + duration_ms
    return t


class _SummaryTransport:
    def __init__(self, job: _job_pb2.JobStatus, tasks: tuple[_job_pb2.TaskStatus, ...]):
        self.job = job
        self.tasks = tasks

    def get_job_status(self, _job_id):
        return self.job

    def list_tasks(self, _job_id):
        return list(self.tasks)


def _summary_statuses(job: _job_pb2.JobStatus, *tasks: _job_pb2.TaskStatus):
    client = IrisClient(_SummaryTransport(job, tasks))
    job_id = JobName.from_wire(job.job_id)
    return client.job_status(job_id), client.list_tasks(job_id)


def _description_task_rows(output: str) -> list[list[str]]:
    rows = [line.split() for line in output.splitlines()]
    return [row for row in rows if row and row[0].isdigit()]


def test_job_describe_cli_includes_peak_memory_and_sorts_numerically(monkeypatch):
    job, tasks = _summary_statuses(
        _job_pb2.JobStatus(
            job_id="/u/j",
            name="train",
            state=_job_pb2.JOB_STATE_FAILED,
            exit_code=1,
            task_count=3,
            completed_count=3,
            task_state_counts={"succeeded": 2, "failed": 1},
        ),
        _task(10, _job_pb2.TASK_STATE_SUCCEEDED, peak_mb=2048, cur_mb=100, exit_code=0, duration_ms=65_000),
        _task(2, _job_pb2.TASK_STATE_FAILED, peak_mb=10_240, cur_mb=0, exit_code=137, duration_ms=5_000, error="OOM"),
        _task(1, _job_pb2.TASK_STATE_SUCCEEDED, peak_mb=1024, cur_mb=50, exit_code=0, duration_ms=3_000),
    )

    class FakeClient:
        def job_status(self, _job_id):
            return job

        def list_tasks(self, _job_id):
            return tasks

    monkeypatch.setattr("iris.cli.job._remote_client", lambda _ctx: FakeClient())
    result = CliRunner().invoke(describe, ["/u/j"], obj={"controller_url": "http://controller.test"})

    assert result.exit_code == 0, result.output
    task_lines = _description_task_rows(result.output)
    assert [line[0] for line in task_lines] == ["1", "2", "10"]
    assert task_lines[1][1:3] == ["failed", "137"]
    assert "10.24 GB" in result.output
    assert "OOM" in result.output


def test_job_describe_cli_hides_exit_code_for_non_terminal_tasks(monkeypatch):
    # The wire scalar default for exit_code is 0 — a RUNNING/BUILDING task must
    # not be reported as a clean exit=0 in the description.
    job, tasks = _summary_statuses(
        _job_pb2.JobStatus(job_id="/u/j", state=_job_pb2.JOB_STATE_RUNNING, task_count=3, completed_count=0),
        _task(0, _job_pb2.TASK_STATE_RUNNING, peak_mb=100, cur_mb=80, exit_code=0, duration_ms=1000),
        _job_pb2.TaskStatus(task_id="/u/j/1", state=_job_pb2.TASK_STATE_BUILDING, exit_code=0),
        _task(2, _job_pb2.TASK_STATE_SUCCEEDED, peak_mb=100, cur_mb=0, exit_code=0, duration_ms=1000),
    )

    class FakeClient:
        def job_status(self, _job_id):
            return job

        def list_tasks(self, _job_id):
            return tasks

    monkeypatch.setattr("iris.cli.job._remote_client", lambda _ctx: FakeClient())
    result = CliRunner().invoke(describe, ["/u/j"], obj={"controller_url": "http://controller.test"})

    assert result.exit_code == 0, result.output
    task_lines = {row[0]: row for row in _description_task_rows(result.output)}
    assert task_lines["0"][2] == "-"
    assert task_lines["1"][2] == "-"
    assert task_lines["2"][2] == "0"


def test_job_describe_cli_shows_active_backend_status(monkeypatch):
    job, tasks = _summary_statuses(
        _job_pb2.JobStatus(job_id="/u/j", state=_job_pb2.JOB_STATE_RUNNING, task_count=1),
        _job_pb2.TaskStatus(
            task_id="/u/j/0",
            state=_job_pb2.TASK_STATE_BUILDING,
            status_message='Kueue: excluded: resource "memory": 32',
        ),
    )

    class FakeClient:
        def job_status(self, _job_id):
            return job

        def list_tasks(self, _job_id):
            return tasks

    monkeypatch.setattr("iris.cli.job._remote_client", lambda _ctx: FakeClient())
    result = CliRunner().invoke(describe, ["/u/j"], obj={"controller_url": "http://controller.test"})

    assert result.exit_code == 0, result.output
    assert 'Kueue: excluded: resource "memory": 32' in result.output


class _JobActionClusterClient:
    def __init__(self):
        self.cancelled: list[JobName] = []
        self.completed: list[JobName] = []

    def list_jobs(self, *, query, **_kwargs):
        jobs = [
            _job_pb2.JobStatus(job_id="/alice/running", state=_job_pb2.JOB_STATE_RUNNING),
            _job_pb2.JobStatus(job_id="/alice/done", state=_job_pb2.JOB_STATE_SUCCEEDED),
            _job_pb2.JobStatus(job_id="/bob/running", state=_job_pb2.JOB_STATE_RUNNING),
        ]
        return [job for job in jobs if job.job_id.startswith(query.job_id_prefix)]

    def terminate_job(self, job_id):
        self.cancelled.append(job_id)

    def complete_job(self, job_id):
        self.completed.append(job_id)


def test_job_cancel_combines_positional_and_csv_stdin_targets():
    result = CliRunner().invoke(
        cancel,
        ["/alice/first", "--stdin", "--dry-run"],
        input='job_id,state\n"/alice/second,run",3\n',
        obj={"controller_url": "http://controller.test", "config": None, "credentials": None},
    )

    assert result.exit_code == 0, result.output
    assert "/alice/first" in result.output
    assert "/alice/second,run" in result.output


def test_job_cancel_prefix_cancels_only_active_jobs(monkeypatch):
    cluster = _JobActionClusterClient()
    monkeypatch.setattr("iris.cli.job._remote_client", lambda _ctx: IrisClient(cluster))

    result = CliRunner().invoke(
        cancel,
        ["--prefix", "/alice/"],
        obj={"controller_url": "http://controller.test", "config": None, "credentials": None},
    )

    assert result.exit_code == 0, result.output
    assert cluster.cancelled == [JobName.from_wire("/alice/running")]
    assert "/alice/running" in result.output
    assert "/alice/done" not in result.output


def test_job_complete_targets_selected_job(monkeypatch):
    cluster = _JobActionClusterClient()
    monkeypatch.setattr("iris.cli.job._remote_client", lambda _ctx: IrisClient(cluster))

    result = CliRunner().invoke(
        complete,
        ["/alice/running"],
        obj={"controller_url": "http://controller.test", "config": None, "credentials": None},
    )

    assert result.exit_code == 0, result.output
    assert cluster.completed == [JobName.from_wire("/alice/running")]
