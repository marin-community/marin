# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for environment variable propagation from parent jobs to child jobs.

Env inheritance uses JobInfo.env (populated from IRIS_JOB_ENV) which contains
only the explicit vars from the parent's EnvironmentConfig — not infrastructure
vars like TPU_NAME or PATH that happen to be in os.environ.

The parent's resolved setup is inherited via IRIS_JOB_SETUP_SCRIPTS.
"""

from dataclasses import dataclass, field
from unittest.mock import patch

import pytest
from iris.client.client import IrisClient, IrisContext, iris_ctx_scope
from iris.cluster.client.job_info import JobInfo, get_job_info, set_job_info
from iris.cluster.constraints import Constraint, ConstraintOp, WellKnownAttribute, any_region_constraint
from iris.cluster.secrets import IRIS_ENABLE_INSECURE_SECRET_ENV, InsecureSecretError
from iris.cluster.types import Entrypoint, EnvironmentSpec, JobName, ResourceSpec
from iris.preemption import TERMINATION_GRACE_ENV
from iris.rpc import job_pb2
from rigging.secrets import SecretBehavior


def dummy_entrypoint():
    pass


@dataclass
class _RecordingClusterClient:
    """Records submit_job kwargs without running anything."""

    captured_env: dict = field(default_factory=dict)
    captured_secrets: dict = field(default_factory=dict)
    captured_constraints: list = field(default_factory=list)
    captured_setup_scripts: list = field(default_factory=list)

    def submit_job(self, *, job_id=None, environment=None, constraints=None, **kwargs) -> JobName:
        if environment:
            self.captured_env = dict(environment.env_vars)
            self.captured_secrets = dict(environment.secrets)
            self.captured_setup_scripts = list(environment.setup_scripts)
        if constraints:
            self.captured_constraints = list(constraints)
        return job_id or JobName.root("test", "dummy")

    def shutdown(self, wait: bool = True) -> None:
        pass


@pytest.fixture
def capturing_client(monkeypatch, tmp_path):
    """IrisClient wired to a recording stub — no cluster boots."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("CW_KEY_ID", raising=False)
    monkeypatch.delenv("CW_KEY_SECRET", raising=False)
    monkeypatch.delenv("IRIS_TASK_ID", raising=False)
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path))
    set_job_info(None)
    stub = _RecordingClusterClient()
    client = IrisClient(cluster=stub)
    return client, stub


@pytest.fixture
def parent_context(capturing_client):
    """Simulate running inside a parent Iris job."""
    client, _ = capturing_client
    return IrisContext(
        job_id=JobName.root("test-user", "parent-job"),
        client=client,
    )


def _parent_job_info(
    env: dict[str, str],
    constraints: list[Constraint] | None = None,
) -> JobInfo:
    return JobInfo(
        task_id=JobName.from_wire("/parent-job/0"),
        env=env,
        constraints=constraints or [],
    )


def test_child_job_does_not_inherit_os_environ(capturing_client, parent_context):
    """Infrastructure vars in os.environ (TPU_NAME, PATH, etc.) should NOT
    be inherited — only the explicit vars from JobInfo.env."""
    client, stub = capturing_client
    entrypoint = Entrypoint.from_callable(dummy_entrypoint)
    resources = ResourceSpec(cpu=1, memory="1g")
    parent_env = {"MY_VAR": "keep"}

    with (
        iris_ctx_scope(parent_context),
        patch("iris.client.client.get_job_info", return_value=_parent_job_info(parent_env)),
    ):
        client.submit(entrypoint, "infra-test", resources)

    assert stub.captured_env["MY_VAR"] == "keep"
    assert "PATH" not in stub.captured_env
    assert "HOME" not in stub.captured_env


def test_child_explicit_env_overrides_inherited(capturing_client, parent_context):
    """Explicit env_vars in EnvironmentSpec override inherited parent env vars."""
    client, stub = capturing_client
    entrypoint = Entrypoint.from_callable(dummy_entrypoint)
    resources = ResourceSpec(cpu=1, memory="1g")
    env = EnvironmentSpec(env_vars={"MY_VAR": "child_override", "CHILD_ONLY": "yes"})
    parent_env = {"MY_VAR": "parent_value", "PARENT_ONLY": "yes"}

    with (
        iris_ctx_scope(parent_context),
        patch("iris.client.client.get_job_info", return_value=_parent_job_info(parent_env)),
    ):
        client.submit(entrypoint, "override-test", resources, environment=env)

    assert stub.captured_env["MY_VAR"] == "child_override"
    assert stub.captured_env["CHILD_ONLY"] == "yes"
    assert stub.captured_env["PARENT_ONLY"] == "yes"


def test_submitter_credentials_use_files_and_respect_isolation(capturing_client, monkeypatch):
    client, stub = capturing_client
    monkeypatch.setenv(IRIS_ENABLE_INSECURE_SECRET_ENV, "1")
    monkeypatch.setenv("HF_TOKEN", "submitter-hf")
    monkeypatch.setenv("WANDB_API_KEY", "submitter-wandb")
    monkeypatch.setenv("DAYTONA_API_KEY", "not-implicitly-forwarded")
    entrypoint = Entrypoint.from_command("true")
    resources = ResourceSpec(cpu=1, memory="1g")

    client.submit(entrypoint, "root", resources)
    assert stub.captured_secrets == {"HF_TOKEN": "submitter-hf", "WANDB_API_KEY": "submitter-wandb"}
    assert "HF_TOKEN" not in stub.captured_env
    assert "WANDB_API_KEY" not in stub.captured_env

    client.submit(entrypoint, "override", resources, environment=EnvironmentSpec(secrets={"HF_TOKEN": "explicit-hf"}))
    assert stub.captured_secrets == {"HF_TOKEN": "explicit-hf", "WANDB_API_KEY": "submitter-wandb"}

    client.submit(
        entrypoint,
        "isolated",
        resources,
        environment=EnvironmentSpec(secrets={"HF_TOKEN": "explicit-hf"}, secret_behavior=SecretBehavior.ISOLATE),
    )
    assert stub.captured_secrets == {"HF_TOKEN": "explicit-hf"}

    client.submit(
        entrypoint,
        "sandbox",
        resources,
        environment=EnvironmentSpec(secrets={"SERVICE_KEY": "explicit"}),
        container_profile=job_pb2.CONTAINER_PROFILE_SANDBOX,
    )
    assert stub.captured_secrets == {"SERVICE_KEY": "explicit"}


@pytest.mark.parametrize(
    ("behavior", "profile", "expected"),
    [
        (
            SecretBehavior.INHERIT,
            job_pb2.CONTAINER_PROFILE_DEFAULT,
            {"SERVICE_KEY": "child-value", "PARENT_ONLY": "parent"},
        ),
        (SecretBehavior.ISOLATE, job_pb2.CONTAINER_PROFILE_DEFAULT, {"SERVICE_KEY": "child-value"}),
        (SecretBehavior.INHERIT, job_pb2.CONTAINER_PROFILE_SANDBOX, {"SERVICE_KEY": "child-value"}),
    ],
)
def test_client_resolves_inheritance_from_current_bundle(
    capturing_client, parent_context, tmp_path, monkeypatch, behavior, profile, expected
):
    client, stub = capturing_client
    monkeypatch.setenv(IRIS_ENABLE_INSECURE_SECRET_ENV, "1")
    (tmp_path / "SERVICE_KEY").write_text("parent-value")
    (tmp_path / "PARENT_ONLY").write_text("parent")
    with (
        iris_ctx_scope(parent_context),
        patch("iris.client.client.get_job_info", return_value=_parent_job_info({"FLAG": "keep"})),
    ):
        client.submit(
            Entrypoint.from_command("true"),
            "child",
            ResourceSpec(cpu=1, memory="1g"),
            environment=EnvironmentSpec(secrets={"SERVICE_KEY": "child-value"}, secret_behavior=behavior),
            container_profile=profile,
        )
    assert stub.captured_secrets == expected

    child_bundle = tmp_path / "child"
    child_bundle.mkdir()
    for name, value in stub.captured_secrets.items():
        (child_bundle / name).write_text(value)
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(child_bundle))
    child_context = IrisContext(job_id=parent_context.job_id.child("child"), client=client)
    with iris_ctx_scope(child_context):
        client.submit(Entrypoint.from_command("true"), "grandchild", ResourceSpec(cpu=1, memory="1g"))
    assert stub.captured_secrets == expected


def test_child_job_inherits_parent_constraints(capturing_client, parent_context):
    client, stub = capturing_client
    entrypoint = Entrypoint.from_callable(dummy_entrypoint)
    resources = ResourceSpec(cpu=1, memory="1g")
    parent_constraints = [
        Constraint.create(key=WellKnownAttribute.REGION, op=ConstraintOp.EQ, value="us-west4"),
        Constraint.create(key=WellKnownAttribute.PREEMPTIBLE, op=ConstraintOp.EQ, value="true"),
    ]

    with (
        iris_ctx_scope(parent_context),
        patch("iris.client.client.get_job_info", return_value=_parent_job_info({}, constraints=parent_constraints)),
    ):
        client.submit(entrypoint, "child-inherit-constraints", resources)

    assert any(
        c.key == WellKnownAttribute.REGION and c.value.string_value == "us-west4" for c in stub.captured_constraints
    )
    assert any(
        c.key == WellKnownAttribute.PREEMPTIBLE and c.value.string_value == "true" for c in stub.captured_constraints
    )


def test_child_explicit_constraints_override_parent(capturing_client, parent_context):
    client, stub = capturing_client
    entrypoint = Entrypoint.from_callable(dummy_entrypoint)
    resources = ResourceSpec(cpu=1, memory="1g")
    parent_constraints = [Constraint.create(key=WellKnownAttribute.REGION, op=ConstraintOp.EQ, value="us-west4")]
    child_constraints = [Constraint.create(key=WellKnownAttribute.REGION, op=ConstraintOp.EQ, value="europe-west4")]

    with (
        iris_ctx_scope(parent_context),
        patch("iris.client.client.get_job_info", return_value=_parent_job_info({}, constraints=parent_constraints)),
    ):
        client.submit(entrypoint, "child-override-constraints", resources, constraints=child_constraints)

    assert any(
        c.key == WellKnownAttribute.REGION and c.value.string_value == "europe-west4" for c in stub.captured_constraints
    )
    assert not any(
        c.key == WellKnownAttribute.REGION and c.value.string_value == "us-west4" for c in stub.captured_constraints
    )


@pytest.mark.parametrize(
    ("child_constraints", "expected_regions"),
    [
        (None, ["us-central2"]),
        (
            [Constraint.create(key=WellKnownAttribute.REGION, op=ConstraintOp.EQ, value="europe-west4")],
            ["europe-west4"],
        ),
        ([any_region_constraint()], []),
    ],
    ids=("inherit-worker", "explicit-child", "any-region"),
)
def test_child_region_placement_uses_parent_worker_region(
    capturing_client,
    parent_context,
    monkeypatch,
    child_constraints,
    expected_regions,
):
    client, stub = capturing_client
    entrypoint = Entrypoint.from_callable(dummy_entrypoint)
    resources = ResourceSpec(cpu=1, memory="1g")
    monkeypatch.setenv("IRIS_TASK_ID", "/test-user/parent-job/0:0")
    monkeypatch.setenv(TERMINATION_GRACE_ENV, "10000")
    monkeypatch.setenv("IRIS_WORKER_REGION", "us-central2")

    set_job_info(None)
    try:
        with iris_ctx_scope(parent_context):
            client.submit(entrypoint, "child-region", resources, constraints=child_constraints)
    finally:
        set_job_info(None)

    region_constraints = [c for c in stub.captured_constraints if c.key == WellKnownAttribute.REGION]
    assert [constraint.value.string_value for constraint in region_constraints] == expected_regions


def test_child_any_region_marker_clears_inherited_region_constraint(capturing_client, parent_context):
    """A child carrying the ANY marker submits with no region constraint, even when the
    parent job is pinned to a region."""
    client, stub = capturing_client
    entrypoint = Entrypoint.from_callable(dummy_entrypoint)
    resources = ResourceSpec(cpu=1, memory="1g")
    parent_constraints = [Constraint.create(key=WellKnownAttribute.REGION, op=ConstraintOp.EQ, value="us-west4")]

    with (
        iris_ctx_scope(parent_context),
        patch(
            "iris.client.client.get_job_info",
            return_value=_parent_job_info({}, constraints=parent_constraints),
        ),
    ):
        client.submit(entrypoint, "child-any-clears-pin", resources, constraints=[any_region_constraint()])

    region_constraints = [c for c in stub.captured_constraints if c.key == WellKnownAttribute.REGION]
    assert region_constraints == []


def test_sandbox_child_receives_only_its_own_env(capturing_client, parent_context, monkeypatch):
    """A sandbox child gets neither the parent's env and setup nor the submitter's tokens."""
    client, stub = capturing_client
    monkeypatch.setenv("HF_TOKEN", "submitter-token")
    monkeypatch.setenv("CW_KEY_ID", "submitter-key")
    monkeypatch.setenv("CW_KEY_SECRET", "submitter-secret")
    parent = _parent_job_info({"PARENT_SECRET": "parent"})
    parent.setup_scripts = ["uv sync"]

    with (
        iris_ctx_scope(parent_context),
        patch("iris.client.client.get_job_info", return_value=parent),
    ):
        client.submit(
            Entrypoint.from_command("sleep", "infinity"),
            "sandbox",
            ResourceSpec(cpu=1, memory="1g"),
            environment=EnvironmentSpec(env_vars={"TASK_VAR": "1"}),
            container_profile=job_pb2.CONTAINER_PROFILE_SANDBOX,
        )

    assert stub.captured_env == {"TASK_VAR": "1"}
    assert stub.captured_setup_scripts == []


def test_task_client_presents_the_task_token_from_its_env(monkeypatch):
    monkeypatch.setenv("IRIS_TASK_ID", "/alice/train/0:0")
    monkeypatch.setenv(TERMINATION_GRACE_ENV, "10000")
    monkeypatch.setenv("IRIS_TASK_TOKEN", "task-token")

    set_job_info(None)
    try:
        info = get_job_info()
        assert info is not None and info.credentials is not None
        assert info.credentials.headers() == {"authorization": "Bearer task-token"}
    finally:
        set_job_info(None)


def test_submit_does_not_forward_shell_cw_credentials(capturing_client, monkeypatch):
    """Ambient shell CW_KEY_ID / CW_KEY_SECRET are not forwarded on job submission."""
    client, stub = capturing_client
    monkeypatch.setenv(IRIS_ENABLE_INSECURE_SECRET_ENV, "1")
    monkeypatch.setenv("CW_KEY_ID", "shell-key")
    monkeypatch.setenv("CW_KEY_SECRET", "shell-secret")
    monkeypatch.setenv("HF_TOKEN", "shell-hf")
    client.submit(
        Entrypoint.from_command("true"),
        "storage",
        ResourceSpec(cpu=1, memory="1g"),
        environment=EnvironmentSpec(setup_scripts=[]),
    )
    assert "CW_KEY_ID" not in stub.captured_secrets
    assert "CW_KEY_SECRET" not in stub.captured_secrets
    assert "CW_KEY_ID" not in stub.captured_env
    assert "CW_KEY_SECRET" not in stub.captured_env
    assert stub.captured_secrets.get("HF_TOKEN") == "shell-hf"


def test_insecure_secret_env_propagates_unless_isolated_or_sandboxed(capturing_client, monkeypatch):
    client, stub = capturing_client
    monkeypatch.setenv(IRIS_ENABLE_INSECURE_SECRET_ENV, "1")
    entrypoint = Entrypoint.from_command("true")
    resources = ResourceSpec(cpu=1, memory="1g")

    client.submit(entrypoint, "inherit", resources)
    assert stub.captured_env.get(IRIS_ENABLE_INSECURE_SECRET_ENV) == "1"

    client.submit(
        entrypoint,
        "explicit-override",
        resources,
        environment=EnvironmentSpec(env_vars={IRIS_ENABLE_INSECURE_SECRET_ENV: "0"}),
    )
    assert stub.captured_env.get(IRIS_ENABLE_INSECURE_SECRET_ENV) == "0"

    client.submit(
        entrypoint,
        "isolated",
        resources,
        environment=EnvironmentSpec(secret_behavior=SecretBehavior.ISOLATE),
    )
    assert IRIS_ENABLE_INSECURE_SECRET_ENV not in stub.captured_env

    client.submit(
        entrypoint,
        "sandbox",
        resources,
        container_profile=job_pb2.CONTAINER_PROFILE_SANDBOX,
    )
    assert IRIS_ENABLE_INSECURE_SECRET_ENV not in stub.captured_env


def test_submit_gates_root_plaintext_secrets_behind_opt_in_env(capturing_client, monkeypatch):
    client, stub = capturing_client
    monkeypatch.delenv(IRIS_ENABLE_INSECURE_SECRET_ENV, raising=False)
    entrypoint = Entrypoint.from_command("true")
    resources = ResourceSpec(cpu=1, memory="1g")

    # Root explicit EnvironmentSpec.secrets is blocked without IRIS_ENABLE_INSECURE_SECRET.
    with pytest.raises(InsecureSecretError, match=IRIS_ENABLE_INSECURE_SECRET_ENV) as explicit_err:
        client.submit(
            entrypoint,
            "explicit-blocked",
            resources,
            environment=EnvironmentSpec(secrets={"SERVICE_KEY": "explicit-secret-val"}),
        )
    assert "explicit-secret-val" not in str(explicit_err.value)

    # Root sandbox explicit secrets are also blocked without IRIS_ENABLE_INSECURE_SECRET.
    with pytest.raises(InsecureSecretError, match=IRIS_ENABLE_INSECURE_SECRET_ENV):
        client.submit(
            entrypoint,
            "sandbox-blocked",
            resources,
            environment=EnvironmentSpec(secrets={"SERVICE_KEY": "sandbox-secret-val"}),
            container_profile=job_pb2.CONTAINER_PROFILE_SANDBOX,
        )

    # Ambient forwarded_secrets() on root submit is blocked without IRIS_ENABLE_INSECURE_SECRET.
    monkeypatch.setenv("HF_TOKEN", "hf_ambient_secret_value")
    with pytest.raises(InsecureSecretError, match=IRIS_ENABLE_INSECURE_SECRET_ENV) as ambient_err:
        client.submit(entrypoint, "ambient-blocked", resources)
    assert "HF_TOKEN" in str(ambient_err.value)
    assert "hf_ambient_secret_value" not in str(ambient_err.value)

    # Isolating secrets succeeds cleanly even when ambient HF_TOKEN is exported.
    client.submit(
        entrypoint,
        "isolated-ok",
        resources,
        environment=EnvironmentSpec(secret_behavior=SecretBehavior.ISOLATE),
    )
    assert stub.captured_secrets == {}

    # Enabling IRIS_ENABLE_INSECURE_SECRET=1 permits both explicit and ambient plaintext secrets.
    monkeypatch.setenv(IRIS_ENABLE_INSECURE_SECRET_ENV, "1")
    client.submit(
        entrypoint,
        "opt-in-ok",
        resources,
        environment=EnvironmentSpec(secrets={"SERVICE_KEY": "explicit-secret-val"}),
    )
    assert stub.captured_secrets == {"SERVICE_KEY": "explicit-secret-val", "HF_TOKEN": "hf_ambient_secret_value"}


def test_submit_child_exempts_coreweave_and_warns_on_other_plaintext(capturing_client, monkeypatch, tmp_path, caplog):
    client, stub = capturing_client
    monkeypatch.delenv(IRIS_ENABLE_INSECURE_SECRET_ENV, raising=False)
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path))
    entrypoint = Entrypoint.from_command("true")
    resources = ResourceSpec(cpu=1, memory="1g")
    cw_secrets = {"CW_KEY_ID": "broker-key", "CW_KEY_SECRET": "broker-secret"}
    for name, value in cw_secrets.items():
        (tmp_path / name).write_text(value)

    # Root job (no parent) with CW_KEY_ID is blocked without IRIS_ENABLE_INSECURE_SECRET.
    with pytest.raises(InsecureSecretError, match="CW_KEY_ID"):
        client.submit(entrypoint, "root-cw-blocked", resources)

    parent_ctx = IrisContext(job_id=JobName.from_string("/alice/parent-job"), client=client)
    with iris_ctx_scope(parent_ctx):
        # Child job inheriting only brokered CoreWeave S3 credentials passes with no warning.
        with caplog.at_level("WARNING", logger="iris.client.client"):
            caplog.clear()
            client.submit(entrypoint, "child-cw-ok", resources)
        assert stub.captured_secrets == cw_secrets
        assert not caplog.records

        # Child job with non-CoreWeave explicit secrets (for example ephemeral SOLVER_ENDPOINT)
        # warns instead of failing and never logs secret values.
        with caplog.at_level("WARNING", logger="iris.client.client"):
            caplog.clear()
            client.submit(
                entrypoint,
                "child-ephemeral-warn",
                resources,
                environment=EnvironmentSpec(
                    secret_behavior=SecretBehavior.ISOLATE,
                    secrets={"EVALUATION_SOLVER_ENDPOINT": "https://solver.invalid/cap/top-secret-token"},
                ),
            )
        assert stub.captured_secrets == {"EVALUATION_SOLVER_ENDPOINT": "https://solver.invalid/cap/top-secret-token"}
        assert any("deprecated" in record.getMessage() for record in caplog.records)
        assert all("top-secret-token" not in record.getMessage() for record in caplog.records)

        # Child sandbox with explicit secrets also warns instead of failing.
        with caplog.at_level("WARNING", logger="iris.client.client"):
            caplog.clear()
            client.submit(
                entrypoint,
                "child-sandbox-warn",
                resources,
                environment=EnvironmentSpec(secrets={"SERVICE_KEY": "sandbox-secret-val"}),
                container_profile=job_pb2.CONTAINER_PROFILE_SANDBOX,
            )
        assert stub.captured_secrets == {"SERVICE_KEY": "sandbox-secret-val"}
        assert any("deprecated" in record.getMessage() for record in caplog.records)
        assert all("sandbox-secret-val" not in record.getMessage() for record in caplog.records)
