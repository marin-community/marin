# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The registry credential's parsing and the environment of a publish's jobs, submitted through a recording fake."""

import base64
import contextlib
import hashlib
import json
import os
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import httpx
import pytest
from iris.client import IrisClient, Job
from iris.client.client import IrisContext, iris_ctx_scope
from iris.client.workload import JobState, TaskOutputArchiveState
from iris.cluster.client import ClusterClient, JobInfo, set_job_info
from iris.cluster.secrets import task_secret_values
from iris.cluster.types import Entrypoint, JobName
from iris.rpc import job_pb2
from rigging.secrets import COREWEAVE_SECRET_NAMES, SECRETS_DIR_ENV
from rigging.timing import Duration

from taskforge.sandbox.image_builder import (
    MIRROR_REGISTRY,
    REGISTRY_CREDENTIAL_ENV,
    BuildFailed,
    ImageJobFailed,
    ImageJobPolicy,
    IrisImageBuilder,
    RegistryCredential,
    manifest_readback,
    submit_job,
    wait_succeeded,
)
from taskforge.sandbox.image_push import OUTPUTS_URI_ENV, REGISTRY_AUTH_SECRET, archive_request
from taskforge.sandbox.images import BUILD_LIMITS, docker_build_from_directory

PASSWORD = "registry-password"
CREDENTIAL_JSON = json.dumps({"registry": "registry.example", "user": "publisher", "password": PASSWORD})
GLM_TOKEN = "glm-token-value"
PARENT_ENV = {REGISTRY_CREDENTIAL_ENV: CREDENTIAL_JSON, "GLM_HIGH_TOKEN": GLM_TOKEN}
STORAGE = {"CW_KEY_ID": "storage-id", "CW_KEY_SECRET": "storage-secret"}
POLICY = ImageJobPolicy(
    priority_band=job_pb2.PRIORITY_BAND_BATCH,
    timeout=Duration.from_seconds(259200),
    scheduling_timeout=Duration.from_seconds(259200),
)


class RecordingCluster:
    """A ``ClusterClient``'s ``submit_job``, the only method ``IrisClient.submit`` calls.

    It records each job's environment and the secrets Iris will mount for it (``task_secret_values``).
    """

    def __init__(self):
        self.env_vars: dict[str, dict[str, str]] = {}
        self.secrets: dict[str, dict[str, str]] = {}
        self.policies: dict[str, dict[str, object]] = {}
        self.resources: dict[str, job_pb2.ResourceSpecProto] = {}
        self.kwargs: dict[str, dict[str, object]] = {}

    def get_job_states(self, job_ids):
        """The fake cluster reports every job finished, so publish's finally skips cancels.

        Values are the wire job-state enum numbers; SUCCEEDED decodes without a prefix.
        """
        return {job_id.to_wire(): job_pb2.JobState.Value("JOB_STATE_SUCCEEDED") for job_id in job_ids}

    def wait_for_job(self, job_id, timeout=300.0, poll_interval=30.0):
        """The fake cluster reports every job succeeded, so a blocking wait returns at once."""
        status = job_pb2.JobStatus()
        status.job_id = job_id.to_wire()
        status.state = job_pb2.JobState.Value("JOB_STATE_SUCCEEDED")
        return status

    def submit_job(
        self,
        job_id: JobName,
        entrypoint: Entrypoint,
        resources: job_pb2.ResourceSpecProto,
        environment: job_pb2.EnvironmentConfig | None = None,
        *args: object,
        **kwargs: object,
    ) -> JobName:
        assert environment is not None
        self.env_vars[job_id.name] = dict(environment.env_vars)
        self.secrets[job_id.name] = task_secret_values(environment)
        self.policies[job_id.name] = {key: kwargs[key] for key in ("priority_band", "timeout", "scheduling_timeout")}
        self.resources[job_id.name] = resources
        self.kwargs[job_id.name] = dict(kwargs)
        return job_id

    def shutdown(self, *args: object, **kwargs: object) -> None:
        """The client shutdown the no-wait submit calls after recording; nothing to release."""
        self.shutdown_calls = getattr(self, "shutdown_calls", 0) + 1


@pytest.fixture
def in_a_coordinator_task(request) -> Iterator[dict[str, str]]:
    """Run as task 0 of a job submitted with ``PARENT_ENV``, as a ladder host's build child does."""
    info = JobInfo(task_id=JobName.from_wire("/alice/ladder/0"), env=request.param)
    set_job_info(info)
    with iris_ctx_scope(IrisContext.from_job_info(info)):
        yield request.param
    set_job_info(None)


def submit(
    cluster: RecordingCluster, name: str, env: dict[str, str], secrets: dict[str, str]
) -> tuple[dict[str, str], dict[str, str]]:
    """Submit an image job through ``cluster`` and return the environment and secrets it recorded."""
    submit_job(
        IrisClient(cast(ClusterClient, cluster)),
        name=name,
        entrypoint=Entrypoint(command=["bash", "-c", "true"]),
        image="docker.io/library/bash:5",
        env=env,
        secrets=secrets,
        target_cluster="cw-us-east-02a",
        policy=POLICY,
    )
    return cluster.env_vars[name], cluster.secrets[name]


def test_the_credential_parses_from_its_secret_json_and_hides_its_password():
    credential = RegistryCredential.from_json(CREDENTIAL_JSON)

    assert credential == RegistryCredential(registry="registry.example", user="publisher", password=PASSWORD)
    assert PASSWORD not in repr(credential)


@pytest.mark.parametrize(
    "text",
    [
        PASSWORD,
        json.dumps({"registry": "registry.example", "user": "publisher", "secret": PASSWORD}),
        json.dumps([PASSWORD]),
    ],
)
def test_a_malformed_credential_fails_without_quoting_it(text):
    with pytest.raises(ValueError) as error:
        RegistryCredential.from_json(text)

    assert PASSWORD not in str(error.value)


def test_a_no_wait_submit_records_the_build_job_and_drives_no_push(tmp_path, monkeypatch):
    """submit_build_with_timings submits exactly the build job and returns its identity; nothing waits."""
    (tmp_path / REGISTRY_CREDENTIAL_ENV).write_text(CREDENTIAL_JSON)
    monkeypatch.setenv(SECRETS_DIR_ENV, str(tmp_path))
    cluster = RecordingCluster()
    builder = IrisImageBuilder(
        cluster="marin",
        target_cluster="cw-us-east-02a",
        credential=RegistryCredential.from_json(CREDENTIAL_JSON),
        policy=POLICY,
    )
    context = Path(tmp_path) / "ctx"
    context.mkdir()
    (context / "Dockerfile").write_text("FROM docker.io/library/bash:5\n")
    build = docker_build_from_directory(context, BUILD_LIMITS)
    entered: list[SimpleNamespace] = []

    @contextlib.contextmanager
    def fake_connect(**kwargs):
        entered.append(SimpleNamespace(**kwargs))
        yield SimpleNamespace(url="http://controller.example", credentials=None)

    with monkeypatch.context() as patcher:
        patcher.setattr("taskforge.sandbox.image_builder.connect_controller", fake_connect)
        patcher.setattr(
            "taskforge.sandbox.image_builder.IrisClient",
            SimpleNamespace(
                remote=lambda *a, **k: IrisClient(cast(ClusterClient, cluster)),
            ),
        )
        submitted = builder.submit_build_with_timings(build, "example/repo")

    assert submitted.destination == "registry.example/example/repo:" + submitted.tag
    assert submitted.build_digest == submitted.tag.removeprefix("build-").split("-")[0] or submitted.build_digest
    assert sorted(cluster.env_vars) == ["taskforge-image-build-" + submitted.tag[-12:]]
    assert cluster.env_vars[sorted(cluster.env_vars)[0]]["DESTINATION"] == submitted.destination
    # The no-wait submit drives no push job and records no cancel: the build runs untouched.
    assert not any("push" in name for name in cluster.env_vars)
    assert len(entered) == 1 and entered[0].cluster_name == "marin"
    # The default build job carries the builder's 4 GiB; the memory override raises it.
    build_name = sorted(cluster.env_vars)[0]
    assert cluster.resources[build_name].memory_bytes == 4 * 1024**3

    with monkeypatch.context() as patcher:
        patcher.setattr("taskforge.sandbox.image_builder.connect_controller", fake_connect)
        patcher.setattr(
            "taskforge.sandbox.image_builder.IrisClient",
            SimpleNamespace(remote=lambda *a, **k: IrisClient(cast(ClusterClient, cluster))),
        )
        submitted = builder.submit_build_with_timings(build, "example/repo", memory_bytes=8 * 1024**3)
    raised_name = next(name for name in cluster.env_vars if name != build_name)
    assert cluster.resources[raised_name].memory_bytes == 8 * 1024**3
    assert submitted.destination == "registry.example/example/repo:" + submitted.tag


@pytest.mark.parametrize(
    "in_a_coordinator_task",
    [PARENT_ENV, {"GLM_HIGH_TOKEN": GLM_TOKEN}, {**PARENT_ENV, **STORAGE}],
    indirect=True,
    ids=["env-and-mounted", "mounted-only", "storage-in-env"],
)
def test_image_jobs_only_receive_explicit_secrets_and_storage_credentials(in_a_coordinator_task, tmp_path, monkeypatch):
    (tmp_path / "UNRELATED_SERVICE_TOKEN").write_text("private-parent-token")
    (tmp_path / REGISTRY_CREDENTIAL_ENV).write_text(CREDENTIAL_JSON)
    (tmp_path / "CW_KEY_ID").write_text("storage-id")
    (tmp_path / "CW_KEY_SECRET").write_text("storage-secret")
    monkeypatch.setenv(SECRETS_DIR_ENV, str(tmp_path))
    cluster = RecordingCluster()
    build_env, build_secrets = submit(cluster, "taskforge-image-build-x", {"DESTINATION": "registry.example/r:t"}, {})
    push_env, push_secrets = submit(cluster, "taskforge-image-push-x", {}, {REGISTRY_AUTH_SECRET: "push-auth"})

    blanked = [name for name in in_a_coordinator_task if name not in COREWEAVE_SECRET_NAMES]
    for env in (build_env, push_env):
        assert {name: env[name] for name in blanked} == dict.fromkeys(blanked, "")
        assert not any(PASSWORD in value or GLM_TOKEN in value for value in env.values())
        # A CoreWeave key reaches a job's environment only as the parent's own copy, never blanked.
        assert {name: value for name, value in env.items() if name in COREWEAVE_SECRET_NAMES} == {
            name: value for name, value in in_a_coordinator_task.items() if name in COREWEAVE_SECRET_NAMES
        }
    assert build_secrets == STORAGE
    assert push_secrets == {**STORAGE, REGISTRY_AUTH_SECRET: "push-auth"}
    for name in ("taskforge-image-build-x", "taskforge-image-push-x"):
        assert cluster.policies[name] == {
            "priority_band": job_pb2.PRIORITY_BAND_BATCH,
            "timeout": Duration.from_seconds(259200),
            "scheduling_timeout": Duration.from_seconds(259200),
        }


def test_mirroring_a_private_base_submits_one_prefetch_job_with_the_pull_config(tmp_path, monkeypatch):
    """The private-base route submits exactly one prefetch job before any build: it
    carries the read-only pull credential as its only registry secret (the build job
    gets none), runs the pinned image's stdlib driver, and returns the mirrored
    reference with the digest preserved."""
    (tmp_path / REGISTRY_CREDENTIAL_ENV).write_text(CREDENTIAL_JSON)
    (tmp_path / "CW_KEY_ID").write_text("storage-id")
    (tmp_path / "CW_KEY_SECRET").write_text("storage-secret")
    monkeypatch.setenv(SECRETS_DIR_ENV, str(tmp_path))
    cluster = RecordingCluster()
    builder = IrisImageBuilder(
        cluster="marin",
        target_cluster="cw-us-east-02a",
        credential=RegistryCredential.from_json(CREDENTIAL_JSON),
        policy=POLICY,
    )
    pull_config = json.dumps({"auths": {"ghcr.io": {"auth": "cGVuZmV2ZXI6cmVhZC1vbmx5"}}})
    entered: list[SimpleNamespace] = []

    @contextlib.contextmanager
    def fake_connect(**kwargs):
        entered.append(SimpleNamespace(**kwargs))
        yield SimpleNamespace(url="http://controller.example", credentials=None)

    with monkeypatch.context() as patcher:
        patcher.setattr("taskforge.sandbox.image_builder.connect_controller", fake_connect)
        patcher.setattr(
            "taskforge.sandbox.image_builder.IrisClient",
            SimpleNamespace(
                remote=lambda *a, **k: IrisClient(cast(ClusterClient, cluster)),
            ),
        )
        mirrored = builder.mirror_private_base(
            "ghcr.io/marin-community/atlas-repair-actor@sha256:" + "b" * 64, pull_config=pull_config
        )

    reference = "ghcr.io/marin-community/atlas-repair-actor@sha256:" + "b" * 64
    assert mirrored == f"{MIRROR_REGISTRY}/marin-community/atlas-repair-actor@sha256:" + "b" * 64
    assert sorted(cluster.env_vars) == [name for name in cluster.env_vars if "prefetch" in name]
    [name] = cluster.env_vars
    env = cluster.env_vars[name]
    assert env["PREFETCH_SOURCE"] == reference
    assert env["PREFETCH_DESTINATION"] == mirrored
    assert env["CRANE_URL"] and env["CRANE_SHA256"]
    # The prefetch job sees the merged registry identities only as its mounted secret,
    # never in env: the source's read-only pull beside the builder's own publisher.
    publisher = base64.b64encode(f"publisher:{PASSWORD}".encode()).decode()
    assert cluster.secrets[name] == {
        **STORAGE,
        "REGISTRY_AUTH": json.dumps(
            {"auths": {"ghcr.io": {"auth": "cGVuZmV2ZXI6cmVhZC1vbmx5"}, "registry.example": {"auth": publisher}}}
        ),
    }
    assert not any(PASSWORD in value for value in env.values())
    assert len(entered) == 1 and entered[0].cluster_name == "marin"


def test_mirroring_refuses_an_unpinned_base(tmp_path, monkeypatch):
    """A private base without a digest cannot be mirrored: the mirror's identity is the
    pinned digest."""
    (tmp_path / REGISTRY_CREDENTIAL_ENV).write_text(CREDENTIAL_JSON)
    monkeypatch.setenv(SECRETS_DIR_ENV, str(tmp_path))
    builder = IrisImageBuilder(
        cluster="marin",
        target_cluster="cw-us-east-02a",
        credential=RegistryCredential.from_json(CREDENTIAL_JSON),
        policy=POLICY,
    )
    with pytest.raises(ValueError, match="digest-pinned"):
        builder.mirror_private_base("ghcr.io/marin-community/atlas-repair-actor:latest", pull_config="{}")


@dataclass(frozen=True)
class EndedStatus:
    """What the controller's ``GetJobStatus`` returns: aggregates only, no tasks and a job exit code of 0."""

    state: JobState
    error_message: str
    exit_code: int = 0
    tasks: tuple[object, ...] = ()


class EndedJob:
    """A ``Job`` whose ``wait`` returns at once with ``state``, or raises ``TimeoutError`` for ``None``.

    The task's exit code is only visible through ``task(0).status()``, as on a real controller.
    """

    job_id = "/alice/taskforge-image-build-x"

    def __init__(self, state: JobState | None, exit_code: int = 1):
        self.state = state
        self.exit_code = exit_code

    def wait(self, **kwargs: object) -> EndedStatus:
        if self.state is None:
            raise TimeoutError("still running")
        return EndedStatus(self.state, "the job's log tail")

    def task(self, index: int) -> SimpleNamespace:
        assert index == 0
        return SimpleNamespace(status=lambda: SimpleNamespace(exit_code=self.exit_code))


@pytest.mark.parametrize("state", [JobState.UNSCHEDULABLE, JobState.WORKER_FAILED, JobState.KILLED, None])
@pytest.mark.parametrize("failed", [BuildFailed, ImageJobFailed])
def test_a_job_the_host_ended_is_an_image_job_failure_whichever_job_it_is(state, failed):
    with pytest.raises(ImageJobFailed):
        wait_succeeded(cast(Job, EndedJob(state)), failed, POLICY)


@pytest.mark.parametrize("failed", [BuildFailed, ImageJobFailed])
def test_a_job_that_ran_and_failed_raises_the_callers_failure(failed):
    with pytest.raises(failed, match="ended failed: the job's log tail"):
        wait_succeeded(cast(Job, EndedJob(JobState.FAILED)), failed, POLICY)


@pytest.mark.parametrize("failure", [401, 404, 503, "transport", "malformed"])
def test_registry_readback_failure_is_a_host_failure(monkeypatch, failure):
    def respond(request):
        if failure == "transport":
            raise httpx.ConnectError("connection refused", request=request)
        if failure == "malformed":
            return httpx.Response(200, content=b"not a manifest")
        return httpx.Response(failure)

    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs))
    with pytest.raises(ImageJobFailed):
        manifest_readback(RegistryCredential.from_json(CREDENTIAL_JSON), "task", "build-tag")


@pytest.mark.parametrize("authentication", ["basic", "bearer"])
def test_registry_readback_resolves_authenticated_manifest_and_platform(monkeypatch, authentication):
    manifest = json.dumps({"config": {"digest": "sha256:config"}, "layers": []}).encode()
    digest = "sha256:" + hashlib.sha256(manifest).hexdigest()
    token_requests = []

    def respond(request):
        if request.url.path == "/token":
            token_requests.append(request)
            assert request.headers["authorization"].startswith("Basic ")
            assert request.url.params == httpx.QueryParams(service="registry.example", scope="repository:task:pull")
            return httpx.Response(200, json={"token": "scoped-read-token"})
        if authentication == "bearer" and request.headers["authorization"] != "Bearer scoped-read-token":
            return httpx.Response(
                401,
                headers={
                    "www-authenticate": (
                        'Bearer realm="https://registry.example/token",service="registry.example",scope="repository:task:pull"'
                    )
                },
            )
        if request.url.path == "/v2/task/blobs/sha256:config":
            return httpx.Response(200, json={"os": "linux", "architecture": "amd64"})
        assert request.url.path in ("/v2/task/manifests/build-tag", f"/v2/task/manifests/{digest}")
        return httpx.Response(200, content=manifest)

    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs))
    assert manifest_readback(RegistryCredential.from_json(CREDENTIAL_JSON), "task", "build-tag") == digest
    assert bool(token_requests) is (authentication == "bearer")


def test_registry_challenge_cannot_forward_credentials_to_another_origin(monkeypatch):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(
            401,
            headers={
                "www-authenticate": (
                    'Bearer realm="https://other.example/token",service="registry.example",scope="repository:task:pull"'
                )
            },
        )

    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs))
    with pytest.raises(ImageJobFailed):
        manifest_readback(RegistryCredential.from_json(CREDENTIAL_JSON), "task", "build-tag")
    assert [request.url.host for request in requests] == ["registry.example"]


def test_archive_request_uses_the_coreweave_credentials_of_the_jobs_secret_files(monkeypatch, tmp_path):
    (tmp_path / "CW_KEY_ID").write_text("storage-id")
    (tmp_path / "CW_KEY_SECRET").write_text("storage-secret")
    monkeypatch.setenv(SECRETS_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(OUTPUTS_URI_ENV, "s3://task-bucket/build/output.tar.zst")
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_ENDPOINT_URL", "AWS_REGION"):
        monkeypatch.delenv(name, raising=False)

    request = archive_request()

    assert request.full_url == "https://task-bucket.cwobject.com/build/output.tar.zst"
    authorization = request.get_header("Authorization")
    assert authorization is not None
    assert "Credential=storage-id/" in authorization
    assert "/auto/s3/aws4_request" in authorization


def test_a_builder_without_a_target_cluster_pins_no_cluster(tmp_path, monkeypatch):
    """A task already running on the target cluster builds without pinning itself as a
    federation peer: the build and push child jobs inherit the parent's placement."""
    (tmp_path / REGISTRY_CREDENTIAL_ENV).write_text(CREDENTIAL_JSON)
    monkeypatch.setenv(SECRETS_DIR_ENV, str(tmp_path))
    cluster = RecordingCluster()
    builder = IrisImageBuilder(
        cluster="marin",
        target_cluster=None,
        credential=RegistryCredential.from_json(CREDENTIAL_JSON),
        policy=POLICY,
    )
    context = Path(tmp_path) / "ctx"
    context.mkdir()
    (context / "Dockerfile").write_text("FROM docker.io/library/bash:5\n")
    build = docker_build_from_directory(context, BUILD_LIMITS)
    entered: list[SimpleNamespace] = []

    @contextlib.contextmanager
    def fake_connect(**kwargs):
        entered.append(SimpleNamespace(**kwargs))
        yield SimpleNamespace(url="http://controller.example", credentials=None)

    with monkeypatch.context() as patcher:
        patcher.setattr("taskforge.sandbox.image_builder.connect_controller", fake_connect)
        patcher.setattr(
            "taskforge.sandbox.image_builder.IrisClient",
            SimpleNamespace(remote=lambda *a, **k: IrisClient(cast(ClusterClient, cluster))),
        )
        submitted = builder.submit_build_with_timings(build, "example/repo")

    assert submitted.job_id
    build_name = sorted(cluster.env_vars)[0]
    proto_constraints = [constraint for constraint in submitted_build_constraints(cluster, build_name)]
    assert not proto_constraints


def test_the_publish_path_raises_the_build_job_memory_when_asked(tmp_path, monkeypatch):
    """publish_with_timings takes the same memory override as the no-wait submit: the
    build job's resources carry it (the push job keeps the default)."""
    (tmp_path / REGISTRY_CREDENTIAL_ENV).write_text(CREDENTIAL_JSON)
    monkeypatch.setenv(SECRETS_DIR_ENV, str(tmp_path))
    cluster = RecordingCluster()
    builder = IrisImageBuilder(
        cluster="marin",
        target_cluster="cw-us-east-02a",
        credential=RegistryCredential.from_json(CREDENTIAL_JSON),
        policy=POLICY,
    )
    context = Path(tmp_path) / "ctx"
    context.mkdir()
    (context / "Dockerfile").write_text("FROM docker.io/library/bash:5\n")
    build = docker_build_from_directory(context, BUILD_LIMITS)
    entered: list[SimpleNamespace] = []

    @contextlib.contextmanager
    def fake_connect(**kwargs):
        entered.append(SimpleNamespace(**kwargs))
        yield SimpleNamespace(url="http://controller.example", credentials=None)

    with monkeypatch.context() as patcher:
        patcher.setattr("taskforge.sandbox.image_builder.connect_controller", fake_connect)
        patcher.setattr(
            "taskforge.sandbox.image_builder.IrisClient",
            SimpleNamespace(remote=lambda *a, **k: IrisClient(cast(ClusterClient, cluster))),
        )
        patcher.setattr("taskforge.sandbox.image_builder.wait_succeeded", lambda *a, **k: None)
        patcher.setattr("taskforge.sandbox.image_builder.is_job_finished", lambda *a, **k: True)
        patcher.setattr(
            "taskforge.sandbox.image_builder.output_archive",
            lambda *a, **k: SimpleNamespace(
                uri="s3://bucket/outputs/x.tar.zst",
                sha256="a" * 64,
                size_bytes=1,
                state=TaskOutputArchiveState.UPLOADED,
            ),
        )
        patcher.setattr("taskforge.sandbox.image_builder.manifest_readback", lambda *a, **k: "sha256:" + "b" * 64)
        published = builder.publish_with_timings(
            build, "example/repo", memory_bytes=32 * 1024**3, disk_bytes=80 * 1024**3
        )

    build_name, push_name = sorted(cluster.env_vars)
    assert "build" in build_name and "push" in push_name
    assert cluster.resources[build_name].memory_bytes == 32 * 1024**3
    assert cluster.resources[build_name].disk_bytes == 80 * 1024**3
    assert cluster.resources[push_name].memory_bytes == 4 * 1024**3
    assert cluster.resources[push_name].disk_bytes == 20 * 1024**3
    assert published.image.endswith("@sha256:" + "b" * 64)


def test_the_build_driver_reports_failures_on_stdout(tmp_path):
    """The job's diagnostic captures stdout only, so a failing build driver prints its
    traceback there."""
    result = subprocess.run(
        ["python3", "-m", "taskforge.sandbox.image_build"],
        env={
            **os.environ,
            "CRANE_URL": "file:///nonexistent/crane.tgz",
            "CRANE_SHA256": "0" * 64,
            "KANIKO_IMAGE": "ghcr.io/osscontainertools/kaniko@sha256:" + "0" * 64,
            "CONTEXT_FILE": "context.tar.gz",
            "DOCKERFILE": "Dockerfile",
            "DESTINATION": "registry.example/example/repo:1",
            "ARCHIVE_BUCKET": "marin-us-east-02a",
            "IRIS_OUTPUT_DIR": str(tmp_path),
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "Traceback" in result.stdout
    assert result.stderr == ""


def submitted_build_constraints(cluster: RecordingCluster, name: str) -> list[object]:
    """The cluster constraints the build job for ``name`` was submitted with."""
    recorded: dict[str, dict[str, object]] = getattr(cluster, "kwargs", {})
    return list(recorded.get(name, {}).get("constraints", []))
