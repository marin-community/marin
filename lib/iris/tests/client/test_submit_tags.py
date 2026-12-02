# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from typing import cast

import pytest
from iris.client.client import IrisClient
from iris.cluster.client import remote_client
from iris.cluster.client.job_info import set_job_info
from iris.cluster.client.protocol import ClusterClient
from iris.cluster.client.remote_client import RemoteClusterClient
from iris.cluster.types import MAX_JOB_DESCRIPTION_CHARS, Entrypoint, JobName, ResourceSpec
from iris.rpc import controller_pb2, job_pb2

ISSUE_URL = "https://github.com/marin-community/marin/issues/7"


class _RecordingCluster:
    def __init__(self) -> None:
        self.submitted_tags: list[job_pb2.JobTags | None] = []

    def submit_job(self, *, job_id: JobName, tags: job_pb2.JobTags | None = None, **_kwargs) -> JobName:
        self.submitted_tags.append(tags)
        return job_id


def _noop() -> None:
    pass


@pytest.fixture
def cluster(monkeypatch, tmp_path) -> _RecordingCluster:
    monkeypatch.delenv("IRIS_TASK_ID", raising=False)
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path))
    set_job_info(None)
    return _RecordingCluster()


def _submit(cluster: _RecordingCluster, tags: job_pb2.JobTags) -> None:
    client = IrisClient(cast(ClusterClient, cluster))
    client.submit(Entrypoint.from_callable(_noop), "job", ResourceSpec(cpu=1, memory="1g"), tags=tags)


@pytest.mark.parametrize("gh_issue", ["Marin-Community/marin#7", "https://github.com/Marin-Community/Marin/issues/7"])
def test_submit_sends_a_short_or_mixed_case_issue_as_its_lowercase_url(cluster, gh_issue):
    tags = job_pb2.JobTags(category="rl", gh_issue=gh_issue)
    _submit(cluster, tags)
    assert cluster.submitted_tags == [job_pb2.JobTags(category="rl", gh_issue=ISSUE_URL)]
    assert tags.gh_issue == gh_issue


def test_submit_refuses_an_issue_in_another_form(cluster):
    with pytest.raises(ValueError, match="'#7' is not a GitHub issue"):
        _submit(cluster, job_pb2.JobTags(gh_issue="#7"))
    assert cluster.submitted_tags == []


class _RecordingController:
    def __init__(self) -> None:
        self.requests: list[controller_pb2.Controller.LaunchJobRequest] = []

    def launch_job(self, request, *, timeout_ms=None):
        self.requests.append(request)
        return controller_pb2.Controller.LaunchJobResponse(job_id=request.name)

    def close(self):
        pass


@pytest.fixture
def workspace_submit(monkeypatch, tmp_path):
    """Submits through a RemoteClusterClient with a workspace; returns the bundles built and requests sent."""
    monkeypatch.delenv("IRIS_TASK_ID", raising=False)
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path / "secrets"))
    set_job_info(None)
    bundles: list[Path] = []

    def record_bundle(workspace: Path, **_kwargs) -> bytes:
        bundles.append(workspace)
        return b"made-up bundle"

    monkeypatch.setattr(remote_client, "create_workspace_zip", record_bundle)
    controller = _RecordingController()
    cluster = RemoteClusterClient("http://controller.example:8080/", workspace=tmp_path)
    cluster._client = controller

    def submit(tags: job_pb2.JobTags | None = None, description: str | None = None) -> None:
        IrisClient(cluster).submit(
            Entrypoint.from_callable(_noop), "job", ResourceSpec(cpu=1, memory="1g"), tags=tags, description=description
        )

    yield submit, bundles, controller.requests
    cluster.shutdown()


@pytest.mark.parametrize(
    "tags, description, error",
    [
        (
            job_pb2.JobTags(category="post-training"),
            None,
            "Job tag category 'post-training' is not one of pre-training,",
        ),
        (None, "d" * (MAX_JOB_DESCRIPTION_CHARS + 1), "Job description has 1001 characters; the limit is 1000"),
    ],
    ids=["unknown-category", "long-description"],
)
def test_submit_refuses_what_the_controller_would_before_bundling(workspace_submit, tags, description, error):
    submit, bundles, requests = workspace_submit
    with pytest.raises(ValueError, match=error):
        submit(tags=tags, description=description)
    assert bundles == []
    assert requests == []


def test_submit_bundles_and_sends_a_listed_category_and_a_description_at_the_limit(workspace_submit):
    submit, bundles, requests = workspace_submit
    description = "d" * MAX_JOB_DESCRIPTION_CHARS
    submit(tags=job_pb2.JobTags(category="data-processing"), description=description)
    assert len(bundles) == 1
    [request] = requests
    assert request.tags.category == "data-processing"
    assert request.description == description
