# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import pytest
from iris.client.client import IrisClient
from iris.cluster.client.job_info import set_job_info
from iris.cluster.client.protocol import ClusterClient
from iris.cluster.types import MAX_JOB_DESCRIPTION_CHARS, Entrypoint, JobName, ResourceSpec
from iris.rpc import job_pb2

ISSUE_URL = "https://github.com/marin-community/marin/issues/7"


class _RecordingCluster:
    def __init__(self) -> None:
        self.submitted_tags: list[job_pb2.JobTags | None] = []
        self.submitted_descriptions: list[str | None] = []

    def submit_job(
        self, *, job_id: JobName, tags: job_pb2.JobTags | None = None, description: str | None = None, **_kwargs
    ) -> JobName:
        self.submitted_tags.append(tags)
        self.submitted_descriptions.append(description)
        return job_id


def _noop() -> None:
    pass


@pytest.fixture
def cluster(monkeypatch, tmp_path) -> _RecordingCluster:
    monkeypatch.delenv("IRIS_TASK_ID", raising=False)
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path))
    set_job_info(None)
    return _RecordingCluster()


def _submit(cluster: _RecordingCluster, tags: job_pb2.JobTags | None, description: str | None = None) -> None:
    client = IrisClient(cast(ClusterClient, cluster))
    client.submit(
        Entrypoint.from_callable(_noop), "job", ResourceSpec(cpu=1, memory="1g"), tags=tags, description=description
    )


@pytest.mark.parametrize("gh_issue", ["Marin-Community/marin#7", "https://github.com/Marin-Community/Marin/issues/7"])
def test_submit_sends_a_short_or_mixed_case_issue_as_its_lowercase_url(cluster, gh_issue):
    tags = job_pb2.JobTags(category="rl", gh_issue=gh_issue)
    _submit(cluster, tags)
    assert cluster.submitted_tags == [job_pb2.JobTags(category="rl", gh_issue=ISSUE_URL)]
    assert tags.gh_issue == gh_issue


@pytest.mark.parametrize(
    "tags, description, error",
    [
        (job_pb2.JobTags(gh_issue="#7"), None, "'#7' is not a GitHub issue"),
        (job_pb2.JobTags(category="post-training"), None, "'post-training'"),
        (None, "d" * (MAX_JOB_DESCRIPTION_CHARS + 1), f"{MAX_JOB_DESCRIPTION_CHARS + 1} characters"),
    ],
    ids=["issue-in-another-form", "unknown-category", "long-description"],
)
def test_submit_refuses_a_bad_tag_or_an_over_long_description_before_the_cluster_sees_it(
    cluster, tags, description, error
):
    with pytest.raises(ValueError, match=error):
        _submit(cluster, tags, description)
    assert cluster.submitted_tags == []


def test_submit_sends_a_description_exactly_at_the_limit(cluster):
    description = "d" * MAX_JOB_DESCRIPTION_CHARS
    _submit(cluster, None, description)
    assert cluster.submitted_descriptions == [description]
