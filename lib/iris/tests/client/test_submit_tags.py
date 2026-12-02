# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import pytest
from iris.client.client import IrisClient
from iris.cluster.client.job_info import set_job_info
from iris.cluster.client.protocol import ClusterClient
from iris.cluster.types import Entrypoint, JobName, ResourceSpec
from iris.rpc import job_pb2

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
