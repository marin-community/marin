# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A real local reviewer campaign used by ingest and publication recovery tests."""

import pytest
from marin.inference.openai_chat import OpenAIChatClient
from taskcompendium.pipeline.review import ChatReviewer

from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.full_qc import SAMPLE_REVIEWER_VERSION, local_reviewer
from experiments.post_training.task_curation.ingest_stages.qc import QCRequest
from experiments.post_training.task_curation.sample_qc import review_panel
from experiments.post_training.task_curation.sample_qc_artifacts import SampleCampaignSource


@pytest.fixture
def completed_campaign(sample_panel, review_server, tmp_path):
    reviewer = ChatReviewer(
        OpenAIChatClient(f"http://127.0.0.1:{review_server.server_port}/v1", "unused", timeout=2),
        local_reviewer(SAMPLE_REVIEWER_VERSION),
        query_cache_root=str(tmp_path / "cache"),
    )
    output = tmp_path / "review"
    result = review_panel(sample_panel, reviewer, str(output))
    campaign = SampleCampaignSource(
        source_id=sample_panel.source_id,
        review_artifact=result.path,
        result=result.result,
        serving_jobs=(),
        reviewer_version=SAMPLE_REVIEWER_VERSION.value,
        qualification_status="pending",
    )
    path = output / "campaigns/producer-run/source.json"
    path.parent.mkdir(parents=True)
    path.write_text(campaign.model_dump_json())
    queue = seal_manifest({"panels": [sample_panel.model_dump(mode="json")]}, str(tmp_path / "queue.json"))
    request = QCRequest(
        input_sha256="a" * 64,
        source_id=sample_panel.source_id,
        source_revision="a" * 40,
        queue=queue,
        output_root=str(output),
    )
    reference = seal_manifest(request.model_dump(mode="json"), str(tmp_path / "request.json"))
    return reference, campaign, path
