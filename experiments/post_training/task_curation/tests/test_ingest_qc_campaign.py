# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import subprocess
from pathlib import Path

import pytest
from marin.inference.openai_chat import OpenAIChatClient
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.pipeline.review import ChatReviewer

from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.full_qc import SAMPLE_REVIEWER_VERSION, local_reviewer
from experiments.post_training.task_curation.ingest_stages import qc, submission
from experiments.post_training.task_curation.ingest_stages.qc import QCRequest
from experiments.post_training.task_curation.release_stages.manifest import read_ref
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


def test_completed_campaign_pointer_binds_real_attempt_without_relaunch(
    completed_campaign, staged_job, tmp_path, monkeypatch
):
    request, campaign, manifest = completed_campaign
    original = manifest.read_bytes()
    execution = staged_job.execution.model_copy(
        update={"policy": staged_job.execution.policy.model_copy(update={"source_id": campaign.source_id})}
    )
    outcome_path = tmp_path / "outcome.json"
    prepared = seal_manifest(
        {"sample_request": request.model_dump(mode="json"), "qc_outcome_uri": str(outcome_path)},
        str(tmp_path / "prepared.json"),
    )

    def no_submission(*args, **kwargs):
        raise AssertionError("a completed campaign must not be submitted again")

    monkeypatch.setattr(submission.subprocess, "run", no_submission)
    reference = submission.review_sample(prepared, execution, Path(__file__).resolve().parents[4])
    outcome = qc.QCOutcome.model_validate(read_ref(reference))
    assert outcome.state is qc.QCState.REVIEWED
    assert outcome.review is not None
    assert read_ref(outcome.review)["review"]["path"] == campaign.review_artifact
    assert outcome.sample_count == campaign.result.sample_count == 3
    assert outcome.no_verdict_count == 0
    assert manifest.read_bytes() == original
    assert submission.review_sample(prepared, execution, Path(__file__).resolve().parents[4]) == reference


def test_successful_job_without_campaign_pointer_cannot_invent_an_unavailable_review(completed_campaign):
    request, _, path = completed_campaign
    path.unlink()
    with pytest.raises(ValueError, match="no producer campaign pointer"):
        qc.sample_outcome(request, "fixture-job", 0)


def test_completed_observations_survive_driver_failure_but_corrupt_records_fail_closed(completed_campaign):
    request, _, _ = completed_campaign
    outcome = qc.sample_outcome(request, "fixture-job", 1)
    assert outcome.state is qc.QCState.REVIEWED and outcome.no_verdict_count == 0
    # The actual records path is producer-owned too; the sealed review records it.
    observed = read_ref(outcome.review)
    records = StoragePath(observed["review"]["records_path"])
    records.write_bytes(records.read_bytes() + b"corrupt")
    with pytest.raises(ValueError):
        qc.sample_outcome(request, "fixture-job", 0)


def test_two_source_campaign_pointers_are_ambiguous_even_when_both_are_well_formed(completed_campaign):
    request, _, path = completed_campaign
    other = path.parent.parent / "another-run/source.json"
    other.parent.mkdir()
    other.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="ambiguous campaign"):
        qc.sample_outcome(request, "fixture-job", 0)


def test_running_qc_job_is_reattached_and_its_completed_observations_are_used(
    completed_campaign, staged_job, tmp_path, monkeypatch
):
    request, campaign, path = completed_campaign
    pending = tmp_path / "pending-campaign.json"
    path.rename(pending)
    execution = staged_job.execution.model_copy(
        update={"policy": staged_job.execution.policy.model_copy(update={"source_id": campaign.source_id})}
    )
    prepared = seal_manifest(
        {"sample_request": request.model_dump(mode="json"), "qc_outcome_uri": str(tmp_path / "outcome.json")},
        str(tmp_path / "prepared.json"),
    )
    # Controller lookup and wait are the scheduler I/O boundary. This scheduler
    # already owns the job and refuses any attempt to submit another one.
    monkeypatch.setattr(submission, "submitted_job", lambda _: True)

    def finish_existing(argv, **kwargs):
        if "wait" not in argv:
            raise AssertionError("the existing scheduler job must be reattached")
        pending.rename(path)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(submission.subprocess, "run", finish_existing)
    result = submission.review_sample(prepared, execution, Path(__file__).resolve().parents[4])
    outcome = qc.QCOutcome.model_validate(read_ref(result))
    assert outcome.state is qc.QCState.REVIEWED and outcome.sample_count == 3
    assert outcome.review is not None and read_ref(outcome.review)["review"]["path"] == campaign.review_artifact
