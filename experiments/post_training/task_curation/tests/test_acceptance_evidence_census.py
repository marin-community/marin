# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The acceptance-evidence census classification binds only verified declarative execution.

Ruling 2026-11-25 13:00 EST: a cohort's passing acceptance run is the declarative
execution evidence. Ruling 2026-11-30 wires that classification into the in-graph
census: the census measures declared demands as now and classifies
safe-with-zero-snapshots only when the config names a passing acceptance run whose
succeeded state the submission verified fail-closed.
"""

import json

import pytest
from finestore.rl.curation import DaytonaSafety
from iris.resources.state import JobState
from marin.execution.artifact import ArtifactRecord, result_type_name, write_record
from pydantic import ValidationError

from experiments.post_training.task_curation.census_binding import check_receipt_evidence, receipt_from_census
from experiments.post_training.task_curation.claim_retirement import backend_unretired
from experiments.post_training.task_curation.ingest_stages.ingest_config import (
    AcceptanceEvidence,
    IngestConfig,
    IngestMode,
)
from experiments.post_training.task_curation.ingest_stages.submission import (
    acceptance_job_state,
    verify_acceptance_evidence,
)
from experiments.post_training.task_curation.lexical_artifacts import SourceTextPopulation
from experiments.post_training.task_curation.lexical_contamination import write_text_population
from experiments.post_training.task_curation.local import artifact_prefix
from experiments.post_training.task_curation.published_census import (
    CensusConfig,
    classify_with_acceptance_evidence,
    measure_population,
)
from experiments.post_training.task_curation.tests.prebuilt_fixtures import prebuilt_task

EVIDENCE = AcceptanceEvidence(job="acceptance-fixture-job", cluster="cw-us-east-02a")


@pytest.fixture
def over_budget_census(tmp_path):
    """An eleven-image population whose declared identities exceed the snapshot budget."""
    documents = [
        (
            json.loads(prebuilt_task(f"task-{index}", image=f"image-{index}@sha256:" + "a" * 64)["lowered_task_spec"])[
                "task"
            ],
            {},
        )
        for index in range(11)
    ]
    with artifact_prefix(str(tmp_path)):
        files = write_text_population(documents, str(tmp_path / "population"))
        population = SourceTextPopulation(
            path=str(tmp_path / "population"),
            source_id="fixture",
            dataset_id="open-athena/fixture",
            dataset_revision="a" * 40,
            source_version="1",
            converter_revision="b" * 40,
            text_renderer_version="renderer-v1",
            task_count=files.task_count,
            text_sha256=files.text_sha256,
            task_specs_sha256=files.task_specs_sha256,
            main_output_dir=files.main_output_dir,
            specs_output_dir=files.specs_output_dir,
            converter_rejections={},
            admission_rejections={},
        )
        write_record(
            ArtifactRecord(
                output_path=population.path,
                result_type=result_type_name(type(population)),
                result=population.result_payload(),
            )
        )
        census = measure_population(CensusConfig(population.path, str(tmp_path / "snapshots")))
    assert census.daytona_snapshot_count == census.task_count == 11
    assert census.daytona_unsafe_reasons == ["too_many_snapshots"]
    return census


def test_the_classification_clears_only_snapshot_accounting(over_budget_census):
    """Safe with zero snapshots; the declared measurement stays archived, slots preserved."""
    classified = classify_with_acceptance_evidence(over_budget_census, EVIDENCE.job, EVIDENCE.cluster)
    assert classified.daytona_safety == "safe"
    assert classified.daytona_snapshot_count == 0 and classified.snapshot_sizes == {}
    assert classified.daytona_execution_failures == 0 and not classified.daytona_unsafe_reasons
    assert classified.daytona_machine_slots == over_budget_census.daytona_machine_slots == 11
    assert classified.daytona_roles == over_budget_census.daytona_roles
    assert classified.task_specs_sha256 == over_budget_census.task_specs_sha256
    assert classified.acceptance_evidence == f"iris://{EVIDENCE.cluster}/benfeuer/{EVIDENCE.job}"
    declared = classified.declared_measurement
    assert declared is not None and declared["snapshot_count"] == 11
    assert declared["snapshot_sizes"] == over_budget_census.snapshot_sizes
    assert "2026-11-25" in declared["superseded_by"] and "2026-11-30" in declared["superseded_by"]
    assert EVIDENCE.job in classified.daytona_count_basis
    # The measured record is not mutated in place.
    assert over_budget_census.daytona_snapshot_count == 11


def test_the_classified_census_binds_a_safe_receipt(over_budget_census, tmp_path):
    """The classified record satisfies the receipt-evidence binding and retires a backend claim."""
    classified = classify_with_acceptance_evidence(over_budget_census, EVIDENCE.job, EVIDENCE.cluster)
    with artifact_prefix(str(tmp_path)):
        write_record(
            ArtifactRecord(
                output_path=classified.path,
                result_type=result_type_name(type(classified)),
                result=classified.result_payload(),
            )
        )
        receipt = receipt_from_census(classified.model_dump(mode="json"), None)
        check_receipt_evidence(receipt)
    assert receipt.measurement.safety is DaytonaSafety.SAFE
    assert backend_unretired(receipt.measurement) is None


def test_a_plainly_measured_census_carries_no_evidence(over_budget_census):
    """The classification is opt-in: the measured census has no evidence fields."""
    assert over_budget_census.acceptance_evidence is None
    assert over_budget_census.declared_measurement is None


def test_the_acceptance_block_validates():
    """A block without its job or cluster refuses; the block round-trips."""
    assert AcceptanceEvidence(job="j", cluster="c").job == "j"
    with pytest.raises(ValidationError):
        AcceptanceEvidence(job="", cluster="c")
    with pytest.raises(ValidationError):
        AcceptanceEvidence.model_validate({"job": "j"})


@pytest.fixture
def policy():
    return IngestConfig(
        source_id="fixture:source",
        upstream={"repository": "open-athena/fixture", "revision": "a" * 40, "path": "tasks.parquet"},
        intended_use=["train"],
        converter_module="experiments.post_training.task_curation.datasets.rst_v5_repair",
        cluster="cw-us-east-02a",
        mode=IngestMode.REPAIR,
    )


def test_the_evidence_block_is_excluded_when_absent(policy):
    """An absent block must not drift an existing config's digest dump."""
    dump = policy.model_dump(mode="json")
    assert "acceptance_evidence" not in dump
    with_evidence = policy.model_copy(update={"acceptance_evidence": EVIDENCE})
    assert with_evidence.model_dump(mode="json")["acceptance_evidence"] == {
        "job": EVIDENCE.job,
        "cluster": EVIDENCE.cluster,
    }


def _policy_with_evidence(policy) -> IngestConfig:
    return policy.model_copy(update={"acceptance_evidence": EVIDENCE})


def test_the_submission_verifies_a_succeeded_run(policy, monkeypatch):
    """A succeeded acceptance run verifies; the census may classify on it."""
    seen = {}

    def state(job_id: str, cluster: str):
        seen["query"] = (job_id, cluster)
        return JobState.SUCCEEDED

    monkeypatch.setattr("experiments.post_training.task_curation.ingest_stages.submission.acceptance_job_state", state)
    verify_acceptance_evidence(_policy_with_evidence(policy))
    assert seen["query"] == (f"/benfeuer/{EVIDENCE.job}", EVIDENCE.cluster)


@pytest.mark.parametrize("state", [JobState.RUNNING, JobState.FAILED, None])
def test_the_submission_refuses_an_unverified_run(policy, monkeypatch, state):
    """A pending, failed or missing acceptance run refuses every entry path."""
    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.submission.acceptance_job_state",
        lambda job_id, cluster: state,
    )
    with pytest.raises(ValueError, match="REFUSED"):
        verify_acceptance_evidence(_policy_with_evidence(policy))


def test_the_submission_skips_a_policy_without_evidence(policy, monkeypatch):
    """A policy without the block queries nothing."""

    def fail(job_id: str, cluster: str):
        raise AssertionError("a policy without acceptance evidence must not query the controller")

    monkeypatch.setattr("experiments.post_training.task_curation.ingest_stages.submission.acceptance_job_state", fail)
    verify_acceptance_evidence(policy)


def test_acceptance_job_state_resolves_the_named_cluster(monkeypatch):
    """The state query connects to the evidence's own cluster, not the submitting one."""
    opened = {}

    class FakeEndpoint:
        url = "https://controller"

        credentials = None

        def __enter__(self):
            opened["cluster"] = self.cluster
            return self

        def __exit__(self, *args):
            return False

    class FakeClient:
        def __init__(self, url, credentials=None):
            pass

        @classmethod
        def remote(cls, url, credentials=None):
            return cls(url, credentials)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def list_jobs(self, prefix):
            return []

    def connect(cluster_name):
        endpoint = FakeEndpoint()
        endpoint.cluster = cluster_name
        return endpoint

    monkeypatch.setattr("experiments.post_training.task_curation.ingest_stages.submission.connect_controller", connect)
    monkeypatch.setattr("experiments.post_training.task_curation.ingest_stages.submission.IrisClient", FakeClient)
    assert acceptance_job_state("/benfeuer/j", "cw-us-east-02a") is None
    assert opened["cluster"] == "cw-us-east-02a"
