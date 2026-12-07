# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A subset reuses only unchanged physical SAMPLE observations."""

import hashlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.rl.curation import (
    ContentEvidenceReference,
    DatasetRelease,
    LexicalContaminationEvidence,
    RuledTaskExclusion,
)
from marin.inference.openai_chat import OpenAIChatClient
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.pipeline.review import ChatReviewer

from experiments.post_training.task_curation.admission_inventory import inventory_population
from experiments.post_training.task_curation.full_qc import ReviewerVersion, local_reviewer
from experiments.post_training.task_curation.registry import RegistryReference
from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.retained_census import StoredPopulationInput, stored_spec_population
from experiments.post_training.task_curation.ruled_subset_carry import carry_sample, carry_zero_overlap
from experiments.post_training.task_curation.ruled_subset_evidence import RuledSubsetProof
from experiments.post_training.task_curation.ruled_subset_population import write_ruled_subset
from experiments.post_training.task_curation.sample_qc import review_panel
from experiments.post_training.task_curation.sample_qc_receipts import sample_qc_receipt
from experiments.post_training.task_curation.tests.admission_fixtures import actor_census_input
from experiments.post_training.task_curation.tests.ruled_subset_fixtures import stored_task_rows


def reference(path):
    return ContentEvidenceReference(uri=str(path), sha256=file_sha256(StoragePath(str(path))))


def test_subset_carries_identical_seeded_panel_without_new_reviews_and_rejects_changed_task(tmp_path, review_server):
    ids = [f"task-{i:03d}" for i in range(101)]
    specs = tmp_path / "old-specs"
    specs.mkdir()
    original = specs / "tasks.parquet"
    pq.write_table(pa.Table.from_pylist(stored_task_rows(ids)), original)
    old_release = DatasetRelease(repo="fixture/old", revision="a" * 40, url="https://example.test/old")
    population = stored_spec_population(
        StoredPopulationInput("Fixture:source", old_release, str(specs), 101, "fixture"),
        str(tmp_path / "old-population"),
        "b" * 40,
    )
    old_input = actor_census_input(old_release.repo, old_release.revision, population.source_version, 101).model_copy(
        update={
            "converter_revision": "b" * 40,
            "task_specs_sha256": population.task_specs_sha256,
            "evidence_url": str(tmp_path / "old-population/.artifact.json"),
        }
    )
    inventory = inventory_population(population, old_input, str(tmp_path / "old-inventory"), None)
    with StoragePath(inventory.panel_path).open("rb") as stream:
        panel_ids = set(pq.read_table(stream, columns=["task_id"]).column(0).to_pylist())
    dropped = (set(ids) - panel_ids).pop()
    reviewer = ChatReviewer(
        OpenAIChatClient(f"http://127.0.0.1:{review_server.server_port}/v1", "unused", timeout=2),
        local_reviewer(ReviewerVersion.V3),
    )
    parent = sample_qc_receipt(review_panel(inventory.qc_panel(), reviewer, str(tmp_path / "review")).path)
    observations = StoragePath(parent.review.records_path).read_bytes()
    requests = len(review_server.requests)
    exclusion = RuledTaskExclusion(
        task_id=dropped,
        reason="environment-build-failed",
        ruling="Fixture ruling",
        evidence=[ContentEvidenceReference(uri="https://example.test/build", sha256="c" * 64)],
    )
    new_specs = tmp_path / "new-specs"
    new_specs.mkdir()
    output = new_specs / "tasks.parquet"
    subset = write_ruled_subset(original, output, old_input, (exclusion,))
    new_release = DatasetRelease(repo="fixture/subset", revision="d" * 40, url="https://example.test/subset")
    current_population = stored_spec_population(
        StoredPopulationInput("Fixture:source", new_release, str(new_specs), 100, "fixture"),
        str(tmp_path / "new-population"),
        "b" * 40,
    )
    current_input = old_input.model_copy(
        update={
            "dataset_id": new_release.repo,
            "dataset_revision": new_release.revision,
            "measured_tasks": 100,
            "task_specs_sha256": current_population.task_specs_sha256,
            "evidence_url": str(tmp_path / "new-population/.artifact.json"),
        }
    )
    current_inventory = inventory_population(current_population, current_input, str(tmp_path / "new-inventory"), None)
    qualification = seal(str(tmp_path / "qualification.json"), {})
    proof = RuledSubsetProof(
        source_id="Fixture:source",
        producer_revision="e" * 40,
        execution_job="registered-fixture",
        parent_receipt=RegistryReference(
            repo="fixture/registry", revision="f" * 40, path="parent.json", sha256="a" * 64
        ),
        parent_qualification=ContentEvidenceReference.model_validate(qualification.model_dump()),
        original_input=old_input,
        current_input=current_input,
        original_tasks=reference(original),
        current_tasks=reference(output),
        original=subset.original,
        retained=subset.retained,
        exclusions=(exclusion,),
    )
    proof_ref = ContentEvidenceReference.model_validate(
        seal(str(tmp_path / "proof.json"), proof.model_dump(mode="json")).model_dump()
    )
    carried = carry_sample(parent, current_inventory, proof_ref, proof, str(tmp_path / "carried"))
    assert carried.review.panel.retained_tasks == 100 and parent.review.panel.retained_tasks == 101
    assert carried.review.records_path == parent.review.records_path
    assert StoragePath(carried.review.records_path).read_bytes() == observations
    assert carried.review.result == parent.review.result and carried.review.result.reviewed == 100
    assert carried.review.panel.carry_forward and len(review_server.requests) == requests
    flags = tmp_path / "old-flags"
    flags.mkdir()
    marks = [{"id": task_id, "max_overlap": 0.0, "contaminated": False} for task_id in ids]
    mark_path = flags / "part-0.parquet"
    pq.write_table(pa.Table.from_pylist(marks), mark_path)
    original_marks = mark_path.read_bytes()
    lexical = LexicalContaminationEvidence(
        version=1,
        input_dataset_id=old_input.dataset_id,
        input_dataset_revision=old_input.dataset_revision,
        converter_revision=old_input.converter_revision,
        text_renderer_version=population.text_renderer_version,
        measured_tasks=101,
        contaminated_tasks=0,
        contaminated_fraction=0,
        max_overlap=0,
        mean_max_overlap=0,
        p95_max_overlap=0,
        matched_evals={},
        eval_corpus_version="frozen-fixture",
        eval_bloom_uri="s3://fixture/bloom",
        eval_hash_index_uri="s3://fixture/hash-index",
        feature_filter_version=4,
        ngram_length=13,
        overlap_threshold=0.5,
        min_matched_features=2,
        drop_set_uris=["s3://fixture/source-df", "s3://fixture/global-df"],
        task_flags_uri=str(flags),
        evidence_url="s3://fixture/original-lexical",
        receipt={
            "use": "train",
            "status": "clean",
            "retained_tasks": 101,
            "dropped_tasks": 0,
            "release": {
                "private": True,
                "format": "taskspec-parquet",
                "dataset_id": old_input.dataset_id,
                "dataset_revision": old_input.dataset_revision,
                "drop_manifest_uri": None,
                "original_private_dataset_id": None,
                "original_private_dataset_revision": None,
            },
        },
    )
    derived = carry_zero_overlap(lexical, proof_ref, proof, str(tmp_path / "lexical-subset"))
    with StoragePath(str(StoragePath(derived.task_flags_uri) / "part-000000.parquet")).open("rb") as stream:
        assert pq.read_table(stream).to_pylist() == [mark for mark in marks if mark["id"] != dropped]
    assert mark_path.read_bytes() == original_marks
    assert derived.drop_set_uris == lexical.drop_set_uris
    assert derived.eval_corpus_version == lexical.eval_corpus_version
    assert derived.receipt.retained_tasks == 100
    marks[0]["max_overlap"] = 0.25
    pq.write_table(pa.Table.from_pylist(marks), mark_path)
    with pytest.raises(ValueError, match="zero overlap"):
        carry_zero_overlap(lexical, proof_ref, proof, str(tmp_path / "foreign-lexical"))
    panel_path = Path(current_inventory.panel_path)
    rows = pq.read_table(panel_path).to_pylist()
    rows[0]["task_spec"] = rows[0]["task_spec"].replace("Do the task.", "Changed public instructions.")
    pq.write_table(pa.Table.from_pylist(rows), panel_path)
    forged_inventory = current_inventory.model_copy(
        update={"panel_sha256": hashlib.sha256(panel_path.read_bytes()).hexdigest()}
    )
    StoragePath(forged_inventory.evidence_url).write_text(forged_inventory.model_dump_json())
    with pytest.raises(ValueError, match="seeded content panel"):
        carry_sample(parent, forged_inventory, proof_ref, proof, str(tmp_path / "forged"))
