# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The ruled task-level population drop on the retention-plan side.

A coordinator-ruled task whose environment or collect is measured broken must
not ship: the plan carries the typed ``RuledTaskExclusion`` records, the
selection drops the ruled rows beside the combined lexical/duplicate drops,
the counts conserve with a ruled term, and the publication receipt binds the
same records with their sealed evidence.
"""

import json
import pathlib

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.rl.curation import (
    DeconReceiptStatus,
    DecontaminatedRelease,
    LexicalContaminationEvidence,
    LexicalReceipt,
    LexicalUse,
    RuledTaskExclusion,
)
from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.ingest_stages.publication import ruled_plan_drop
from experiments.post_training.task_curation.lexical_artifacts import SourceTextPopulation
from experiments.post_training.task_curation.remediation_publish import ReleasePlan, filter_population

SOURCE = "Test:fixture-source"
POPULATION_SHA = "1" * 64


def _exclusion(row: str) -> RuledTaskExclusion:
    return RuledTaskExclusion(
        task_id=row,
        reason="environment/collect-timeout",
        ruling="Coordinator ruling 2026-11-29: typed row-level exclusion with sealed control evidence.",
        evidence=[{"uri": "s3://stub/receipt.json", "sha256": "a" * 64}],
    )


def _population(tmp_path: pathlib.Path) -> SourceTextPopulation:
    """raw=3 (retained, duplicate, lexical); the combined drops remove duplicate+lexical."""
    root = tmp_path / "population"
    (root / "specs").mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "id": name,
            "task_spec": json.dumps(
                {
                    "id": name,
                    "source": {
                        "dataset": "fixture",
                        "revision": "1",
                        "row": f"tasks.parquet:{i}",
                        "importer_revision": "1",
                    },
                    "answer": name,
                }
            ),
            "runtime": '{ "cpus": 2 }',
        }
        for i, name in enumerate(("retained", "duplicate", "lexical"))
    ]
    pq.write_table(pa.Table.from_pylist(rows), root / "specs" / "part-000000.parquet")
    return SourceTextPopulation(
        path=str(root),
        source_id=SOURCE,
        dataset_id="upstream/fixture",
        dataset_revision="a" * 40,
        source_version="1",
        converter_revision="b" * 40,
        text_renderer_version="test",
        task_count=3,
        text_sha256=POPULATION_SHA,
        task_specs_sha256=POPULATION_SHA,
        main_output_dir=str(root / "outputs" / "main"),
        specs_output_dir=str(root / "specs"),
        converter_rejections={},
        admission_rejections={},
        within_source_dedup={
            "raw_count": 3,
            "unique_count": 3,
            "within_source_duplicates": 0,
            "drop_manifest_uri": None,
        },
    )


def _plan(tmp_path: pathlib.Path, *, ruled: tuple[RuledTaskExclusion, ...] = ()) -> ReleasePlan:
    drops = tmp_path / "drops.parquet"
    pq.write_table(pa.table({"task_id": ["duplicate", "lexical"]}), drops)
    return ReleasePlan(
        source_id=SOURCE,
        source_dataset_id="upstream/fixture",
        source_revision="a" * 40,
        converter_revision="b" * 40,
        converter_version="1",
        input_artifact=str(tmp_path / "population"),
        task_specs_sha256=POPULATION_SHA,
        raw_count=3,
        unique_count=2,
        within_source_duplicates=1,
        raw_lexical_count=1,
        unique_lexical_count=1,
        combined_drop_count=2,
        ruled_drop_count=len(ruled),
        retained_count=1 - len(ruled),
        multiplicities={"1": 1, "2": 1},
        drop_manifest_uri=str(drops),
        combined_drop_manifest_uri=str(drops),
        evidence_url="https://example.test/frozen-plan",
        lexical_use="train",
        census_evidence_url="https://example.test/census",
        data_restriction=DataRestriction.OPEN,
        ruled_exclusions=ruled,
    )


def test_ruled_plan_drop_adjusts_the_counts_and_binds_the_records(tmp_path):
    population = _population(tmp_path)
    exclusions = (_exclusion("tasks.parquet:0"),)
    adjusted = ruled_plan_drop(_plan(tmp_path), population, exclusions)
    assert adjusted.retained_count == 0
    assert adjusted.ruled_drop_count == 1
    assert adjusted.ruled_exclusions == exclusions
    # The conservation identity: raw == retained + combined + ruled.
    assert adjusted.raw_count == adjusted.retained_count + adjusted.combined_drop_count + adjusted.ruled_drop_count


def test_a_ruled_row_absent_with_the_parent_witness_records_applied_at_parent(tmp_path):
    """Second-order repair: the parent release already dropped the rows — recorded, counts unchanged."""
    population = _population(tmp_path)
    exclusions = (_exclusion("tasks.parquet:9"),)
    parent_plan = _plan(tmp_path).model_copy(
        update={"ruled_exclusions": exclusions, "ruled_drop_count": 1, "retained_count": 0}
    )
    adjusted = ruled_plan_drop(_plan(tmp_path), population, exclusions, parent_plan)
    assert adjusted.retained_count == _plan(tmp_path).retained_count
    assert adjusted.ruled_drop_count == 0 and adjusted.ruled_exclusions == ()
    assert adjusted.ruled_applied_at_parent == exclusions
    # The conservation identity is untouched by the applied-at-parent record.
    assert adjusted.raw_count == adjusted.retained_count + adjusted.combined_drop_count + adjusted.ruled_drop_count


def test_a_ruled_row_absent_without_witness_coverage_refuses(tmp_path):
    """An absent row the parent plan does not name is an unexplained absence."""
    population = _population(tmp_path)
    exclusions = (_exclusion("tasks.parquet:9"),)
    parent_plan = _plan(tmp_path).model_copy(
        update={"ruled_exclusions": (_exclusion("tasks.parquet:7"),), "ruled_drop_count": 1}
    )
    with pytest.raises(ValueError, match="no parent release plan records dropping"):
        ruled_plan_drop(_plan(tmp_path), population, exclusions, parent_plan)


def test_a_ruled_row_absent_without_any_witness_refuses(tmp_path):
    """The first-order strictness: no parent plan witness, an absent row refuses."""
    with pytest.raises(ValueError, match="no parent release plan records dropping"):
        ruled_plan_drop(_plan(tmp_path), _population(tmp_path), (_exclusion("tasks.parquet:9"),), None)


def test_a_ruled_row_the_witness_dropped_but_is_present_refuses(tmp_path):
    """The parent plan claims the drop; the staged bytes carry the row — an inconsistency."""
    population = _population(tmp_path)
    exclusions = (_exclusion("tasks.parquet:0"),)
    parent_plan = _plan(tmp_path).model_copy(
        update={"ruled_exclusions": exclusions, "ruled_drop_count": 1, "retained_count": 0}
    )
    with pytest.raises(ValueError, match="are present in the staged bytes"):
        ruled_plan_drop(_plan(tmp_path), population, exclusions, parent_plan)


def test_a_mixed_ruling_drops_the_present_row_and_records_the_absent_one(tmp_path):
    """A ruled row present drops with shifted counts; an absent one records applied-at-parent."""
    population = _population(tmp_path)
    present_row, absent_row = _exclusion("tasks.parquet:0"), _exclusion("tasks.parquet:9")
    parent_plan = _plan(tmp_path).model_copy(update={"ruled_exclusions": (absent_row,), "ruled_drop_count": 1})
    adjusted = ruled_plan_drop(_plan(tmp_path), population, (present_row, absent_row), parent_plan)
    assert adjusted.ruled_exclusions == (present_row,)
    assert adjusted.ruled_drop_count == 1
    assert adjusted.retained_count == 0
    assert adjusted.ruled_applied_at_parent == (absent_row,)


def test_the_parent_bytes_stamps_judge_presence_across_the_locator_collision(tmp_path):
    """Second-order collision: the population re-stamps rows with the parent release's
    positions, whose strings collide with the ruled document's locators while naming
    different rows — presence is judged in the parent bytes' own stamp space."""
    population = _population(tmp_path)  # its rows stamp tasks.parquet:0/1/2
    exclusions = (_exclusion("tasks.parquet:1"),)  # collides with the population's row-1 stamp
    parent_plan = _plan(tmp_path).model_copy(
        update={"ruled_exclusions": exclusions, "ruled_drop_count": 1, "retained_count": 0}
    )
    # The parent bytes carry different stamps and lack the ruled locator: the row
    # is absent because the parent dropped it — applied at the parent, counts unchanged.
    adjusted = ruled_plan_drop(
        _plan(tmp_path), population, exclusions, parent_plan, parent_locators=frozenset({"tasks.parquet:7"})
    )
    assert adjusted.ruled_applied_at_parent == exclusions
    assert adjusted.ruled_drop_count == 0 and adjusted.retained_count == _plan(tmp_path).retained_count


def test_a_ruled_row_present_in_the_parent_bytes_drops_from_the_population(tmp_path):
    """A ruled locator the parent bytes carry is present: the first-order drop path."""
    population = _population(tmp_path)  # its rows stamp tasks.parquet:0/1/2 — the parent's space
    exclusions = (_exclusion("tasks.parquet:0"),)
    adjusted = ruled_plan_drop(
        _plan(tmp_path), population, exclusions, None, parent_locators=frozenset({"tasks.parquet:0", "tasks.parquet:5"})
    )
    assert adjusted.ruled_exclusions == exclusions and adjusted.ruled_drop_count == 1
    assert adjusted.retained_count == 0 and adjusted.ruled_applied_at_parent == ()


def test_a_present_ruled_row_unmatchable_in_the_population_refuses(tmp_path):
    """A ruled row the parent bytes carry but the population's stamps cannot map refuses
    rather than silently skipping the drop."""
    population = _population(tmp_path)
    with pytest.raises(ValueError, match="cannot be matched to the population"):
        ruled_plan_drop(
            _plan(tmp_path),
            population,
            (_exclusion("tasks.parquet:5"),),
            None,
            parent_locators=frozenset({"tasks.parquet:5"}),
        )


@pytest.mark.parametrize(
    ("exclusions", "match"),
    [
        ((_exclusion("tasks.parquet:9"),), "the population lacks"),
        ((_exclusion("tasks.parquet:2"),), "combined drops"),
        ((_exclusion("tasks.parquet:0"), _exclusion("tasks.parquet:0")), r"repeat a row locator"),
    ],
)
def test_ruled_plan_drop_refuses_stale_or_repeated_rulings(tmp_path, exclusions, match):
    with pytest.raises(ValueError, match=match):
        ruled_plan_drop(_plan(tmp_path), _population(tmp_path), exclusions)


def test_the_selection_drops_ruled_rows_beside_the_combined_manifest(tmp_path):
    population = _population(tmp_path)
    plan = ruled_plan_drop(_plan(tmp_path), population, (_exclusion("tasks.parquet:0"),))
    retained = tmp_path / "retained.parquet"
    result = filter_population(plan, str(population.specs_output_dir), retained, None)
    assert [row["id"] for row in pq.read_table(retained).to_pylist()] == []
    assert result["hashes"] == {}


def test_the_selection_refuses_a_ruled_id_sitting_in_the_combined_manifest(tmp_path):
    population = _population(tmp_path)
    plan = _plan(tmp_path).model_copy(
        update={"ruled_exclusions": (_exclusion("tasks.parquet:2"),), "ruled_drop_count": 1, "retained_count": 0}
    )
    retained = tmp_path / "retained-refused.parquet"
    with pytest.raises(ValueError, match="does not match plan"):
        filter_population(plan, str(population.specs_output_dir), retained, None)


def _lexical_evidence(measured_tasks: int, retained: int, ruled: int):
    """Lexical evidence wrapping a training receipt whose accounting includes
    the ruled drop term."""
    return LexicalContaminationEvidence(
        version=1,
        input_dataset_id="open-athena/retained-fixture",
        input_dataset_revision="d" * 40,
        converter_revision="b" * 40,
        text_renderer_version="test",
        measured_tasks=measured_tasks,
        contaminated_tasks=0,
        contaminated_fraction=0.0,
        max_overlap=0.0,
        mean_max_overlap=0.0,
        p95_max_overlap=0.0,
        matched_evals={},
        eval_corpus_version="aa-index-v4.1.1-v3",
        eval_bloom_uri="s3://bloom/example",
        eval_hash_index_uri="s3://bloom/example/_bloom/eval_hash_index.parquet",
        feature_filter_version=4,
        ngram_length=13,
        overlap_threshold=0.5,
        min_matched_features=2,
        drop_set_uris=["s3://drops/example"],
        task_flags_uri="s3://flags/example",
        evidence_url="s3://lexical/example/.artifact.json",
        receipt=LexicalReceipt(
            use=LexicalUse.TRAIN,
            status=DeconReceiptStatus.CLEAN,
            retained_tasks=retained,
            dropped_tasks=0,
            duplicate_dropped_tasks=0,
            ruled_dropped_tasks=ruled,
            release=DecontaminatedRelease(
                private=True,
                format="taskcompendium",
                dataset_id="open-athena/retained-fixture",
                dataset_revision="d" * 40,
                drop_manifest_uri="s3://drops/combined.parquet",
                original_private_dataset_id="upstream/fixture",
                original_private_dataset_revision="a" * 40,
            ),
        ),
    )


def test_the_lexical_receipt_conserves_with_ruled_drops():
    """The decontamination receipt conserves the measured population with the
    ruled-drop term: raw == retained + lexical + duplicate + ruled."""
    assert _lexical_evidence(measured_tasks=6665, retained=6662, ruled=3)


def test_the_lexical_receipt_refuses_a_missing_ruled_term():
    """A receipt that drops the ruled rows from retained but records no ruled
    drop term no longer accounts for the measured population."""
    with pytest.raises(ValueError, match="does not conserve the measured population"):
        _lexical_evidence(measured_tasks=6665, retained=6662, ruled=0)
