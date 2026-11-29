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
from finestore.rl.curation import RuledTaskExclusion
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
