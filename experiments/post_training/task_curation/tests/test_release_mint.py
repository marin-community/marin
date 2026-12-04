# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The release minter projects a normalize output onto a parent release's envelope."""

import hashlib
import json
from argparse import Namespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from taskcompendium.models import Source
from taskcompendium.pipeline.conversion import task_id

from experiments.post_training.task_curation.scripts.release_mint import (
    UpstreamLocator,
    load_mint_inputs,
    project_rows,
    retained_drop_locators,
    write_release,
)

RECIPE_NAME = "polaris-53k"
DATASET = "POLARIS-Project/Polaris-Dataset-53K"
REVISION = "296f8e34132e63f4a1d70e0dcc8bddebb43f03e4"
IMPORTER = "2026.12.02.1"
RETAINED_IMPORTER = "2026.11.16.1"


def task_of(locator: str, answer: str = "42") -> dict:
    """A minimal converted task carrying the fields the projection reads."""
    return {
        "id": f"task-{locator}",
        "context": {"events": [{"role": "user", "type": "message", "content": "q"}]},
        "grader": {"kind": "verifyit", "mode": "exact", "parameters": {"expected": [answer]}},
        "source": {"dataset": DATASET, "revision": REVISION, "row": locator, "importer_revision": IMPORTER},
    }


def normalized_record(locator: str, task: dict | None) -> dict:
    return {
        "task_id": task["id"] if task else f"task-{locator}",
        "source_row": locator,
        "task_json": json.dumps(task, sort_keys=True) if task else None,
    }


def write_normalize(tmp_path, records: list[dict]) -> str:
    normalize = tmp_path / "artifact" / "normalize"
    normalize.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(records), normalize / "part-00000.parquet")
    (tmp_path / "artifact" / "manifest.json").write_text(
        json.dumps(
            {
                "source": RECIPE_NAME,
                "source_dataset": DATASET,
                "source_revision": REVISION,
                "input_rows": 4,
                "converted_rows": 3,
                "rejections": {"source_defect:invalid_reference": 1},
            }
        )
    )
    return str(normalize)


def write_parent(tmp_path, locators: list[str]) -> str:
    """A parent release whose rows carry path and runtime per locator."""
    rows = []
    for locator in locators:
        task = task_of(locator)
        task["id"] = f"parent-{locator}"
        encoded = json.dumps(task, sort_keys=True)
        rows.append(
            {
                "id": task["id"],
                "path": f"parent-path-{locator}",
                "task_spec": encoded,
                "task_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
                "runtime": {"seed": 7},
            }
        )
    parent = tmp_path / "parent"
    parent.mkdir()
    pq.write_table(pa.Table.from_pylist(rows), parent / "tasks.parquet")
    return str(parent / "tasks.parquet")


def write_drops(tmp_path, locators: list[str]) -> str:
    """The retained release's combined-drops table, keyed by its own task ids."""
    drops = tmp_path / "combined-drops.parquet"
    rows = []
    for locator in locators:
        source = Source(dataset=DATASET, revision=REVISION, row=locator, importer_revision=RETAINED_IMPORTER)
        rows.append({"task_id": task_id(RECIPE_NAME, source), "reasons": ["LEXICAL_CONTAMINATION"]})
    pq.write_table(pa.Table.from_pylist(rows), drops)
    return str(drops)


def test_mint_excludes_retained_drops_and_reports_rejected_overlap(tmp_path):
    """One retained drop, one conversion-rejected row and one unmatched row reconcile."""
    kept, contaminated, rejected, unmatched = (
        "file.jsonl:1",
        "file.jsonl:2",
        "file.jsonl:3",
        "file.jsonl:4",
    )
    records = [
        normalized_record(kept, task_of(kept)),
        normalized_record(contaminated, task_of(contaminated)),
        normalized_record(rejected, None),
        normalized_record(unmatched, task_of(unmatched)),
    ]
    normalize = write_normalize(tmp_path, records)
    drops = write_drops(tmp_path, [contaminated, rejected])

    args = Namespace(
        normalize=normalize,
        parent_repo="unused",
        parent_revision="unused",
        source_id="POLARIS-Project:Polaris-Dataset-53K",
        recipe_version=IMPORTER,
        grader_version=IMPORTER,
        release_name="release",
        out=str(tmp_path / "out"),
        retained_drops=drops,
        retained_importer=RETAINED_IMPORTER,
    )
    inputs = load_mint_inputs(args)

    # The contaminated row is excluded; the rejected row's drop is reported as overlap,
    # not counted as a release exclusion.
    assert set(inputs.retained_dropped) == {contaminated}
    assert inputs.retained_overlap == [rejected]

    parent = {
        UpstreamLocator(DATASET, REVISION, kept): {
            "task_spec": json.dumps({**task_of(kept), "id": "parent-kept"}, sort_keys=True),
            "path": "parent-path",
            "runtime": '{"seed": 7}',
            "task_sha256": "0" * 64,
        },
        UpstreamLocator(DATASET, REVISION, contaminated): {
            "task_spec": json.dumps({**task_of(contaminated), "id": "parent-drop"}, sort_keys=True),
            "path": "parent-path",
            "runtime": '{"seed": 7}',
            "task_sha256": "0" * 64,
        },
    }
    result = project_rows(inputs, parent, args)

    assert [row["id"] for row in result.rows] == [f"task-{kept}", f"task-{unmatched}"]
    assert result.rows[0]["path"] == "parent-path"
    assert result.rows[0]["runtime"] == '{"seed": 7}'
    assert result.rows[1]["path"] == unmatched
    assert result.manifest["row_set_diff"]["converted_without_parent"] == [unmatched]
    assert result.manifest["retained_drops"]["count"] == 1
    assert result.manifest["retained_drops"]["already_rejected_by_conversion"] == [rejected]
    # rows + conversion rejections + retained drops == input rows: every row is counted
    # exactly once, and the overlap rows are already counted by the conversion's
    # rejections, which is why they are reported but not excluded again.
    assert (
        result.manifest["rows"]
        + sum(result.manifest["conversion"]["rejections"].values())
        + result.manifest["retained_drops"]["count"]
        == result.manifest["conversion"]["input_rows"]
    )

    write_release(result, str(tmp_path / "out"))
    written = pq.read_table(tmp_path / "out" / "tasks.parquet").to_pylist()
    assert [row["id"] for row in written] == [f"task-{kept}", f"task-{unmatched}"]
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert manifest["retained_drops"]["reasons"] == {"LEXICAL_CONTAMINATION": 1}


def test_unresolved_retained_drop_fails(tmp_path):
    """A drop the conversion's locators cannot produce fails instead of passing silently."""
    drops = write_drops(tmp_path, ["file.jsonl:99"])
    with pytest.raises(ValueError, match="task ids this conversion does not produce"):
        retained_drop_locators(drops, RECIPE_NAME, DATASET, REVISION, RETAINED_IMPORTER, {"file.jsonl:1"})
