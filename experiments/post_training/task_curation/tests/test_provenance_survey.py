# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# Copyright The Authors
# SPDX-License-Identifier: Apache-2.0

"""The provenance survey counts declared source datasets over pinned rows only."""

import json
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.post_training.task_curation.provenance_survey import (
    _declared_source_datasets,
    survey,
    survey_release,
)


def _release(directory, rows: list[dict]) -> str:
    table = pa.table({"task_spec": pa.array([json.dumps(row) for row in rows], type=pa.string())})
    path = directory / "tasks.parquet"
    pq.write_table(table, path)
    return str(path)


def _row(number: int, dataset: str, revision: str = "a" * 40) -> dict:
    return {
        "id": f"task-{number}",
        "source": {"dataset": dataset, "revision": revision, "row": "0", "importer_revision": revision},
    }


def test_survey_counts_declared_datasets(tmp_path, monkeypatch):
    path = _release(
        tmp_path,
        [
            _row(0, "nvidia/Nemotron-RL-SysBench-v1"),
            _row(1, "nvidia/Nemotron-RL-SysBench-v1"),
            _row(2, "open-thoughts/TaskTrove", revision="b" * 40),
        ],
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.provenance_survey.hf_hub_download",
        lambda **kwargs: path,
    )
    report = survey_release("open-athena/repo", "c" * 40)
    assert report["rows"] == 3
    assert report["datasets"] == {"nvidia/Nemotron-RL-SysBench-v1": 2, "open-thoughts/TaskTrove": 1}
    assert report["dataset_revisions"] == {
        "nvidia/Nemotron-RL-SysBench-v1@" + "a" * 40: 2,
        "open-thoughts/TaskTrove@" + "b" * 40: 1,
    }


def test_survey_refuses_an_empty_release(tmp_path, monkeypatch):
    path = _release(tmp_path, [])
    monkeypatch.setattr(
        "experiments.post_training.task_curation.provenance_survey.hf_hub_download",
        lambda **kwargs: path,
    )
    try:
        survey_release("open-athena/repo", "d" * 40)
    except ValueError as error:
        assert "declares no rows" in str(error)
    else:
        raise AssertionError("an empty release must refuse")


def test_declared_source_datasets_reaches_every_nesting_level():
    counts: Counter[str] = Counter()
    _declared_source_datasets(
        {
            "source": {"dataset": "open-thoughts/TaskTrove"},
            "labels": {"source_dataset": "nvidia/Nemotron-RL-SysBench-v1"},
            "resources": {"all": [{"meta": {"source_dataset": "nvidia/Nemotron-RL-SysBench-v1"}}]},
        },
        counts,
    )
    assert counts == {"nvidia/Nemotron-RL-SysBench-v1": 2}


def test_survey_names_each_release_in_its_report(tmp_path, monkeypatch):
    (tmp_path / "one").mkdir()
    (tmp_path / "two").mkdir()
    paths = {
        "e" * 40: _release(tmp_path / "one", [_row(0, "nvidia/Original")]),
        "f" * 40: _release(tmp_path / "two", [_row(0, "open-thoughts/TaskTrove", revision="b" * 40)]),
    }
    monkeypatch.setattr(
        "experiments.post_training.task_curation.provenance_survey.hf_hub_download",
        lambda **kwargs: paths[kwargs["revision"]],
    )
    reports = survey(
        [
            {"name": "original", "repo": "open-athena/one", "revision": "e" * 40},
            {"name": "repackaging", "repo": "open-athena/two", "revision": "f" * 40},
        ]
    )
    assert [report["name"] for report in reports] == ["original", "repackaging"]
    assert reports[0]["datasets"] == {"nvidia/Original": 1}
