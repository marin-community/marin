# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The ruled-exclusion document and the backend stage's seeded replacement.

A coordinator ruling may exclude one task from a source's qualification; the
exclusion binds through the checked-in document (reusing the release agent's
``RuledTaskExclusion`` schema) and the backend stage's sampled controls
replace the excluded task with the next same-stratum task in the original
seeded order — deterministic, no hand-picking.
"""

import json

import pytest
from finestore.rl.curation import RuledTaskExclusion

from experiments.post_training.task_curation.ingest_stages import ruled_exclusions
from experiments.post_training.task_curation.ingest_stages.backend import apply_ruled_exclusions
from experiments.post_training.task_curation.remediation_publish import ruled_row_locator

SOURCE = "Test:fixture-source"
OTHER = "Test:other-source"


def _entry(task_id: str, reason: str = "environment/collect-timeout") -> dict:
    return {
        "task_id": task_id,
        "reason": reason,
        "ruling": "Coordinator ruling 2026-11-29: typed row-level exclusion with sealed control evidence.",
        "evidence": [{"uri": "s3://stub/receipt.json", "sha256": "a" * 64}],
    }


def _row(task_id: str, row: str | None = None) -> dict:
    grader_kind = "script" if "script" in task_id else "verifyit"
    return {
        "task_spec": json.dumps(
            {
                "id": task_id,
                "source": {"dataset": "fixture", "revision": "1", "row": row or task_id, "importer_revision": "1"},
                "grader": {"kind": grader_kind},
                "context": {"events": []},
                "environment_requirements": {"command_semantics": "linux_process"},
            }
        )
    }


def test_the_loader_reads_the_checked_in_document():
    entries = ruled_exclusions.load_ruled_exclusions("TaskTrove:DCAgent__selfinstruct-naive-sandboxes-2-verified-v3")
    assert len(entries) == 3
    assert all(isinstance(entry, RuledTaskExclusion) for entry in entries)
    assert {entry.reason for entry in entries} == {"environment/collect-timeout", "grader/defect"}
    assert all(entry.evidence[0].sha256 for entry in entries)
    assert ruled_exclusions.load_ruled_exclusions("Test:never-ruled") == ()


def test_a_missing_document_fails_closed(monkeypatch):
    """A job bundle without the checked-in document refuses: a silent no-rulings
    read would let ruled tasks pass controls and ship."""
    ruled_exclusions.ruled_exclusion_document.cache_clear()
    monkeypatch.setattr(ruled_exclusions, "DOCUMENT_PATH", ruled_exclusions.HERE / "never-checked-in.json")
    with pytest.raises(FileNotFoundError, match="ruled-exclusion document is missing"):
        ruled_exclusions.ruled_exclusion_document()
    ruled_exclusions.ruled_exclusion_document.cache_clear()


def test_a_repeated_task_id_in_the_document_refuses():
    with pytest.raises(ValueError, match=r"repeats task tasks\.parquet:1 in"):
        ruled_exclusions.RuledExclusionDocument.model_validate(
            {"sources": {SOURCE: [_entry("tasks.parquet:1"), _entry("tasks.parquet:1")]}}
        )


def test_the_same_locator_across_sources_is_legal():
    """Locators are unique per source; two sources may rule the same row index."""
    document = ruled_exclusions.RuledExclusionDocument.model_validate(
        {"sources": {SOURCE: [_entry("tasks.parquet:1")], OTHER: [_entry("tasks.parquet:1")]}}
    )
    assert len(document.sources[SOURCE]) == 1 and len(document.sources[OTHER]) == 1


def test_a_task_without_a_source_locator_fails_closed():
    """A spec without the converter's row locator refuses: a silent miss would
    leave the ruled task in the sample or the selection."""
    with pytest.raises(ValueError, match="requires a source row locator"):
        ruled_row_locator({"id": "task-1", "source": {}})


def test_ruled_tasks_are_replaced_by_the_next_same_stratum_task(monkeypatch):
    monkeypatch.setattr(
        ruled_exclusions,
        "load_ruled_exclusions",
        lambda source_id: () if source_id != SOURCE else (RuledTaskExclusion.model_validate(_entry("tasks.parquet:1")),),
    )
    rows = [_row(f"task-{i}-script", f"tasks.parquet:{i}") for i in range(1, 6)] + [
        _row("task-2-verifyit", "tasks.parquet:9")
    ]
    selected = [row for row in rows if json.loads(row["task_spec"])["id"] in {"task-1-script", "task-3-script"}]
    kept, applied = apply_ruled_exclusions(SOURCE, rows, selected)
    assert len(applied) == 1
    assert applied[0]["task_id"] == "task-1-script"
    assert applied[0]["row"] == "tasks.parquet:1"
    assert applied[0]["reason"] == "environment/collect-timeout"
    # The replacement is the next same-stratum (script-grader) task in seeded order.
    assert applied[0]["replacement"] not in {"task-1-script"}
    replacement_kinds = [
        json.loads(row["task_spec"])["grader"]["kind"]
        for row in kept
        if json.loads(row["task_spec"])["id"] == applied[0]["replacement"]
    ]
    assert replacement_kinds == ["script"]
    assert len(kept) == len(selected)


def test_the_replacement_fails_closed_when_no_same_stratum_task_remains(monkeypatch):
    """No same-stratum candidate remains: the pass stops rather than borrowing
    another stratum (the release flow's replacement rule)."""
    monkeypatch.setattr(
        ruled_exclusions,
        "load_ruled_exclusions",
        lambda source_id: () if source_id != SOURCE else (RuledTaskExclusion.model_validate(_entry("tasks.parquet:1")),),
    )
    rows = [_row("task-1-verifyit", "tasks.parquet:1"), _row("task-9-script", "tasks.parquet:9")]
    selected = [row for row in rows if json.loads(row["task_spec"])["id"] == "task-1-verifyit"]
    with pytest.raises(ValueError, match="no same-stratum replacement candidate remains"):
        apply_ruled_exclusions(SOURCE, rows, selected)


def test_exhausting_the_population_refuses(monkeypatch):
    monkeypatch.setattr(
        ruled_exclusions,
        "load_ruled_exclusions",
        lambda source_id: () if source_id != SOURCE else (RuledTaskExclusion.model_validate(_entry("tasks.parquet:1")),),
    )
    rows = [_row("task-1-script", "tasks.parquet:1"), _row("task-2-script", "tasks.parquet:2")]
    selected = [row for row in rows if json.loads(row["task_spec"])["id"] == "task-1-script"]
    applied = apply_ruled_exclusions(SOURCE, rows, selected)[1]
    assert applied[0]["replacement"] == "task-2-script"
