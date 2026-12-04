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


MULTITURNCHAT_SOURCE = "TaskTrove:laion__nemotron-gym-instruction-following-multiturnchat-v4"
"""The multiturnchat improve's ruled source (DESIGN section 2.4)."""

MULTITURNCHAT_RECEIPTS = (
    (
        "s3://marin-us-east-02a/marin/rl-data/atlas/improve/multiturnchat/empty-pre-measurement/run-1.json",
        "25e76494888c7f93d346fe1ec65774b594a42ce37b08af3e4fa748230c34ac93",
    ),
    (
        "s3://marin-us-east-02a/marin/rl-data/atlas/improve/multiturnchat/empty-pre-measurement/run-2.json",
        "ea78050769ba797ff931ad459adb9f3e7ac47f9e1bc3bef99ab151f409c43f38",
    ),
)
"""The two sealed empty-arm pre-measurement receipts the 2026-12-01 ruling cites."""


def test_the_multiturnchat_ruling_carries_exactly_the_measured_125_rows():
    """The 2026-12-01 multiturnchat ruling: 80 typed rows + 45 empty-reply-passes rows.

    The 80 typed rows (53 deterministic_variant + 27 no_positive_criterion) are the
    converter's own typed refusals (PR #12505, coordinator ruling 2026-11-30), measured
    in the served pin's positional space by both pre-measurement receipts' population
    blocks. The 45 empty-reply-passes rows are the union of both runs' empty-arm
    defects (30 + 31, 16 shared; 2.37% of the 1,901 kept rows, under the 10%
    escalation threshold), disjoint from the 80. Every entry cites both sealed
    receipts pinned by URI and payload sha256.
    """
    entries = ruled_exclusions.load_ruled_exclusions(MULTITURNCHAT_SOURCE)
    assert len(entries) == 125
    by_reason: dict[str, set[str]] = {}
    for entry in entries:
        by_reason.setdefault(entry.reason, set()).add(entry.task_id)
        assert (entry.evidence[0].uri, entry.evidence[0].sha256) == MULTITURNCHAT_RECEIPTS[0]
        assert (entry.evidence[1].uri, entry.evidence[1].sha256) == MULTITURNCHAT_RECEIPTS[1]
    assert {reason: len(rows) for reason, rows in by_reason.items()} == {
        "grader/deterministic_variant": 53,
        "grader/no_positive_criterion": 27,
        "grader/empty-reply-passes": 45,
    }
    # The empty-pass rows are disjoint from the typed rows.
    assert not by_reason["grader/empty-reply-passes"] & (
        by_reason["grader/deterministic_variant"] | by_reason["grader/no_positive_criterion"]
    )
    # Every locator is a served-pin positional locator.
    assert all(entry.startswith("tasks.parquet:") for entry in by_reason["grader/empty-reply-passes"])


CURRICULUM_EASY_SOURCE = "TaskTrove:DCAgent__exp_rpt_curriculum-easy"
CURRICULUM_EASY_CENSUS_RECEIPTS = (
    "s3://marin-us-east-02a/marin/rl-data/atlas/improve/curriculum-easy/exclusion-census-v2/exclusions.json",
    "112f5870dc30d39a903a14849584f33fdc879993496d4d3f6c687b00f1198815",
)
"""The sealed 48-row exclusion census the 2026-12-04 rulings cite (17 audit + 6 control + 25 prior)."""
CURRICULUM_EASY_CONTROL_RECEIPTS = (
    (
        "s3://marin-us-east-02a/marin/rl-data/atlas/ingest/028706eefa64d7819209e5c14c1686f4824cf53308322e609d0e33ace56763ee/91ef017569138e828c6c6c5a4b75d44ed940c4cd/atlas-ingest/1008e6dfe764085298ec95d9a5df8152cc9961ba0281a432959efad1511897c8/backend-oracle/2026.12.04.0933/attempts/bc8db5af4db24b3e9c4ca10bdc80d70b/refused-controls.json",
        "561e0f225c3c15c5ca9938a41c6a6bd281e106bb54c86ee670dcc5eb6eea5bce",
    ),
    (
        "s3://marin-us-east-02a/marin/rl-data/atlas/ingest/028706eefa64d7819209e5c14c1686f4824cf53308322e609d0e33ace56763ee/91ef017569138e828c6c6c5a4b75d44ed940c4cd/atlas-ingest/1008e6dfe764085298ec95d9a5df8152cc9961ba0281a432959efad1511897c8/backend-oracle/2026.12.04.0933/attempts/dfcc51a262ff4e53991347173b72895b/refused-controls.json",
        "f4c92dcb60e148ce5e0d343fb76981b385717ae2453be4b25de5d9d7e9290d8c",
    ),
)
"""The two sealed refused-controls receipts the 6-row control ruling cites."""


def test_the_curriculum_easy_ruling_carries_exactly_the_measured_42_rows():
    """The 2026-12-04 curriculum-easy ruling: 17 audit rows + 25 prior f3/env rows.

    The 17 audit rows are the #105 control audit's ungradeable tasks (comment
    7410691106: missing grader-env dependencies, collection failures, fixture and
    deliverable drift, unsatisfiable tests); every content-changing repair would edit
    the hidden tests embedded in the task spec's verifier resources, changing task
    identity, so the rows drop without repair. The 25 prior rows are the drops #12843
    promised but never recorded (22 f3-census hard solution imports, 3 environment
    build refusals), which the v2 release already omitted; recording them binds the
    improve's conservation diff to drop exactly these rows against the served v1 pin.
    Every entry cites the sealed census receipt pinned by URI and payload sha256.
    """
    entries = ruled_exclusions.load_ruled_exclusions(CURRICULUM_EASY_SOURCE)
    assert len(entries) == 48
    by_reason: dict[str, int] = {}
    for entry in entries:
        by_reason[entry.reason] = by_reason.get(entry.reason, 0) + 1
        if entry.reason == "grader/noop-collection-defect":
            assert [(ref.uri, ref.sha256) for ref in entry.evidence] == list(CURRICULUM_EASY_CONTROL_RECEIPTS)
        else:
            assert (entry.evidence[0].uri, entry.evidence[0].sha256) == CURRICULUM_EASY_CENSUS_RECEIPTS
        assert entry.task_id.startswith("tasks.parquet:")
    assert by_reason == {
        "task/hard-solution-import": 22,
        "environment/build-blocked": 3,
        "task/unsatisfiable-tests": 6,
        "task/missing-fixtures": 2,
        "environment/missing-dependency": 2,
        "task/instruction-test-drift": 2,
        "environment/collection-failure": 1,
        "environment/incompatible-venv": 1,
        "task/deliverable-test-drift": 3,
        "grader/noop-collection-defect": 6,
    }
    # No locator repeats; together the 48 cover the served pin's 505 minus the 457 candidate.
    locators = [int(entry.task_id.split(":")[1]) for entry in entries]
    assert len(set(locators)) == 48
    assert all(0 <= locator < 505 for locator in locators)


def test_the_curriculum_easy_control_ruling_carries_exactly_the_measured_6_rows():
    """The 2026-12-04 control ruling (message c37ae47a): 6 grader-defect rows.

    The improve prepare's sealed backend-oracle control pass measured 457 of 463
    sampled rows all-pass while two attempts and an internal force-rerun failed on
    exactly the same 6 tasks: their hidden tests hard-fail pytest collection when the
    deliverable module is absent (the #12449 import-attribution family), so the
    grader cannot produce a reward on the noop control — the same defect shape as the
    selfinstruct grader/defect ruling 2026-11-29 (d572ac78ab). Every entry cites both
    sealed refused-controls receipts (URI and payload sha256), one per attempt.
    """
    entries = ruled_exclusions.load_ruled_exclusions(CURRICULUM_EASY_SOURCE)
    control = [entry for entry in entries if entry.reason == "grader/noop-collection-defect"]
    assert len(control) == 6
    assert {entry.task_id for entry in control} == {
        "tasks.parquet:24",
        "tasks.parquet:60",
        "tasks.parquet:116",
        "tasks.parquet:186",
        "tasks.parquet:313",
        "tasks.parquet:382",
    }
