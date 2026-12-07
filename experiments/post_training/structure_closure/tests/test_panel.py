# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from finestore.rl.strata import TaskStrata
from marin.execution.step_status import StatusFile
from rigging.filesystem.step_status import STATUS_FAILED
from taskcompendium.grading_result import Outcome
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    NoGrader,
    PlainText,
    Source,
    TaskSpec,
    TextMessage,
)
from zephyr.writers import write_parquet_file

from experiments.post_training.structure_closure import mix_v2
from experiments.post_training.structure_closure.panel import (
    FAMILIES,
    PanelTask,
    ProtocolPanel,
    family_panel,
    family_rows,
    freeze_panel,
    publish_panel,
    replace_panel_family,
)
from experiments.post_training.task_curation import selection as selection_module
from experiments.post_training.task_curation.selection import TASK_SCHEMA, TASK_SPEC_COLUMN


def test_mix_v2_builds_all_remaining_rows_after_freezing_each_family(tmp_path, monkeypatch):
    monkeypatch.setattr(mix_v2, "ARTIFACT_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setattr(selection_module, "CANONICAL_ARTIFACT_ROOT", str(tmp_path / "artifacts"))
    checked_in_recipe = json.loads(
        (
            Path(mix_v2.__file__).parent.parent / "task_curation/recipes/launch/mochi-loop-judge-105-mix-v2.json"
        ).read_text()
    )
    releases = []
    released_tasks = []
    for family in sorted(mix_v2.FAMILIES):
        rows = []
        for index in range(66):
            identifier = f"{family}-{index}"
            task = TaskSpec(
                id=identifier,
                source=Source(dataset=family, revision="fixture", row=identifier, importer_revision="1"),
                context=ConversationInput(events=(TextMessage(role="user", content=f"Solve {identifier}"),)),
                environment_requirements=EnvironmentRequirements(),
                answer_type=AnswerType.TEXT,
                answer_format=PlainText(),
                grader=NoGrader(reason="Regional publication fixture"),
                tags=("harbor",),
            )
            rows.append({TASK_SPEC_COLUMN: task.model_dump_json(), **TaskStrata(family=family).model_dump()})
            released_tasks.append(task)
        path = tmp_path / f"{family}.parquet"
        write_parquet_file(iter(rows), str(path), schema=TASK_SCHEMA)
        releases.append(
            {
                "family": family,
                "uri": str(path),
                "format": "task_spec",
                "rows": len(rows),
                "version": "2026.12.04.1",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "agentic": False,
                "license": "fixture",
            }
        )
    probe_name, probe_version = "fixture-probe", "2026.12.04.9"
    probe = tmp_path / "artifacts" / selection_module.SELECTION_PREFIX / probe_name / probe_version
    probe.mkdir(parents=True)
    (probe / "summary.json").write_text(
        json.dumps({"recipe": {"released": [{"sha256": release["sha256"]} for release in releases]}})
    )
    attempts = tmp_path / "attempts.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "selection": f"{probe_name}@{probe_version}",
                    "task_id": task.id,
                    "task_digest": canonical_sha256(task.model_dump(mode="json")),
                    "outcome": Outcome.GRADED,
                }
                for task in released_tasks
            ]
        ),
        attempts,
    )
    admission = {"uri": str(attempts), "sha256": hashlib.sha256(attempts.read_bytes()).hexdigest()}
    for release in releases:
        release["admission"] = admission
    recipe = {
        "name": "fixture-mix",
        "version": "2026.12.04.1",
        "sources": {},
        "family_limits": dict.fromkeys(mix_v2.FAMILIES),
        "heldout": [],
        "exclusions": [
            {
                "uri": str(tmp_path / "panel/protocol_full.parquet"),
                "format": "task_spec",
                "rows": 384,
                "version": "2026.12.04.2",
            }
        ],
        "seed": 20261204,
        "validation_per_family": 1,
        "admitted_graders": checked_in_recipe["admitted_graders"],
        "released": releases,
    }
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(recipe))
    candidates = tmp_path / "artifacts/rl-data/task-selection/fixture-mix-mix-v2-candidates/2026.12.04.1"
    StatusFile(str(candidates), worker_id="fixture").write_status(STATUS_FAILED)
    receipt = mix_v2.build_selection(path)
    assert receipt["training_family_counts"] == dict.fromkeys(mix_v2.FAMILIES, 2)
    assert receipt["training_rows"] == 12
    assert receipt["excluded_panel_ids"] == 384
    assert receipt["panel_id_overlap"] == receipt["panel_digest_overlap"] == 0
    panel = json.loads((tmp_path / "panel/panel.json").read_text())
    assert panel["full_family_counts"] == dict.fromkeys(mix_v2.FAMILIES, 64)
    assert panel["monitor_family_counts"] == dict.fromkeys(mix_v2.FAMILIES, 16)


def test_frozen_panel_is_order_independent_nested_and_preserves_canonical_tasks(tmp_path):
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "summary.json").write_text(
        json.dumps({"recipe": {"name": "mochi-loop-judge-105", "version": "2026.12.03.4"}})
    )
    rows = []
    originals = {}
    for family in FAMILIES:
        for index in range(70):
            identifier = f"{family}-{index}"
            task = TaskSpec(
                id=identifier,
                source=Source(dataset=family, revision="fixture", row=identifier, importer_revision="1"),
                context=ConversationInput(events=(TextMessage(role="user", content=f"Solve {identifier}"),)),
                environment_requirements=EnvironmentRequirements(),
                answer_type=AnswerType.TEXT,
                answer_format=PlainText(),
                grader=NoGrader(reason="Protocol fixture"),
            )
            originals[identifier] = task.model_dump(mode="json")
            rows.append({TASK_SPEC_COLUMN: task.model_dump_json(), **TaskStrata(family=family).model_dump()})
    write_parquet_file(iter(rows), str(parent / "train.parquet"), schema=TASK_SCHEMA)
    first = freeze_panel(str(parent), str(tmp_path / "first"), seed=20261203)
    write_parquet_file(iter(reversed(rows)), str(parent / "train.parquet"), schema=TASK_SCHEMA)
    second = freeze_panel(str(parent), str(tmp_path / "second"), seed=20261203)
    assert first == second
    full = pq.read_table(tmp_path / "first/protocol_full.parquet").to_pylist()
    monitor = pq.read_table(tmp_path / "first/protocol_monitor.parquet").to_pylist()
    local = pq.read_table(tmp_path / "first/local_full.parquet").to_pylist()
    assert Counter(row["family"] for row in full) == dict.fromkeys(FAMILIES, 64)
    assert Counter(row["family"] for row in monitor) == dict.fromkeys(FAMILIES, 16)
    assert {row["family"] for row in local} == {"math_tir", "reasoning_gym", "curriculum_easy"}
    tasks = {task["id"]: task for task in (json.loads(row[TASK_SPEC_COLUMN]) for row in full)}
    monitor_ids = {json.loads(row[TASK_SPEC_COLUMN])["id"] for row in monitor}
    assert monitor_ids < tasks.keys()
    assert tasks == {identifier: originals[identifier] for identifier in tasks}
    assert {row["task_id"]: row["task_digest"] for row in first["tasks"]} == {
        identifier: canonical_sha256(task) for identifier, task in tasks.items()
    }
    assert {row["task_id"] for row in first["tasks"] if row["monitor"]} == monitor_ids

    parent_rows = tuple(
        row for family in FAMILIES for row in family_rows(tmp_path / "first/protocol_full.parquet", family)
    )
    parent_panel = ProtocolPanel(parent_rows, tuple(row for row in parent_rows if row.task.id in monitor_ids))
    replacement = family_panel(
        (
            PanelTask(parent_rows[0].task.model_copy(update={"id": f"polaris-{index}"}), TaskStrata(family="polaris"))
            for index in range(70)
        ),
        full_count=64,
        monitor_count=16,
        seed=20261203,
    )
    updated = replace_panel_family(parent_panel, replacement, removed_family="math_tir")
    new_receipt = publish_panel(
        updated,
        str(tmp_path / "polaris-panel"),
        parent={"root": str(tmp_path / "first")},
        seed=20261203,
        local_success_families=frozenset(("curriculum_easy", "polaris", "reasoning_gym")),
    )
    kept = {row["task_id"]: row for row in first["tasks"] if row["family"] != "math_tir"}
    assert len(kept) == 256
    assert {row["task_id"]: row for row in new_receipt["tasks"] if row["family"] != "polaris"} == kept
    assert new_receipt["full_family_counts"] == {
        "calibforge": 64,
        "curriculum_easy": 64,
        "polaris": 64,
        "reasoning_gym": 64,
        "terminal_pivot": 64,
    }
    assert {row.task.id: row.task for row in updated.full if row.strata.family != "polaris"} == {
        row.task.id: row.task for row in parent_panel.full if row.strata.family != "math_tir"
    }
