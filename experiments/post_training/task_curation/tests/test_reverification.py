# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Definition checks conserve exact task identity and fail closed on evidence gaps."""

import hashlib
import json
import os
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import TaskSpec
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.release_stages.definition_process import (
    freeze_value,
    thaw_value,
)
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef
from experiments.post_training.task_curation.release_stages.reverification import (
    ComparisonState,
    DefinitionProbe,
    FrozenDefinition,
    ProbeState,
    SampleCandidate,
    TaskProbe,
    admitted_control_concurrency,
    compare_definitions,
    stratified_sample,
)
from experiments.post_training.task_curation.release_stages.reverification_evidence import (
    baseline_from_filter,
    selected_filter_evidence,
    stage_verified,
)
from experiments.post_training.task_curation.release_stages.reverification_prepare import population_sample
from experiments.post_training.task_curation.tests.prebuilt_fixtures import prebuilt_task
from lib.taskcompendium.tests.oracle_filter_fixtures import oracle_receipt


def task_document(task_id):
    return json.loads(prebuilt_task(task_id)["lowered_task_spec"])["task"]


def test_regional_panel_conserves_the_full_frozen_population_and_rereads_selected_payloads(tmp_path):
    documents = [task_document(f"task-{index}") for index in range(40)]
    encoded = [json.dumps(document) for document in documents]
    pq.write_table(
        pa.table({"task_spec": encoded, "runtime": ['{"task_machine": {}}'] * 40}),
        tmp_path / "tasks.parquet",
        row_group_size=7,
    )
    source = SimpleNamespace(
        source_id="Marin:fixture",
        population={"specs_output_dir": str(tmp_path)},
        current_input={"measured_tasks": 40, "task_specs_sha256": hashlib.sha256("".join(encoded).encode()).hexdigest()},
        static_audit=None,
    )
    panel, records = population_sample(source)
    assert panel.population == 40 and len(records) == 32
    for candidate in panel.selected:
        assert json.loads(records[candidate.task_id]["runtime"]) == {"task_machine": {}}
        assert candidate.task_sha256 == canonical_sha256(json.loads(records[candidate.task_id]["task_spec"]))
    encoded[-1] = json.dumps(task_document("replaced-task"))
    pq.write_table(pa.table({"task_spec": encoded}), tmp_path / "tasks.parquet")
    with pytest.raises(ValueError, match="TaskSpec stream differs"):
        population_sample(source)


def test_separate_definition_process_records_real_static_outcomes_and_unavailable_imports(tmp_path):
    repo = Path(__file__).resolve().parents[4]
    valid = task_document("retained")
    invalid = task_document("ungraded")
    invalid["grader"] = {"kind": "none", "reason": "Missing original grader"}
    request = tmp_path / "request.json"
    result = tmp_path / "result.json"
    request.write_text(
        json.dumps(
            {
                "code_root": str(repo),
                "mode": "static",
                "adapter": "task-spec-import",
                "baseline": False,
                "records": [{"task_spec": json.dumps(task)} for task in (valid, invalid)],
            }
        )
    )
    script = repo / "experiments/post_training/task_curation/release_stages/definition_process.py"
    environment = {**os.environ, "PYTHONPATH": str(repo)}
    subprocess.run(
        [sys.executable, str(script), "--request", str(request), "--output", str(result)],
        cwd=repo,
        env=environment,
        check=True,
    )
    tasks = json.loads(result.read_text())["tasks"]
    assert tasks[0]["outcome"] == {"retained": True} and tasks[0]["state"] == "passed", tasks[0]
    assert tasks[1]["outcome"] is None and tasks[1]["state"] == "unavailable"
    request.write_text(request.read_text().replace(str(repo), str(tmp_path)))
    subprocess.run(
        [sys.executable, str(script), "--request", str(request), "--output", str(result)],
        cwd=repo,
        env=environment,
        check=True,
    )
    assert all(task["state"] == "unavailable" for task in json.loads(result.read_text())["tasks"])


def test_verified_filter_stream_keeps_dot_ids_and_rejects_incomplete_population(tmp_path):
    document = {
        "input_rows": 3,
        "conversion_rejections": 1,
        "tasks": {"task.with.dots": {"outcome": "static_retained"}, "other": {"large": [1, 2]}},
        "header_after_tasks": {"version": "sealed"},
    }
    source = tmp_path / "filter.json"
    source.write_text(json.dumps(document))
    reference = ArtifactRef(uri=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    staged = stage_verified(reference, tmp_path / "cache/filter.json")
    selected = selected_filter_evidence(staged, {"task.with.dots"})
    assert selected["tasks"] == {"task.with.dots": {"outcome": "static_retained"}}
    assert selected["header_after_tasks"] == {"version": "sealed"}
    document["input_rows"] = 4
    staged.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="conserve"):
        selected_filter_evidence(staged, {"task.with.dots"})
    with pytest.raises(ValueError, match="digest"):
        stage_verified(reference, staged)


def candidates():
    return [
        SampleCandidate(
            task_id=f"task-{index}",
            task_sha256=f"{index:064x}",
            shard_uri="s3://regional/tasks.parquet",
            row_index=index,
            grader="script" if index % 2 else "answer",
            backend="daytona" if index % 2 else "cpu",
            blocker_contract=str(index % 3),
        )
        for index in range(100)
    ]


def test_stratified_panel_is_order_independent_and_covers_contract_groups_before_repeats():
    rows = candidates()
    panel = stratified_sample("Marin:source", rows)
    assert panel == stratified_sample("Marin:source", reversed(rows))
    assert panel.population == 100 and len(panel.selected) == 32
    assert {row.stratum for row in panel.selected} == {row.stratum for row in rows}
    tiny = stratified_sample("Marin:tiny", rows[:3])
    assert len(tiny.selected) == tiny.population == 3
    with pytest.raises(ValueError, match="Repeated task ID"):
        stratified_sample("Marin:source", [rows[0], rows[0]])


def probes():
    panel = stratified_sample("Marin:source", candidates()[:3])
    ref = ArtifactRef(uri="s3://regional/sample.json", sha256="1" * 64)
    definition = FrozenDefinition(
        revision="a" * 40,
        tree_sha="b" * 40,
        definition_sha256="c" * 64,
        code=ArtifactRef(uri="s3://regional/code.tar", sha256="d" * 64),
    )
    old = DefinitionProbe(
        source_id=panel.source_id,
        definition=definition,
        sample=ref,
        tasks=tuple(TaskProbe(task_id=row.task_id, state="passed", outcome={"reward": 1}) for row in panel.selected),
        elapsed_seconds=1,
    )
    current = old.model_copy(update={"definition": definition.model_copy(update={"revision": "e" * 40})})
    return panel, ref, old, current


def test_only_completed_matching_outcomes_reseal_a_changed_definition():
    panel, ref, old, current = probes()
    assert compare_definitions(panel, ref, old, current).state is ComparisonState.MATCHED
    changed = current.tasks[0].model_copy(update={"outcome": {"reward": 0}})
    current = current.model_copy(update={"tasks": (changed, *current.tasks[1:])})
    result = compare_definitions(panel, ref, old, current)
    assert result.state is ComparisonState.RECIPE_DRIFT and result.changed_tasks == (changed.task_id,)


def test_missing_baseline_or_provider_failure_blocks_instead_of_demoting_or_passing():
    panel, ref, old, current = probes()
    missing = current.tasks[0].model_copy(update={"state": ProbeState.UNAVAILABLE, "outcome": None})
    current = current.model_copy(update={"tasks": (missing, *current.tasks[1:])})
    assert compare_definitions(panel, ref, old, current).state is ComparisonState.UNAVAILABLE
    with pytest.raises(ValueError, match="complete identical frozen sample"):
        compare_definitions(panel, ref, old, current.model_copy(update={"tasks": current.tasks[1:]}))


def test_sealed_oracle_baseline_preserves_reward_changes_between_two_passing_controls(tmp_path):
    document = task_document("oracle.sample")
    document["answer_type"] = "workspace_state"
    document["grader"]["answer_path"] = None
    task = TaskSpec.model_validate(document)
    task = task.model_copy(
        update={
            "resources": task.resources.model_copy(update={"oracle": (inline_resource("solution/solve.sh", b"true\n"),)})
        }
    )
    receipt = oracle_receipt([task]).model_dump(mode="json")
    entry = receipt["tasks"][task.id]
    for trial in (*entry["trials"], *entry["calibration"]["attempts"]):
        trial["result"]["verifier_result"]["rewards"]["quality"] = 0.25
        trial["result_sha256"] = canonical_sha256(trial["result"])
    path = tmp_path / "filter.json"
    path.write_text(json.dumps(receipt))
    reference = ArtifactRef(uri=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    panel = stratified_sample(
        "Marin:source",
        [
            SampleCandidate(
                task_id=task.id,
                task_sha256=canonical_sha256(task.model_dump(mode="json")),
                shard_uri="s3://regional/tasks.parquet",
                row_index=0,
                grader="script",
                backend="daytona",
                blocker_contract="shared",
            )
        ],
    )
    _, sample_ref, probe, _ = probes()
    declaration = {
        "oracle_filtration": {
            "oracle_filter": reference.model_dump(),
            "original_cohort": {"sha256": receipt["input_cohort_sha256"]},
            "original_count": 1,
            "oracle_filter_version": receipt["version"],
        }
    }
    old = baseline_from_filter(panel, sample_ref, probe.definition, reference, path, declaration, {})
    assert old.tasks[0].outcome == {"oracle": {"reward": 1, "quality": 0.25}, "noop": {"reward": 0}}
    changed = deepcopy(old.tasks[0].outcome)
    changed["oracle"]["quality"] = 0.75
    current = old.model_copy(update={"tasks": (old.tasks[0].model_copy(update={"outcome": changed}),)})
    assert compare_definitions(panel, sample_ref, old, current).state is ComparisonState.RECIPE_DRIFT


def test_provider_headroom_and_one_third_org_limit_both_bound_control_admission():
    usage = {
        "usage_source": "sandbox_inventory",
        "resources": {
            name: {"quota": quota, "available": available}
            for name, quota, available in (("cpu", 6000, 5000), ("memory_gib", 11000, 9000), ("disk_gib", 18000, 16000))
        },
    }
    assert admitted_control_concurrency(usage) == 64
    usage["resources"]["memory_gib"]["available"] = 80
    assert admitted_control_concurrency(usage) == 5
    assert admitted_control_concurrency(usage, unobserved_reserved_sandboxes=4) == 3
    usage["resources"]["memory_gib"]["available"] = 0
    assert admitted_control_concurrency(usage) == 0


def test_frozen_converter_arguments_and_enum_types_survive_separate_interpreters():
    function = partial(replace, changes={"grade": 1})
    restored = thaw_value(freeze_value(function))
    assert restored.func is replace and restored.keywords == function.keywords
    assert thaw_value(freeze_value(ComparisonState.MATCHED)) is ComparisonState.MATCHED
