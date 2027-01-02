# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The SystemVerilog-RL-12k declaration grades with the maintained script and drops its broken tasks."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    GraderMachine,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.runtime.resources import inline_resource, resource_bytes

from experiments.post_training.task_curation import prebuilt
from experiments.post_training.task_curation.datasets import (
    seed155_tools,
    systemverilog_rl_12k,
    systemverilog_rl_12k_grade,
)
from experiments.post_training.task_curation.prebuilt import import_canonical_prebuilt

FIXTURES = Path(__file__).with_name("fixtures")
PUBLISHED_GRADER = FIXTURES / "systemverilog_rl_12k_published_grade.py"
"""The shared grader the pinned cohort publishes, kept as the audit's evidence."""

IMAGE = "ubuntu:24.04@sha256:" + "a" * 64
CASE = b"a reference design and its mutants"
DEFECT_COUNTS = Counter(
    {
        "golden_spec_or_reference_contradiction": 565,
        "equivalent_mutant_impossible_to_reject": 394,
        "mixed_golden_verdict": 367,
        "golden_dut_uncompilable": 75,
    }
)


def _published_task(task_id: str = "ai_institute_bsc_systemverilog_rl_12k:10", grader: bytes | None = None) -> TaskSpec:
    environment = EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, docker_image=IMAGE)
    verifier = () if grader is None else (inline_resource("grade.py", grader),)
    return TaskSpec(
        id=task_id,
        context=ConversationInput(events=(TextMessage(role="user", content="Write the testbench."),)),
        environment_requirements=environment,
        answer_type=AnswerType.FILE,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=list(systemverilog_rl_12k.GRADER_ARGV),
            placement=GraderMachine(environment=environment),
            answer_path=None,
        ),
        source=Source(dataset="d", revision="r", row=task_id, importer_revision="1"),
        resources=ResourceGroups(verifier=(*verifier, inline_resource("case.json.gz", CASE))),
    )


def test_a_mutant_that_does_not_compile_against_a_passing_testbench_is_killed():
    reward, counts = systemverilog_rl_12k_grade.score(["reject", "compile_error", "compile_error"])

    assert reward == pytest.approx(1.0)
    assert counts == {"mutants": 3, "rejected": 1, "compile_errors": 2, "killed": 3}


def test_a_mutant_that_survives_a_passing_testbench_is_not_killed():
    reward, counts = systemverilog_rl_12k_grade.score(["pass", "reject"])

    assert reward == pytest.approx(0.5)
    assert counts == {"mutants": 2, "rejected": 1, "compile_errors": 0, "killed": 1}


def test_repair_task_installs_the_maintained_script_and_keeps_the_case():
    published = _published_task(grader=PUBLISHED_GRADER.read_bytes())
    repaired = systemverilog_rl_12k.repair_task(published.model_dump_json())
    task = repaired.task

    verifier = {resource.path: resource_bytes(resource) for resource in task.resources.verifier}
    assert verifier["grade.py"] == systemverilog_rl_12k.GRADE_SCRIPT.read_bytes()
    assert verifier["case.json.gz"] == CASE
    assert task.grader == published.grader
    assert task.context == published.context
    assert task.output_paths == published.output_paths
    assert [change.field for change in repaired.changes] == ["resources.verifier.grade.py"]
    assert repaired.changes[0].original == systemverilog_rl_12k.PUBLISHED_GRADER_SHA256


def test_repair_task_makes_declared_network_setup_only():
    published = _published_task(grader=PUBLISHED_GRADER.read_bytes())
    environment = published.environment_requirements.model_copy(
        update={"network": NetworkPolicy.ALLOW, "offline_after_setup": False}
    )
    placement = published.grader.placement
    grader_environment = placement.environment.model_copy(
        update={"network": NetworkPolicy.ALLOW, "offline_after_setup": False}
    )
    published = published.model_copy(
        update={
            "environment_requirements": environment,
            "grader": published.grader.model_copy(
                update={"placement": placement.model_copy(update={"environment": grader_environment})}
            ),
        }
    )

    repaired = systemverilog_rl_12k.repair_task(published.model_dump_json())

    assert repaired.task.environment_requirements.offline_after_setup is True
    assert repaired.task.grader.placement.environment.offline_after_setup is True
    assert [change.field for change in repaired.changes] == [
        "resources.verifier.grade.py",
        "environment_requirements.offline_after_setup",
        "grader.placement.environment.offline_after_setup",
    ]


def test_repair_task_refuses_a_task_whose_grade_script_moved():
    task = _published_task(grader=b"print(1.0)\n")

    with pytest.raises(ValueError, match="not the audited"):
        systemverilog_rl_12k.repair_task(task.model_dump_json())


def test_repair_task_refuses_a_task_without_the_published_script():
    with pytest.raises(ValueError, match=r"0 grade\.py verifier resources"):
        systemverilog_rl_12k.repair_task(_published_task().model_dump_json())


def _canonical_row(task: TaskSpec) -> dict:
    document = json.loads(task.model_dump_json())
    document["schema_version"] = "0.30"
    serialized = json.dumps(document)
    return {"path": task.id, "task_spec": serialized, "task_sha256": hashlib.sha256(serialized.encode()).hexdigest()}


def _write_cohort(tmp_path, rows: list[dict]):
    path = tmp_path / "tasks.parquet"
    table = pa.Table.from_pylist(
        rows,
        schema=pa.schema([("path", pa.string()), ("task_spec", pa.string()), ("task_sha256", pa.string())]),
    )
    pq.write_table(table, path)
    return path


def _declaration():
    return next(
        declaration
        for declaration in seed155_tools.sources()
        if declaration.info.upstream_dataset == "SystemVerilog-RL-12k"
    )


def test_the_declaration_admits_the_repaired_population_and_drops_the_content_defects():
    source = _declaration()
    cohort = source.config
    defects = systemverilog_rl_12k.content_defects()

    assert cohort.expected_rows == 10563 - 1401
    assert cohort.require_task_sha256 is False
    assert cohort.defect_keys == frozenset(defects)
    assert Counter(defects.values()) == DEFECT_COUNTS
    assert "9,162 admitted tasks" in source.info.notes
    assert "1,401 audited source defects dropped (394 equivalent_mutant_impossible_to_reject" in source.info.notes
    assert source.pipeline.func is import_canonical_prebuilt
    assert source.pipeline.keywords["read_task"] is systemverilog_rl_12k.repair_task


def test_the_pinned_defect_is_dropped_from_the_admitted_cohort(tmp_path, monkeypatch):
    defect = "ai_institute_bsc_systemverilog_rl_12k:10"
    rows = [
        _canonical_row(_published_task("ai_institute_bsc_systemverilog_rl_12k:9", grader=PUBLISHED_GRADER.read_bytes())),
        _canonical_row(_published_task(defect, grader=PUBLISHED_GRADER.read_bytes())),
    ]
    path = _write_cohort(tmp_path, rows)
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    cohort = prebuilt.PrebuiltCohort(
        name="systemverilog-rl-12k-train",
        version="1",
        repo="org/repo",
        revision="rev",
        expected_rows=1,
        defect_keys=frozenset({defect}),
    )

    assert prebuilt.canonical_cohort(cohort, read_task=systemverilog_rl_12k.repair_task) == str(path)


def test_the_pinned_defect_is_dropped_from_the_rows_the_import_admits(tmp_path, monkeypatch):
    defect = "ai_institute_bsc_systemverilog_rl_12k:10"
    rows = [
        _canonical_row(_published_task("ai_institute_bsc_systemverilog_rl_12k:9", grader=PUBLISHED_GRADER.read_bytes())),
        _canonical_row(_published_task(defect, grader=PUBLISHED_GRADER.read_bytes())),
    ]
    path = _write_cohort(tmp_path, rows)
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    cohort = prebuilt.PrebuiltCohort(
        name="systemverilog-rl-12k-train",
        version="1",
        repo="org/repo",
        revision="rev",
        expected_rows=1,
        defect_keys=frozenset({defect}),
    )

    admitted = prebuilt._canonical_rows(path, cohort, systemverilog_rl_12k.repair_task)

    assert [item.task.id for item, _ in admitted] == ["ai_institute_bsc_systemverilog_rl_12k:9"]


def test_a_defect_pin_the_cohort_no_longer_holds_is_refused(tmp_path, monkeypatch):
    path = _write_cohort(tmp_path, [_canonical_row(_published_task(grader=PUBLISHED_GRADER.read_bytes()))])
    monkeypatch.setattr(prebuilt, "hf_hub_download", lambda **_kwargs: str(path))
    cohort = prebuilt.PrebuiltCohort(
        name="systemverilog-rl-12k-train",
        version="1",
        repo="org/repo",
        revision="rev",
        expected_rows=1,
        defect_keys=frozenset({"ai_institute_bsc_systemverilog_rl_12k:0"}),
    )

    with pytest.raises(ValueError, match="no longer holds the pinned defective tasks"):
        prebuilt.canonical_cohort(cohort, read_task=systemverilog_rl_12k.repair_task)


def test_the_defect_registry_records_the_pinned_cohort():
    document = json.loads(systemverilog_rl_12k.DEFECTS_FILE.read_text())
    cohort = _declaration().config

    assert document["cohort"] == f"{cohort.repo}@{cohort.revision}"
    assert len(document["defects"]) == len(cohort.defect_keys)
