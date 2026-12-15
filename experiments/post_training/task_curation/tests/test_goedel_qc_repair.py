# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The #13487 Goedel reference repair: context repair, exclusions and row receipts."""

import base64
import hashlib
import json

import pytest
from taskcompendium.convert.script_grader import script_package
from taskcompendium.models import (
    AnswerType,
    EnvironmentRequirements,
    GraderMachine,
    PlainText,
    ScriptGrader,
    Source,
    StdoutReward,
    TaskSpec,
    TextMessage,
)
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.datasets.lean.goedel_qc_repair import (
    CONTEXT_ONLY,
    EXCLUSIONS,
    FULL_FRAGMENT,
    REPAIRS,
    context_lines,
    repair_reference_task,
    repair_release_rows,
)

FIXTURE_IMAGE = (
    "ghcr.io/marin-community/rollout-images@sha256:" "0000000000000000000000000000000000000000000000000000000000000000"
)


def _task(task_id: str, prefix: str, statement: str) -> str:
    environment = EnvironmentRequirements.model_validate(
        {"docker_image": FIXTURE_IMAGE, "command_semantics": "linux_process"}
    )
    grader = ScriptGrader(
        argv=("python3", "/tests/grade.py"),
        cwd="/",
        placement=GraderMachine(environment=environment),
        answer_path="/app/answer.txt",
        reward=StdoutReward(),
        timeout=450.0,
    )
    package = script_package(
        (inline_resource("grade.py", b"print(0.0)"),),
        {"prefix": prefix, "statement": statement, "target": "goal"},
        environment=environment,
        timeout=450.0,
        answer_path="/app/answer.txt",
    )
    task = TaskSpec.model_validate(
        {
            "id": task_id,
            "context": {
                "events": [
                    TextMessage(
                        role="user", content=f"Prove `goal`.\n\n```lean4\n{prefix}\n\n{statement} by\n  sorry\n```"
                    ).model_dump()
                ]
            },
            "environment_requirements": EnvironmentRequirements(),
            "answer_type": AnswerType.TEXT,
            "answer_format": PlainText(),
            "grader": package.grader.model_copy(update={"kind": grader.kind}),
            "source": Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        }
    )
    resources = (*task.resources.verifier, package.resources[1]) if package.resources else task.resources.verifier
    return task.model_copy(
        update={"resources": task.resources.model_copy(update={"verifier": tuple(resources)})}
    ).model_dump_json()


@pytest.fixture
def released_rows():
    """Three release rows: a full-fragment repair, a context repair and an unchanged task."""
    broken = "def helper := broken\n\nopen Complex Metric\n\ntheorem goal (x : Nat) : x + 0 = x :="
    rows = [
        {
            "task_spec": _task("goedel-iter2-1733", broken, "theorem goal (x : Nat) : x + 0 = x :="),
            "task_sha256": "",
            "extra": "a",
        },
        {
            "task_spec": _task("goedel-iter1-35", broken, "theorem goal (x : Nat) : x + 0 = x :="),
            "task_sha256": "",
            "extra": "b",
        },
        {
            "task_spec": _task("goedel-iter2-400", "import Mathlib", "theorem goal (x : Nat) : x + 0 = x :="),
            "task_sha256": "",
            "extra": "c",
        },
    ]
    for row in rows:
        row["task_sha256"] = hashlib.sha256(row["task_spec"].encode()).hexdigest()
    return rows


def test_context_lines_keeps_the_trailing_in_run_and_drops_declarations():
    prefix = "\n".join(
        [
            "import Mathlib",
            "",
            "open Complex Metric",
            "",
            "lemma helper : 1 = 1 := rfl",
            "",
            "open scoped Topology in",
            "theorem goal : 1 = 1 :=",
        ]
    )
    assert context_lines(prefix) == ["open Complex Metric", "open scoped Topology in"]


def test_repair_reference_task_rewrites_prompt_and_config(released_rows):
    task = json.loads(released_rows[0]["task_spec"])
    contract = {
        "prefix": "import Mathlib\nopen Complex Metric",
        "statement": "theorem goal (x : Nat) : x + 0 = x :=",
        "target": "goal",
    }
    repaired = json.loads(repair_reference_task(released_rows[0]["task_spec"], contract))
    assert repaired["id"] == task["id"]
    prompt = repaired["context"]["events"][0]["content"]
    assert (
        "```lean4\nimport Mathlib\nopen Complex Metric\n\ntheorem goal (x : Nat) : x + 0 = x := by\n  sorry\n```"
        in prompt
    )
    assert "def helper" not in prompt
    configs = [
        json.loads(base64.b64decode(resource["source"]["content_base64"]).decode())
        for resource in repaired["resources"]["verifier"]
        if resource["path"] == "config.json"
    ]
    assert configs == [contract]
    # the grader script resource is untouched
    grade_scripts = [resource for resource in repaired["resources"]["verifier"] if resource["path"] == "grade.py"]
    assert grade_scripts == [resource for resource in task["resources"]["verifier"] if resource["path"] == "grade.py"]


def test_repair_release_rows_rebuilds_and_receipts(released_rows):
    contracts = {
        "goedel-iter2-1733": {
            "prefix": "import Mathlib\nopen Complex Metric",
            "statement": "theorem goal (x : Nat) : x + 0 = x :=",
            "target": "goal",
        },
    }
    rebuilt, actions = repair_release_rows(released_rows, contracts)
    assert [json.loads(row["task_spec"])["id"] for row in rebuilt] == ["goedel-iter2-1733", "goedel-iter2-400"]
    assert actions["goedel-iter1-35"]["action"] == "excluded"
    assert actions["goedel-iter1-35"]["reason"] == EXCLUSIONS["goedel-iter1-35"]
    assert actions["goedel-iter2-1733"]["action"] == "repaired"
    assert actions["goedel-iter2-1733"]["rung"] == FULL_FRAGMENT
    assert actions["goedel-iter2-1733"]["old_task_sha256"] == released_rows[0]["task_sha256"]
    repaired_row = rebuilt[0]
    assert repaired_row["task_sha256"] != released_rows[0]["task_sha256"]
    assert repaired_row["extra"] == "a"
    unchanged = rebuilt[1]
    assert unchanged["task_spec"] == released_rows[2]["task_spec"]
    assert unchanged["task_sha256"] == released_rows[2]["task_sha256"]
    assert actions["goedel-iter2-400"] == {"action": "unchanged"}


def test_repair_reference_task_refuses_unrecorded_tasks():
    with pytest.raises(ValueError, match="goedel-iter1-35"):
        repair_reference_task(
            _task("goedel-iter1-35", "import Mathlib", "theorem goal (x : Nat) : x + 0 = x :="),
            {"prefix": "", "statement": "", "target": "goal"},
        )


def test_the_recorded_repairs_and_exclusions_partition_the_invalid_population():
    invalid = {
        "goedel-iter1-35",
        "goedel-iter1-84",
        "goedel-iter1-125",
        "goedel-iter1-312",
        "goedel-iter1-329",
        "goedel-iter1-349",
        "goedel-iter1-864",
        "goedel-iter1-1930",
        "goedel-iter2-628",
        "goedel-iter2-810",
        "goedel-iter2-1633",
        "goedel-iter2-1733",
        "goedel-iter2-1797",
        "goedel-iter2-2764",
        "goedel-iter2-3733",
        "goedel-iter2-4499",
    }
    assert set(REPAIRS) | set(EXCLUSIONS) == invalid
    assert not set(REPAIRS) & set(EXCLUSIONS)
    assert all(rung in (FULL_FRAGMENT, CONTEXT_ONLY) for rung in REPAIRS.values())
