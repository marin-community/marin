# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
from pathlib import Path, PurePosixPath

import pytest
from shellbox.machine import CommandSemantics
from taskcompendium.grader import grader_config
from taskcompendium.models import EnvironmentRequirements, ScriptGrader, Source
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import (
    Admission,
    Disposition,
    GraderReadiness,
    ImportRejection,
    NormalizedTask,
    RawRow,
)
from taskcompendium.pipeline.source_processing import row_admission
from taskcompendium.pipeline.source_verification import SourceVerificationStatus
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets import leetcode_dataset

NATIVE = json.loads((Path(__file__).parent / "fixtures/leetcode_problem.json").read_text())
CONFIG_FILENAME = "config.json"
ANSWER_FILENAME = "answer.txt"
GRADER_TEST_TIMEOUT = 5
CONTEXT = ConversionContext(
    {},
    EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="test-requirements.lock"),
)
LINKED_LIST_CONFIG = {
    "task_id": "reverse-list",
    "preamble": (
        "class ListNode:\n"
        "    def __init__(self, val=0, next=None):\n"
        "        self.val = val\n"
        "        self.next = next\n"
        "\n"
        "\n"
        "def list_node(values):\n"
        "    if not values:\n"
        "        return None\n"
        "    head = ListNode(values[0])\n"
        "    node = head\n"
        "    for value in values[1:]:\n"
        "        node.next = ListNode(value)\n"
        "        node = node.next\n"
        "    return head\n"
        "\n"
        "\n"
        "def is_same_list(left, right):\n"
        "    if left is None and right is None:\n"
        "        return True\n"
        "    if not left or not right:\n"
        "        return False\n"
        "    return left.val == right.val and is_same_list(left.next, right.next)\n"
    ),
    "entry_point": "Solution().reverseList",
    "starter_code": "class Solution:\n    def reverseList(self, head):\n        ",
    "test_source": (
        "def check(candidate):\n"
        "    assert is_same_list(candidate(head=list_node([1, 2, 3])), list_node([3, 2, 1]))\n"
        "    assert is_same_list(candidate(head=list_node([])), list_node([]))\n"
    ),
}
LINKED_LIST_REPLY = (
    "class Solution:\n"
    "    def reverseList(self, head):\n"
    "        previous = None\n"
    "        while head:\n"
    "            head.next, previous, head = previous, head, head.next\n"
    "        return previous\n"
)
FORGED_EQUALITY_REPLY = (
    "class _Any:\n"
    "    def __eq__(self, other):\n"
    "        return True\n"
    "\n"
    "\n"
    "class Solution:\n"
    "    def twoSum(self, nums, target):\n"
    "        return _Any()\n"
)
FORGED_REPLY = (
    "import os\n"
    "\n"
    'FORGED = b\'{"ok": true, "nonce": "forged", "result": [0, 1]}\\n\'\n'
    "for descriptor in range(3, 32):\n"
    "    try:\n"
    "        os.write(descriptor, FORGED)\n"
    "    except OSError:\n"
    "        pass\n"
    "\n"
    "\n"
    "class Solution:\n"
    "    def twoSum(self, nums, target):\n"
    "        return []\n"
)
READS_SHIPPED_ANSWERS = (
    "class Solution:\n"
    "    def twoSum(self, nums, target):\n"
    "        import json\n"
    "\n"
    f"        config = json.load(open({CONFIG_FILENAME!r}))\n"
    "        namespace = {}\n"
    "        exec(config['preamble'], namespace)\n"
    "        exec(config['reference_solution'], namespace)\n"
    "        return namespace['Solution']().twoSum(nums, target)\n"
)
LONG_LINKED_LIST_CONFIG = {
    **LINKED_LIST_CONFIG,
    "test_source": (
        "def check(candidate):\n"
        "    values = list(range(300))\n"
        "    assert is_same_list(candidate(head=list_node(values)), list_node(values[::-1]))\n"
    ),
}


def conversion(native):
    row = RawRow(
        id="original-leetcode-row",
        source=Source(
            dataset=leetcode_dataset.REPO, revision=leetcode_dataset.REVISION, row="fixture", importer_revision="test"
        ),
        data=native,
    )
    result = leetcode_dataset.convert_problem(row, CONTEXT)
    return result


def converted(native):
    result = conversion(native)
    assert isinstance(result, NormalizedTask)
    return result


def rejected(native):
    result = conversion(native)
    assert isinstance(result, ImportRejection)
    return result


def test_context_is_the_native_query_framing_with_the_completion_instruction_recorded():
    result = converted(NATIVE)
    task = result.task
    (user,) = task.context.events
    assert user.role == "user" and user.content == NATIVE["query"] + leetcode_dataset.COMPLETION_INSTRUCTION
    assert NATIVE["problem_description"] in user.content
    assert len(result.changes) == 1
    assert task.labels["native_task_id"] == "two-sum" and task.labels["difficulty"] == "Easy"
    assert not task.resources.worker and not task.resources.oracle


def test_the_source_harness_is_the_grader_and_the_reference_stays_private():
    task = converted(NATIVE).task
    assert isinstance(task.grader, ScriptGrader) and task.grader.judge is None
    config = grader_config(task)
    assert config["preamble"] == NATIVE["prompt"]
    assert config["starter_code"] == NATIVE["starter_code"]  # provenance; the runner never execs it
    assert config["entry_point"] == "Solution().twoSum"
    assert config["test_source"] == NATIVE["test"]
    assert config["reference_solution"] == NATIVE["completion"]
    assert all(NATIVE["completion"] not in event.content for event in task.context.events)


def test_a_passing_source_verification_admits_the_converted_row():
    """A declared control makes the source sample decide admission instead of being skipped."""

    recipe = leetcode_dataset.source().config
    assert recipe.controls is not None
    task = converted(NATIVE).task
    row = {
        "filter_status": Disposition.KEEP.value,
        "task_json": task.model_dump_json(),
        "grader_readiness": GraderReadiness.UNVERIFIED.value,
    }
    assert row_admission(row, SourceVerificationStatus.PASSED) is Admission.ADMITTED
    assert row_admission(row, SourceVerificationStatus.SKIPPED) is Admission.UNVERIFIED


def test_the_declared_golden_control_replies_with_the_source_reference():
    recipe = leetcode_dataset.source().config
    assert recipe.controls is not None
    task = converted(NATIVE).task
    submission = recipe.controls.golden(task)
    assert submission is not None
    assert submission.event.content == NATIVE["completion"]


def test_rows_inside_the_live_code_bench_window_are_held_out():
    assert leetcode_dataset.select_train_row({"estimated_date": "2023-04-30"}, CONTEXT)
    assert not leetcode_dataset.select_train_row({"estimated_date": "2023-05-01"}, CONTEXT)
    assert not leetcode_dataset.select_train_row({}, CONTEXT)


@pytest.fixture
def shipped_grader(tmp_path: Path) -> Path:
    task = converted(NATIVE).task
    grader = task.grader
    assert isinstance(grader, ScriptGrader)
    for resource in task.resources.verifier:
        (tmp_path / resource.path).write_bytes(resource_bytes(resource))
    return tmp_path / PurePosixPath(grader.argv[1]).name


def run_shipped_grader(script: Path, answer: str) -> subprocess.CompletedProcess[str]:
    config_path = script.parent / CONFIG_FILENAME
    answer_path = script.parent / ANSWER_FILENAME
    answer_path.write_text(answer)
    return subprocess.run(
        [sys.executable, "-E", str(script), config_path.name, answer_path.name],
        cwd=script.parent,
        capture_output=True,
        text=True,
        timeout=GRADER_TEST_TIMEOUT,
        check=False,
    )


@pytest.mark.parametrize(
    ("answer", "reward"),
    [
        pytest.param(f"```python\n{NATIVE['completion']}```", 1, id="reference"),
        pytest.param(
            "class Solution:\n    def twoSum(self, nums, target):\n        print('checking', nums)\n        return []",
            0,
            id="wrong_with_output",
        ),
        pytest.param("print('leaving early')\nraise SystemExit(0)", 0, id="early_exit"),
        pytest.param(FORGED_EQUALITY_REPLY, 0, id="forged_equality"),
        pytest.param(FORGED_REPLY, 0, id="forged_reply"),
        pytest.param(READS_SHIPPED_ANSWERS, 0, id="reads_shipped_answers"),
        pytest.param(
            "class Solution:\n" "    def twoSum(self, nums, target):\n" "        import os\n" "        os._exit(0)\n",
            0,
            id="exits_during_call",
        ),
    ],
)
def test_shipped_grader_emits_only_binary_reward(shipped_grader: Path, answer: str, reward: int):
    result = run_shipped_grader(shipped_grader, answer)
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"{reward}\n"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("test_source", "def check(candidate):\n    assert (", id="invalid_harness"),
        pytest.param("entry_point", None, id="invalid_entry_point"),
    ],
)
def test_shipped_grader_reports_harness_defect(shipped_grader: Path, field: str, value: str | None):
    config_path = shipped_grader.parent / CONFIG_FILENAME
    config = json.loads(config_path.read_text())
    config[field] = value
    config_path.write_text(json.dumps(config))

    result = run_shipped_grader(shipped_grader, NATIVE["completion"])
    assert result.returncode != 0
    assert result.stdout == ""


@pytest.mark.parametrize(
    ("config", "answer"),
    [
        pytest.param(LINKED_LIST_CONFIG, LINKED_LIST_REPLY, id="three-nodes"),
        pytest.param(LONG_LINKED_LIST_CONFIG, LINKED_LIST_REPLY, id="longer-than-the-encoding-depth"),
    ],
)
def test_shipped_grader_grades_a_source_node_result(shipped_grader: Path, config: dict[str, str], answer: str):
    """A correct solution scores 1 for a chain longer than the encoding depth."""
    (shipped_grader.parent / CONFIG_FILENAME).write_text(json.dumps(config))
    result = run_shipped_grader(shipped_grader, answer)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "1\n"


def test_shipped_grader_removes_the_shipped_config(shipped_grader: Path):
    result = run_shipped_grader(shipped_grader, NATIVE["completion"])
    assert result.returncode == 0, result.stderr
    assert result.stdout == "1\n"
    assert not (shipped_grader.parent / CONFIG_FILENAME).exists()


def test_contract_defects_fail_closed():
    assert rejected({**NATIVE, "query": ""}).reason.startswith("incomplete_leetcode_contract")
    assert rejected({**NATIVE, "test": ""}).reason.startswith("incomplete_leetcode_contract")
    assert rejected(
        {
            **NATIVE,
            "entry_point": "Solution().threeSum",
            "starter_code": "class Solution:\n    def twoSum(self, nums):\n        ",
        }
    ).reason.startswith("entry_point_not_in_starter")
    assert rejected({**NATIVE, "test": "def verify(x):\n    pass"}).reason.startswith("missing_check_harness")
    assert rejected({"prompt": NATIVE["prompt"]}).reason.startswith("incomplete_leetcode_contract")
