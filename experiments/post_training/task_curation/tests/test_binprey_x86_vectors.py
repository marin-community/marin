# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
from pathlib import Path

from finestore.rl.curation import SourceUse
from finestore.rl.licenses import LicenseClass
from taskcompendium.models import ScriptGrader, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow
from taskcompendium.runtime.resources import resource_bytes
from verifyit.spec import DEFAULT_OUTPUT

from experiments.post_training.task_curation.datasets import binprey_x86_vectors
from experiments.post_training.task_curation.datasets.binprey_x86_vectors import convert, golden_source, sources
from experiments.post_training.task_curation.tests.conversion import fixture_context

ASM = "adc cl, al"
ENCODING = "10C1"
BEFORE = '{"rax": "05CCCCCCCCCCCCCC", "rcx": "FACCCCCCCCCCCCCC", "flags": "01000000"}'
AFTER = '{"rcx": "00CCCCCCCCCCCCCC", "flags": "55000000"}'


def _row(**overrides) -> RawRow:
    data = {
        "address": 67108865,
        "asm": ASM,
        "mnemonic": "adc",
        "encoding": ENCODING,
        "inputs": BEFORE,
        "outputs": AFTER,
        "exception": None,
    }
    data.update(overrides)
    return RawRow("row-1", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), data)


def _context() -> ConversionContext:
    return fixture_context(sources()[0].config)


def _convert(row: RawRow) -> TaskSpec | ImportRejection:
    return convert(row, _context())


def test_the_prompt_states_the_instruction_and_the_state_it_ran_against():
    task = _convert(_row())
    assert isinstance(task, TaskSpec)
    prompt = task.context.events[0].content
    assert ENCODING in prompt
    assert ASM in prompt
    assert json.loads(BEFORE)["rcx"] in prompt
    assert json.loads(AFTER)["rcx"] not in prompt
    assert task.labels["mnemonic"] == "adc"


def test_the_verifier_ships_the_measured_state_and_keeps_it_out_of_the_prompt():
    task = _convert(_row())
    assert isinstance(task, TaskSpec)
    resources = {resource.path: resource_bytes(resource) for resource in task.resources.verifier}
    assert set(resources) == {"grade.py", "config.json"}
    config = json.loads(resources["config.json"])
    assert (config["inputs"], config["outputs"]) == (BEFORE, AFTER)
    assert "55000000" not in task.context.events[0].content
    assert isinstance(task.grader, ScriptGrader)


def test_rows_the_silicon_could_not_complete_are_source_defects():
    assert isinstance(_convert(_row(exception="INT_DIVIDE_ERROR")), ImportRejection)
    assert _convert(_row(exception="INT_DIVIDE_ERROR")).reason == "fault_case"
    for field in ("asm", "encoding", "inputs", "outputs"):
        rejected = _convert(_row(**{field: "  "}))
        assert isinstance(rejected, ImportRejection)
        assert rejected.reason == f"missing_{field}"
    assert _convert(_row(outputs="not json")).reason == "unreadable_outputs"


def test_the_golden_control_replies_with_the_rows_measured_state():
    submission = golden_source(_convert(_row()))
    assert submission is not None
    assert json.loads(submission.event.content) == json.loads(AFTER)


def test_the_source_declares_one_cpu_config_and_the_card_licence():
    (source,) = sources()
    assert source.config.intended_use is IntendedUse.TRAIN
    assert source.intended_use is SourceUse.TRAIN
    assert source.info.id == f"BinPrey:x86-instruction-test-vectors/{binprey_x86_vectors.CONFIG}"
    receipt = source.info.license_receipt
    assert receipt is not None and receipt.classification is LicenseClass.PERMISSIVE
    assert (receipt.dataset_id, receipt.revision) == (binprey_x86_vectors.REPO, binprey_x86_vectors.REVISION)
    assert source.config.source.files == (binprey_x86_vectors.ARROW_FILE,)
    source.require_license()


def _grade_reply(task: TaskSpec, reply: str, root: Path) -> float:
    for resource in task.resources.verifier:
        path = root / "tests" / resource.path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(resource_bytes(resource))
    answer = root / DEFAULT_OUTPUT.lstrip("/")
    answer.parent.mkdir(parents=True, exist_ok=True)
    answer.write_text(reply)
    script = (root / "tests/grade.py").read_text().replace('"/tests', f'"{root}/tests').replace('"/app', f'"{root}/app')
    result = subprocess.run((sys.executable, "-I", "-c", script), capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return float(result.stdout.splitlines()[-1])


def test_the_verifier_rewards_the_measured_state_and_rejects_a_wrong_one(tmp_path):
    task = _convert(_row())
    assert isinstance(task, TaskSpec)
    assert _grade_reply(task, f"```json\n{AFTER}\n```", tmp_path / "measured") == 1.0
    # The unchanged destination may be repeated, but only with its measured value.
    assert (
        _grade_reply(
            task,
            json.dumps({"rcx": "00cccccccccccccc", "rax": "05cccccccccccccc", "flags": "55000000"}),
            tmp_path / "repeat",
        )
        == 1.0
    )
    other = json.loads(AFTER)
    other["flags"] = "54000000"
    assert _grade_reply(task, f"```json\n{json.dumps(other)}\n```", tmp_path / "wrong-flags") == 0.0
    incomplete = json.loads(AFTER)
    del incomplete["flags"]
    assert _grade_reply(task, f"```json\n{json.dumps(incomplete)}\n```", tmp_path / "missing-flags") == 0.0
