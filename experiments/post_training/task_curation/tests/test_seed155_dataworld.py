# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib

import pytest
from finestore.rl.licenses import LicenseCheckRule, check_license
from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.grading import answer_submission
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    ConversationTrace,
    EnvironmentRequirements,
    GradingAttempt,
    PlainText,
    Source,
    SubmissionFailure,
    TaskSpec,
    TextMessage,
    TextSubmission,
    VerifyitGrader,
)
from taskcompendium.pipeline.controls import run_controls
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import RawRow, WorkspaceFiles
from verifyit.modes.grade_judge import JudgeConnection

from experiments.post_training.task_curation.datasets import seed155_dataworld
from experiments.post_training.task_curation.pipeline import CurationRecipe

GOOD_IMAGE = "cr.hf.co/open-athena/seed155-dataworld-repair@sha256:" + "a" * 64
BROKEN_IMAGE = "cr.hf.co/open-athena/seedtasks-envs@sha256:" + seed155_dataworld.BROKEN_IMAGE_DIGEST


def _task(*, image=GOOD_IMAGE, prompt="... env/ is mounted at /app/data/ ... write /app/answer.txt"):
    return TaskSpec(
        id="zhanli_li_dataworld_train_2k_part1:dataworld-p000115-cause-2",
        context=ConversationInput(events=(TextMessage(role="user", content=prompt),)),
        environment_requirements=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_image=image,
            working_directory="/app",
            network=NetworkPolicy.ALLOW,
        ),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=VerifyitGrader(
            mode="judge",
            parameters={
                "rubric": "checklist",
                "criteria": ["A substantive answer."],
                "question": "Grade the answer.",
                "exact_gate": False,
                "output": "/app/answer.txt",
                "empty_output": "zero",
                "max_completion_tokens": 8192,
                "incomplete_retry_tokens": 0,
            },
        ),
        source=Source(dataset="fixture", revision="pin", row="0", importer_revision="1"),
    )


def test_app_data_preflight_rejects_missing_and_empty_directories(tmp_path):
    with pytest.raises(ValueError, match="/app/data is missing"):
        seed155_dataworld.app_data_preflight(tmp_path)
    (tmp_path / "app" / "data").mkdir(parents=True)
    with pytest.raises(ValueError, match="/app/data is empty"):
        seed155_dataworld.app_data_preflight(tmp_path)
    (tmp_path / "app" / "data" / "nested").mkdir()
    (tmp_path / "app" / "data" / "nested" / "values.csv").write_text("x\n1\n")
    assert seed155_dataworld.app_data_preflight(tmp_path) == ("nested/values.csv",)


def test_repair_task_reads_the_answer_file_and_raises_the_judge_budget():
    repaired = seed155_dataworld.repair_task(_task())
    assert repaired.answer_type == AnswerType.FILE
    assert repaired.output_paths == ("/app/answer.txt",)
    parameters = repaired.grader.parameters
    assert parameters["max_completion_tokens"] == seed155_dataworld.JUDGE_MAX_COMPLETION_TOKENS
    assert parameters["incomplete_retry_tokens"] == seed155_dataworld.JUDGE_INCOMPLETE_RETRY_TOKENS
    assert parameters["output"] == "/app/answer.txt"
    assert parameters["empty_output"] == "zero"
    environment = repaired.environment_requirements
    assert (environment.cpus, environment.memory_mb, environment.storage_mb) == (4, 8192, 10240)
    assert environment.network is NetworkPolicy.ALLOW


def test_repaired_task_grades_the_captured_answer_file_not_the_reply():
    task = seed155_dataworld.repair_task(_task())
    attempt = GradingAttempt(
        ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content="I wrote the file."))),
        {"/app/answer.txt": b"The file answer."},
    )
    assert answer_submission(task, attempt) == TextSubmission("The file answer.")
    with pytest.raises(SubmissionFailure, match="No answer file at"):
        answer_submission(task, GradingAttempt(attempt.conversation))


def test_validate_data_preflight_rejects_the_empty_shared_image_and_missing_prompt_note():
    with pytest.raises(ValueError, match="empty /app/data image"):
        seed155_dataworld.validate_data_preflight(_task(image=BROKEN_IMAGE))
    with pytest.raises(ValueError, match="prompt does not declare /app/data"):
        seed155_dataworld.validate_data_preflight(_task(prompt="write /app/answer.txt"))


def test_convert_verifies_the_published_task_hash_and_applies_the_repair():
    document = _task().model_dump_json()
    recorded = hashlib.sha256(document.encode()).hexdigest()
    row = RawRow(
        id="0",
        source=Source(dataset="fixture", revision="pin", row="0", importer_revision="1"),
        data={"task_spec": document, "task_sha256": recorded},
    )
    repaired = seed155_dataworld.convert(row, ConversionContext({}, None))
    assert repaired.answer_type == AnswerType.FILE
    assert repaired.output_paths == ("/app/answer.txt",)
    bad = RawRow(id="0", source=row.source, data={"task_spec": document, "task_sha256": "0" * 64})
    with pytest.raises(ValueError, match="recorded hash"):
        seed155_dataworld.convert(bad, ConversionContext({}, None))


def test_source_pins_the_repaired_release_and_has_a_judge_control():
    source = seed155_dataworld.sources()[0]
    assert source.info.id == "Zhanli-Li:DataWorld-Train-2k-part1"
    assert isinstance(source.config, CurationRecipe)
    assert source.config.source.name == seed155_dataworld.REPO
    assert source.config.source.revision == seed155_dataworld.REVISION
    assert source.config.source.files == ("tasks.parquet",)
    receipt = source.info.license_receipt
    assert receipt is not None and check_license(receipt).rule_id is LicenseCheckRule.PERMISSIVE
    assert (receipt.dataset_id, receipt.revision) == (seed155_dataworld.REPO, seed155_dataworld.REVISION)
    assert receipt.evidence[0].url.startswith(f"https://huggingface.co/datasets/{seed155_dataworld.UPSTREAM_REPO}/")
    assert source.config.controls is not None and source.config.controls.negative is not None
    submission = source.config.controls.negative(_task())
    assert isinstance(submission, WorkspaceFiles)
    assert submission.files == {"/app/answer.txt": b""}
    assert seed155_dataworld.ROWS == 589
    assert seed155_dataworld.REPO == "open-athena/seed155-zhanli-li-dataworld-train-2k-part1-repair-20270102-v1"
    assert seed155_dataworld.REVISION != "PENDING"


def test_empty_answer_file_negative_control_is_the_declared_zero_gate():
    source = seed155_dataworld.sources()[0]
    task = seed155_dataworld.repair_task(_task())
    report = run_controls(
        task,
        controls=source.config.controls,
        machines=None,
        judge_connection=JudgeConnection("http://unused.invalid/v1", "secret"),
    )
    assert [(check.check, check.status) for check in report.checks] == [("negative", "pass")]
