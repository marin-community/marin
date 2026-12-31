# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from finestore.rl.licenses import LicenseClass
from taskcompendium.models import ScriptGrader, Source
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, NormalizedTask, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets import pascal_dialects
from experiments.post_training.task_curation.datasets.pascal_dialects_grade import (
    candidate_blocks,
    normalized,
    write_sources,
)
from experiments.post_training.task_curation.tests.conversion import fixture_context

PROGRAM = "program Hello;\nbegin\n  WriteLn('hi');\nend."
ANSWER = "It prints a greeting.\n\n```pascal\n" + PROGRAM + "\n```"


def _context():
    return fixture_context(pascal_dialects.sources()[0].config)


def _task(result):
    assert isinstance(result, NormalizedTask)
    return result.task


def _row(**overrides) -> RawRow:
    data = {
        "id": "objfpc-00001",
        "prompt": "Write an Object Pascal program that prints hi.",
        "answer": ANSWER,
        "expected_stdout": "hi\n",
        "dialect": "objfpc",
        "task_type": "write",
        "class": "compiled-run",
        "language": "en",
        "topic": "io",
        "verify": "accepted",
        **overrides,
    }
    return RawRow("pascal-1", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), data)


def test_train_conversion_appends_the_fenced_source_instruction():
    task = _task(pascal_dialects.convert_train(_row(), _context()))
    prompt = task.context.events[0].content
    assert prompt.startswith("Write an Object Pascal program that prints hi.")
    assert "```pascal fenced block" in prompt
    assert task.tags[0] == "train"
    assert task.labels["dialect"] == "objfpc"
    assert isinstance(task.grader, ScriptGrader)


def test_valid_conversion_marks_the_task_for_evaluation():
    task = _task(pascal_dialects.convert_valid(_row(id="objfpc-00003", dialect="objfpc"), _context()))
    assert task.tags[0] == "eval"


def test_dialect_modes_match_the_compilers_the_release_validated():
    objfpc = _task(pascal_dialects.convert_train(_row(), _context()))
    fpc_delphi = _task(pascal_dialects.convert_train(_row(dialect="fpc-delphi"), _context()))
    for task, mode in ((objfpc, "objfpc"), (fpc_delphi, "delphi")):
        config = _config(task)
        assert config["mode"] == mode
        assert config["expected_stdout"] == "hi\n"


def test_unsupported_dialects_are_rejected_rather_than_graded_under_fpc():
    for dialect in ("delphi", "unleashed", "oxygene"):
        rejection = pascal_dialects.convert_train(_row(dialect=dialect), _context())
        assert isinstance(rejection, ImportRejection)
        assert rejection.reason == "dialect_compiler_unavailable"


def test_a_program_using_a_delphi_namespaced_unit_is_unsupported():
    delphi_rtl = "```pascal\nprogram P;\nuses System.SysUtils, Classes;\nbegin\nend.\n```"
    rejection = pascal_dialects.convert_train(_row(answer=delphi_rtl), _context())
    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "delphi_unit_unavailable"
    assert "System.SysUtils" in rejection.detail
    fpc_units = "```pascal\nprogram P;\nuses SysUtils, Classes;\nbegin\nend.\n```"
    assert not isinstance(pascal_dialects.convert_train(_row(answer=fpc_units), _context()), ImportRejection)


def test_source_defects_are_typed():
    assert _reason(_row(verify="pending")) == "unverified_row"
    assert _reason(_row(expected_stdout="")) == "missing_expected_stdout"
    assert _reason(_row(answer="It prints a greeting.")) == "reference_without_program"
    assert _reason(_row(dialect="fortran")) == "unknown_dialect"


def test_reference_answer_replays_the_released_program():
    task = _task(pascal_dialects.convert_train(_row(), _context()))
    reply = pascal_dialects.reference_answer(task)
    assert reply is not None
    assert "program Hello;" in reply.event.content


def test_the_two_splits_are_separate_sources_under_their_own_use():
    train, valid = pascal_dialects.sources()
    assert train.info.id == "Tankoha:pascal-dialects-sft-v1/train"
    assert valid.info.id == "Tankoha:pascal-dialects-sft-v1/valid"
    assert train.intended_use == IntendedUse.TRAIN
    assert valid.intended_use == IntendedUse.EVAL
    assert train.files and valid.files and not set(train.files) & set(valid.files)
    for source in (train, valid):
        assert source.info.license_receipt is not None
        assert source.info.license_receipt.classification is LicenseClass.PERMISSIVE
        # A model-generated receipt that names no model waits on the model record.
        with pytest.raises(ValueError, match="blocks ingest"):
            source.require_license()


def test_grade_script_writes_each_fenced_block_and_names_headerless_blocks(tmp_path: Path):
    blocks = candidate_blocks(
        "```pascal\nunit Helper;\ninterface\nimplementation\nend.\n```\n\n"
        "```pascal\nprogram Main;\nuses Helper;\nbegin\nend.\n```"
    )
    programs = write_sources(blocks, tmp_path)
    assert [path.name for path in programs] == ["Main.pas"]
    assert (tmp_path / "Helper.pas").read_text().startswith("unit Helper;")
    unnamed = write_sources(["begin\nend."], tmp_path)
    assert [path.name for path in unnamed] == ["candidate0.pas"]
    assert (tmp_path / "candidate0.pas").read_text().startswith("program candidate0;")
    assert normalized("hi\r\nthere\n\n") == "hi\nthere"


def _config(task) -> dict:
    resources = {resource.path: resource for resource in task.resources.verifier}
    return json.loads(resource_bytes(resources["config.json"]))


def _reason(row: RawRow) -> str:
    rejection = pascal_dialects.convert_train(row, _context())
    assert isinstance(rejection, ImportRejection)
    return rejection.reason
