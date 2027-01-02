# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import io
import json
import zipfile
from xml.sax.saxutils import escape

from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import ArtifactKind, FileReward, GraderMachine, ScriptGrader, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.spreadsheet_rl import convert, sources
from experiments.post_training.task_curation.datasets.spreadsheet_rl_positions import (
    parse_answer_positions,
    resolve_sheet_name,
)
from experiments.post_training.task_curation.datasets.spreadsheet_rl_repairs import repair_workbook_metadata

MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def _xlsx(sheets: dict[str, dict[str, tuple[str | None, object]]]) -> bytes:
    """Build a minimal xlsx workbook with optional formula/string cells."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{MAIN_NS}" xmlns:r="{REL_NS}"><sheets>'
            + "".join(
                f'<sheet name="{escape(name)}" sheetId="{index}" r:id="rId{index}"/>'
                for index, name in enumerate(sheets, 1)
            )
            + "</sheets></workbook>",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            f'<Relationships xmlns="{PKG_REL_NS}">'
            + "".join(
                f'<Relationship Id="rId{index}" Type="worksheet" Target="worksheets/sheet{index}.xml"/>'
                for index in range(1, len(sheets) + 1)
            )
            + "</Relationships>",
        )
        for index, cells in enumerate(sheets.values(), 1):
            rows: dict[int, list[str]] = {}
            for coord, (formula, value) in cells.items():
                letters = "".join(ch for ch in coord if ch.isalpha())
                row_number = int("".join(ch for ch in coord if ch.isdigit()))
                inner = ""
                if formula is not None:
                    inner += f"<f>{escape(formula)}</f>"
                if isinstance(value, str):
                    if formula is None:
                        inner += f"<is><t>{escape(value)}</t></is>"
                    else:
                        inner += f"<v>{escape(value)}</v>"
                elif value is not None:
                    inner += f"<v>{value}</v>"
                cell_type = ' t="inlineStr"' if isinstance(value, str) and formula is None else ""
                rows.setdefault(row_number, []).append(f'<c r="{letters}{row_number}"{cell_type}>{inner}</c>')
            sheet_xml = (
                f'<worksheet xmlns="{MAIN_NS}"><sheetData>'
                + "".join(f'<row r="{row}">' + "".join(rows[row]) + "</row>" for row in sorted(rows))
                + "</sheetData></worksheet>"
            )
            archive.writestr(f"xl/worksheets/sheet{index}.xml", sheet_xml)
    return buffer.getvalue()


def _archive(
    tmp_path,
    task_id: str,
    *,
    input_bytes=b"input-book",
    target_bytes=b"target-book",
):
    directory = tmp_path / "spreadsheets"
    directory.mkdir(exist_ok=True)
    archive_path = directory / "spreadsheets.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(f"{task_id}/input.xlsx", input_bytes)
        archive.writestr(f"{task_id}/target.xlsx", target_bytes)
    return ConversionContext(inputs={"spreadsheets": StoragePath(str(directory))}, grader_environment=None)


def _row(
    task_id: str = "excelforum/excel-general/task-job-1",
    *,
    split: str = "train",
    answer_position: str = "Entries'!J2:J41,Summary'!B3:E12",
    prompt: list[dict[str, str]] | None = None,
    locator: str = "0",
) -> RawRow:
    data = {
        "prompt": (
            prompt
            or [
                {"role": "system", "content": "Edit the workbook."},
                {"role": "user", "content": "Fill J2:J41 with decimal hours."},
            ]
        ),
        "extra_info": {"id": task_id, "answer_position": answer_position, "split": split},
    }
    return RawRow("row-1", Source(dataset="fixture", revision="pin", row=locator, importer_revision="1"), data)


def test_conversion_stages_workbooks_and_preserves_messages(tmp_path):
    target_book = _xlsx({"Entries": {}, "Summary": {}})
    context = _archive(tmp_path, "excelforum/excel-general/task-job-1", target_bytes=target_book)
    task = convert(_row(), context)
    assert isinstance(task, TaskSpec)
    assert [(event.role, event.content) for event in task.context.events] == [
        ("system", "Edit the workbook."),
        ("user", "Fill J2:J41 with decimal hours."),
    ]
    assert task.output_paths == ("/workspace/data.xlsx",)
    worker = {item.path: resource_bytes(item) for item in task.resources.worker}
    assert worker == {"setup_files/seeds/data.xlsx": b"input-book"}
    verifier = {item.path: resource_bytes(item) for item in task.resources.verifier}
    assert set(verifier) == {"grade.py", "spreadsheet_rl_positions.py", "target.xlsx", "meta.json"}
    assert verifier["target.xlsx"] == target_book
    meta = json.loads(verifier["meta.json"])
    assert meta["answer_position"] == "'Entries'!J2:J41,'Summary'!B3:E12"
    assert meta["positions"] == [
        {"sheet": "Entries", "range": "J2:J41"},
        {"sheet": "Summary", "range": "B3:E12"},
    ]
    assert isinstance(task.grader, ScriptGrader)
    assert isinstance(task.grader.placement, GraderMachine)
    assert isinstance(task.grader.reward, FileReward)
    assert [(a.source, a.target, a.kind) for a in task.grader.placement.artifacts] == [
        ("/workspace/data.xlsx", "/workspace/data.xlsx", ArtifactKind.FILE)
    ]


def test_missing_archive_entry_and_non_train_split_are_rejected(tmp_path):
    context = _archive(tmp_path, "excelforum/excel-general/task-job-1", target_bytes=_xlsx({"Entries": {}}))
    missing = convert(_row("missing/task"), context)
    assert isinstance(missing, ImportRejection) and missing.reason == "missing_spreadsheet_row"
    non_train = convert(_row(split="test"), context)
    assert isinstance(non_train, ImportRejection) and non_train.reason == "non_train_split"


def test_duplicate_task_locator_is_a_typed_source_defect(tmp_path):
    context = _archive(tmp_path, "spreadsheetbench_2/Debugging/04_07", target_bytes=_xlsx({"Step1": {}}))
    row = _row(
        "spreadsheetbench_2/Debugging/04_07",
        answer_position="'step1'!D1:G639",
        locator="test_2_qwen3_coder.parquet:14",
    )
    rejected = convert(row, context)
    assert isinstance(rejected, ImportRejection)
    assert rejected.reason == "duplicate_task_spec"


def test_answer_positions_handle_quoted_commas_and_malformed_quotes():
    assert parse_answer_positions("'PP&E, Debt, NWC'!B2:L91", ["PP&E, Debt, NWC"]) == [("PP&E, Debt, NWC", "B2:L91")]
    assert parse_answer_positions("'RAWDATA!'A1:P6,'OUTPUT!'A1:P6'", ["RAWDATA", "OUTPUT"]) == [
        ("RAWDATA", "A1:P6"),
        ("OUTPUT", "A1:P6"),
    ]
    assert parse_answer_positions("'Calculation!'C11:I490'", ["Calculation"]) == [("Calculation", "C11:I490")]
    assert parse_answer_positions("'Received'!'Received!A1:G16'", ["Original", "Received"]) == [("Received", "A1:G16")]
    assert parse_answer_positions("'Orders!A1:H788','Sigma_Data!A1:F428'", ["Orders", "Sigma_Data"]) == [
        ("Orders", "A1:H788"),
        ("Sigma_Data", "A1:F428"),
    ]
    assert parse_answer_positions("G12\uff1aJ15", ["Sample Data"]) == [("Sample Data", "G12:J15")]
    assert parse_answer_positions("'Sheet1'!BD2:308", ["Sheet1"]) == [("Sheet1", "BD2:BD308")]


def test_sheet_resolution_uses_case_whitespace_comma_prefix_and_single_sheet():
    assert resolve_sheet_name("step1", ["Original Data", "Step1", "Expected"]) == "Step1"
    assert resolve_sheet_name("Sheet 2", ["all data", "Sheet2"]) == "Sheet2"
    assert resolve_sheet_name("b2b", ["b2b, sez, de", "cdnr", "Expected"]) == "b2b, sez, de"
    assert resolve_sheet_name("Sheet1", ["Ark1"]) == "Ark1"


def test_repair_recovers_missing_cached_range_and_maps_missing_sheet():
    target_cells = {"A1": (None, "student id"), "I3": (None, 1), "I4": (None, 2), "I5": (None, 3)}
    target_book = _xlsx({"Sheet1": target_cells})
    input_book = _xlsx({"Sheet1": {"A1": (None, "student id")}})
    repair = repair_workbook_metadata("J3:J8", input_book, target_book)
    assert repair.source_defect is None
    assert repair.answer_position == "'Sheet1'!I3:I5"
    assert repair.refreshed_target
    single = repair_workbook_metadata("'Sheet1'!C2:C20", _xlsx({"Ark1": {}}), _xlsx({"Ark1": {}}))
    assert single.source_defect is None
    assert single.answer_position == "'Ark1'!C2:C20"
    blank = repair_workbook_metadata("'Sheet1'!A9:D9", _xlsx({"Sheet1": {}}), _xlsx({"Sheet1": {}}))
    assert blank.source_defect == "target_workbook_missing_expected_values"


def test_repair_row_rewrites_answer_position_and_public_prompt(tmp_path):
    task_id = "spreadsheetbench/spreadsheet/2_45181"
    target_book = _xlsx({"Sheet1": {"A1": (None, "student id"), "I3": (None, 1), "I4": (None, 2)}})
    input_book = _xlsx({"Sheet1": {"A1": (None, "student id")}})
    prompt = [
        {
            "role": "user",
            "content": (
                "Task:\nFill the days remaining.\n\n"
                "Target sheet and cell range(s) that you need to fill or update to complete the task:\n"
                "Target sheet: Sheet1\nTarget range(s): J3:J8\n\n"
                "Edit `/workspace/data.xlsx` so the target ranges (J3:J8) satisfy the request."
            ),
        }
    ]
    context = _archive(tmp_path, task_id, input_bytes=input_book, target_bytes=target_book)
    task = convert(
        _row(task_id, answer_position="J3:J8", prompt=prompt),
        context,
    )
    assert isinstance(task, TaskSpec)
    verifier = {item.path: resource_bytes(item) for item in task.resources.verifier}
    meta = json.loads(verifier["meta.json"])
    assert meta["answer_position"] == "'Sheet1'!I3:I4"
    assert meta["positions"] == [{"sheet": "Sheet1", "range": "I3:I4"}]
    content = task.context.events[0].content
    assert "Target range(s): I3:I4" in content
    assert "target ranges ('Sheet1'!I3:I4)" in content


def test_a_multi_range_repair_rewrites_every_recovered_range_in_the_prompt(tmp_path):
    """A repair that recovers disjoint ranges must not leave part of the prompt on the source ranges."""
    task_id = "spreadsheetbench/spreadsheet/2_45181"
    target_book = _xlsx(
        {
            "Sheet1": {
                "A1": (None, "student id"),
                "I3": (None, 1),
                "I4": (None, 2),
                "K7": (None, 3),
                "K8": (None, 4),
            }
        }
    )
    input_book = _xlsx({"Sheet1": {"A1": (None, "student id")}})
    prompt = [
        {
            "role": "user",
            "content": (
                "Task:\nFill the days remaining.\n\n"
                "Target sheet and cell range(s) that you need to fill or update to complete the task:\n"
                "Target sheet: Sheet2\nTarget range(s): J3:J8\n\n"
                "Edit `/workspace/data.xlsx` so the target ranges (J3:J8) satisfy the request."
            ),
        }
    ]
    context = _archive(tmp_path, task_id, input_bytes=input_book, target_bytes=target_book)
    task = convert(_row(task_id, answer_position="J3:J8", prompt=prompt), context)
    assert isinstance(task, TaskSpec)
    verifier = {item.path: resource_bytes(item) for item in task.resources.verifier}
    meta = json.loads(verifier["meta.json"])
    assert meta["positions"] == [
        {"sheet": "Sheet1", "range": "I3:I4"},
        {"sheet": "Sheet1", "range": "K7:K8"},
    ]
    content = task.context.events[0].content
    assert "Target sheet: Sheet1" in content
    assert "Target range(s): I3:I4,K7:K8" in content
    assert "target ranges ('Sheet1'!I3:I4,'Sheet1'!K7:K8)" in content


def test_error_target_cells_are_a_typed_source_defect(tmp_path):
    task_id = "spreadsheetbench/spreadsheet/1_33094"
    target_book = _xlsx({"Sheet2": {"D1": ("SUM(1,2)", "#REF!")}})
    input_book = _xlsx({"Sheet2": {}})
    context = _archive(tmp_path, task_id, input_bytes=input_book, target_bytes=target_book)
    rejected = convert(_row(task_id, answer_position="'Sheet2'!D1"), context)
    assert isinstance(rejected, ImportRejection)
    assert rejected.reason == "target_workbook_error_values"


def test_declared_source_carries_the_card_license_receipt():
    source = sources()[0]
    assert source.info.license_receipt is not None
    assert source.info.license_receipt.dataset_id == "Spreadsheet-RL/Spreadsheet-RL"
    source.require_license()
