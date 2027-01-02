# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Workbook-side Spreadsheet-RL metadata repairs used by the converter.

The grader can parse malformed positions and compare case-folded sheet names at
grading time, but some upstream rows also point their answer ranges at cells
that are blank in ``target.xlsx`` while the workbook's real expected answers
live in different cells, contain spreadsheet error values, or contain formulas
whose cached values were never saved.  This module inspects the pinned
workbooks (with stdlib xlsx parsing so the converter needs no openpyxl) and
returns canonical positions or a typed source defect when the target workbook
has no recoverable expected values.
"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass

from experiments.post_training.task_curation.datasets.spreadsheet_rl_positions import (
    MAIN_NS,
    SPREADSHEET_ERROR_VALUES,
    column_index,
    expand_range,
    format_positions,
    iter_merged_positions,
    parse_answer_positions,
    parse_position,
    split_positions,
)


@dataclass(frozen=True)
class CellState:
    has_formula: bool
    formula: str | None
    value: str | None


@dataclass(frozen=True)
class WorkbookRepair:
    answer_position: str
    positions: tuple[tuple[str, str], ...]
    raw_sheet: str
    raw_range: str
    refreshed_target: bool
    source_defect: str | None = None
    source_defect_detail: str | None = None
    error_cells: tuple[str, ...] = ()


def _sheet_paths(archive: zipfile.ZipFile) -> list[tuple[str, str]]:
    names = set(archive.namelist())
    rels: dict[str, str] = {}
    if "xl/_rels/workbook.xml.rels" in names:
        root = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        for rel in root:
            rels[rel.attrib["Id"]] = rel.attrib["Target"]
    workbook = ET.fromstring(archive.read("xl/workbook.xml"))
    paths: list[tuple[str, str]] = []
    for sheet in workbook.findall(".//m:sheets/m:sheet", MAIN_NS):
        rid = next(value for key, value in sheet.attrib.items() if key.endswith("}id"))
        target = rels.get(rid, "")
        clean = target.lstrip("/")
        path = clean if clean.startswith("xl/") else f"xl/{clean}"
        paths.append((sheet.attrib["name"], path))
    return paths


def _compact_formula(text: str) -> str:
    output: list[str] = []
    quote: str | None = None
    for character in text:
        if quote is not None:
            output.append(character)
            if character == quote:
                quote = None
            continue
        if character in ("'", '"'):
            quote = character
            output.append(character)
        elif not character.isspace():
            output.append(character)
    return "".join(output)


def read_workbook_cells(data: bytes) -> dict[str, dict[str, CellState]]:
    """Read each sheet's formulas and cached values from xlsx bytes."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = set(archive.namelist())
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in root.findall("m:si", MAIN_NS):
                shared.append("".join(text.text or "" for text in item.findall(".//m:t", MAIN_NS)))
        sheets: dict[str, dict[str, CellState]] = {}
        for sheet_name, path in _sheet_paths(archive):
            sheet_root = ET.fromstring(archive.read(path))
            cells: dict[str, CellState] = {}
            for cell in sheet_root.findall(".//m:sheetData/m:row/m:c", MAIN_NS):
                coord = cell.attrib.get("r")
                if not coord:
                    continue
                cell_type = cell.attrib.get("t")
                formula_element = cell.find("m:f", MAIN_NS)
                value_element = cell.find("m:v", MAIN_NS)
                inline_element = cell.find("m:is", MAIN_NS)
                raw = value_element.text if value_element is not None else None
                if cell_type == "s" and raw is not None:
                    try:
                        raw = shared[int(raw)]
                    except Exception:
                        pass
                if inline_element is not None:
                    raw = "".join(text.text or "" for text in inline_element.findall(".//m:t", MAIN_NS))
                cells[coord] = CellState(
                    has_formula=formula_element is not None,
                    formula=formula_element.text if formula_element is not None else None,
                    value=raw,
                )
            sheets[sheet_name] = cells
        return sheets


def _normalized_value(value: str | None) -> str:
    return "" if value is None else str(value)


def _formula_signature(cell: CellState) -> str | None:
    if not cell.has_formula:
        return None
    if cell.formula is None:
        return "<shared>"
    return _compact_formula(cell.formula)


def cells_differ(target: CellState | None, source: CellState | None) -> bool:
    """Whether a cell's structural expected content differs from the input cell.

    Cached values of cells with the same formula are ignored because the grader
    recalculates both workbooks with LibreOffice.  A formula added where the
    input already carries the same literal value is also ignored.
    """
    target_cell = target or CellState(False, None, None)
    source_cell = source or CellState(False, None, None)
    target_formula = _formula_signature(target_cell)
    source_formula = _formula_signature(source_cell)
    if target_formula is not None and source_formula is not None:
        if target_formula == "<shared>" or source_formula == "<shared>":
            return False
        return target_formula != source_formula
    if target_formula is not None:
        if target_cell.value is not None and _normalized_value(target_cell.value) == _normalized_value(
            source_cell.value
        ):
            return False
        return True
    if source_formula is not None:
        if (
            _normalized_value(target_cell.value) == _normalized_value(source_cell.value)
            and target_cell.value is not None
        ):
            return False
        return target_cell.has_formula or target_cell.value is not None
    return _normalized_value(target_cell.value) != _normalized_value(source_cell.value)


def _has_cached_value_in_range(cells: dict[str, dict[str, CellState]], positions: Sequence[tuple[str, str]]) -> bool:
    for sheet, cell_range in positions:
        sheet_cells = cells.get(sheet)
        if sheet_cells is None:
            continue
        for coord in expand_range(cell_range):
            cell = sheet_cells.get(coord)
            if cell is not None and cell.value not in (None, ""):
                return True
    return False


def _error_cells_in_range(
    cells: dict[str, dict[str, CellState]], positions: Sequence[tuple[str, str]]
) -> tuple[str, ...]:
    errors: list[str] = []
    for sheet, cell_range in positions:
        sheet_cells = cells.get(sheet)
        if sheet_cells is None:
            continue
        for coord in expand_range(cell_range):
            cell = sheet_cells.get(coord)
            if cell is not None and cell.value is not None and str(cell.value).strip() in SPREADSHEET_ERROR_VALUES:
                errors.append(f"{sheet}!{coord}={cell.value}")
    return tuple(errors)


def _changed_cells(
    target_workbook: dict[str, dict[str, CellState]],
    input_workbook: dict[str, dict[str, CellState]],
    sheets: Sequence[str],
) -> dict[tuple[str, int, int], None]:
    changed: dict[tuple[str, int, int], None] = {}
    for sheet in sheets:
        target_cells = target_workbook.get(sheet, {})
        input_cells = input_workbook.get(sheet, {})
        for coord in set(target_cells) | set(input_cells):
            if cells_differ(target_cells.get(coord), input_cells.get(coord)):
                match = re.fullmatch(r"([A-Z]+)(\d+)", coord.upper())
                if match is None:
                    continue
                changed[(sheet, column_index(match.group(1)), int(match.group(2)))] = None
    return changed


def repair_workbook_metadata(
    raw_answer_position: str,
    input_bytes: bytes,
    target_bytes: bytes,
    *,
    allow_empty_target_drop: bool = True,
) -> WorkbookRepair:
    """Canonicalize and, when needed, recover the answer positions from workbooks."""
    target_workbook = read_workbook_cells(target_bytes)
    sheet_names = tuple(target_workbook)
    tokens = split_positions(raw_answer_position)
    default_sheet = sheet_names[0] if sheet_names else ""
    raw_first_sheet, raw_first_range = parse_position(tokens[0], default_sheet) if tokens else ("", "")
    positions = parse_answer_positions(raw_answer_position, sheet_names)
    canonical = format_positions(positions)
    if not positions:
        return WorkbookRepair(canonical, tuple(positions), raw_first_sheet, raw_first_range, False)
    has_cached = _has_cached_value_in_range(target_workbook, positions)
    error_cells = _error_cells_in_range(target_workbook, positions)
    refreshed_target = not has_cached
    result_positions = list(positions)
    if not has_cached:
        input_workbook = read_workbook_cells(input_bytes)
        declared_sheets = tuple(dict.fromkeys(sheet for sheet, _ in positions))
        changed = _changed_cells(target_workbook, input_workbook, declared_sheets)
        if changed:
            result_positions = iter_merged_positions(changed)
            canonical = format_positions(result_positions)
        else:
            target_has_formula = any(
                (target_workbook.get(sheet, {}).get(coord) or CellState(False, None, None)).has_formula
                for sheet, cell_range in positions
                for coord in expand_range(cell_range)
            )
            raw_sheet_existed = raw_first_sheet in sheet_names
            if allow_empty_target_drop and raw_sheet_existed and not target_has_formula:
                return WorkbookRepair(
                    canonical,
                    tuple(positions),
                    raw_first_sheet,
                    raw_first_range,
                    refreshed_target,
                    source_defect="target_workbook_missing_expected_values",
                    source_defect_detail=raw_answer_position,
                    error_cells=error_cells,
                )
    return WorkbookRepair(
        canonical,
        tuple(result_positions),
        raw_first_sheet,
        raw_first_range,
        refreshed_target,
        error_cells=error_cells,
    )
