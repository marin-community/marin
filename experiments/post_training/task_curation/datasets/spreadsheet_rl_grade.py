# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recalculate an edited spreadsheet and score the answer ranges against the target workbook."""

import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import openpyxl
from spreadsheet_rl_positions import SPREADSHEET_ERROR_VALUES, parse_answer_positions, resolve_sheet_name

REWARD_PATH = Path("/logs/verifier/reward.txt")
WORK_BOOK = Path("/workspace/data.xlsx")
TARGET_BOOK = Path("/tests/target.xlsx")


def _normalize(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).strip()
    if isinstance(value, (int, float)):
        return round(float(value), 4)
    return str(value).strip()


def _recalculate(workbook: Path) -> Path:
    recalc_dir = Path(tempfile.mkdtemp(prefix="spreadsheet-recalc-"))
    profile_dir = Path(tempfile.mkdtemp(prefix="spreadsheet-lo-profile-"))
    try:
        subprocess.run(
            [
                "soffice",
                f"-env:UserInstallation=file://{profile_dir}",
                "--headless",
                "--convert-to",
                "xlsx",
                "--outdir",
                str(recalc_dir),
                str(workbook),
            ],
            capture_output=True,
            check=False,
        )
        evaluated = recalc_dir / workbook.name
        if not evaluated.exists():
            raise RuntimeError("LibreOffice recalculation produced no workbook")
        return evaluated
    finally:
        shutil.rmtree(profile_dir, ignore_errors=True)


def _cells(sheet, cell_range: str) -> tuple[tuple, ...]:
    cells = sheet[cell_range]
    if not isinstance(cells, tuple):
        return ((cells,),)
    if cells and not isinstance(cells[0], tuple):
        return (cells,)
    return cells


def _meta_positions(meta: dict, target_book) -> list[tuple[str, str]]:
    entries = meta.get("positions")
    if (
        isinstance(entries, list)
        and entries
        and all(
            isinstance(entry, dict) and isinstance(entry.get("sheet"), str) and isinstance(entry.get("range"), str)
            for entry in entries
        )
    ):
        return [(resolve_sheet_name(entry["sheet"], target_book.sheetnames), entry["range"]) for entry in entries]
    return parse_answer_positions(str(meta.get("answer_position") or ""), target_book.sheetnames)


def _target_needs_recalculation(target_book, formula_book, positions: list[tuple[str, str]]) -> bool:
    for sheet, cell_range in positions:
        if sheet not in target_book.sheetnames or sheet not in formula_book.sheetnames:
            continue
        cached_rows = _cells(target_book[sheet], cell_range)
        for row in cached_rows:
            for cell in row:
                cached = cell.value
                formula_value = formula_book[sheet][cell.coordinate].value
                if isinstance(cached, str) and cached.strip() in SPREADSHEET_ERROR_VALUES:
                    return True
                if isinstance(formula_value, str) and formula_value.startswith("="):
                    return True
    return False


def _score(student_book, target_book, positions: list[tuple[str, str]]) -> float:
    total = 0
    matched = 0
    for sheet, cell_range in positions:
        student_sheet = resolve_sheet_name(sheet, student_book.sheetnames, fallback_single=False)
        if sheet not in target_book.sheetnames or student_sheet not in student_book.sheetnames:
            total += 1
            continue
        target_rows = _cells(target_book[sheet], cell_range)
        for row in target_rows:
            for cell in row:
                total += 1
                student_value = _normalize(student_book[student_sheet][cell.coordinate].value)
                target_value = _normalize(cell.value)
                if student_value == target_value:
                    matched += 1
                elif (
                    isinstance(student_value, (int, float))
                    and isinstance(target_value, (int, float))
                    and math.isclose(student_value, target_value, rel_tol=1e-3, abs_tol=1e-3)
                ):
                    matched += 1
    return matched / total if total > 0 else 0.0


def main() -> None:
    REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not WORK_BOOK.is_file():
            REWARD_PATH.write_text("0.0\n", encoding="utf-8")
            return
        meta = json.loads(Path("/tests/meta.json").read_text(encoding="utf-8"))
        target_cached = openpyxl.load_workbook(TARGET_BOOK, data_only=True)
        positions = _meta_positions(meta, target_cached)
        target_formulas = openpyxl.load_workbook(TARGET_BOOK, data_only=False)
        if _target_needs_recalculation(target_cached, target_formulas, positions):
            evaluated_target = _recalculate(TARGET_BOOK)
            target_book = openpyxl.load_workbook(evaluated_target, data_only=True)
        else:
            target_book = target_cached
        evaluated = _recalculate(WORK_BOOK)
        student_book = openpyxl.load_workbook(evaluated, data_only=True)
        score = _score(student_book, target_book, positions)
        REWARD_PATH.write_text(f"{score:.6f}\n", encoding="utf-8")
    except Exception as error:
        print(f"grade failed: {type(error).__name__}: {error}", file=sys.stderr)
        REWARD_PATH.write_text("0.0\n", encoding="utf-8")


if __name__ == "__main__":
    main()
