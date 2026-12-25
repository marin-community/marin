# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recalculate an edited spreadsheet and score the answer ranges against the target workbook."""

import json
import math
import subprocess
from collections.abc import Iterator
from pathlib import Path

import openpyxl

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
    recalc_dir = Path("/tmp/recalc")
    recalc_dir.mkdir(exist_ok=True)
    subprocess.run(
        ["soffice", "--headless", "--convert-to", "xlsx", "--outdir", str(recalc_dir), str(workbook)],
        capture_output=True,
        check=False,
    )
    evaluated = recalc_dir / workbook.name
    if not evaluated.exists():
        raise RuntimeError("LibreOffice recalculation produced no workbook")
    return evaluated


def _cells(sheet, cell_range: str) -> tuple[tuple, ...]:
    cells = sheet[cell_range]
    if not isinstance(cells, tuple):
        return ((cells,),)
    if cells and not isinstance(cells[0], tuple):
        return (cells,)
    return cells


def _answer_positions(answer_position: str, target_book) -> Iterator[tuple[str, str]]:
    for position in (part.strip() for part in answer_position.split(",") if part.strip()):
        if "!" in position:
            sheet, cell_range = position.split("!", 1)
            yield sheet.strip("'\""), cell_range
        else:
            yield target_book.sheetnames[0], position


def _score(student_book, target_book, answer_position: str) -> float:
    total = 0
    matched = 0
    for sheet, cell_range in _answer_positions(answer_position, target_book):
        if sheet not in target_book.sheetnames or sheet not in student_book.sheetnames:
            total += 1
            continue
        for row in _cells(target_book[sheet], cell_range):
            for cell in row:
                total += 1
                student_value = _normalize(student_book[sheet][cell.coordinate].value)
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
    if not WORK_BOOK.is_file():
        REWARD_PATH.write_text("0.0\n", encoding="utf-8")
        return
    meta = json.loads(Path("/tests/meta.json").read_text(encoding="utf-8"))
    evaluated = _recalculate(WORK_BOOK)
    student_book = openpyxl.load_workbook(evaluated, data_only=True)
    target_book = openpyxl.load_workbook(TARGET_BOOK, data_only=True)
    score = _score(student_book, target_book, str(meta.get("answer_position") or ""))
    REWARD_PATH.write_text(f"{score:.6f}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
