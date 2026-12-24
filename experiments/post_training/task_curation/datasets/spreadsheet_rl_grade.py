# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recalculate an edited spreadsheet and score the answer ranges against the target workbook."""

import json
import math
import subprocess
import sys
from pathlib import Path

import openpyxl

REWARD_PATH = Path("/logs/verifier/reward.txt")
WORK_BOOK = Path("/workspace/data.xlsx")
TARGET_BOOK = Path("/tests/target.xlsx")


def _normalize(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, float):
        return round(value, 4)
    return str(value).strip()


def main() -> None:
    REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not WORK_BOOK.is_file():
        REWARD_PATH.write_text("0.0\n", encoding="utf-8")
        return
    meta = json.loads(Path("/tests/meta.json").read_text(encoding="utf-8"))
    recalc_dir = Path("/tmp/recalc")
    recalc_dir.mkdir(exist_ok=True)
    subprocess.run(
        ["soffice", "--headless", "--convert-to", "xlsx", "--outdir", str(recalc_dir), str(WORK_BOOK)],
        capture_output=True,
        check=False,
    )
    evaluated = recalc_dir / WORK_BOOK.name
    if not evaluated.exists():
        evaluated = WORK_BOOK
    student_book = openpyxl.load_workbook(evaluated, data_only=True)
    target_book = openpyxl.load_workbook(TARGET_BOOK, data_only=True)
    positions = [part.strip() for part in (meta.get("answer_position") or "").split(",") if part.strip()]
    total = 0
    matched = 0
    for position in positions:
        if "!" in position:
            sheet, cell_range = position.split("!", 1)
            sheet = sheet.strip("'\"")
        else:
            sheet, cell_range = target_book.sheetnames[0], position
        if sheet not in target_book.sheetnames or sheet not in student_book.sheetnames:
            total += 1
            continue
        target_cells = target_book[sheet][cell_range]
        if not isinstance(target_cells, tuple):
            target_cells = ((target_cells,),)
        elif target_cells and not isinstance(target_cells[0], tuple):
            target_cells = (target_cells,)
        for row in target_cells:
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
    score = matched / total if total > 0 else 0.0
    REWARD_PATH.write_text(f"{score:.6f}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
