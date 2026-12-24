#!/usr/bin/env python3
"""Score one edited Office document with the pinned OfficeRL OOXML rule engine."""

import json
import sys
from pathlib import Path

sys.path.insert(0, "/opt")

from officerl_rules.engine import score_app  # noqa: E402
from officerl_rules.ooxml import OpenXmlPackage  # noqa: E402

REWARD_PATH = Path("/logs/verifier/reward.txt")
WORK_DIR = Path("/workspace")
SEED_DIR = Path("/seeds")


class _RuleContext:
    """The scorer's rule context backed by the task's original seed file."""

    def __init__(self, result_path: Path, seed_file: Path | None) -> None:
        self.result_path = result_path
        self._seed_file = seed_file
        self._seed_package: OpenXmlPackage | None = None

    def find_question_file(self, name: str) -> Path | None:
        for directory in (SEED_DIR, self.result_path.parent):
            candidate = directory / name
            if candidate.exists():
                return candidate
        return None

    def seed_document(self) -> OpenXmlPackage | None:
        if self._seed_file is None or not self._seed_file.exists():
            return None
        if self._seed_package is None:
            self._seed_package = OpenXmlPackage(self._seed_file)
        return self._seed_package


def main() -> None:
    REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        meta = json.loads(Path("/tests/meta.json").read_text(encoding="utf-8"))
        rules = json.loads(Path("/tests/rules.json").read_text(encoding="utf-8"))
        target_name = meta["target_name"]
        student_file = WORK_DIR / target_name
        if not student_file.is_file():
            REWARD_PATH.write_text("0.0\n", encoding="utf-8")
            return
        seed_file = SEED_DIR / target_name
        context = _RuleContext(student_file, seed_file if seed_file.is_file() else None)
        earned = 0.0
        possible = 0.0
        for app, definition in (rules.get("rules") or {}).items():
            lines = score_app(app, definition, student_file, context)
            for line in lines:
                earned += float(getattr(line, "score", 0.0))
                possible += float(getattr(line, "full_score", 1.0))
        score = earned / possible if possible > 0 else 0.0
    except Exception as error:  # noqa: BLE001 - a malformed submission or document scores zero
        print(f"OfficeRL grade error: {error}", file=sys.stderr)
        score = 0.0
    REWARD_PATH.write_text(f"{score:.6f}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
