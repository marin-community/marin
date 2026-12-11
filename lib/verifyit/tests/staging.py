# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage an agent's answer and a grading contract for a mode test."""

import json
from pathlib import Path


def staged_answer(workspace: Path, text: str) -> None:
    (workspace / "answer.txt").write_text(text)


def staged_contract(tests: Path, value: dict) -> None:
    (tests / "contract.json").write_text(json.dumps(value))
