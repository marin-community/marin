# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check an nl2bash capture and its declared workspace file effects."""

import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
PATH_PREFIX = re.compile(r"^((?:[+-]?\d+\s+|Only in |Files |Binary file )?)(?:/workspace/|\./)")


def records(text: str) -> Counter[str]:
    """Canonicalize path prefixes in output records without rewriting their payloads."""
    return Counter(PATH_PREFIX.sub(r"\1", ANSI.sub("", line)) for line in text.replace("\0", "\n").splitlines())


def matches(capture: Path, expected: str, file_sha256: dict[str, str]) -> bool:
    expected_records = records(expected)
    if not expected_records and not file_sha256:
        return False
    if not capture.is_file() or capture.is_symlink():
        return False
    if records(capture.read_bytes().decode("utf-8")) != expected_records:
        return False
    for name, expected_hash in file_sha256.items():
        path = Path(name)
        if not path.is_file() or path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            return False
    return True


def main() -> None:
    tests_dir = Path(os.environ["VERIFYIT_TESTS_DIR"])
    logs_dir = Path(os.environ["VERIFYIT_LOGS_DIR"])
    data = json.loads((tests_dir / "nl2bash_expected.json").read_text())
    capture = Path(sys.argv[1])
    try:
        reward = int(matches(capture, data["expected_output"], data["file_sha256"]))
    except (OSError, UnicodeDecodeError):
        reward = 0
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / "reward.json").write_text(json.dumps({"reward": reward}))


if __name__ == "__main__":
    main()
