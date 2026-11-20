# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A unit-test arm: run pytest on the given arguments and write the loop's result.json from its outcome.

r2253 (q0160) ran ``ARM_MODULE=pytest bash experiments/belay_loop/arm.sh cpu <tests>``: arm.sh exec'd bare pytest,
which passed (18 passed, exit 0) but writes no result.json, so the loop recorded the arm as failed. arm.sh now routes
``ARM_MODULE=pytest`` here.

    python -m experiments.belay_loop.pytest_arm experiments/belay_loop/test_tpu_layout.py -q

The arm exits with pytest's own code, and result.json is written whatever that is (metrics pytest_exit, passed,
failed, errors, skipped), with the full output in pytest.txt beside it.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

COUNTS = ("passed", "failed", "errors", "error", "skipped", "xfailed", "xpassed")


def run_dir() -> Path:
    path = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/pytest-arm"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def parse_counts(output: str) -> dict:
    """The counts in pytest's last summary line ("18 passed, 1 failed in 3.2s"); "error" folds into "errors"."""
    summary = ""
    for line in output.splitlines():
        if re.search(r"\d+ (passed|failed|errors?|skipped|xfailed|xpassed)", line) and " in " in line:
            summary = line
    counts = {k: 0 for k in ("passed", "failed", "errors", "skipped", "xfailed", "xpassed")}
    for n, word in re.findall(r"(\d+) (passed|failed|errors?|skipped|xfailed|xpassed)", summary):
        counts["errors" if word == "error" else word] += int(n)
    return counts


def result(exit_code: int, counts: dict, seconds: float, args: list[str]) -> dict:
    ok = exit_code == 0 and counts["passed"] > 0 and counts["failed"] == 0 and counts["errors"] == 0
    return {
        "metrics": {"pytest_exit": exit_code, "tests_ok": float(ok), **counts},
        "state": {},
        "cost": {"accelerator_hours": 0.0, "wall_s": round(seconds, 1)},
        "tracking_url": "",
        "pytest_args": args,
        "report": "pytest.txt",
    }


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if subprocess.run([sys.executable, "-m", "pytest", "--version"], capture_output=True).returncode != 0:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytest"], check=False)
    start = time.time()
    proc = subprocess.run([sys.executable, "-m", "pytest", *args], capture_output=True, text=True)
    output = proc.stdout + proc.stderr
    print(output[-20000:], flush=True)
    (run_dir() / "pytest.txt").write_text(output)
    out = result(proc.returncode, parse_counts(output), time.time() - start, args)
    (run_dir() / "result.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps(out, indent=1, sort_keys=True), flush=True)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
