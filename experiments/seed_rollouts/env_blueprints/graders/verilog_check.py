# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score a SystemVerilog testbench on a reference DUT and its supplied mutants."""

import gzip
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

TESTBENCH = Path("/workspace/testbench.sv")
CASE = Path("/tests/case.json.gz")
SIMULATOR_USER = 65534
FAILURE_LINE = re.compile(r"(?mi)^\s*(?:FAIL(?:ED|URE)?\b|ERROR\b|FATAL\b)")


def simulate(root: Path, dut: str, testbench: str, entrypoint: str) -> str:
    """Compile and simulate one variant under the unprivileged sandbox user."""
    with tempfile.TemporaryDirectory(dir=root) as path:
        workdir = Path(path)
        os.chown(workdir, SIMULATOR_USER, SIMULATOR_USER)
        (workdir / "dut.sv").write_text(dut)
        (workdir / "testbench.sv").write_text(testbench)
        compile_result = subprocess.run(
            ["iverilog", "-g2012", "-s", entrypoint, "-o", "sim.vvp", "dut.sv", "testbench.sv"],
            cwd=workdir,
            user=SIMULATOR_USER,
            group=SIMULATOR_USER,
            extra_groups=(),
            capture_output=True,
        )
        if compile_result.returncode != 0:
            return "compile_error"
        with tempfile.TemporaryFile() as output:
            result = subprocess.run(
                ["vvp", "sim.vvp"],
                cwd=workdir,
                user=SIMULATOR_USER,
                group=SIMULATOR_USER,
                extra_groups=(),
                stdout=output,
                stderr=subprocess.STDOUT,
            )
            output.seek(0)
            failed = result.returncode != 0 or FAILURE_LINE.search(output.read(1 << 20).decode(errors="replace"))
            return "reject" if failed else "pass"


def main() -> None:
    if not TESTBENCH.is_file():
        print(json.dumps({"reason": "missing_testbench"}))
        print(0.0)
        return
    CASE.parent.chmod(0o700)
    with gzip.open(CASE, "rt") as handle:
        case = json.load(handle)
    candidate = TESTBENCH.read_text()
    with tempfile.TemporaryDirectory(prefix="testbench-") as scratch:
        root = Path(scratch)
        root.chmod(0o711)
        golden = simulate(root, case["golden"], candidate, case["instance"])
        if golden != "pass":
            print(json.dumps({"golden": golden}))
            print(0.0)
            return
        outcomes = [simulate(root, mutant, candidate, case["instance"]) for mutant in case["mutations"]]
    rejected = outcomes.count("reject")
    print(
        json.dumps(
            {
                "golden": golden,
                "mutants": len(outcomes),
                "rejected": rejected,
                "compile_errors": outcomes.count("compile_error"),
            }
        )
    )
    print(rejected / len(outcomes))


if __name__ == "__main__":
    main()
