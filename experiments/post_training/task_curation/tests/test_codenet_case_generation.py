# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The codenet case-generation engine: shape-preserving mutations through the oracle."""

import base64
import json
import random

from experiments.post_training.task_curation.codenet_case_generation import (
    generate_row,
    mutate,
    oracle_program,
    read_release_rows,
    run_oracle,
    shard_paths,
    structural_check,
)

SUM_PROGRAM = """a, b = map(int, input().split(' '))
print(a + b)
"""

RANDOM_PROGRAM = """import random
input()
print(random.randint(1, 10**9))
"""


def b64_oracle(program: str) -> str:
    payload = base64.b64encode(program.encode()).decode()
    return f"""#!/bin/bash
set -euo pipefail
APP_DIR="${{APP_DIR:-/app}}"
mkdir -p "$APP_DIR"
printf '%s' '{payload}' | base64 -d > "$APP_DIR/solution.py"
"""


def test_oracle_program_decodes_the_pinned_payload_shape():
    assert oracle_program(b64_oracle(SUM_PROGRAM)) == SUM_PROGRAM
    assert oracle_program("#!/bin/bash\nexit 0\n") is None


def test_mutate_preserves_the_declared_shape_and_freezes_count_headers():
    seed = "3\n10 20\n30 40\n50 60\n"  # first line 3 == the remaining line count
    rng = random.Random(0)
    for _ in range(50):
        candidate = mutate(seed, rng)
        assert structural_check(candidate, seed)
        lines = candidate.strip().split("\n")
        assert lines[0] == "3"
        assert len(lines) == 4 and all(len(line.split()) == 2 for line in lines[1:])


def test_structural_check_rejects_shape_breaks():
    seed = "3\n10 20\n30 40\n50 60\n"
    assert not structural_check("4\n10 20\n30 40\n50 60\n", seed)
    assert not structural_check("3\n10 20 30\n30 40\n50 60\n", seed)
    assert not structural_check("3\n10 20\n30 40\n", seed)


def test_run_oracle_gates_on_determinism_and_nonempty():
    assert run_oracle(SUM_PROGRAM, "2 3\n", 10.0) == "5\n"
    assert run_oracle(RANDOM_PROGRAM, "1\n", 10.0) is None
    assert run_oracle("import sys\nsys.exit(1)\n", "1\n", 10.0) is None


def test_generate_row_reaches_the_target_through_the_oracle():
    seeds = ["2 3\n", "10 20\n", "100 250\n"]
    result = generate_row("row-0", seeds, SUM_PROGRAM, random.Random(1))
    assert len(result.cases) >= 20
    assert result.shortfall == 0
    for stdin, stdout in result.cases:
        a, b = (int(part) for part in stdin.split())
        assert stdout == f"{a + b}\n"


def test_generate_row_records_a_shortfall_for_an_ungeneratable_task():
    result = generate_row("row-1", ["1 2\n"], RANDOM_PROGRAM, random.Random(2))
    assert result.shortfall > 0
    assert "shortfall" in (result.note or "")


def test_shard_paths_partition_without_overlap():
    all_indices = [index for shard in range(4) for index in shard_paths(10, shard, 4)]
    assert sorted(all_indices) == list(range(10))


def test_a_real_pinned_row_generates_through_its_own_oracle():
    rows = read_release_rows(
        "open-athena/task-trove-laion-exp-rpt-codenet-python-v4-36a8f53c-taskcompendium-20261112",
        "339b44af844aa0742706a9f8ab8a4d6a145f36f0",
    )
    row = rows[0]
    spec = json.loads(row["task_spec"])
    resources = spec["resources"]

    def content(items, wanted):
        for item in items:
            if item.get("path") == wanted:
                return base64.b64decode(item["source"]["content_base64"]).decode(errors="replace")
        return None

    program = oracle_program(content(resources["oracle"], "solution/solve.sh"))
    assert program is not None
    seeds = [
        content(resources["verifier"], path)
        for path in sorted(
            i["path"] for i in resources["verifier"] if str(i.get("path", "")).startswith("tests/inputs/")
        )
    ]
    seeds = [seed for seed in seeds if seed and seed.strip()]
    assert seeds
    result = generate_row(row["path"], seeds, program, random.Random(0), target=8, floor=8)
    assert not result.shortfall
    assert len(result.cases) >= len(seeds)
