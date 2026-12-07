# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The codenet case-generation engine: shape-preserving mutations through the oracle."""

import base64
import hashlib
import json
import random
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rigging.filesystem.storage_path import StoragePath

import experiments.post_training.task_curation.codenet_case_generation as generation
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


def test_run_oracle_caps_a_pathological_allocation_instead_of_ooming_the_pod():
    if sys.platform != "linux":
        pytest.skip("RLIMIT_AS enforcement is Linux-only; the cap applies in-region")
    hog = "n = int(input())\nx = [0] * (n * 1000)\nprint(len(x))\n"
    assert run_oracle(hog, "1000000\n", 10.0) is None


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


def test_main_streams_a_shard_manifest_end_to_end(tmp_path, monkeypatch):
    """The CLI path itself: main() writes the chunked JSONL manifest and the header."""
    program = "print(sum(map(int, input().split(' '))))\n"
    oracle_line = f"printf '%s' '{base64.b64encode(program.encode()).decode()}' | base64 -d > solution.py"
    spec_resources = {
        "resources": {
            "oracle": [
                {
                    "path": "solution/solve.sh",
                    "source": {"content_base64": base64.b64encode(oracle_line.encode()).decode()},
                }
            ],
            "verifier": [
                {"path": "tests/inputs/input_0.txt", "source": {"content_base64": base64.b64encode(b"2 3\n").decode()}},
                {"path": "tests/outputs/output_0.txt", "source": {"content_base64": base64.b64encode(b"5\n").decode()}},
            ],
        }
    }
    task_spec = json.dumps({"id": "row-0", **spec_resources})
    path = tmp_path / "tasks.parquet"
    pq.write_table(pa.table({"path": ["row-0"], "task_spec": [task_spec], "task_sha256": ["0" * 64]}), path)

    outputs = tmp_path / "out"
    monkeypatch.setattr(generation, "release_row_count", lambda _path: 1)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *_args, **_kwargs: str(path))
    monkeypatch.setattr(
        generation,
        "read_release_rows",
        lambda _repo, _rev, indices=None: (
            pq.read_table(path).take(indices).to_pylist() if indices is not None else pq.read_table(path).to_pylist()
        ),
    )
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps(["row-0"]))
    monkeypatch.setattr(
        "sys.argv",
        [
            "codenet_case_generation",
            "--source-id",
            "fixture",
            "--release-repo",
            "fixture/repo",
            "--revision",
            "0" * 40,
            "--shard-index",
            "0",
            "--shard-count",
            "1",
            "--row-budget",
            "120",
            "--only-paths",
            str(selection),
            "--output",
            str(outputs / "shard-0.json"),
        ],
    )
    generation.main()
    chunk = StoragePath(str(outputs / "shard-0.json.chunk-0000.jsonl")).read_bytes().decode().splitlines()
    record = json.loads(chunk[0])
    assert record["path"] == "row-0" and len(record["cases"]) >= 1
    assert record["cases"][0]["input_sha256"] == hashlib.sha256(record["inputs"][0].encode()).hexdigest()
    assert record["cases"][0]["output_sha256"] == hashlib.sha256(record["outputs"][0].encode()).hexdigest()
    # The generated case is the oracle's own arithmetic on the mutated input.
    stdin = record["inputs"][0]
    assert record["outputs"][0] == f"{sum(int(part) for part in stdin.split())}\n"
    header = json.loads(StoragePath(str(outputs / "shard-0.json.header.json")).read_bytes())
    assert header["generated_rows"] == 1 and header["ungeneratable_rows"] == 0 and header["chunks"] == 1


@pytest.mark.data_integration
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
