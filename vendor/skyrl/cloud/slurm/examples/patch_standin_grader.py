"""Patch the grader settings of a Snowball-format ``train.parquet`` so Reasoning Gym grading survives hundreds of simultaneous grades.

    python patch_standin_grader.py SRC_DIR DST_DIR

Each Reasoning Gym task grades in a bubblewrap sandbox that imports numpy. The sandbox starts from a clean environment, so numpy's BLAS
library starts one thread per core (64 on a GB200 node) in every grader. With a few hundred graders at once, the per-user process limit
runs out, thread creation fails and graders exit with code 130 or crash the rollout worker. This sets the BLAS thread variables to 1 in
the ``env`` of every script grader and raises the grader command limit to ``--timeout`` seconds (default 300), which grading needs when
the node is also running vLLM and training. Everything else in the rows is left as it is; task ids do not change.
"""

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def patch_rows(rows: list[dict], timeout: float) -> int:
    patched = 0
    for row in rows:
        spec = json.loads(row["task_spec"])
        grader = spec.get("grader")
        if isinstance(grader, dict) and grader.get("kind") == "script":
            grader["env"] = {**grader.get("env", {}), **{name: "1" for name in THREAD_VARIABLES}}
            grader["timeout"] = timeout
            patched += 1
        row["task_spec"] = json.dumps(spec, separators=(",", ":"), ensure_ascii=False)
    return patched


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="directory holding train.parquet")
    parser.add_argument("destination", type=Path, help="directory to write the patched train.parquet to")
    parser.add_argument("--timeout", type=float, default=300.0, help="grader command limit in seconds")
    args = parser.parse_args()
    table = pq.read_table(args.source / "train.parquet")
    rows = table.to_pylist()
    patched = patch_rows(rows, args.timeout)
    args.destination.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), args.destination / "train.parquet")
    print(f"patched {patched} of {len(rows)} rows -> {args.destination / 'train.parquet'}")


if __name__ == "__main__":
    main()
