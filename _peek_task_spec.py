#!/usr/bin/env python3
"""Print the stored answer_format block of the first rows of a published TaskSpec cohort."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
from rigging.filesystem.transfer import copy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet-uri", required=True)
    parser.add_argument("--rows", type=int, default=3)
    parser.add_argument("--field", default="task_spec")
    args = parser.parse_args()

    local = Path(tempfile.mkdtemp()) / "tasks.parquet"
    copy(args.parquet_uri, str(local))
    table = pq.read_table(local, columns=[args.field]).slice(0, args.rows)
    for i, raw in enumerate(table.column(args.field).to_pylist()):
        spec = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
        print(f"=== row {i} task id {spec.get('id')}", flush=True)
        print(json.dumps({k: spec.get(k) for k in ("answer_type", "answer_format", "grader", "final_tools")}, indent=2)[:4000], flush=True)
        messages = (spec.get("input") or {}).get("messages") or []
        print("turns:", len(messages), flush=True)
        for message in messages[:4]:
            print("  role:", message.get("role"), "| keys:", sorted(message), flush=True)


if __name__ == "__main__":
    main()
