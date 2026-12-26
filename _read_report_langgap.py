#!/usr/bin/env python3
"""Print the runtime_check control report for the SWE-smith sources."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import fsspec

GO = "s3://marin-us-east-02a/marin/scratch/atlas-manager/lang-gap/storage/runtime/swe-bench-swe-smith-go-train/0e6a3043-f813-48c1-b682-c9d208401e27.json"


def fetch(uri: str) -> dict:
    fs, path = fsspec.core.url_to_fs(uri)
    dest = Path(tempfile.mkdtemp()) / "report.json"
    with fs.open(path, "rb") as src, dest.open("wb") as dst:
        dst.write(src.read())
    return json.loads(dest.read_text())


def main() -> None:
    report = fetch(GO)
    controls = report["controls"]
    print("summary:", json.dumps({k: v for k, v in controls.items() if k != "failures"}, sort_keys=True), flush=True)
    oracle = [f for f in controls["failures"] if f["control_kind"] == "oracle"]
    setup = [f for f in controls["failures"] if "Task machine setup" in f.get("stderr", "")]
    print(f"failures={len(controls['failures'])} oracle={len(oracle)} setup={len(setup)}", flush=True)
    for record in oracle[:2]:
        print(f"--- task {record['task_id']} exit={record['exit_code']}", flush=True)
        print(record.get("stderr", "")[:1500], flush=True)
        print("traceback:", record.get("traceback", "")[:600], flush=True)


if __name__ == "__main__":
    main()
