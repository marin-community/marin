#!/usr/bin/env python3
"""In-region: print the registry row and stage receipt summary for one local catalog."""

from __future__ import annotations

import argparse
import json
import sqlite3
import tempfile
from pathlib import Path

import fsspec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("db_uri")
    parser.add_argument("sources", nargs="*")
    args = parser.parse_args()
    local = Path(tempfile.mkdtemp()) / "atlas.db"
    fs, path = fsspec.core.url_to_fs(args.db_uri)
    with fs.open(path, "rb") as src:
        local.write_bytes(src.read())
    with sqlite3.connect(local) as conn:
        conn.row_factory = sqlite3.Row
        for row in conn.execute(
            "select source_id,status,intended_use,final_task_count,commit_receipt_id,"
            "spec_commit_sha,spec_digest,grader_digest,exclusion_reason from atlas_v2_source_registry "
            "order by source_id"
        ):
            sid = row["source_id"]
            if args.sources and sid not in args.sources:
                continue
            print("ROW", json.dumps(dict(row), sort_keys=True, default=str), flush=True)
            for receipt in conn.execute(
                "select stage,status,stage_commit_sha,input_pin,output_ref from atlas_v2_stage_receipts "
                "where source_id=? order by created_at",
                (sid,),
            ):
                out = receipt["output_ref"]
                out = json.loads(out) if isinstance(out, str) else out
                pin = receipt["input_pin"]
                pin = json.loads(pin) if isinstance(pin, str) else pin
                keep = {}
                for key in (
                    "disposition", "error", "raw_rows", "converted_rows", "rejected_rows",
                    "rejection_reasons", "unique_tasks", "tasks_uri", "retained_tasks",
                    "oracle_pass_rate", "noop_false_positives", "control_summary",
                    "final_task_count", "environment_profile", "reason",
                ):
                    if isinstance(out, dict) and key in out:
                        value = out[key]
                        if key == "environment_profile":
                            value = {
                                "sample_size": value.get("sample_size"),
                                "roles": [
                                    {
                                        "role": role.get("role"),
                                        "selected": role.get("selected"),
                                        "basis": role.get("sizing_basis"),
                                        "controls_missing": role.get("controls_missing"),
                                        "attempts": [
                                            {
                                                "sizing": a.get("sizing"),
                                                "passed": a.get("outcome", {}).get("passed"),
                                                "golden": [
                                                    a.get("outcome", {}).get("golden_passed"),
                                                    a.get("outcome", {}).get("golden_tested"),
                                                ],
                                                "negative": [
                                                    a.get("outcome", {}).get("negative_failed"),
                                                    a.get("outcome", {}).get("negative_tested"),
                                                ],
                                                "infra": a.get("outcome", {}).get("infra_failures"),
                                                "detail": a.get("outcome", {}).get("detail", "")[:180],
                                            }
                                            for a in role.get("attempts", [])
                                        ],
                                    }
                                    for role in value.get("roles", [])
                                ],
                            }
                        keep[key] = value
                print(
                    "  RECEIPT",
                    receipt["stage"],
                    receipt["status"],
                    json.dumps(keep, sort_keys=True, default=str)[:2200],
                    flush=True,
                )


if __name__ == "__main__":
    main()
