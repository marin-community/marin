# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import argparse
import hashlib
import json
from pathlib import Path

from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3

configure_coreweave_s3()
parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
out = args.output
out.mkdir(exist_ok=True)
base = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/mochi-lr-steps/"
results = {}
for label, arm, ver, attempt, steps in [
    ("S", "lr-s-150", "2026.11.28.731", "ad6ad2130cb1", [50, 100]),
    ("L3", "lr-3e-5", "2026.11.28.732", "a46c9f8c60d5", [50]),
    ("L3r", "lr-3e-5-ratio", "2026.11.29.735", "aca300c23b7a", [0, 50, 75, 100]),
    ("low", "lr-3e-6-ratio", "2026.11.29.737", "ad2e6c108244", [50]),
]:
    for step in steps:
        uri = f"{base}{arm}/{ver}/exports/dumped_evals/{attempt}/global_step_{step}_evals"
        fs, k = filesystem_for(uri)
        items = fs.ls(k, detail=True)
        assert sum(x["size"] for x in items) < 500_000_000
        rows = []
        files = []
        metrics = {}
        for item in items:
            if item["type"] != "file":
                continue
            name = item["name"]
            files.append({"uri": "s3://" + name, "bytes": item["size"]})
            with fs.open(name, "rt") as stream:
                for line in stream:
                    d = json.loads(line)
                    if name.endswith("aggregated_results.jsonl"):
                        metrics = d
                        continue
                    v = d.get("verification") or {}
                    rows.append(
                        {
                            key: d.get(key)
                            for key in [
                                "uid",
                                "task_id",
                                "ordinal",
                                "is_last_step",
                                "data_source",
                                "score",
                                "stop_reason",
                                "exception_type",
                                "error_treatment",
                                "server_error",
                            ]
                        }
                        | {
                            "verification": v,
                            "prompt_sha256": (
                                hashlib.sha256(
                                    json.dumps(d["prompt_token_ids"], separators=(",", ":")).encode()
                                ).hexdigest()
                            ),
                        }
                    )
        data = {"uri": uri, "files": files, "metrics": metrics, "rows": rows}
        (out / f"{label}{step}.json").write_text(json.dumps(data, indent=2))
        results[f"{label}{step}"] = {
            "rows": len(rows),
            "last": sum(bool(r["is_last_step"]) for r in rows),
            "verified": sum(r["verification"].get("status") == "verified" for r in rows),
            "keys": {
                key: metrics[key]
                for key in metrics
                if key.startswith("eval/all/") and any(x in key for x in ["avg_score", "num_scored", "avg_verifier"])
            },
        }
(out / "extraction-summary.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
