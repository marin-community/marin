# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind the Forge confirmation export and all accepted follow-up payloads."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = "s3://marin-us-east-02a/marin/rl-data/atlas/draft-intake/taskforge-20261207-v1"


def reference(file, prefix, name):
    return {"uri": f"{ROOT}/{prefix}/{name}", "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}


def assemble_manifest(temp):
    """Check the census and staged parts, then bind the cohort's source manifest."""
    original = json.loads((temp / "glm-candidate/manifest.json").read_bytes())
    old_inventory = (temp / "glm-candidate/inventory.jsonl").read_bytes()
    assert hashlib.sha256(old_inventory).hexdigest() == original["inventory_sha256"]
    old_ids = {json.loads(line)["id"] for line in old_inventory.splitlines()}
    prior = set((temp / "glm-original-ids.txt").read_text().splitlines())
    census = json.loads((temp / "glm-repair-summary.json").read_bytes())
    followup_input = temp / "glm-followup-accepted.jsonl"
    selected = {json.loads(line)["id"] for line in followup_input.read_bytes().splitlines()}

    parts = [json.loads(p.read_bytes()) for p in sorted((temp / "glm-followup-candidate").glob("part-*.json"))]
    assert len(parts) == 8
    digest = hashlib.sha256(followup_input.read_bytes()).hexdigest()
    assert all(part["inventory_sha256"] == digest for part in parts)
    followup_rows = [r for part in parts for r in part["rows"]]
    ids = {row["id"] for row in followup_rows}
    assert len(ids) == len(followup_rows) == census["additional_accepted"] and ids == selected
    assert len(old_ids) == original["converted"] == original["remainder"]
    assert not (ids & prior or ids & old_ids or old_ids & prior)
    assert census["atlas"] == len(prior)
    assert census["confirmed_export"] == len(prior | old_ids)
    assert census["remainder"] == len(ids | old_ids)
    assert census["unique_accepted"] == len(ids | old_ids | prior)
    ledger = temp / "glm-followup-candidate/inventory.jsonl"
    ledger.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in sorted(followup_rows, key=lambda r: r["id"]))
    )

    verified = sum(not row["schema_errors"] for row in followup_rows)
    clean = sum(row["clean"] for row in followup_rows)
    route_counts = Counter(row["root"].partition("-")[0] for row in followup_rows)
    unsupported = Counter(error for row in followup_rows for error in row["schema_errors"])
    final = {
        "source_id": "Marin:forge-main-remainder-20261207",
        "atlas_base_revision": "71f91c2cd0a184350d1686f5ef4efd130ad60a5f",
        "prior_source": {"pin": original["original_pin"], "rows": census["atlas"]},
        "main_split_accepted": census["unique_accepted"],
        "remainder": census["remainder"],
        "original_export": {
            "rows": original["remainder"],
            "selection_counts": original["choices"],
            "inventory": reference(temp / "glm-candidate/inventory.jsonl", "glm-candidate", "inventory.jsonl"),
            "lowered_tasks": {"uri": f"{ROOT}/glm-candidate/tasks.parquet", "sha256": original["tasks_sha256"]},
        },
        "followups": {
            "rows": census["additional_accepted"],
            "clean": clean,
            "routes": dict(sorted(route_counts.items())),
            "atlas_taskspec_valid": verified,
            "atlas_taskspec_schema_errors": dict(sorted(unsupported.items())),
            "with_confirmation_evidence": sum(row["confirmation"] for row in followup_rows),
            "with_at_least_8_solver_trials": sum(row["solver_trials"] >= 8 for row in followup_rows),
            "inventory": reference(ledger, "glm-followup-candidate", "inventory.jsonl"),
            "status_selection": reference(followup_input, "glm-followup-inputs", "accepted.jsonl"),
            "authored_task_parts": [
                {
                    "uri": f"{ROOT}/glm-followup-candidate/{p['payload']}",
                    "sha256": p["payload_sha256"],
                    "rows": len(p["rows"]),
                }
                for p in parts
            ],
        },
        "census_summary": reference(temp / "glm-repair-summary.json", "glm-followup-inputs", "census-summary.json"),
        "census_shards": [
            reference(p, "glm-repair-census", p.name) for p in sorted((temp / "glm-repair-census").glob("*.json"))
        ],
        "producer": {
            label: reference(temp / "staging-code" / name, "glm-inputs", filename)
            for label, name, filename in (
                ("original_export_remainder", "atlas_taskforge_glm_stage.py", "stage.py"),
                ("main_split_census", "atlas_glm_repair_census.py", "repair-census.py"),
                ("encode_followups", "atlas_glm_followups_stage.py", "followups-stage.py"),
                ("assemble_manifest", "assemble-glm-manifest.py", "assemble-manifest.py"),
            )
        },
    }
    return final, Counter(row["proposal_verification"] for row in followup_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workdir", type=Path)
    args = parser.parse_args()
    final, proposals = assemble_manifest(args.workdir)
    dest = args.workdir / "glm-candidate/source-manifest.json"
    dest.write_text(json.dumps(final, indent=2) + "\n")
    print(
        json.dumps(
            {
                "manifest_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                "main_split_accepted": final["main_split_accepted"],
                "remainder": final["remainder"],
                "followups": {
                    k: final["followups"][k]
                    for k in (
                        "rows",
                        "clean",
                        "routes",
                        "atlas_taskspec_valid",
                        "atlas_taskspec_schema_errors",
                        "with_confirmation_evidence",
                        "with_at_least_8_solver_trials",
                    )
                },
                "proposals": proposals,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
