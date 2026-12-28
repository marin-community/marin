# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print the MultiChallenge repair receipts as Markdown for the status report.

Run inside an in-region Iris CPU task so the private S3 artifacts are read from their own region:

    python -m experiments.post_training.task_curation.datasets.tasktrove.multichallenge.scripts.report
"""

import argparse
import json

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

DATA_ROOT = "s3://marin-us-east-08a/marin/users/benfeuer/atlas-repair-multichallenge/20261227-v1"
RECEIPT_ROOT = "s3://marin-rno2a/marin/users/benfeuer/atlas-repair-multichallenge/20261227-v1"


def read(path: str) -> dict:
    return json.loads(StoragePath(path).read_text())


def classification_table(artifact: dict) -> list[str]:
    lines = [
        "| source | rows | classifiable | kept clean | repaired | discarded | unclassified |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for config, record in artifact["configs"].items():
        stats = record.get("stats", {})
        lines.append(
            f"| `{config}` | {record['rows']} | {record['classifiable']} | {stats.get('kept_clean', 0)} "
            f"| {stats.get('repaired', 0)} | {stats.get('discarded', 0)} | {stats.get('unclassified', 0)} |"
        )
    return lines


def pattern_table(artifact: dict) -> list[str]:
    keys = sorted({key for record in artifact["configs"].values() for key in record.get("stats", {}) if ":" in key})
    lines = ["| key | " + " | ".join(artifact["configs"]) + " |", "| --- |" + " ---: |" * len(artifact["configs"])]
    for key in keys:
        lines.append(
            f"| `{key}` | "
            + " | ".join(str(record.get("stats", {}).get(key, 0)) for record in artifact["configs"].values())
            + " |"
        )
    return lines


def release_table(receipt: dict) -> list[str]:
    lines = [
        "| source | release | rows | parquet sha256 |",
        "| --- | --- | ---: | --- |",
    ]
    for config, record in receipt["releases"].items():
        lines.append(
            f"| `{config}` | `{record['repo']}@{record.get('revision', 'not uploaded')}` | {record['rows']} "
            f"| `{record['parquet_sha256']}` |"
        )
    return lines


def qc_section(qc: dict) -> list[str]:
    lines = []
    for config, record in qc["configs"].items():
        lines.append(f"### `{config}`")
        lines.append("")
        lines.append(f"- release: `{record['release']}`")
        lines.append(f"- reviewer: `{record['judge']['spec_id']}`")
        lines.append(f"- panel: {record['sample_size']}")
        lines.append(f"- verdicts: `{json.dumps(record['verdict_counts'], sort_keys=True)}`")
        pattern_counts = json.dumps(record["pattern_counts"], sort_keys=True)
        lines.append(f"- issues: {record['issue_count']}; pattern counts: `{pattern_counts}`")
        lines.append(
            f"- flagged tasks: {record['flagged_tasks']}; missing-history tasks: {record['missing_history_tasks']}"
        )
        lines.append("")
        if not record["findings"]:
            lines.append("No non-good reviewed task.")
            lines.append("")
            continue
        for finding in record["findings"]:
            lines.append(f"- `{finding['task_id']}` — **{finding['verdict']}**: {finding['summary']}")
            for criterion in finding["criteria"]:
                lines.append(f"  - criterion {criterion['index']} `{criterion['pattern']}`: {criterion['reason']}")
            if finding["missing_history"]["flag"]:
                lines.append(f"  - missing history: {finding['missing_history']['reason']}")
        lines.append("")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classifications", default=f"{DATA_ROOT}/classifications.json")
    parser.add_argument("--releases", default=f"{RECEIPT_ROOT}/release-receipt.json")
    parser.add_argument("--qc", default=f"{DATA_ROOT}/qc-sample.json")
    args = parser.parse_args()
    configure_coreweave_s3()
    artifact, receipt, qc = read(args.classifications), read(args.releases), read(args.qc)
    print("## Classification")
    print()
    print("\n".join(classification_table(artifact)))
    print()
    print("## Repair keys")
    print()
    print("\n".join(pattern_table(artifact)))
    print()
    print("## Releases")
    print()
    print("\n".join(release_table(receipt)))
    print()
    print("## Post-repair SAMPLE QC")
    print()
    print("\n".join(qc_section(qc)))
    print("REPORT OK")


if __name__ == "__main__":
    main()
