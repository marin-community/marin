# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Draw a stratified spot-check sample from assembled records and emit it for local review.

The sample is written to object storage and printed as base64 chunks of a tar.gz so it can be decoded on
the workstation; the review folder receives one readable Markdown file per trace plus a manifest.
"""

import argparse
import base64
import gzip
import hashlib
import io
import json
import logging
import random
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from experiments.bigmochi_trace_repair import common, deepseek_continue

logger = logging.getLogger(__name__)

EMIT_CHUNK = 4000


def assembled(family: str, version: str) -> list[dict[str, Any]]:
    url = f"{common.OUTPUT}/assembled/{version}/{family}.jsonl.gz"
    if not common.StoragePath(url).isfile():
        return []
    with common.StoragePath(url).open("rb") as handle:
        rows = [json.loads(line) for line in gzip.decompress(handle.read()).decode().splitlines() if line.strip()]
    clean = []
    for row in rows:
        if row.get("assembly") != "joined" or (row.get("grade") or {}).get("reward") != 1.0:
            continue
        if len((row.get("continued_reasoning") or "").strip()) < deepseek_continue.MIN_REASONING_CHARS:
            continue
        if not row.get("trace_text"):
            continue
        clean.append(row)
    return clean


def readme(row: dict[str, Any], evidence_name: str) -> str:
    grade = row.get("grade") or {}
    cut = row.get("cut") or {}
    original = row["original"]
    continuation = row.get("continuation") or {}
    return "\n".join(
        [
            f"# {row['task_id']}",
            "",
            f"- family: {row['family']}",
            f"- original attempt: run {row['run']} step {row['step']} "
            f"attempt {row['attempt_id']} rollout {row['rollout_id']}",
            f"- original reward: {original['reward']} ({original['failure_kind']}, stop {original['stop_reason']})",
            f"- cut: message index {cut['turn']}, token offset {cut['token_offset']} of that turn",
            f"- failure type: {cut['failure_type']}",
            f"- retries used: {row.get('retries_used')}",
            f"- grader: {grade.get('status')} reward {grade.get('reward')}",
            f"- checker evidence: {evidence_name}",
            f"- new tokens start at {row['new_token_start']} (kept tokens)",
            f"- kept tokens {len(row['prompt_token_ids'])}, new tokens {len(row['response_token_ids'])}",
            *(
                [
                    f"- continuation generated {continuation.get('generated_tokens')} DeepSeek tokens "
                    f"of {continuation['max_new_tokens']} allowed; total response cap {continuation['response_limit']}"
                ]
                if continuation.get("max_new_tokens")
                else []
            ),
            "",
            "## Locate note",
            "",
            f"- quote: {cut['quote']}",
            f"- analysis: {cut['analysis']}",
            "",
            "## Rewritten pivot",
            "",
            "~~~",
            row.get("rewrite") or "",
            "~~~",
            "",
            "## DeepSeek continued reasoning",
            "",
            "The span below starts immediately after the rewritten pivot in the repaired trace.",
            "",
            "~~~",
            row.get("continued_reasoning") or "",
            "~~~",
            "",
            "## Repaired trace",
            "",
            "```",
            row["trace_text"],
            "```",
            "",
        ]
    )


def add_file(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def checker_evidence(row: dict[str, Any], references: dict[str, Any]) -> dict[str, Any]:
    """Collect the original grader contract and results for the authorized spot checker."""
    spec = common.task_spec_blob(row["task_id"])
    grader = {key: value for key, value in spec["grader"].items() if key != "env"}
    reference = references.get(row["task_id"], {})
    return {
        "task_id": row["task_id"],
        "grader": grader,
        "verifier_resources": spec.get("resources", {}).get("verifier", []),
        "reference_answers": reference.get("references", []),
        "reference_grades": reference.get("reference_grades", []),
        "original_grades": row.get("original_grades", []),
        "repaired_grade": row["grade"],
        "replay": row.get("replay"),
        **({"original_cut": row["original_cut"]} if "original_cut" in row else {}),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[sample] %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="block1")
    parser.add_argument("--extra-version", action="append", default=[])
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--round", default="block-01-round-01")
    parser.add_argument("--exclude-rollout", action="append", default=[])
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument(
        "--all-eligible", action="store_true", help="Send all eligible rows with a seeded IFEval cap of 25"
    )
    args = parser.parse_args()

    excluded = set(args.exclude_rollout)
    versions = [args.version, *args.extra_version]
    seen = set(excluded)
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for family in (
        "calibforge",
        "polaris",
        "reasoning_gym",
        "ifeval",
        "stem_mcqa_rima",
        "swe_rebench",
        "if_calendar",
        "taskforge",
        "structural",
    ):
        for version in versions:
            for row in assembled(family, version):
                if row["rollout_id"] not in seen:
                    row["repair_version"] = version
                    by_family[family].append(row)
                    seen.add(row["rollout_id"])
    total = sum(len(rows) for rows in by_family.values())
    logger.info(
        "passing records by family: %s total=%d", {family: len(rows) for family, rows in by_family.items()}, total
    )
    rng = random.Random(args.seed)
    for rows in by_family.values():
        if args.all_eligible:
            rows.sort(key=lambda row: row["rollout_id"])
        rng.shuffle(rows)
    if args.all_eligible:
        sample = [row for family, rows in by_family.items() for row in (rows[:25] if family == "ifeval" else rows)]
    else:
        if total < args.count:
            raise SystemExit(f"only {total} passing records; need {args.count}")
        sample = proportional_sample(by_family, total, args.count)
    rng.shuffle(sample)
    logger.info("sample=%d by_family=%s", len(sample), Counter(row["family"] for row in sample))
    write_sample(sample, args, by_family)


def proportional_sample(by_family: dict[str, list[dict[str, Any]]], total: int, count: int) -> list[dict[str, Any]]:
    quota = {family: max(1, round(count * len(rows) / total)) for family, rows in by_family.items() if rows}
    while sum(quota.values()) > count:
        family = max(quota, key=lambda key: quota[key])
        quota[family] -= 1
    while sum(quota.values()) < count:
        family = min(
            (key for key in quota if quota[key] < len(by_family[key])),
            key=lambda key: quota[key] / len(by_family[key]),
        )
        quota[family] += 1
    sample: list[dict[str, Any]] = []
    for family, count in quota.items():
        rows = by_family[family]
        picked: list[dict[str, Any]] = []
        used_tasks: set[str] = set()
        for row in rows:
            if len(picked) >= count:
                break
            if row["task_id"] in used_tasks:
                continue
            used_tasks.add(row["task_id"])
            picked.append(row)
        for row in rows:
            if len(picked) >= count:
                break
            if row not in picked:
                picked.append(row)
        sample.extend(picked)
    return sample


def write_sample(
    sample: list[dict[str, Any]], args: argparse.Namespace, by_family: dict[str, list[dict[str, Any]]]
) -> None:
    reference_path = Path(__file__).parent / "inputs" / "reference_grades.json"
    references = {row["task_id"]: row for row in json.loads(reference_path.read_text())}

    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        for index, row in enumerate(sample):
            name = f"{index:03d}-{row['family']}-{row['rollout_id'][:12]}"
            evidence_name = name + "-grader.json"
            add_file(tar, name + ".md", readme(row, evidence_name).encode())
            evidence = checker_evidence(row, references)
            add_file(tar, evidence_name, json.dumps(evidence, indent=1, ensure_ascii=False).encode())
        manifest = {
            "round": args.round,
            "version": args.version,
            "extra_versions": args.extra_version,
            "count": len(sample),
            "seed": args.seed,
            "by_family": dict(Counter(row["family"] for row in sample)),
            "by_version": dict(Counter(row["repair_version"] for row in sample)),
            "eligible_by_family": {family: len(rows) for family, rows in by_family.items()},
            "rows": [
                {
                    "file": f"{index:03d}-{row['family']}-{row['rollout_id'][:12]}.md",
                    "evidence": f"{index:03d}-{row['family']}-{row['rollout_id'][:12]}-grader.json",
                    "task_id": row["task_id"],
                    "family": row["family"],
                    "repair_version": row["repair_version"],
                    "rollout_id": row["rollout_id"],
                    "attempt_id": row["attempt_id"],
                    "retries_used": row.get("retries_used"),
                    "reward": (row.get("grade") or {}).get("reward"),
                    "continued_reasoning_chars": len(row.get("continued_reasoning") or ""),
                }
                for index, row in enumerate(sample)
            ],
        }
        add_file(tar, "manifest.json", json.dumps(manifest, indent=1).encode())
    blob = archive.getvalue()
    digest = hashlib.sha256(blob).hexdigest()
    target = f"{common.OUTPUT}/spotcheck/{args.round}/sample.tar.gz"
    common.StoragePath(target).write_bytes(blob)
    logger.info("wrote %s bytes=%d sha256=%s", target, len(blob), digest)
    encoded = base64.b64encode(blob).decode()
    print(f"FILE sample.tar.gz BYTES {len(blob)} SHA256 {digest}", flush=True)
    for index in range(0, len(encoded), EMIT_CHUNK):
        print(f"CHUNK{index // EMIT_CHUNK:05d} {encoded[index : index + EMIT_CHUNK]}", flush=True)
    print("EMIT DONE sample.tar.gz", flush=True)


if __name__ == "__main__":
    main()
