# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage only the frozen Round 3 cohort and inventory CalibForge build inputs in-region."""

import argparse
import base64
import gzip
import hashlib
import json
import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path

from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.bigmochi_trace_repair import common, prepare, stats

COHORT = Path(__file__).with_name("inputs") / "round3-cohort.json"
STAGED = f"{common.OUTPUT}/round3-inputs"


def build_inventory() -> None:
    contexts = Counter()
    dockerfiles = set()
    bases = Counter()
    context_sizes = []
    registry = 0
    safety_categories = Counter()
    for row in common.jsonl_gz(common.RELEASE_SPECS):
        spec = json.loads(zlib.decompress(base64.b64decode(row["spec_zlib"])))
        requirements = spec["environment_requirements"]
        context = requirements.get("docker_build")
        if not context:
            registry += bool(requirements.get("docker_image"))
            continue
        files = sorted(context["files"], key=lambda item: item["path"])
        key = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        contexts[key] += 1
        context_sizes.append(sum(len(base64.b64decode(item["source"]["content_base64"])) for item in files))
        dockerfile = next(item for item in files if item["path"] == "Dockerfile")
        recipe = base64.b64decode(dockerfile["source"]["content_base64"])
        dockerfiles.add(hashlib.sha256(recipe).hexdigest())
        for base in re.findall(r"(?im)^\s*FROM\s+(?:--platform=\S+\s+)?(\S+)", recipe.decode()):
            bases["digest pinned" if "@sha256:" in base else "tag, alias, or variable"] += 1
        safety_categories["security path marker" if re.search(r"(?i)(?:^|[/_-])security", spec["id"]) else "other"] += 1
    print(
        "BUILD_INVENTORY",
        json.dumps(
            {
                "build_context_tasks": sum(contexts.values()),
                "distinct_declared_contexts": len(contexts),
                "distinct_dockerfiles": len(dockerfiles),
                "registry_tasks": registry,
                "base_references": bases,
                "total_context_bytes": sum(context_sizes),
                "largest_context_bytes": max(context_sizes, default=0),
                "category_markers": safety_categories,
            }
        ),
        flush=True,
    )


def pilot_diagnostics() -> None:
    versions = {
        "token-pilot-1": ("polaris", "if_calendar", "reasoning_gym", "taskforge"),
        "token-machine-qual-2": ("taskforge",),
        "token-calibforge-qual-2": ("calibforge",),
    }
    for version, families in versions.items():
        for family in families:
            reasons = Counter()
            for row in stats.rows(version, family):
                grade = row.get("grade") or {}
                stage = row.get("stage")
                detail = row.get("detail") or ""
                if stage == "machine":
                    detail = detail.partition(":")[0]
                reasons[f"{stage}: {detail}" if stage else f"reward {grade.get('reward')}"] += 1
            print("PILOT_DIAG", version, family, json.dumps(reasons), flush=True)


def stage() -> None:
    cohort = json.loads(COHORT.read_text())
    by_family = defaultdict(list)
    for row in cohort["rows"]:
        family = row["family"]
        task_id = row["task_id"]
        rollout = row["rollout_id"]
        try:
            spec = common.task_spec_blob(task_id)
        except KeyError:
            print("SLOT", family, rollout, "missing_spec", flush=True)
            continue
        requirements = spec["environment_requirements"]
        if family == "swe_rebench":
            print("SLOT", family, rollout, "private_base", flush=True)
            continue
        if requirements.get("docker_build"):
            print("SLOT", family, rollout, "build_context", flush=True)
            continue
        prompt = [event.get("content") for event in spec["context"]["events"] if event.get("role") in {"user", "system"}]
        print(
            "SCREEN",
            json.dumps(
                {
                    "family": family,
                    "rollout_id": rollout,
                    "task_id": task_id,
                    "prompt": prompt,
                    "tool_count": len(spec.get("interaction_tools", [])),
                },
                ensure_ascii=True,
            ),
            flush=True,
        )
        by_family[family].append(row)

    tokenizer = common.mochi_tokenizer()
    references_path = COHORT.with_name("reference_grades.json")
    references = {row["task_id"]: row for row in json.loads(references_path.read_text())}
    for family, attempts in sorted(by_family.items()):
        raw = list(prepare.read_attempt_records(attempts))
        compact = [prepare.compact_attempt(row, tokenizer, {}, references, {}) for row in raw]
        for kind, records in (("extracted", raw), ("compact", compact)):
            path = common.StoragePath(f"{STAGED}/{kind}/{family}.jsonl.gz")
            path.write_bytes(gzip.compress("\n".join(map(json.dumps, records)).encode()))
        print("STAGED", family, len(raw), len(attempts), flush=True)


def summarize(version: str) -> None:
    """Verify that every slot has one result and report the usable exact joins."""
    cohort = json.loads(COHORT.read_text())
    for family, slots in cohort["slots"].items():
        expected = {row["rollout_id"] for row in cohort["rows"] if row["family"] == family}
        if not slots:
            continue
        results = stats.rows(version, family)
        ids = {row["rollout_id"] for row in results}
        if len(results) != slots or ids != expected:
            raise ValueError(
                f"{family}: expected {slots} frozen results, found {len(results)} with {len(ids)} unique IDs"
            )
        counts = Counter()
        problems = Counter()
        for row in results:
            stage = row.get("stage")
            detail = row.get("detail") or ""
            grade = row.get("grade") or {}
            if row["status"] == "skipped":
                counts["skipped"] += 1
                problems[detail] += 1
            elif row["status"] == "running" and grade.get("reward") == 1:
                counts["full_credit"] += 1
            elif stage in {"continue", "machine"} and ("finish=length" in detail or "token limit" in detail):
                counts["length"] += 1
            elif row["status"] == "running" and grade.get("reward") is not None:
                counts["graded_below_full_credit"] += 1
            else:
                stage = stage or grade.get("status") or row["status"]
                counts[stage] += 1
                if stage in {"validate", "rewrite", "replay"} and detail:
                    problems.update(detail.split("; "))
                elif stage == "machine" and detail:
                    problems[f"machine: {detail.partition(':')[0]}"] += 1
                else:
                    problems[stage] += 1
        assembly = list(common.jsonl_gz(f"{common.OUTPUT}/assembled/{version}/{family}.jsonl.gz"))
        joined = {row["rollout_id"] for row in assembly if row["assembly"] == "joined"}
        accepted = {
            row["rollout_id"]
            for row in results
            if row["status"] == "running" and (row.get("grade") or {}).get("reward") == 1
        }
        if not joined <= accepted:
            raise ValueError(f"{family}: an exact join did not pass the repair and grading gates")
        print(
            "COHORT_RESULT",
            json.dumps(
                {
                    "family": family,
                    "slots": slots,
                    "counts": counts,
                    "problems": problems,
                    "joined": len(joined),
                    "assembly_rejections": dict(
                        Counter(row.get("reason") for row in assembly if row["assembly"] != "joined")
                    ),
                }
            ),
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("inventory", "cohort", "summary"))
    parser.add_argument("--version", default="round3-v1")
    args = parser.parse_args()
    configure_coreweave_s3()
    if args.stage == "inventory":
        build_inventory()
        pilot_diagnostics()
    elif args.stage == "summary":
        summarize(args.version)
    else:
        stage()


if __name__ == "__main__":
    main()
