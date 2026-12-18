# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze the Block 1 bank and package campaign spot checks."""

import argparse
import json
import logging
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.bigmochi_trace_repair import (
    agentic,
    assemble,
    block1,
    block1_agentic,
    block1_machine_audit,
    common,
    sample,
)
from experiments.bigmochi_trace_repair.block1_inventory import pool_rows

TEXT_LANES = (
    "text",
    "text-recovered-pivots",
    "text-backfill",
    "text-final-backfill",
    "text-independent-derivation",
)
AGENTIC_LANE = "agentic-rewind-block1-filtered-v2"
SANDBOX_FAMILIES = block1.MACHINE_FAMILIES | {"swe_rebench"}
FINAL_REVIEW = "block-01-final"
FINAL_SEED = block1.SAMPLE_SEED + 8
ROOT = f"{common.OUTPUT}/campaign-v1"
TEXT_BUDGET_SECONDS = 20 * 60
BLOCK_SIZE = 1000


def package_review(
    rows: list[dict], review: str, seed: int, workers: int, *, excluded: frozenset[str] = frozenset()
) -> None:
    """Sample across the accepted families and independently verify each archived cut."""
    by_family = defaultdict(list)
    for row in sorted(rows, key=lambda record: record["rollout_id"]):
        if row["rollout_id"] not in excluded:
            by_family[row["family"]].append(row)
    rng = random.Random(seed)
    for group in by_family.values():
        rng.shuffle(group)
    eligible = sum(map(len, by_family.values()))
    picked = sample.proportional_sample(by_family, eligible, min(100, eligible))
    rng.shuffle(picked)
    source = {row["rollout_id"]: row for row in pool_rows()}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        evidence = executor.map(block1.checker_cut_evidence, picked, (source[row["rollout_id"]] for row in picked))
        for row, excerpt in zip(picked, evidence, strict=True):
            row["original_cut"] = excerpt
            row["trace_text"] = assemble.trace_text(row["messages"])
    sample.write_sample(
        picked, argparse.Namespace(round=review, version="campaign", extra_version=[], seed=seed), by_family
    )


def freeze_block1(expected_rows: int, workers: int) -> None:
    """Freeze the selected text and filtered agentic cohorts for review and deduplication."""
    text = [row for row in block1.accepted_rows(list(TEXT_LANES)) if row["family"] in block1.TEXT_FAMILIES]
    sandbox = list(block1.accepted_rows([AGENTIC_LANE]))
    if len(text) != 804 or any(
        row["family"] not in SANDBOX_FAMILIES or agentic.post_cut_shell_probe(row["messages"], row["cut"]["turn"])
        for row in sandbox
    ):
        raise ValueError("the saved Block 1 checkpoints failed cohort verification")
    rows = text + sandbox
    counts = Counter(row["family"] for row in rows)
    rollout_ids = {row["rollout_id"] for row in rows}
    if len(rows) != expected_rows or len(rollout_ids) != expected_rows:
        raise ValueError(f"expected {expected_rows} distinct Block 1 repairs, found {dict(counts)}")
    if any(row["grade"]["reward"] != 1.0 or row["new_token_start"] != len(row["prompt_token_ids"]) for row in rows):
        raise ValueError("the saved Block 1 checkpoints failed full-credit or exact-join verification")
    if max(Counter(row["task_id"] for row in rows).values()) > block1.TASK_CAP or counts["ifeval"] > 250:
        raise ValueError("the saved Block 1 checkpoints exceeded task or family caps")
    target = common.StoragePath(f"{block1.ROOT}/final-bank.json")
    target.write_text(json.dumps({"count": len(rows), "by_family": counts, "rollout_ids": sorted(rollout_ids)}))
    print("BLOCK1_FINAL_BANK", json.dumps({"count": len(rows), "by_family": counts}), flush=True)
    package_review(rows, FINAL_REVIEW, FINAL_SEED, workers)


def audit_block1() -> None:
    """Recheck the frozen membership against the latest guards without mutating the bank."""
    frozen = json.loads(common.StoragePath(f"{block1.ROOT}/final-bank.json").read_text())
    original = set(frozen["rollout_ids"])
    text = (
        row
        for row in block1.accepted_rows(list(TEXT_LANES))
        if row["rollout_id"] in original and row["family"] in block1.TEXT_FAMILIES
    )
    sandbox = [
        row
        for chunk in common.StoragePath(f"{block1.ROOT}/{AGENTIC_LANE}/accepted/*.jsonl.gz").glob()
        for row in common.jsonl_gz(str(chunk))
        if row["rollout_id"] in original
    ]
    blocked = {row["rollout_id"] for row in sandbox if agentic.post_cut_shell_probe(row["messages"], row["cut"]["turn"])}
    kept = {row["rollout_id"] for row in text} | {
        row["rollout_id"] for row in sandbox if row["rollout_id"] not in blocked and block1.admissible(row)
    }
    universe = {row["rollout_id"]: row for row in pool_rows()}
    removed = original - kept
    summary = {
        "before": len(original),
        "kept": len(kept),
        "removed": Counter(universe[rollout_id]["family"] for rollout_id in removed),
        "shell_filter": Counter(universe[rollout_id]["family"] for rollout_id in blocked),
    }
    target = common.StoragePath(f"{block1.ROOT}/final-bank-revalidation.json")
    target.write_text(json.dumps({"summary": summary, "removed": sorted(removed), "kept": sorted(kept)}))
    print("BLOCK1_FINAL_REVALIDATION", json.dumps(summary), flush=True)


def review_revalidated_block1(previous_sample: Path, workers: int) -> None:
    """Draw a disjoint follow-up from the revalidated Block 1 bank."""
    audit = json.loads(common.StoragePath(f"{block1.ROOT}/final-bank-revalidation.json").read_text())
    kept = set(audit["kept"])
    text = [
        row
        for row in block1.accepted_rows(list(TEXT_LANES))
        if row["rollout_id"] in kept and row["family"] in block1.TEXT_FAMILIES
    ]
    sandbox = [
        row
        for row in block1.accepted_rows([AGENTIC_LANE])
        if row["rollout_id"] in kept and not agentic.post_cut_shell_probe(row["messages"], row["cut"]["turn"])
    ]
    rows = text + sandbox
    if len(rows) != len(kept):
        raise ValueError("the bank changed after the whole-bank revalidation")
    previous = frozenset(row["rollout_id"] for row in json.loads(previous_sample.read_text())["rows"])
    package_review(rows, "block-01-final-revalidated", FINAL_SEED + 1, workers, excluded=previous)


def plan_pool(wave_size: int, text_shards: int) -> None:
    """Partition the remaining pool once, recording prior attempts and scope exclusions."""
    target = common.StoragePath(f"{ROOT}/plan.json")
    if target.exists():
        raise ValueError("the pool already has a frozen campaign plan")
    frozen = json.loads(common.StoragePath(f"{block1.ROOT}/final-bank.json").read_text())
    prior = set(frozen["rollout_ids"])
    receipts, _ = block1.attempt_history((*TEXT_LANES, AGENTIC_LANE))
    prior.update(
        rollout_id
        for rollout_id, row in receipts.items()
        if row.get("quality_version") == block1.QUALITY_VERSION and row["stage"] != "place_filled"
    )
    review_file = block1.INPUTS / "block1-agentic-scale-reviewed-tasks.json"
    reviewed = {family: set(ids) for family, ids in json.loads(review_file.read_text()).items()}
    rows = block1.candidate_order(pool_rows())
    eligible = []
    withheld = defaultdict(list)
    already_disposed = Counter()
    for row in rows:
        family = row["family"]
        rollout_id = row["rollout_id"]
        if rollout_id in prior:
            already_disposed[family] += 1
        elif row["task_id"] in block1.INVALID_TASKS:
            withheld["broken_task"].append(row)
        elif family in block1.TEXT_FAMILIES or row["task_id"] in reviewed.get(family, ()):
            eligible.append(row)
        else:
            withheld["unreviewed_scope"].append(row)
    waves = []
    for start in range(0, len(eligible), wave_size):
        wave = eligible[start : start + wave_size]
        text = [row["rollout_id"] for row in wave if row["family"] in block1.TEXT_FAMILIES]
        sandbox = [row["rollout_id"] for row in wave if row["family"] in SANDBOX_FAMILIES]
        lanes = {f"text-{shard:02d}": text[shard::text_shards] for shard in range(text_shards)}
        waves.append({name: ids for name, ids in {**lanes, "sandbox": sandbox}.items() if ids})
    report = {
        "pool": len(rows),
        "already_disposed": already_disposed,
        "queued": Counter(row["family"] for row in eligible),
        "withheld": {reason: Counter(row["family"] for row in entries) for reason, entries in withheld.items()},
        "wave_sizes": [{name: len(ids) for name, ids in wave.items()} for wave in waves],
    }
    target.write_text(
        json.dumps(
            {
                "report": report,
                "waves": waves,
                "withheld": {reason: [row["rollout_id"] for row in entries] for reason, entries in withheld.items()},
            }
        )
    )
    print("CAMPAIGN_PLAN", json.dumps(report), flush=True)


def inventory_scope() -> None:
    """Summarize held sandbox tasks for review without opening or executing their environments."""
    plan = json.loads(common.StoragePath(f"{ROOT}/plan.json").read_text())
    held = set(plan["withheld"].get("unreviewed_scope", ()))
    counts = Counter((row["family"], row["task_id"]) for row in pool_rows() if row["rollout_id"] in held)
    report = defaultdict(Counter)
    for (family, task), attempts in sorted(counts.items()):
        try:
            spec = common.task_spec_blob(task)
        except KeyError:
            report[family]["missing_spec"] += attempts
            continue
        objective = "\n".join(
            str(event.get("content") or "") for event in spec["context"]["events"] if event.get("role") == "user"
        ).strip()
        if not objective:
            report[family]["missing_objective"] += attempts
            continue
        if (
            "security_" in task
            or agentic.OUT_OF_SCOPE.search(objective)
            or block1_machine_audit.SWE_SECURITY.search(objective)
        ):
            report[family]["excluded_scope"] += attempts
            continue
        report[family]["inspect"] += attempts
        print(
            "CAMPAIGN_SCOPE_TASK",
            json.dumps(
                {
                    "family": family,
                    "task": task,
                    "attempts": attempts,
                    "objective": block1_machine_audit.redact(objective[:520]),
                }
            ),
            flush=True,
        )
    print("CAMPAIGN_SCOPE_SUMMARY", json.dumps(report), flush=True)


def run_pool_lane(wave: int, lane: str, workers: int, endpoint: str) -> None:
    """Repair one frozen wave lane using the shared interactive endpoint."""
    plan = json.loads(common.StoragePath(f"{ROOT}/plan.json").read_text())
    if not 1 <= wave <= len(plan["waves"]) or lane not in plan["waves"][wave - 1]:
        raise ValueError(f"wave {wave} has no lane {lane}")
    path = f"{ROOT}/wave-{wave:02d}"
    if common.StoragePath(f"{path}/{lane}/summary.json").exists():
        print(f"CAMPAIGN_LANE_ALREADY_COMPLETE {wave} {lane}", flush=True)
        return
    rollout_ids = set(plan["waves"][wave - 1][lane])
    rows = [row for row in block1.candidate_order(pool_rows()) if row["rollout_id"] in rollout_ids]
    if len(rows) != len(rollout_ids):
        raise ValueError("the frozen wave does not match the attempt archive")
    references = {row["task_id"]: row for row in json.loads((block1.INPUTS / "reference_grades.json").read_text())}
    sandbox = lane == "sandbox"
    repair = (
        partial(block1_agentic.try_trace, approved=frozenset(rollout_ids), reviewed_maintenance=True)
        if sandbox
        else None
    )
    block1.repair_lane(
        lane,
        rows,
        dict(Counter(row["family"] for row in rows)),
        workers,
        references,
        repair_candidate=repair,
        text_budget=None if sandbox else TEXT_BUDGET_SECONDS,
        storage_root=path,
        endpoint_record=f"{common.OUTPUT}/serving/{endpoint}.json",
        task_cap=len(rows),
    )


def collect_block(number: int, waves: int, workers: int, *, allow_partial: bool) -> None:
    """Pack a global output block from completed lanes and verify a mixed-family sample."""
    plan = json.loads(common.StoragePath(f"{ROOT}/plan.json").read_text())
    if not 1 <= waves <= len(plan["waves"]) or number < 2:
        raise ValueError("invalid output block or number of completed waves")
    used = set()
    for previous in range(2, number):
        manifest = json.loads(common.StoragePath(f"{ROOT}/block-{previous:02d}/bank.json").read_text())
        used.update(manifest["rollout_ids"])
    rows = []
    per_task = Counter()
    by_family = Counter()
    rejected_checkpoints = Counter()
    for wave, lanes in enumerate(plan["waves"][:waves], start=1):
        for lane in sorted(lanes):
            path = f"{ROOT}/wave-{wave:02d}/{lane}"
            if not common.StoragePath(f"{path}/summary.json").exists():
                raise ValueError(f"wave {wave} lane {lane} has not finished")
            for chunk in sorted(common.StoragePath(f"{path}/accepted").glob("*.jsonl.gz"), key=str):
                for row in common.jsonl_gz(str(chunk)):
                    task_id, family = row["task_id"], row["family"]
                    if (
                        row["rollout_id"] in used
                        or per_task[task_id] >= block1.TASK_CAP
                        or (family == "ifeval" and by_family[family] >= 250)
                        or len(rows) == BLOCK_SIZE
                    ):
                        continue
                    if not block1.admissible(row):
                        rejected_checkpoints[family] += 1
                        continue
                    used.add(row["rollout_id"])
                    rows.append(row)
                    per_task[task_id] += 1
                    by_family[family] += 1
    print("CAMPAIGN_REVALIDATION", json.dumps(rejected_checkpoints), flush=True)
    if not rows or (len(rows) < BLOCK_SIZE and not allow_partial):
        print("CAMPAIGN_BLOCK_PENDING", json.dumps({"block": number, "ready": len(rows), "families": by_family}))
        return
    prefix = f"{ROOT}/block-{number:02d}"
    target = common.StoragePath(f"{prefix}/bank.json")
    manifest = {"count": len(rows), "by_family": by_family, "rollout_ids": [row["rollout_id"] for row in rows]}
    if target.exists() and json.loads(target.read_text()) != manifest:
        raise ValueError("the requested block already has a different frozen membership")
    target.write_text(json.dumps(manifest))
    print("CAMPAIGN_BLOCK_FROZEN", json.dumps({"block": number, "count": len(rows), "families": by_family}), flush=True)
    package_review(rows, f"block-{number:02d}-final", FINAL_SEED + number - 1, workers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    freeze = phases.add_parser("freeze-block1")
    freeze.add_argument("--expected-rows", type=int, required=True, choices=(999, 1000))
    freeze.add_argument("--workers", type=int, default=16)
    phases.add_parser("audit-block1")
    review = phases.add_parser("review-block1")
    review.add_argument("--previous-sample", type=Path, required=True)
    review.add_argument("--workers", type=int, default=16)
    plan = phases.add_parser("plan")
    plan.add_argument("--wave-size", type=int, default=1000)
    plan.add_argument("--text-shards", type=int, default=4)
    phases.add_parser("inventory-scope")
    run = phases.add_parser("run")
    run.add_argument("--wave", type=int, required=True)
    run.add_argument("--lane", required=True)
    run.add_argument("--workers", type=int, required=True)
    run.add_argument("--endpoint", required=True)
    collect = phases.add_parser("collect")
    collect.add_argument("--block", type=int, required=True)
    collect.add_argument("--waves", type=int, required=True)
    collect.add_argument("--workers", type=int, default=16)
    collect.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    configure_coreweave_s3()
    match args.phase:
        case "freeze-block1":
            freeze_block1(args.expected_rows, args.workers)
        case "audit-block1":
            audit_block1()
        case "review-block1":
            review_revalidated_block1(args.previous_sample, args.workers)
        case "plan":
            if args.wave_size <= 0 or args.text_shards <= 0:
                parser.error("wave size and text shards must be positive")
            plan_pool(args.wave_size, args.text_shards)
        case "inventory-scope":
            inventory_scope()
        case "run":
            if args.workers <= 0:
                parser.error("worker count must be positive")
            run_pool_lane(args.wave, args.lane, args.workers, args.endpoint)
        case "collect":
            collect_block(args.block, args.waves, args.workers, allow_partial=args.allow_partial)


if __name__ == "__main__":
    main()
