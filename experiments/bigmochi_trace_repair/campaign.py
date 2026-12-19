# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze the Block 1 bank and package campaign spot checks."""

import argparse
import asyncio
import json
import logging
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from time import sleep

from iris.cluster.types import JobName
from iris.resources.state import is_job_finished
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.bigmochi_trace_repair import (
    agentic,
    assemble,
    block1,
    block1_agentic,
    block1_machine_audit,
    common,
    quality,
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
BLOCK1_REGENERATION = "final-calibforge-regeneration"
SANDBOX_FAMILIES = block1.MACHINE_FAMILIES | {"swe_rebench"}
FINAL_REVIEW = "block-01-final"
FINAL_SEED = block1.SAMPLE_SEED + 8
ROOT = f"{common.OUTPUT}/campaign-v1"
TEXT_BUDGET_SECONDS = 20 * 60
BLOCK_SIZE = 1000
SWE_PILOT_LANE = "swe-base-only-pilot"
HARNESS_RETRY_PREFIX = "workspace-v3-retry"
HARNESS_RETRY_PARTS = 2
HARNESS_RETRY_FAMILIES = ("swe_rebench", "taskforge")
STRUCTURAL_PADDING_AUDIT = f"{ROOT}/ifeval-structural-padding-audit.json"


def harness_retry_paths() -> list[str]:
    """Return the checkpoint paths for the authorized harness-only retry lanes."""
    return [
        f"{ROOT}/{HARNESS_RETRY_PREFIX}-{family}-{part}"
        for family in HARNESS_RETRY_FAMILIES
        for part in range(HARNESS_RETRY_PARTS)
    ]


def legacy_retry_paths() -> list[str]:
    """Return prior task repair checkpoints that remain eligible for revalidation."""
    return [
        f"{ROOT}/workspace-v2-retry-{family}-{part}"
        for family in HARNESS_RETRY_FAMILIES
        for part in range(HARNESS_RETRY_PARTS)
    ]


def package_review(
    rows: list[dict],
    review: str,
    seed: int,
    workers: int,
    *,
    excluded: frozenset[str] = frozenset(),
    include_swe: bool = False,
    required: frozenset[str] = frozenset(),
) -> None:
    """Sample across the accepted families and independently verify each archived cut."""
    by_family = defaultdict(list)
    for row in sorted(rows, key=lambda record: record["rollout_id"]):
        if row["rollout_id"] not in excluded:
            by_family[row["family"]].append(row)
    rng = random.Random(seed)
    for group in by_family.values():
        rng.shuffle(group)
    if required:
        priority = [row for group in by_family.values() for row in group if row["rollout_id"] in required]
        if len(priority) != len(required) or len(priority) > 100:
            raise ValueError("the review cannot include the required set exactly once")
        other = {
            family: [row for row in group if row["rollout_id"] not in required] for family, group in by_family.items()
        }
        if sum(map(len, other.values())) + len(priority) < 100:
            raise ValueError("there are fewer than 100 distinct review candidates")
    else:
        priority = by_family["swe_rebench"][:20] if include_swe else []
        other = {family: group for family, group in by_family.items() if not include_swe or family != "swe_rebench"}
    eligible = sum(map(len, other.values()))
    picked = priority + sample.proportional_sample(other, eligible, min(100 - len(priority), eligible))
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
        for lane in (BLOCK1_REGENERATION, AGENTIC_LANE)
        for chunk in common.StoragePath(f"{block1.ROOT}/{lane}/accepted/*.jsonl.gz").glob()
        for row in common.jsonl_gz(str(chunk))
        if row["rollout_id"] in original
    ]
    blocked = {row["rollout_id"] for row in sandbox if agentic.post_cut_shell_probe(row["messages"], row["cut"]["turn"])}
    quarantined = {row["rollout_id"] for row in sandbox if row["family"] in block1.QUARANTINED_FAMILIES}
    kept = {row["rollout_id"] for row in text} | {
        row["rollout_id"] for row in sandbox if row["rollout_id"] not in quarantined and block1.admissible(row)
    }
    universe = {row["rollout_id"]: row for row in pool_rows()}
    removed = original - kept
    summary = {
        "before": len(original),
        "kept": len(kept),
        "removed": Counter(universe[rollout_id]["family"] for rollout_id in removed),
        "shell_filter": Counter(universe[rollout_id]["family"] for rollout_id in blocked),
        "quarantined": Counter(universe[rollout_id]["family"] for rollout_id in quarantined),
    }
    target = common.StoragePath(f"{block1.ROOT}/final-bank-revalidation.json")
    target.write_text(json.dumps({"summary": summary, "removed": sorted(removed), "kept": sorted(kept)}))
    print("BLOCK1_FINAL_REVALIDATION", json.dumps(summary), flush=True)


def review_revalidated_block1(
    previous_samples: list[Path], review: str, seed: int, workers: int, *, include_swe: bool
) -> None:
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
        for row in block1.accepted_rows([BLOCK1_REGENERATION, AGENTIC_LANE])
        if row["rollout_id"] in kept and not agentic.post_cut_shell_probe(row["messages"], row["cut"]["turn"])
    ]
    rows = text + sandbox
    if len(rows) != len(kept):
        raise ValueError("the bank changed after the whole-bank revalidation")
    previous = frozenset(row["rollout_id"] for path in previous_samples for row in json.loads(path.read_text())["rows"])
    package_review(rows, review, seed, workers, excluded=previous, include_swe=include_swe)


def regenerate_calibforge(rollout_id: str, endpoint: str) -> None:
    """Regenerate a quarantined CalibForge pivot without reusing its earlier model output."""
    audit = json.loads(common.StoragePath(f"{block1.ROOT}/final-bank-revalidation.json").read_text())
    rows = [row for row in pool_rows() if row["rollout_id"] == rollout_id and row["family"] == "calibforge"]
    if len(rows) != 1 or rollout_id not in audit["removed"]:
        raise ValueError("the requested candidate is not a removed CalibForge repair")
    references = {row["task_id"]: row for row in json.loads((block1.INPUTS / "reference_grades.json").read_text())}
    block1.repair_lane(
        BLOCK1_REGENERATION,
        rows,
        {"calibforge": 1},
        1,
        references,
        repair_candidate=partial(block1_agentic.try_trace, approved=frozenset({rollout_id}), reviewed_maintenance=True),
        endpoint_record=f"{common.OUTPUT}/serving/{endpoint}.json",
    )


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


def task_objective(task: str) -> str:
    spec = common.task_spec_blob(task)
    return "\n".join(
        str(event.get("content") or "") for event in spec["context"]["events"] if event.get("role") == "user"
    ).strip()


def outside_sandbox_scope(task: str, objective: str) -> bool:
    return bool(
        "security_" in task
        or agentic.OUT_OF_SCOPE.search(objective)
        or block1_machine_audit.SWE_SECURITY.search(objective)
    )


def inventory_scope() -> None:
    """Summarize held sandbox tasks for review without opening or executing their environments."""
    plan = json.loads(common.StoragePath(f"{ROOT}/plan.json").read_text())
    held = set(plan["withheld"].get("unreviewed_scope", ()))
    counts = Counter((row["family"], row["task_id"]) for row in pool_rows() if row["rollout_id"] in held)
    report = defaultdict(Counter)
    for (family, task), attempts in sorted(counts.items()):
        try:
            objective = task_objective(task)
        except KeyError:
            report[family]["missing_spec"] += attempts
            continue
        if not objective:
            report[family]["missing_objective"] += attempts
            continue
        if outside_sandbox_scope(task, objective):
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


def extend_pool(scope_manifest: Path, wave_size: int) -> None:
    """Append reviewed sandbox tasks without changing any existing lane assignments."""
    target = common.StoragePath(f"{ROOT}/plan.json")
    plan = json.loads(target.read_text())
    pending = set(plan["withheld"]["unreviewed_scope"])
    review = json.loads(scope_manifest.read_text())
    approved = set(review["approved"])
    excluded = set(review["excluded"])
    unavailable = set(review.get("incompatible_workspace", ()))
    if approved & excluded or approved & unavailable or excluded & unavailable:
        raise ValueError("a reviewed task has multiple scope dispositions")
    rows = block1.candidate_order(pool_rows())
    known = {row["task_id"] for row in rows if row["family"] in SANDBOX_FAMILIES}
    if not (approved | excluded | unavailable) <= known:
        raise ValueError("the scope review contains a task outside the sandbox pool")
    for task in {row["task_id"] for row in rows if row["rollout_id"] in pending}:
        try:
            if outside_sandbox_scope(task, task_objective(task)):
                excluded.add(task)
        except KeyError:
            continue
    if approved & excluded:
        raise ValueError("the approved tasks no longer pass the authored scope check")
    added = [row for row in rows if row["rollout_id"] in pending and row["task_id"] in approved]
    rejected = [row for row in rows if row["rollout_id"] in pending and row["task_id"] in excluded]
    incompatible = [row for row in rows if row["rollout_id"] in pending and row["task_id"] in unavailable]
    by_family = Counter(row["family"] for row in added)
    excluded_by_family = Counter(row["family"] for row in rejected)
    previous_waves = len(plan["waves"])
    for start in range(0, len(added), wave_size):
        plan["waves"].append({"sandbox": [row["rollout_id"] for row in added[start : start + wave_size]]})
    pending.difference_update(row["rollout_id"] for row in added + rejected + incompatible)
    plan["withheld"]["unreviewed_scope"] = sorted(pending)
    plan["withheld"].setdefault("excluded_scope", []).extend(row["rollout_id"] for row in rejected)
    plan["withheld"].setdefault("incompatible_workspace", []).extend(row["rollout_id"] for row in incompatible)
    extension = {
        "wave_start": previous_waves + 1,
        "wave_end": len(plan["waves"]),
        "added": by_family,
        "excluded": excluded_by_family,
        "incompatible_workspace": Counter(row["family"] for row in incompatible),
        "remaining_unreviewed": len(pending),
    }
    plan.setdefault("extensions", []).append(extension)
    target.write_text(json.dumps(plan))
    print("CAMPAIGN_PLAN_EXTENSION", json.dumps(extension), flush=True)


def latest_receipts(path: str) -> dict[str, dict]:
    """Read the last checkpointed disposition for each rollout in a lane."""
    latest = {}
    for chunk in sorted(common.StoragePath(f"{path}/receipts/*.jsonl.gz").glob(), key=str):
        for receipt in common.jsonl_gz(str(chunk)):
            latest[receipt["rollout_id"]] = receipt
    return latest


def machine_failures(path: str) -> frozenset[str]:
    """Find candidates whose latest receipt shows a failed workspace startup or operation."""
    return frozenset(
        rollout
        for rollout, receipt in latest_receipts(path).items()
        if receipt["stage"] != "accepted"
        and (receipt["stage"] == "machine" or any(trial["stage"] == "machine" for trial in receipt.get("trials", [])))
    )


def swe_guidance_retries(paths: list[str]) -> frozenset[str]:
    """Select prior SWE failures whose last disposition failed only the revised guidance rules."""
    guard_issues = {quality.WORKSPACE_GUIDANCE_LEAK_ISSUE, agentic.TOOL_PROBING_ISSUE}
    latest = {}
    for path in paths:
        latest.update(latest_receipts(path))
    prior = {
        rollout_id: receipt
        for rollout_id, receipt in latest.items()
        if receipt["family"] == "swe_rebench"
        and receipt.get("swe_guidance_version", 0) < block1_agentic.SWE_GUIDANCE_VERSION
    }
    retries = set()
    for rollout_id, receipt in prior.items():
        if receipt["stage"] == "validate" and (trials := receipt.get("trials")):
            reasons = set(trials[-1].get("validation", {}).get("reasons", ()))
            if reasons and reasons <= guard_issues:
                retries.add(rollout_id)
    saved = {rollout_id for rollout_id, receipt in prior.items() if receipt["stage"] == "accepted"}
    for path in paths:
        for chunk in common.StoragePath(f"{path}/accepted/*.jsonl.gz").glob():
            for row in common.jsonl_gz(str(chunk)):
                rollout_id = row["rollout_id"]
                if rollout_id in saved and (issues := block1.admissibility_issues(row)) and issues <= guard_issues:
                    retries.add(rollout_id)
    return frozenset(retries)


def quarantined_swe_tasks(count: int) -> list[dict]:
    """Select distinct reviewed SWE-rebench tasks from the original Block 1 bank."""
    frozen = json.loads(common.StoragePath(f"{block1.ROOT}/final-bank.json").read_text())
    rollout_ids = set(frozen["rollout_ids"])
    tasks = {}
    for row in block1.candidate_order(pool_rows()):
        if row["rollout_id"] in rollout_ids and row["family"] == "swe_rebench":
            tasks.setdefault(row["task_id"], row)
    if len(tasks) < count:
        raise ValueError("the frozen bank has too few distinct SWE-rebench tasks")
    return list(tasks.values())[:count]


def prove_swe_workspace(count: int) -> None:
    """Verify quarantined SWE-rebench tasks provision with a base-only checkout."""
    rows = quarantined_swe_tasks(count)

    async def verify(row: dict) -> None:
        _, compact, spec = block1.extract(row, {})
        if not block1.scope_ok(compact, machine=True) or not block1_machine_audit.maintenance_scope_ok(compact):
            raise ValueError("the proof task's recorded objective or commands are out of scope")
        async with agentic.task_machine(spec, agentic.daytona_deployment(), family="swe_rebench") as machine:
            await agentic.check_swe_workspace(machine, verify=True)

    def check(row: dict) -> str:
        try:
            asyncio.run(verify(row))
        except (RuntimeError, TimeoutError, ValueError) as error:
            print("SWE_BASE_PROOF_ERROR", f"{type(error).__name__}: {error}"[:280], flush=True)
            return "failed"
        return "base_only_no_unreachable_objects"

    with ThreadPoolExecutor(max_workers=count) as executor:
        result = Counter(executor.map(check, rows))
    print("SWE_BASE_PROOF", json.dumps(result), flush=True)
    if result["failed"]:
        raise RuntimeError("at least one sandbox failed base-only verification")


def run_swe_pilot(count: int, endpoint: str, checkpoint: str) -> None:
    """Run a small set of early rewinds with clean Git state and the original grader."""
    rows = quarantined_swe_tasks(count)
    approved = frozenset(row["rollout_id"] for row in rows)
    references = {row["task_id"]: row for row in json.loads((block1.INPUTS / "reference_grades.json").read_text())}
    block1.repair_lane(
        checkpoint,
        rows,
        {"swe_rebench": count},
        count,
        references,
        repair_candidate=partial(
            block1_agentic.try_trace, approved=approved, early_proof=True, reviewed_maintenance=True
        ),
        storage_root=ROOT,
        endpoint_record=f"{common.OUTPUT}/serving/{endpoint}.json",
        checkpoint_size=1,
    )


def report_swe_pilots(checkpoints: list[str]) -> None:
    """Count distinct attempts and record guard rejects observed on any generated sample."""
    cohorts = []
    for checkpoint in checkpoints:
        prefix = f"{ROOT}/{checkpoint}"
        receipts = latest_receipts(prefix)
        outcomes = Counter()
        for receipt in receipts.values():
            trials = receipt.get("trials", [])
            reasons = {reason for trial in trials for reason in trial.get("validation", {}).get("reasons", [])}
            outcomes["full_credit"] += any(trial.get("reward") == 1.0 for trial in trials)
            outcomes["quote_leak_rejects"] += quality.WORKSPACE_GUIDANCE_LEAK_ISSUE in reasons
            outcomes["probing_rejects"] += agentic.TOOL_PROBING_ISSUE in reasons
        accepted = {
            row["rollout_id"]
            for chunk in common.StoragePath(f"{prefix}/accepted/*.jsonl.gz").glob()
            for row in common.jsonl_gz(str(chunk))
            if row["rollout_id"] in receipts
            and row["grade"]["reward"] == 1.0
            and row["new_token_start"] == len(row["prompt_token_ids"])
            and block1.admissible(row)
        }
        cohorts.append(
            {
                "checkpoint": checkpoint,
                "attempted": len(receipts),
                "accepted": len(accepted),
                **outcomes,
                "terminal_stages": Counter(receipt["stage"] for receipt in receipts.values()),
            }
        )
    print("SWE_PILOT_COMPARISON", json.dumps(cohorts), flush=True)


def wait_for_serving_record(endpoint: str, server: str) -> None:
    """Wait for the serving root to publish its regional connection record."""
    client = common.iris_ctx().client
    if client is None:
        raise RuntimeError("waiting for a serving record requires an Iris worker")
    job = JobName.from_wire(server)
    target = common.StoragePath(f"{common.OUTPUT}/serving/{endpoint}.json")
    print("SWE_PILOT_WAITING_FOR_SERVING", endpoint, flush=True)
    while not target.exists():
        if is_job_finished(client.job_state(job)):
            raise RuntimeError("the serving root ended before publishing its endpoint")
        sleep(15)


def wait_for_clean_swe_repair(pilot: str, checkpoint: str) -> None:
    """Open the SWE-rebench waves after the pilot checkpoints a verified repair."""
    client = common.iris_ctx().client
    if client is None:
        raise RuntimeError("the SWE-rebench gate requires an Iris worker")
    job = JobName.from_wire(pilot)
    accepted = f"{ROOT}/{checkpoint}/accepted/*.jsonl.gz"
    print("SWE_PILOT_GATE_WAIT", pilot, flush=True)
    while True:
        finished = is_job_finished(client.job_state(job))
        for chunk in common.StoragePath(accepted).glob():
            for row in common.jsonl_gz(str(chunk)):
                if (
                    block1.admissible(row)
                    and row["grade"]["reward"] == 1.0
                    and row["new_token_start"] == len(row["prompt_token_ids"])
                ):
                    print("SWE_PILOT_GATE_OPEN", flush=True)
                    return
        if finished:
            raise ValueError("the SWE-rebench pilot ended without a verified repair")
        sleep(30)


def run_pool_lane(
    wave: int,
    lane: str,
    workers: int,
    endpoint: str,
    *,
    retry_machine: bool,
    retry_prior_model: bool,
    retry_swe_guidance: bool,
    sandbox_cohort: str,
) -> None:
    """Repair one frozen wave lane using the shared interactive endpoint."""
    plan = json.loads(common.StoragePath(f"{ROOT}/plan.json").read_text())
    if not 1 <= wave <= len(plan["waves"]) or lane not in plan["waves"][wave - 1]:
        raise ValueError(f"wave {wave} has no lane {lane}")
    path = f"{ROOT}/wave-{wave:02d}"
    checkpoint_lane = lane if sandbox_cohort == "all" else f"{lane}-{sandbox_cohort}"
    prior = (lane,) if checkpoint_lane != lane else ()
    checkpoint = f"{path}/{checkpoint_lane}"
    endpoint_record = f"{common.OUTPUT}/serving/{endpoint}.json"
    retries = machine_failures(f"{path}/{lane}") | machine_failures(checkpoint) if retry_machine else frozenset()
    if retry_prior_model:
        model = common.read_endpoint_record(endpoint_record).model
        latest = latest_receipts(f"{path}/{lane}") | latest_receipts(checkpoint)
        retries |= frozenset(rollout_id for rollout_id, receipt in latest.items() if receipt.get("model") != model)
    if retry_swe_guidance:
        guard_retries = swe_guidance_retries([f"{path}/{lane}", checkpoint])
        retries |= guard_retries
        print("SWE_GUIDANCE_RETRIES", json.dumps({"wave": wave, "guard_retries": len(guard_retries)}), flush=True)
    if not retries and common.StoragePath(f"{path}/{checkpoint_lane}/summary.json").exists():
        print(f"CAMPAIGN_LANE_ALREADY_COMPLETE {wave} {lane}", flush=True)
        return
    rollout_ids = set(plan["waves"][wave - 1][lane])
    rows = [row for row in block1.candidate_order(pool_rows()) if row["rollout_id"] in rollout_ids]
    if len(rows) != len(rollout_ids):
        raise ValueError("the frozen wave does not match the attempt archive")
    if sandbox_cohort != "all":
        rows = [row for row in rows if (row["family"] == "swe_rebench") == (sandbox_cohort == "swe")]
    references = {row["task_id"]: row for row in json.loads((block1.INPUTS / "reference_grades.json").read_text())}
    sandbox = lane == "sandbox"
    repair = (
        partial(block1_agentic.try_trace, approved=frozenset(rollout_ids), reviewed_maintenance=True)
        if sandbox
        else None
    )
    block1.repair_lane(
        checkpoint_lane,
        rows,
        dict(Counter(row["family"] for row in rows)),
        workers,
        references,
        prior=prior,
        repair_candidate=repair,
        retry_checkpoint_rollouts=retries,
        regenerate_rejected_checkpoints=not retry_swe_guidance,
        text_budget=None if sandbox else TEXT_BUDGET_SECONDS,
        storage_root=path,
        endpoint_record=endpoint_record,
        task_cap=len(rows),
    )


def lane_checkpoint_paths(wave: int, lane: str) -> list[str]:
    """Return the accepted checkpoint locations for a wave lane in collection order."""
    path = f"{ROOT}/wave-{wave:02d}/{lane}"
    return [f"{path}-other", f"{path}-swe", path] if lane == "sandbox" else [path]


def completed_lane_paths(wave: int, lane: str) -> list[str]:
    """Resolve the completed checkpoint directories for a frozen lane."""
    *variants, path = lane_checkpoint_paths(wave, lane)
    if common.StoragePath(f"{path}/summary.json").exists():
        return [path]
    if variants and all(common.StoragePath(f"{variant}/summary.json").exists() for variant in variants):
        return [*variants, path]
    return []


def collect_block(
    number: int,
    waves: int,
    workers: int,
    *,
    allow_partial: bool,
    available_checkpoints: bool = False,
    final_campaign: bool = False,
    final_review: str = "block-03-final",
    quarantine: frozenset[str] = frozenset(),
    previous_draw: frozenset[str] = frozenset(),
    review_families: frozenset[str] = frozenset(),
) -> bool:
    """Pack a global output block and verify a mixed-family sample."""
    plan = json.loads(common.StoragePath(f"{ROOT}/plan.json").read_text())
    if not 1 <= waves <= len(plan["waves"]) or number < 2:
        raise ValueError("invalid output block or number of completed waves")
    used = set(quarantine)
    for path, key in (("final-bank.json", "rollout_ids"), ("final-bank-revalidation.json", "kept")):
        bank = common.StoragePath(f"{block1.ROOT}/{path}")
        if bank.exists():
            used.update(json.loads(bank.read_text())[key])
    padding_audit = common.StoragePath(STRUCTURAL_PADDING_AUDIT)
    if padding_audit.exists():
        used.update(json.loads(padding_audit.read_text())["excluded"])
    for block in range(2, number + 1):
        prefix = f"{ROOT}/block-{block:02d}"
        if common.StoragePath(f"{prefix}/hold.json").exists():
            raise ValueError(f"block {block} is on hold for independent review")
        if block < number:
            manifest = json.loads(common.StoragePath(f"{prefix}/bank.json").read_text())
            used.update(manifest["rollout_ids"])
    rows = []
    checkpoint_by_rollout = {}
    per_task = Counter()
    by_family = Counter()
    rejected_checkpoints = Counter()
    selected_waves = plan["waves"][:waves]
    allowed_rollouts = {rollout for lanes in selected_waves for ids in lanes.values() for rollout in ids}
    paths = []
    for wave, lanes in enumerate(selected_waves, start=1):
        for lane in sorted(lanes):
            variants = lane_checkpoint_paths(wave, lane) if available_checkpoints else completed_lane_paths(wave, lane)
            if not variants:
                raise ValueError(f"wave {wave} lane {lane} has not finished")
            paths.extend(variants)
    paths.extend(legacy_retry_paths() + harness_retry_paths())
    for path in paths:
        for chunk in sorted(common.StoragePath(f"{path}/accepted/*.jsonl.gz").glob(), key=str):
            for row in common.jsonl_gz(str(chunk)):
                task_id, family, rollout = row["task_id"], row["family"], row["rollout_id"]
                if (
                    rollout not in allowed_rollouts
                    or rollout in used
                    or per_task[task_id] >= block1.TASK_CAP
                    or (family == "ifeval" and by_family[family] >= 250)
                    or len(rows) == BLOCK_SIZE
                ):
                    continue
                if (
                    not block1.admissible(row)
                    or row["grade"]["reward"] != 1.0
                    or row["new_token_start"] != len(row["prompt_token_ids"])
                    or (final_campaign and quality.ARCHIVE_SECRET_VALUE.search(json.dumps(row["messages"])))
                ):
                    rejected_checkpoints[family] += 1
                    continue
                used.add(rollout)
                rows.append(row)
                if final_campaign:
                    checkpoint_by_rollout[rollout] = str(chunk)
                per_task[task_id] += 1
                by_family[family] += 1
    print("CAMPAIGN_REVALIDATION", json.dumps(rejected_checkpoints), flush=True)
    if not rows or (len(rows) < BLOCK_SIZE and not allow_partial):
        print("CAMPAIGN_BLOCK_PENDING", json.dumps({"block": number, "ready": len(rows), "families": by_family}))
        return False
    prefix = f"{ROOT}/block-{number:02d}"
    target = common.StoragePath(f"{prefix}/bank.json")
    manifest = {"count": len(rows), "by_family": by_family, "rollout_ids": [row["rollout_id"] for row in rows]}
    if final_campaign:
        manifest.update(
            final=True,
            status="independent_review_required",
            checkpoint_by_rollout=checkpoint_by_rollout,
            review_round=final_review,
        )
    if target.exists() and json.loads(target.read_text()) != manifest:
        current = json.loads(target.read_text())
        if not final_campaign or not quarantine or current["status"] != "independent_review_required":
            raise ValueError("the requested block already has a different frozen membership")
        prior_name = current.get("review_round", "block-03-final")
        common.StoragePath(f"{prefix}/bank-before-{final_review}.json").write_text(json.dumps(current))
        print("FINAL_BLOCK_REPLACED", json.dumps({"previous_round": prior_name, "old_count": current["count"]}))
    target.write_text(json.dumps(manifest))
    print("CAMPAIGN_BLOCK_FROZEN", json.dumps({"block": number, "count": len(rows), "families": by_family}), flush=True)
    review = final_review if final_campaign else f"block-{number:02d}-final"
    review_rows = [row for row in rows if row["family"] in review_families] if review_families else rows
    package_review(review_rows, review, FINAL_SEED + number - 1, workers, excluded=previous_draw)
    return True


def collect_ready_blocks(workers: int, start_block: int = 2, *, wait_harness_retries: bool = False) -> None:
    """Stage review blocks as the ordered candidate waves finish."""
    plan = json.loads(common.StoragePath(f"{ROOT}/plan.json").read_text())["waves"]
    finished = 0
    number = start_block
    for previous in range(2, number):
        bank = common.StoragePath(f"{ROOT}/block-{previous:02d}/bank.json")
        if common.StoragePath(f"{ROOT}/block-{previous:02d}/hold.json").exists():
            raise ValueError(f"block {previous} is on hold for independent review")
        review = common.StoragePath(f"{common.OUTPUT}/spotcheck/block-{previous:02d}-final/sample.tar.gz")
        approved = common.StoragePath(f"{ROOT}/block-{previous:02d}/release.json")
        if not bank.exists() or not (approved.exists() or review.exists()):
            raise ValueError(f"previous block {previous} must be frozen and packaged before resuming collection")
    while True:
        previous = finished
        while finished < len(plan) and all(completed_lane_paths(finished + 1, lane) for lane in plan[finished]):
            finished += 1
        complete = finished == len(plan) and (
            not wait_harness_retries
            or all(common.StoragePath(f"{path}/summary.json").exists() for path in harness_retry_paths())
        )
        if finished > previous or complete:
            while collect_block(number, finished, workers, allow_partial=complete):
                number += 1
        if complete:
            break
        sleep(45)
    print("CAMPAIGN_ALL_WAVES_COLLECTED", json.dumps({"blocks_staged": number - 2}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    freeze = phases.add_parser("freeze-block1")
    freeze.add_argument("--expected-rows", type=int, required=True, choices=(999, 1000))
    freeze.add_argument("--workers", type=int, default=16)
    phases.add_parser("audit-block1")
    review = phases.add_parser("review-block1")
    review.add_argument("--previous-sample", type=Path, action="append", required=True)
    review.add_argument("--review", default="block-01-final-revalidated")
    review.add_argument("--seed", type=int, default=FINAL_SEED + 1)
    review.add_argument("--include-swe", action="store_true")
    review.add_argument("--workers", type=int, default=16)
    regenerate = phases.add_parser("regenerate-calibforge")
    regenerate.add_argument("--rollout", required=True)
    regenerate.add_argument("--endpoint", required=True)
    plan = phases.add_parser("plan")
    plan.add_argument("--wave-size", type=int, default=1000)
    plan.add_argument("--text-shards", type=int, default=4)
    phases.add_parser("inventory-scope")
    extend = phases.add_parser("extend-pool")
    extend.add_argument("--scope-manifest", type=Path, required=True)
    extend.add_argument("--wave-size", type=int, default=200)
    prove = phases.add_parser("prove-swe-workspace")
    prove.add_argument("--count", type=int, default=4)
    pilot = phases.add_parser("pilot-swe-workspace")
    pilot.add_argument("--count", type=int, default=8)
    pilot.add_argument("--endpoint", required=True)
    pilot.add_argument("--checkpoint", default=SWE_PILOT_LANE)
    pilot.add_argument("--wait-for-serve")
    report_pilot = phases.add_parser("report-swe-pilots")
    report_pilot.add_argument("--checkpoint", action="append", required=True)
    run = phases.add_parser("run")
    run.add_argument("--wave", type=int, action="append", required=True)
    run.add_argument("--lane", required=True)
    run.add_argument("--workers", type=int, required=True)
    run.add_argument("--endpoint", required=True)
    run.add_argument("--retry-machine", action="store_true")
    run.add_argument("--retry-prior-model", action="store_true")
    run.add_argument("--retry-swe-guidance", action="store_true")
    run.add_argument("--sandbox-cohort", default="all", choices=("all", "other", "swe"))
    run.add_argument("--after-swe-pilot")
    run.add_argument("--pilot-checkpoint", default=SWE_PILOT_LANE)
    collect = phases.add_parser("collect")
    collect.add_argument("--block", type=int, required=True)
    collect.add_argument("--waves", type=int, required=True)
    collect.add_argument("--workers", type=int, default=16)
    collect.add_argument("--allow-partial", action="store_true")
    collect.add_argument("--available-checkpoints", action="store_true")
    collect_ready = phases.add_parser("collect-ready")
    collect_ready.add_argument("--workers", type=int, default=16)
    collect_ready.add_argument("--start-block", type=int, default=2)
    collect_ready.add_argument("--wait-harness-retries", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    configure_coreweave_s3()
    match args.phase:
        case "freeze-block1":
            freeze_block1(args.expected_rows, args.workers)
        case "audit-block1":
            audit_block1()
        case "review-block1":
            review_revalidated_block1(
                args.previous_sample, args.review, args.seed, args.workers, include_swe=args.include_swe
            )
        case "regenerate-calibforge":
            regenerate_calibforge(args.rollout, args.endpoint)
        case "plan":
            if args.wave_size <= 0 or args.text_shards <= 0:
                parser.error("wave size and text shards must be positive")
            plan_pool(args.wave_size, args.text_shards)
        case "inventory-scope":
            inventory_scope()
        case "extend-pool":
            if args.wave_size <= 0:
                parser.error("wave size must be positive")
            extend_pool(args.scope_manifest, args.wave_size)
        case "prove-swe-workspace":
            if args.count <= 0:
                parser.error("proof count must be positive")
            prove_swe_workspace(args.count)
        case "pilot-swe-workspace":
            if args.count <= 0:
                parser.error("pilot count must be positive")
            if args.wait_for_serve:
                wait_for_serving_record(args.endpoint, args.wait_for_serve)
            run_swe_pilot(args.count, args.endpoint, args.checkpoint)
        case "report-swe-pilots":
            report_swe_pilots(args.checkpoint)
        case "run":
            if args.workers <= 0:
                parser.error("worker count must be positive")
            if args.lane != "sandbox" and (args.retry_machine or args.retry_prior_model or args.sandbox_cohort != "all"):
                parser.error("machine retries and sandbox cohorts require a sandbox lane")
            if args.retry_swe_guidance and (args.lane != "sandbox" or args.sandbox_cohort != "swe"):
                parser.error("the guidance retry is only for the SWE-rebench cohort")
            if len(set(args.wave)) != len(args.wave):
                parser.error("wave numbers must be unique")
            if args.after_swe_pilot:
                if args.sandbox_cohort != "swe":
                    parser.error("the SWE-rebench proof gate is only for the SWE-rebench cohort")
                wait_for_clean_swe_repair(args.after_swe_pilot, args.pilot_checkpoint)
            for wave in args.wave:
                run_pool_lane(
                    wave,
                    args.lane,
                    args.workers,
                    args.endpoint,
                    retry_machine=args.retry_machine,
                    retry_prior_model=args.retry_prior_model,
                    retry_swe_guidance=args.retry_swe_guidance,
                    sandbox_cohort=args.sandbox_cohort,
                )
        case "collect":
            collect_block(
                args.block,
                args.waves,
                args.workers,
                allow_partial=args.allow_partial,
                available_checkpoints=args.available_checkpoints,
            )
        case "collect-ready":
            if args.start_block < 2:
                parser.error("campaign blocks start at 2")
            collect_ready_blocks(args.workers, args.start_block, wait_harness_retries=args.wait_harness_retries)


if __name__ == "__main__":
    main()
