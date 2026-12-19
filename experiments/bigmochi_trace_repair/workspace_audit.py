# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Quarantine leaked workspace instructions and recover the campaign's review blocks."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.bigmochi_trace_repair import agentic, archive_hf, block1, block1_agentic, campaign, common, quality

AUDIT_PATH = f"{campaign.ROOT}/workspace-guidance-quarantine-v3.json"
RETRY_PLAN_PATH = f"{campaign.ROOT}/workspace-harness-retry-plan.json"
WORKERS = 16
SANDBOX_PILOT = "swe-pilot-1214-harness-only"
HARNESS_REVIEW = "block-03-harness-retries-01"
PILOTS = ("swe-pilot-1017", "swe-pilot-1214", "swe-pilot-1214-guidance", "swe-pilot-1214-silent-guidance")
ARCHIVE_SECRET_SHAPE = "credential-shaped text held by the archive"


def legacy_retry_paths() -> list[str]:
    return [
        f"{campaign.ROOT}/workspace-v2-retry-{family}-{part}"
        for family in campaign.HARNESS_RETRY_FAMILIES
        for part in range(campaign.HARNESS_RETRY_PARTS)
    ]


def campaign_paths() -> list[str]:
    """Return all wave and remediation checkpoint locations in deterministic order."""
    waves = json.loads(common.StoragePath(f"{campaign.ROOT}/plan.json").read_text())["waves"]
    paths = [
        path
        for number, lanes in enumerate(waves, 1)
        for lane in sorted(lanes)
        for path in campaign.lane_checkpoint_paths(number, lane)
    ]
    return paths + legacy_retry_paths() + campaign.harness_retry_paths()


def has_workspace_quote(row: dict) -> bool:
    """Check only generated assistant text against the recorded visible instructions."""
    turn = row["cut"]["turn"]
    messages = row["messages"]
    prompt = "\n".join(m.get("content") or "" for m in messages[:turn] if m["role"] in {"system", "user"})
    _, _, answer = (messages[turn].get("content") or "").partition(common.END_THINK)
    first = (row.get("rewrite") or "") + (row.get("continued_reasoning") or "") + "\n" + answer
    return quality.workspace_guidance_leak(prompt, first) or any(
        quality.workspace_guidance_leak(prompt, message.get("content") or "")
        for message in messages[turn + 1 :]
        if message["role"] == "assistant"
    )


def scan(
    paths: list[str], workers: int, *, sandbox_only: bool, exportable: bool = False
) -> tuple[dict, dict, dict, dict]:
    """Index admissible versions and record guidance leaks and numbered keyword lists."""
    chunks = [
        str(chunk)
        for path in paths
        for chunk in sorted(common.StoragePath(f"{path}/accepted/*.jsonl.gz").glob(), key=str)
    ]

    def inspect(path: str) -> list[tuple[str, str, str, bool, str | None, bool]]:
        result = []
        for row in common.jsonl_gz(path):
            sandbox = row["family"] in campaign.SANDBOX_FAMILIES
            if sandbox_only and not sandbox:
                continue
            leaked = sandbox and has_workspace_quote(row)
            issues = block1.admissibility_issues(row)
            reasons = (issue for issue in sorted(issues) if issue.startswith("count padding"))
            defect = quality.VERBAL_KEYWORD_PADDING if quality.VERBAL_KEYWORD_PADDING in issues else next(reasons, None)
            secret_shape = exportable and archive_hf.SECRET_VALUE.search(json.dumps(row["messages"]))
            if secret_shape:
                defect = ARCHIVE_SECRET_SHAPE
            valid = (
                not leaked
                and not issues
                and row["grade"]["reward"] == 1.0
                and row["new_token_start"] == len(row["prompt_token_ids"])
                and not secret_shape
            )
            result.append((row["rollout_id"], row["task_id"], row["family"], leaked, defect, valid))
        return result

    seen = {}
    quotes = {}
    padding = {}
    valid = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for path, batch in zip(chunks, executor.map(inspect, chunks), strict=True):
            for rollout, task, family, leaked, defect, accepted in batch:
                seen[rollout] = family
                if leaked:
                    quotes[rollout] = family
                if defect:
                    padding[rollout] = defect
                if accepted:
                    valid.setdefault(rollout, (task, family, path))
    return seen, quotes, padding, valid


def wave_receipts(paths: list[str], workers: int) -> dict[str, dict]:
    """Merge saved receipts in lane order, preferring split sandbox and retry lanes."""
    latest = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for receipts in executor.map(campaign.latest_receipts, paths):
            latest.update(receipts)
    return latest


def retry_candidates(paths: list[str], quotes: dict, valid: dict, workers: int) -> dict[str, str]:
    """Find quarantined candidates and terminal quote or probe failures without a clean repair."""
    regular = [path for path in paths if path.rsplit("/", 1)[-1] == "sandbox"]
    variants = [path for path in paths if path.rsplit("/", 1)[-1] in {"sandbox-swe", "sandbox-other"}]
    latest = wave_receipts(regular + variants + legacy_retry_paths(), workers)
    guard_issues = {quality.WORKSPACE_GUIDANCE_LEAK_ISSUE, agentic.TOOL_PROBING_ISSUE}
    candidates = dict(quotes)
    for rollout, receipt in latest.items():
        if receipt["stage"] == "validate" and (trials := receipt.get("trials")):
            reasons = set(trials[-1].get("validation", {}).get("reasons", ()))
            if reasons and reasons <= guard_issues:
                candidates[rollout] = receipt["family"]
    return {
        rollout: family
        for rollout, family in candidates.items()
        if rollout not in valid and family in campaign.HARNESS_RETRY_FAMILIES
    }


def plan_retries(quotes: dict, valid: dict, workers: int) -> dict[str, int]:
    """Freeze the initial harness-only retry plan."""
    retry = retry_candidates(campaign_paths(), quotes, valid, workers)
    summary = dict(Counter(retry.values()))
    common.StoragePath(RETRY_PLAN_PATH).write_text(json.dumps({"retry_rollouts": retry, "planned": summary}))
    print("HARNESS_RETRY_PLAN", json.dumps(summary), flush=True)
    return summary


def retry_shards(plan: dict) -> dict[str, list[str]]:
    """Keep prior rollout-to-shard assignments when appending follow-ups."""
    if "shards" in plan:
        return plan["shards"]
    shards = {}
    for family in campaign.HARNESS_RETRY_FAMILIES:
        rollouts = sorted(rollout for rollout, key in plan["retry_rollouts"].items() if key == family)
        for part in range(campaign.HARNESS_RETRY_PARTS):
            shards[f"{family}-{part}"] = rollouts[part :: campaign.HARNESS_RETRY_PARTS]
    return shards


def plan_remaining(workers: int) -> None:
    """Append newly eligible candidates without re-running completed harness-only retries."""
    paths = campaign_paths()
    _, quotes, _, valid = scan(paths, workers, sandbox_only=True)
    candidates = retry_candidates(paths, quotes, valid, workers)
    attempted = wave_receipts(campaign.harness_retry_paths(), workers)
    target = common.StoragePath(RETRY_PLAN_PATH)
    plan = json.loads(target.read_text())
    original = plan["retry_rollouts"]
    shards = retry_shards(plan)
    added = Counter()
    for rollout, family in sorted(candidates.items()):
        if rollout in original or rollout in attempted:
            continue
        part = min(range(campaign.HARNESS_RETRY_PARTS), key=lambda index: len(shards[f"{family}-{index}"]))
        shards[f"{family}-{part}"].append(rollout)
        original[rollout] = family
        added[family] += 1
    plan["shards"] = shards
    plan["planned"] = Counter(original.values())
    target.write_text(json.dumps(plan))
    pending = {shard: sum(rollout not in attempted for rollout in ids) for shard, ids in shards.items()}
    print("HARNESS_PENDING", json.dumps({"added": added, "pending": pending}), flush=True)


def release_block2(excluded_rollout: str, workers: int) -> None:
    """Remove padding from the approved bank and release an exact 1,000 exportable rows."""
    prefix = f"{campaign.ROOT}/block-02"
    bank = common.StoragePath(f"{prefix}/bank.json")
    release = common.StoragePath(f"{prefix}/release.json")
    hold = common.StoragePath(f"{prefix}/hold.json")
    if release.exists():
        if json.loads(bank.read_text()) != json.loads(release.read_text()):
            raise ValueError("the released membership differs from the release receipt")
        if hold.exists():
            hold.rm()
        print("BLOCK2_ALREADY_RELEASED", flush=True)
        return
    backup = common.StoragePath(f"{prefix}/bank-before-verbal-padding.json")
    if not backup.exists():
        backup.write_text(bank.read_text())
    original = json.loads(backup.read_text())["rollout_ids"]
    seen, quotes, excluded, valid = scan(campaign_paths(), workers, sandbox_only=False, exportable=True)
    padding = {rollout: issue for rollout, issue in excluded.items() if issue != ARCHIVE_SECRET_SHAPE}
    if excluded_rollout not in original or padding.get(excluded_rollout) != quality.VERBAL_KEYWORD_PADDING:
        raise ValueError("the reviewed IFEval defect did not reproduce in the bank")
    plan_retries(quotes, valid, workers)
    invalid = (set(original) - valid.keys()) | (set(original) & excluded.keys())
    unknown = invalid - excluded.keys()
    if unknown:
        print("BLOCK2_UNEXPECTED_EXCLUSIONS", json.dumps(Counter(seen.get(r, "missing") for r in unknown)), flush=True)
        raise ValueError("the cleared bank contains another quality defect that needs review")
    keep = [rollout for rollout in original if rollout not in invalid]
    retained_count = len(keep)
    reserved = set(json.loads(common.StoragePath(f"{block1.ROOT}/final-bank.json").read_text())["rollout_ids"])
    used = reserved | set(original)
    by_task = Counter(valid[rollout][0] for rollout in keep)
    by_family = Counter(valid[rollout][1] for rollout in keep)
    needs = Counter(seen[r] if seen[r] in block1.TEXT_FAMILIES else "text" for r in invalid)
    for target in (*sorted(needs.keys() - {"text"}), "text"):
        for rollout, (task, family, _) in valid.items():
            if not needs[target]:
                break
            if (
                (family != target and (target != "text" or family not in block1.TEXT_FAMILIES))
                or rollout in used
                or rollout in excluded
                or by_task[task] >= block1.TASK_CAP
                or (family == "ifeval" and by_family[family] >= 250)
            ):
                continue
            keep.append(rollout)
            used.add(rollout)
            by_task[task] += 1
            by_family[family] += 1
            needs[target] -= 1
        if target != "text":
            needs["text"] += needs[target]
    for rollout, (task, family, _) in valid.items():
        if len(keep) == campaign.BLOCK_SIZE:
            break
        if family != "calibforge" or rollout in used or rollout in excluded or by_task[task] >= block1.TASK_CAP:
            continue
        keep.append(rollout)
        by_task[task] += 1
        by_family[family] += 1
    if len(keep) != campaign.BLOCK_SIZE or len(set(keep)) != len(keep) or (set(keep) & reserved):
        raise ValueError(f"could not refill Block 2 to 1,000 distinct screened rows ({len(keep)} available)")
    report = {
        "count": len(keep),
        "by_family": by_family,
        "rollout_ids": keep,
        "status": "released",
        "padding_removed": Counter(padding[rollout] for rollout in invalid & padding.keys()),
        "excluded_by_archive_screen": len(invalid - padding.keys()),
        "replacement_families": Counter(valid[rollout][1] for rollout in keep[retained_count:]),
        "campaign_padding_matches": Counter(padding.values()),
        "review": "block-02-workspace-v3 (99/100 overall and 39/39 sandbox before the padding sweep)",
        "checkpoint_by_rollout": {rollout: valid[rollout][2] for rollout in keep},
    }
    serialized = json.dumps(report)
    bank.write_text(serialized)
    release.write_text(serialized)
    hold.rm()
    print(
        "BLOCK2_RELEASED",
        json.dumps({k: v for k, v in report.items() if k not in {"rollout_ids", "checkpoint_by_rollout"}}),
        flush=True,
    )


def report_progress(workers: int) -> None:
    """Report unique campaign dispositions and separately count the harness-only retry results."""
    waves = json.loads(common.StoragePath(f"{campaign.ROOT}/plan.json").read_text())["waves"]
    planned = {rollout for lanes in waves for ids in lanes.values() for rollout in ids}
    paths = campaign_paths()
    receipts = wave_receipts(paths, workers)
    _, _, _, valid = scan(paths, workers, sandbox_only=False)
    attempts = Counter(receipts[r]["family"] for r in planned & receipts.keys())
    accepts = Counter(valid[r][1] for r in planned & valid.keys())
    harness = wave_receipts(campaign.harness_retry_paths(), workers)
    _, _, _, harness_valid = scan(campaign.harness_retry_paths(), workers, sandbox_only=True)
    print(
        "CAMPAIGN_PROGRESS",
        json.dumps(
            {
                "pool": len(planned),
                "attempted": attempts,
                "accepted": accepts,
                "harness_attempted": Counter(row["family"] for row in harness.values()),
                "harness_accepted": Counter(family for _, family, _ in harness_valid.values()),
            }
        ),
        flush=True,
    )


def regenerate(family: str, part: int, workers: int) -> None:
    """Regenerate quarantined wave repairs on the family's existing endpoint."""
    audit = json.loads(common.StoragePath(RETRY_PLAN_PATH).read_text())
    approved = frozenset(retry_shards(audit)[f"{family}-{part}"])
    rows = [r for r in block1.candidate_order(campaign.pool_rows()) if r["rollout_id"] in approved]
    if len(rows) != len(approved):
        raise ValueError("some quarantined rollouts are missing from the campaign pool")
    references = {r["task_id"]: r for r in json.loads((block1.INPUTS / "reference_grades.json").read_text())}
    endpoint = "pool-interactive-1214" if family == "swe_rebench" else "pool-interactive-64"
    block1.repair_lane(
        f"{campaign.HARNESS_RETRY_PREFIX}-{family}-{part}",
        rows,
        {family: len(rows)},
        workers,
        references,
        repair_candidate=partial(block1_agentic.try_trace, approved=approved, reviewed_maintenance=True),
        storage_root=campaign.ROOT,
        endpoint_record=f"{common.OUTPUT}/serving/{endpoint}.json",
        task_cap=len(rows),
        checkpoint_size=1,
    )


def quarantine(workers: int) -> None:
    """Audit all saved sandbox waves, the model pilots and the frozen campaign banks."""
    seen, quotes, padding, valid = scan(campaign_paths(), workers, sandbox_only=False)
    pilot_seen, pilot_quotes, _, pilot_valid = scan(
        [f"{campaign.ROOT}/{lane}" for lane in (*PILOTS, SANDBOX_PILOT)], workers, sandbox_only=True
    )
    sandbox = {rollout: fam for rollout, fam in seen.items() if fam in campaign.SANDBOX_FAMILIES}
    retry = {rollout: family for rollout, family in quotes.items() if rollout not in valid}
    output = {
        "seen_sandbox": Counter(sandbox.values()),
        "quote_rollouts": Counter(quotes.values()),
        "quarantined": Counter(retry.values()),
        "padding": Counter(padding[r] for r in padding.keys() - valid.keys()),
        "clean_sandbox": Counter(family for _, family, _ in valid.values() if family in campaign.SANDBOX_FAMILIES),
        "pilot_seen": Counter(pilot_seen.values()),
        "pilot_quotes": Counter(pilot_quotes.values()),
        "pilot_valid": Counter(family for _, family, _ in pilot_valid.values()),
        "retry_rollouts": retry,
    }
    common.StoragePath(AUDIT_PATH).write_text(json.dumps(output))
    previously_selected = set()
    original_block = json.loads(common.StoragePath(f"{block1.ROOT}/final-bank.json").read_text())
    reserved = set(original_block["rollout_ids"])
    summaries = []
    for number in (2, 3):
        prefix = f"{campaign.ROOT}/block-{number:02d}"
        bank = common.StoragePath(f"{prefix}/bank.json")
        if not bank.exists():
            continue
        history = common.StoragePath(f"{prefix}/bank-before-workspace-v2.json")
        if not history.exists():
            history.write_text(bank.read_text())
        original = json.loads(history.read_text())
        current = json.loads(bank.read_text())
        if current.get("status") == "released":
            continue
        preferred = current if current.get("status") == "independent_review_required" else original
        retained = []
        families = Counter()
        by_task = Counter()
        used = reserved | previously_selected
        for rollout in [*preferred["rollout_ids"], *valid]:
            if rollout in used or rollout not in valid:
                continue
            if len(retained) == campaign.BLOCK_SIZE:
                break
            task, family, _ = valid[rollout]
            if by_task[task] >= block1.TASK_CAP or (family == "ifeval" and families[family] >= 250):
                continue
            used.add(rollout)
            retained.append(rollout)
            by_task[task] += 1
            families[family] += 1
        previously_selected.update(retained)
        unsafe = {r for r in preferred["rollout_ids"] if r not in valid}
        hold = {
            "status": "independent_review_required",
            "reason": "workspace guidance or numbered keyword padding",
            "replaced_frozen_members": len(set(original["rollout_ids"]) - set(retained)),
        }
        common.StoragePath(f"{prefix}/hold.json").write_text(json.dumps(hold))
        bank.write_text(json.dumps({"count": len(retained), "by_family": families, "rollout_ids": retained, **hold}))
        summaries.append(
            {
                "block": number,
                "quarantined": Counter(seen.get(r, "unknown") for r in unsafe),
                "quote_rejects": Counter(quotes[r] for r in unsafe if r in quotes),
                "padding": Counter(padding[r] for r in unsafe & padding.keys()),
                "count": len(retained),
                "by_family": families,
            }
        )
    print("WORKSPACE_GUIDANCE_SWEEP", json.dumps({k: v for k, v in output.items() if k != "retry_rollouts"}), flush=True)
    print("WORKSPACE_GUIDANCE_BLOCKS", json.dumps(summaries), flush=True)


def package_revalidated_block(number: int, workers: int) -> None:
    """Package a fresh spot check from the held block without clearing the hold."""
    bank = json.loads(common.StoragePath(f"{campaign.ROOT}/block-{number:02d}/bank.json").read_text())
    expected = set(bank["rollout_ids"])
    if bank.get("status") != "independent_review_required" or len(expected) != campaign.BLOCK_SIZE:
        raise ValueError("the held block must contain 1,000 revalidated rollouts")
    _, _, _, valid = scan(campaign_paths(), workers, sandbox_only=False)
    if not expected <= valid.keys():
        raise ValueError("the held block changed since its audit")
    paths = defaultdict(set)
    for rollout in expected:
        paths[valid[rollout][2]].add(rollout)
    rows = [row for path, ids in paths.items() for row in common.jsonl_gz(path) if row["rollout_id"] in ids]
    if len(rows) != len(expected):
        raise ValueError("the held block contains duplicate or missing review rows")
    campaign.package_review(
        rows, f"block-{number:02d}-workspace-v3", campaign.FINAL_SEED + 200 + number, workers, include_swe=True
    )


def package_harness_pilot(workers: int) -> None:
    """Send every admissible result from the matched harness-only pilot to review packaging."""
    _, _, _, valid = scan([f"{campaign.ROOT}/{SANDBOX_PILOT}"], workers, sandbox_only=True)
    accepted = [
        row
        for path in sorted({item[2] for item in valid.values()})
        for row in common.jsonl_gz(path)
        if row["rollout_id"] in valid and valid[row["rollout_id"]][2] == path
    ]
    campaign.package_review(accepted, SANDBOX_PILOT, campaign.FINAL_SEED + 210, workers, include_swe=True)


def package_harness_run(workers: int) -> None:
    """Audit the completed harness-only shards and review every new admissible repair."""
    paths = campaign.harness_retry_paths()
    receipts = wave_receipts(paths, workers)
    _, _, _, accepted = scan(paths, workers, sandbox_only=True, exportable=True)
    by_family = defaultdict(Counter)
    for rollout, receipt in receipts.items():
        counts = by_family[receipt["family"]]
        trials = receipt.get("trials", [])
        reasons = {reason for trial in trials for reason in trial.get("validation", {}).get("reasons", ())}
        terminal = set(trials[-1].get("validation", {}).get("reasons", ())) if trials else set()
        counts["attempted"] += 1
        counts["raw_accepted"] += receipt["stage"] == "accepted"
        counts["accepted"] += rollout in accepted
        counts["probing"] += agentic.TOOL_PROBING_ISSUE in reasons
        counts["quote"] += quality.WORKSPACE_GUIDANCE_LEAK_ISSUE in reasons
        counts["terminal_probing"] += receipt["stage"] != "accepted" and agentic.TOOL_PROBING_ISSUE in terminal
        counts["terminal_quote"] += receipt["stage"] != "accepted" and quality.WORKSPACE_GUIDANCE_LEAK_ISSUE in terminal
    print("HARNESS_RUN_RESULTS", json.dumps(by_family), flush=True)
    if set(accepted) - receipts.keys() or any(row["raw_accepted"] != row["accepted"] for row in by_family.values()):
        raise ValueError("at least one saved acceptance does not match the active export screen")

    _, _, _, valid = scan(campaign_paths(), workers, sandbox_only=False, exportable=True)
    excluded = set()
    for manifest in (f"{block1.ROOT}/final-bank.json", f"{campaign.ROOT}/block-02/bank.json"):
        excluded.update(json.loads(common.StoragePath(manifest).read_text())["rollout_ids"])
    if accepted.keys() & excluded:
        raise ValueError("a newly repaired rollout was already released in a previous block")
    candidates = {
        **{
            r: entry
            for r, entry in valid.items()
            if r not in excluded and entry[1] not in campaign.HARNESS_RETRY_FAMILIES
        },
        **accepted,
    }
    paths_by_id = defaultdict(set)
    for rollout, (_, _, path) in candidates.items():
        paths_by_id[path].add(rollout)
    rows = [row for path, ids in paths_by_id.items() for row in common.jsonl_gz(path) if row["rollout_id"] in ids]
    if len(rows) != len(candidates):
        raise ValueError("saved review records contain duplicate or missing rows")
    campaign.package_review(rows, HARNESS_REVIEW, campaign.FINAL_SEED + 211, workers, required=frozenset(accepted))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    audit = phases.add_parser("audit")
    audit.add_argument("--workers", type=int, default=WORKERS)
    repair = phases.add_parser("regenerate")
    repair.add_argument("--workers", type=int, default=WORKERS)
    repair.add_argument("--family", choices=campaign.HARNESS_RETRY_FAMILIES, required=True)
    repair.add_argument("--part", choices=range(campaign.HARNESS_RETRY_PARTS), type=int, required=True)
    review = phases.add_parser("review")
    review.add_argument("--block", type=int, required=True, choices=(2, 3))
    review.add_argument("--workers", type=int, default=WORKERS)
    pilot = phases.add_parser("review-pilot")
    pilot.add_argument("--workers", type=int, default=8)
    harness = phases.add_parser("review-harness-run")
    harness.add_argument("--workers", type=int, default=WORKERS)
    remaining = phases.add_parser("plan-remaining")
    remaining.add_argument("--workers", type=int, default=WORKERS)
    release = phases.add_parser("release-block2")
    release.add_argument("--excluded-rollout", required=True)
    release.add_argument("--workers", type=int, default=WORKERS)
    progress = phases.add_parser("progress")
    progress.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    configure_coreweave_s3()
    if args.phase == "audit":
        quarantine(args.workers)
    elif args.phase == "regenerate":
        regenerate(args.family, args.part, args.workers)
    elif args.phase == "review":
        package_revalidated_block(args.block, args.workers)
    elif args.phase == "review-pilot":
        package_harness_pilot(args.workers)
    elif args.phase == "review-harness-run":
        package_harness_run(args.workers)
    elif args.phase == "plan-remaining":
        plan_remaining(args.workers)
    elif args.phase == "release-block2":
        release_block2(args.excluded_rollout, args.workers)
    else:
        report_progress(args.workers)


if __name__ == "__main__":
    main()
