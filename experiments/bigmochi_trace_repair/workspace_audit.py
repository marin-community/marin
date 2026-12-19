# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Quarantine leaked workspace instructions and recover the campaign's review blocks."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.bigmochi_trace_repair import block1, block1_agentic, campaign, common, quality

AUDIT_PATH = f"{campaign.ROOT}/workspace-guidance-quarantine-v3.json"
RETRY_PREFIXES = ("workspace-v2-retry", "workspace-v3-retry")
RETRY_PARTS = 2
WORKERS = 16
SANDBOX_PILOT = "swe-pilot-1214-harness-only"
PILOTS = ("swe-pilot-1017", "swe-pilot-1214", "swe-pilot-1214-guidance", "swe-pilot-1214-silent-guidance")


def campaign_paths() -> list[str]:
    """Return all wave and remediation checkpoint locations in deterministic order."""
    waves = json.loads(common.StoragePath(f"{campaign.ROOT}/plan.json").read_text())["waves"]
    paths = [
        path
        for number, lanes in enumerate(waves, 1)
        for lane in sorted(lanes)
        for path in campaign.lane_checkpoint_paths(number, lane)
    ]
    paths.extend(
        f"{campaign.ROOT}/{prefix}-{family}-{part}"
        for prefix in RETRY_PREFIXES
        for family in sorted(campaign.SANDBOX_FAMILIES)
        for part in range(RETRY_PARTS)
    )
    return paths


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


def scan(paths: list[str], workers: int, *, sandbox_only: bool) -> tuple[dict, dict, set, dict]:
    """Index admissible versions and record guidance leaks and numbered keyword lists."""
    chunks = [
        str(chunk)
        for path in paths
        for chunk in sorted(common.StoragePath(f"{path}/accepted/*.jsonl.gz").glob(), key=str)
    ]

    def inspect(path: str) -> list[tuple[str, str, str, bool, bool, bool]]:
        result = []
        for row in common.jsonl_gz(path):
            sandbox = row["family"] in campaign.SANDBOX_FAMILIES
            if sandbox_only and not sandbox:
                continue
            leaked = sandbox and has_workspace_quote(row)
            issues = block1.admissibility_issues(row)
            numbered_list = "count padding with a numbered keyword list" in issues
            valid = (
                not leaked
                and not issues
                and row["grade"]["reward"] == 1.0
                and row["new_token_start"] == len(row["prompt_token_ids"])
            )
            result.append((row["rollout_id"], row["task_id"], row["family"], leaked, numbered_list, valid))
        return result

    seen = {}
    quotes = {}
    padding = set()
    valid = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for path, batch in zip(chunks, executor.map(inspect, chunks), strict=True):
            for rollout, task, family, leaked, numbered_list, accepted in batch:
                seen[rollout] = family
                if leaked:
                    quotes[rollout] = family
                if numbered_list:
                    padding.add(rollout)
                if accepted:
                    valid.setdefault(rollout, (task, family, path))
    return seen, quotes, padding, valid


def regenerate(family: str, part: int, workers: int) -> None:
    """Regenerate quarantined wave repairs on the family's existing endpoint."""
    audit = json.loads(common.StoragePath(AUDIT_PATH).read_text())
    rollouts = sorted(rollout for rollout, key in audit["retry_rollouts"].items() if key == family)
    approved = frozenset(rollouts[part::RETRY_PARTS])
    rows = [r for r in block1.candidate_order(campaign.pool_rows()) if r["rollout_id"] in approved]
    if len(rows) != len(approved):
        raise ValueError("some quarantined rollouts are missing from the campaign pool")
    references = {r["task_id"]: r for r in json.loads((block1.INPUTS / "reference_grades.json").read_text())}
    endpoint = "pool-interactive-1214" if family == "swe_rebench" else "pool-interactive-64"
    block1.repair_lane(
        f"{RETRY_PREFIXES[-1]}-{family}-{part}",
        rows,
        {family: len(rows)},
        workers,
        references,
        repair_candidate=partial(block1_agentic.try_trace, approved=approved, reviewed_maintenance=True),
        storage_root=campaign.ROOT,
        endpoint_record=f"{common.OUTPUT}/serving/{endpoint}.json",
        task_cap=len(rows),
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
        "numbered_keyword_lists": len(padding - valid.keys()),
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
                "numbered_keyword_lists": len(unsafe & padding),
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    audit = phases.add_parser("audit")
    audit.add_argument("--workers", type=int, default=WORKERS)
    repair = phases.add_parser("regenerate")
    repair.add_argument("--workers", type=int, default=WORKERS)
    repair.add_argument("--family", choices=sorted(campaign.SANDBOX_FAMILIES), required=True)
    repair.add_argument("--part", choices=range(RETRY_PARTS), type=int, required=True)
    review = phases.add_parser("review")
    review.add_argument("--block", type=int, required=True, choices=(2, 3))
    review.add_argument("--workers", type=int, default=WORKERS)
    pilot = phases.add_parser("review-pilot")
    pilot.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    configure_coreweave_s3()
    if args.phase == "audit":
        quarantine(args.workers)
    elif args.phase == "regenerate":
        regenerate(args.family, args.part, args.workers)
    elif args.phase == "review":
        package_revalidated_block(args.block, args.workers)
    else:
        package_harness_pilot(args.workers)


if __name__ == "__main__":
    main()
