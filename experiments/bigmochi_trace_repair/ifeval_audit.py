# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recheck accepted IFEval checkpoints for structural keyword padding."""

import argparse
import io
import json
import tarfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from time import sleep

from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.bigmochi_trace_repair import block1, campaign, common, quality, workspace_audit

REVIEWED_DEFECT = "72fd8e1175c441fd8c4dc15d53f49510"


def accepted_ifeval() -> dict[str, bool]:
    """Read every saved text checkpoint and identify IFEval rollouts with structural padding."""
    paths = [f"{block1.ROOT}/{lane}" for lane in campaign.TEXT_LANES]
    paths.extend(path for path in workspace_audit.campaign_paths() if path.rsplit("/", 1)[-1].startswith("text-"))
    chunks = [str(chunk) for path in paths for chunk in common.StoragePath(f"{path}/accepted/*.jsonl.gz").glob()]

    def inspect(chunk: str) -> list[tuple[str, bool]]:
        matches = []
        for row in common.jsonl_gz(chunk):
            if row["family"] != "ifeval":
                continue
            turn = row["cut"]["turn"]
            messages = row["messages"]
            prompt = "\n".join(m.get("content") or "" for m in messages[:turn] if m["role"] in {"user", "system"})
            _, _, answer = (messages[turn].get("content") or "").partition(common.END_THINK)
            padded = quality.STRUCTURAL_KEYWORD_PADDING in quality.word_count_padding(prompt, answer)
            matches.append((row["rollout_id"], padded))
        return matches

    checked = {}
    with ThreadPoolExecutor(max_workers=16) as executor:
        for matches in executor.map(inspect, chunks):
            for rollout, padded in matches:
                checked[rollout] = checked.get(rollout, False) or padded
    return checked


def block_membership() -> dict[str, set[str]]:
    """Read the historical and currently approved memberships without changing them."""
    paths = {
        "block1_frozen": (f"{block1.ROOT}/final-bank.json", "rollout_ids"),
        "block1_approved": (f"{block1.ROOT}/final-bank-revalidation.json", "kept"),
        "block2_released": (f"{campaign.ROOT}/block-02/bank.json", "rollout_ids"),
        "block3_frozen": (f"{campaign.ROOT}/block-03/bank.json", "rollout_ids"),
    }
    memberships = {}
    for label, (name, key) in paths.items():
        path = common.StoragePath(name)
        if path.exists():
            memberships[label] = set(json.loads(path.read_text())[key])
    return memberships


def audit() -> None:
    """Record rollout-level exclusions and per-bank coverage for the release pass."""
    checked = accepted_ifeval()
    if not checked.get(REVIEWED_DEFECT):
        raise ValueError("the independently confirmed IFEval padding row did not reproduce")
    flagged = {rollout for rollout, padded in checked.items() if padded}
    memberships = block_membership()
    summary = Counter({label: len(rollouts & checked.keys()) for label, rollouts in memberships.items()})
    hits = {label: sorted(rollouts & flagged) for label, rollouts in memberships.items()}
    report = {"checked": len(checked), "bank_ifeval_checked": summary, "bank_hits": hits, "excluded": sorted(flagged)}
    common.StoragePath(campaign.STRUCTURAL_PADDING_AUDIT).write_text(json.dumps(report))
    print(
        "IFEVAL_STRUCTURAL_AUDIT",
        json.dumps(
            {
                "checked": len(checked),
                "excluded": len(flagged),
                "bank_ifeval_checked": summary,
                "bank_hits": {label: len(rows) for label, rows in hits.items()},
            }
        ),
        flush=True,
    )


def replace_block2_padding() -> None:
    """Replace screened-out Block 2 rows while preserving every retained checkpoint version."""
    audit_record = json.loads(common.StoragePath(campaign.STRUCTURAL_PADDING_AUDIT).read_text())
    flagged = set(audit_record["excluded"])
    memberships = block_membership()
    if memberships["block1_approved"] & flagged:
        raise ValueError("Block 1 has an unreconciled structural padding hit")
    prefix = f"{campaign.ROOT}/block-02"
    bank = common.StoragePath(f"{prefix}/bank.json")
    approval = common.StoragePath(f"{prefix}/release.json")
    hold = common.StoragePath(f"{prefix}/hold.json")
    backup = common.StoragePath(f"{prefix}/bank-before-structural-ifeval.json")
    current = json.loads(bank.read_text())
    if not flagged.intersection(current["rollout_ids"]) and current == json.loads(approval.read_text()):
        return
    if not backup.exists():
        backup.write_text(json.dumps(current))
    original = json.loads(backup.read_text())
    if original["status"] != "released" or original["count"] != campaign.BLOCK_SIZE:
        raise ValueError("the source Block 2 bank is not an approved 1,000-row release")
    removed = flagged & set(original["rollout_ids"])
    if not removed:
        return
    hold.write_text(json.dumps({"reason": "structural IFEval exclusions"}))
    _, _, _, valid = workspace_audit.scan(workspace_audit.campaign_paths(), 16, sandbox_only=False, exportable=True)
    kept = [rollout for rollout in original["rollout_ids"] if rollout not in removed]
    if set(kept) - valid.keys():
        raise ValueError("another retained Block 2 row failed revalidation")
    by_task = Counter(valid[rollout][0] for rollout in kept)
    by_family = Counter(valid[rollout][1] for rollout in kept)
    used = flagged | set().union(*memberships.values()) | set(original["rollout_ids"])
    checkpoints = {rollout: original["checkpoint_by_rollout"][rollout] for rollout in kept}
    replacements = Counter()
    for target in ({"ifeval"}, block1.TEXT_FAMILIES, {"calibforge"}):
        for rollout, (task, family, path) in valid.items():
            if len(kept) == campaign.BLOCK_SIZE:
                break
            if (
                family not in target
                or rollout in used
                or by_task[task] >= block1.TASK_CAP
                or (family == "ifeval" and by_family[family] >= 250)
            ):
                continue
            kept.append(rollout)
            used.add(rollout)
            by_task[task] += 1
            by_family[family] += 1
            replacements[family] += 1
            checkpoints[rollout] = path
    if len(set(kept)) != campaign.BLOCK_SIZE:
        raise ValueError("could not refill the padding exclusions with screened reserves")
    padding_removed = {**original["padding_removed"], quality.STRUCTURAL_KEYWORD_PADDING: len(removed)}
    updated = {
        **original,
        "rollout_ids": kept,
        "by_family": by_family,
        "checkpoint_by_rollout": checkpoints,
        "padding_removed": padding_removed,
        "review": original["review"] + "; structural IFEval re-sweep applied after the harness review",
    }
    serialized = json.dumps(updated)
    bank.write_text(serialized)
    approval.write_text(serialized)
    hold.rm()
    print(
        "IFEVAL_BLOCK2_REPLACED",
        json.dumps({"removed": len(removed), "replacements": replacements, "count": len(kept)}),
        flush=True,
    )


def freeze_block3() -> None:
    """Freeze only a full guarded Block 3, using saved checkpoints from live lanes."""
    record = json.loads(common.StoragePath(campaign.STRUCTURAL_PADDING_AUDIT).read_text())
    flagged = set(record["excluded"])
    banks = block_membership()
    active_hits = flagged & (banks["block1_approved"] | banks["block2_released"])
    if active_hits:
        raise ValueError("replace released padding exclusions before freezing Block 3")
    waves = json.loads(common.StoragePath(f"{campaign.ROOT}/plan.json").read_text())["waves"]
    while True:
        if campaign.collect_block(3, len(waves), 16, allow_partial=False, available_checkpoints=True):
            return
        complete = all(
            campaign.completed_lane_paths(number, lane) for number, lanes in enumerate(waves, 1) for lane in lanes
        )
        if complete:
            print("BLOCK3_SHORTFALL all original wave checkpoints are complete", flush=True)
            return
        sleep(90)


def final_review_families(round_name: str) -> dict[str, str]:
    sample = common.StoragePath(f"{common.OUTPUT}/spotcheck/{round_name}/sample.tar.gz").read_bytes()
    with tarfile.open(fileobj=io.BytesIO(sample), mode="r:gz") as archive:
        with archive.extractfile("manifest.json") as manifest:
            return {row["rollout_id"]: row["family"] for row in json.load(manifest)["rows"]}


def final_review_ids(round_name: str) -> set[str]:
    return set(final_review_families(round_name))


def freeze_final_block3(
    defects: frozenset[str] = frozenset(), round_number: int = 1, *, risk_audit: bool = False
) -> None:
    """Freeze the exhausted campaign remainder for independent review."""
    report = json.loads(common.StoragePath(campaign.STRUCTURAL_PADDING_AUDIT).read_text())
    banks = block_membership()
    if set(report["excluded"]) & (banks["block1_approved"] | banks["block2_released"]):
        raise ValueError("the earlier releases still contain a structural padding exclusion")
    waves = json.loads(common.StoragePath(f"{campaign.ROOT}/plan.json").read_text())["waves"]
    previous_draw = set()
    quarantine = set(defects)
    review_name = "block-03-final"
    if defects:
        bank = json.loads(common.StoragePath(f"{campaign.ROOT}/block-03/bank.json").read_text())
        if not defects <= set(bank["rollout_ids"]):
            raise ValueError("independently confirmed defects must be members of the frozen block")
        for number in range(2, round_number):
            previous_bank = common.StoragePath(
                f"{campaign.ROOT}/block-03/bank-before-block-03-final-review-{number:02d}.json"
            )
            quarantine.update(set(json.loads(previous_bank.read_text())["rollout_ids"]) - set(bank["rollout_ids"]))
        review_name = f"block-03-final-review-{round_number:02d}"
        for number in range(1, round_number):
            previous_name = "block-03-final" if number == 1 else f"block-03-final-review-{number:02d}"
            previous_draw.update(final_review_ids(previous_name))
        if not defects <= previous_draw:
            raise ValueError("independently confirmed defects must appear in the earlier review samples")
        counts = Counter()
        scanned = set()
        detected = set()
        for path in sorted(set(bank["checkpoint_by_rollout"].values())):
            for row in common.jsonl_gz(path):
                rollout = row["rollout_id"]
                if bank["checkpoint_by_rollout"].get(rollout) != path:
                    continue
                scanned.add(rollout)
                if issues := block1.admissibility_issues(row):
                    counts.update(issues)
                    detected.add(rollout)
        if scanned != set(bank["rollout_ids"]):
            raise ValueError("the final bank changed during the defect sweep")
        quarantine.update(detected)
        print(
            "FINAL_DEFECT_SWEEP",
            json.dumps(
                {
                    "scanned": len(scanned),
                    "quarantined": len(quarantine),
                    "reviewed_detected": len(defects & detected),
                    "reasons": counts,
                }
            ),
            flush=True,
        )
    if not campaign.collect_block(
        3,
        len(waves),
        16,
        allow_partial=True,
        available_checkpoints=True,
        final_campaign=True,
        final_review=review_name,
        quarantine=frozenset(quarantine),
        previous_draw=frozenset(previous_draw),
        review_families=frozenset({"ifeval", "swe_rebench"}) if risk_audit else frozenset(),
    ):
        raise ValueError("the final block contains no eligible repairs")


def package_reviewed_final(defects: frozenset[str], round_number: int) -> None:
    """Remove independently confirmed risk-audit defects, then package a fresh standard draw."""
    prefix = f"{campaign.ROOT}/block-03"
    target = common.StoragePath(f"{prefix}/bank.json")
    bank = json.loads(target.read_text())
    previous = f"block-03-final-review-{round_number - 1:02d}"
    if round_number < 6 or bank.get("review_round") != previous or bank.get("status") != "independent_review_required":
        raise ValueError("final risk-audit membership is missing")
    if not defects <= final_review_ids(previous):
        raise ValueError("a reported defect was not part of the previous review")
    earlier = set().union(
        *(
            final_review_ids(name)
            for name in (
                "block-03-final",
                "block-03-final-review-02",
                "block-03-final-review-03",
                "block-03-final-review-04",
            )
        )
    )
    if round_number > 6:
        earlier.update(final_review_ids(previous))
    paths = {rollout: path for rollout, path in bank["checkpoint_by_rollout"].items() if rollout not in defects}
    rows = []
    seen = set()
    rejected = Counter()
    for path in sorted(set(paths.values())):
        for row in common.jsonl_gz(path):
            rollout = row["rollout_id"]
            if paths.get(rollout) != path:
                continue
            if rollout in seen:
                raise ValueError("a reviewed checkpoint contains a duplicate rollout")
            seen.add(rollout)
            if issues := block1.admissibility_issues(row):
                rejected.update(issues)
                continue
            rows.append(row)
    retained = {row["rollout_id"] for row in rows}
    if seen != paths.keys() or len(retained - earlier) < 100:
        raise ValueError("the reviewed bank cannot provide a fresh full sample")
    kept = [rollout for rollout in bank["rollout_ids"] if rollout in retained]
    paths = {rollout: paths[rollout] for rollout in kept}
    name = f"block-03-final-review-{round_number:02d}"
    families = Counter(row["family"] for row in rows)
    common.StoragePath(f"{prefix}/bank-before-{name}.json").write_text(json.dumps(bank))
    target.write_text(
        json.dumps(
            {
                **bank,
                "count": len(kept),
                "rollout_ids": kept,
                "by_family": families,
                "checkpoint_by_rollout": paths,
                "review_round": name,
            }
        )
    )
    print("FINAL_RISK_QUARANTINE", json.dumps({"confirmed": len(defects), "additional_screens": rejected}))
    print("CAMPAIGN_BLOCK_FROZEN", json.dumps({"block": 3, "count": len(kept), "families": families}), flush=True)
    campaign.package_review(rows, name, campaign.FINAL_SEED + round_number, 16, excluded=frozenset(earlier))


def quarantine_final_recheck(defects: frozenset[str]) -> None:
    """Remove reclassified earlier findings without changing the disjoint review sample."""
    prefix = f"{campaign.ROOT}/block-03"
    target = common.StoragePath(f"{prefix}/bank.json")
    bank = json.loads(target.read_text())
    if bank["status"] != "independent_review_required" or bank["review_round"] != "block-03-final-review-06":
        raise ValueError("the final draw has not been prepared")
    earlier = final_review_families("block-03-final-review-02") | final_review_families("block-03-final-review-03")
    sample = final_review_ids(bank["review_round"])
    if not defects or not defects <= earlier.keys() or defects & sample or len(sample) != 100:
        raise ValueError("a reclassified finding is outside the earlier review or overlaps the final draw")
    removed = defects.intersection(bank["rollout_ids"])
    kept = [rollout for rollout in bank["rollout_ids"] if rollout not in removed]
    if not sample <= set(kept):
        raise ValueError("the final sample differs from the retained bank")
    families = Counter(bank["by_family"])
    families.subtract(earlier[rollout] for rollout in removed)
    if removed:
        common.StoragePath(f"{prefix}/bank-before-final-recheck.json").write_text(json.dumps(bank))
        target.write_text(
            json.dumps(
                {
                    **bank,
                    "count": len(kept),
                    "rollout_ids": kept,
                    "by_family": +families,
                    "checkpoint_by_rollout": {rollout: bank["checkpoint_by_rollout"][rollout] for rollout in kept},
                }
            )
        )
    print(
        "FINAL_RECHECK_QUARANTINE", json.dumps({"removed": sorted(removed), "count": len(kept), "families": +families})
    )


def report_final() -> None:
    """Count distinct original outcomes and separate terminal validation reasons."""
    waves = json.loads(common.StoragePath(f"{campaign.ROOT}/plan.json").read_text())["waves"]
    planned = {rollout for wave in waves for ids in wave.values() for rollout in ids}
    paths = workspace_audit.campaign_paths()
    receipts = workspace_audit.wave_receipts(paths, 16)
    _, _, _, valid = workspace_audit.scan(paths, 16, sandbox_only=False)
    dispositions = Counter()
    accepted = Counter()
    rejected = Counter()
    validation = Counter()
    for rollout in planned & receipts.keys():
        receipt = receipts[rollout]
        dispositions[receipt["family"]] += 1
        if rollout in valid:
            accepted[receipt["family"]] += 1
            continue
        stage = receipt["stage"]
        rejected[stage if stage != "accepted" else "accepted checkpoint failed screening"] += 1
        if stage == "validate" and (trials := receipt.get("trials")):
            reasons = trials[-1].get("validation", {}).get("reasons", ())
            validation.update(set(reasons))
    print(
        "FINAL_CAMPAIGN_SUMMARY",
        json.dumps(
            {
                "pool": len(planned),
                "dispositions": dispositions,
                "screened": accepted,
                "rejected": rejected,
                "validation_reasons": validation,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--freeze-block3", action="store_true")
    operation.add_argument("--final-block3", action="store_true")
    operation.add_argument("--report-final", action="store_true")
    operation.add_argument("--package-reviewed-final", action="store_true")
    operation.add_argument("--quarantine-final-recheck", action="store_true")
    operation.add_argument("--replace-block2", action="store_true")
    parser.add_argument("--review-round", type=int, default=1)
    parser.add_argument("--quarantine", action="append", default=[])
    parser.add_argument("--risk-audit", action="store_true")
    args = parser.parse_args()
    configure_coreweave_s3()
    if args.freeze_block3:
        freeze_block3()
    elif args.final_block3:
        if bool(args.quarantine) != (args.review_round > 1):
            parser.error("A fresh final review round requires the prior review's defective rollout IDs")
        freeze_final_block3(frozenset(args.quarantine), args.review_round, risk_audit=args.risk_audit)
    elif args.package_reviewed_final:
        package_reviewed_final(frozenset(args.quarantine), max(6, args.review_round))
    elif args.quarantine_final_recheck:
        quarantine_final_recheck(frozenset(args.quarantine))
    elif args.report_final:
        report_final()
    elif args.replace_block2:
        replace_block2_padding()
    else:
        audit()
