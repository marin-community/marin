# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rewind and repair the Block 1 sandbox cohorts."""

import argparse
import json
import logging
import re
from collections import Counter, deque
from dataclasses import asdict
from functools import partial
from pathlib import Path

from rigging.filesystem.s3_compat import configure_coreweave_s3
from taskcompendium.models import NoGrader

from experiments.bigmochi_trace_repair import (
    agentic,
    assemble,
    block1,
    block1_machine_audit,
    common,
    deepseek_continue,
    prepare,
    run,
)
from experiments.bigmochi_trace_repair.repair import TRANSCRIPT_INDEX, Cut, thinking_prefix

logger = logging.getLogger(__name__)

LANE = "agentic-rewind-pilot"
SANDBOX_PLACES = 196
PIVOT_GUIDANCE = (
    "Reconsider a concrete choice already visible in the retained reasoning. State in first person why another approach "
    "is warranted by the prompt and observations already available. Carry out one specific planning or diagnostic step "
    "that informs the next command. At the first turn reason directly from the task and the retained initial thought."
)
FIRST_DECISION_RETRY = (
    "This is the opening decision before any shell command. Build a tentative plan from the task's own statements "
    "and the short opening thought. State which observation you will obtain first and why it would matter."
)
SWE_GUIDANCE_VERSION = 2
BIG_MOCHI_TURNS = 128
CALIBFORGE_TIMEOUT = 45 * 60
BIG_MOCHI_TIMEOUT = 180 * 60
BIG_MOCHI_TRIAL_TTL_MINUTES = 240
THOUGHT_BOUNDARY = re.compile(r"(?:[.!?](?=\s|$)|\n)")


def early_cut(conversation: list[dict], recorded: list[dict], turn: int, reason: str) -> Cut | None:
    """Keep the opening sentence or the first few archived tokens of a reasoning block."""
    served = conversation[turn]["served_text"]
    tokens = (recorded[turn].get("generation") or {}).get("response_token_ids") or []
    if not served.startswith(common.START_THINK) or len(tokens) < 7:
        return None
    thinking = thinking_prefix(conversation[turn], len(served))
    boundary = THOUGHT_BOUNDARY.search(thinking)
    target = len(common.START_THINK) + min(boundary.end() if boundary else len(thinking), 160)
    stop = assemble.token_offset(tokens, target, served)
    end = len(common.START_THINK) + len(thinking)
    offset = next(
        (
            len(decoded)
            for count in range(max(6, stop), 5, -1)
            if len(tokens) > count
            and (decoded := common.decode(tokens[:count], skip_special_tokens=False))
            and len(common.START_THINK) < len(decoded) < end
            and served.startswith(decoded)
        ),
        None,
    )
    if offset is None:
        return None
    return Cut(turn, offset, reason, "", thinking[:100].splitlines()[0] if thinking else "")


def rewind_points(conversation: list[dict], recorded: list[dict], late: Cut | None) -> deque[tuple[int, Cut]]:
    """Choose the prior decision, earlier decisions by halves, and the first reasoning block."""
    decisions = [i for i, entry in enumerate(conversation) if entry.get("role") == "assistant" and entry.get("thinking")]
    if not decisions:
        return deque()
    first = decisions[0]
    first_command = next((i for i, entry in enumerate(conversation) if agentic.calls_of(entry)), len(conversation))
    first_cut = early_cut(conversation, recorded, first, "first_reasoning") if first <= first_command else None
    points = [(1, late)] if late and (first_cut is None or late != first_cut) else []
    previous = [turn for turn in decisions if turn > first and (late is None or turn < late.turn)]
    if previous:
        index = len(previous) - 1
        rung = 2
        while index >= 0:
            cut = early_cut(conversation, recorded, previous[index], "earlier_decision")
            if cut is not None:
                points.append((rung, cut))
                rung = 3
            index = (index - 1) // 2
    if first_cut is not None:
        if late and (late.turn, late.char_offset) <= (first_cut.turn, first_cut.char_offset):
            points = [(4, late)]
        else:
            points.append((4, first_cut))
    return deque(points)


def continuation_budget(raw: dict, family: str) -> agentic.ContinuationBudget:
    """Use archived limits when present and the original Big Mochi family settings otherwise."""
    settings = raw.get("sampling") or {}
    if isinstance(settings, str):
        settings = json.loads(settings)
    limits = settings.get("limits") or settings
    seconds = CALIBFORGE_TIMEOUT if family == "calibforge" else BIG_MOCHI_TIMEOUT
    return agentic.ContinuationBudget(
        int(limits.get("max_turns") or BIG_MOCHI_TURNS),
        float(limits.get("total_turn_timeout") or seconds),
        reasoning_across_turns=True,
    )


def rewind_before_mismatch(
    points: deque[tuple[int, Cut]], comparison: dict, conversation: list[dict], recorded: list[dict]
) -> deque[tuple[int, Cut]]:
    """Drop known-divergent starts and preserve the history immediately before the first changed call."""
    mismatch = next((item["turn"] for item in comparison.get("mismatches", []) if item.get("turn") is not None), None)
    if mismatch is None:
        return points
    earlier = deque((rung, cut) for rung, cut in points if cut.turn <= mismatch)
    if not earlier or earlier[0][1].turn != mismatch:
        before_call = early_cut(conversation, recorded, mismatch, "before_replay_divergence")
        if before_call is not None:
            earlier.appendleft((3, before_call))
    return earlier


def try_trace(
    candidate: dict,
    endpoint: common.Endpoint,
    references: dict,
    *,
    approved: frozenset[str],
    early_proof: bool = False,
    reviewed_maintenance: bool = False,
) -> tuple[dict, dict | None]:
    """Follow the rewind ladder until one sample passes all guards or the last start is exhausted."""
    receipt = {key: candidate[key] for key in ("family", "task_id", "rollout_id", "attempt_id")}
    receipt["quality_version"] = block1.QUALITY_VERSION
    receipt["model"] = endpoint.model
    family = receipt["family"]
    if family == "swe_rebench":
        receipt["swe_guidance_version"] = SWE_GUIDANCE_VERSION
    if receipt["rollout_id"] not in approved:
        return {**receipt, "stage": "scope"}, None
    try:
        raw, compact, spec = block1.extract(candidate, references)
        if not block1.scope_ok(compact, machine=True):
            return {**receipt, "stage": "scope"}, None
        if reviewed_maintenance and not block1_machine_audit.maintenance_scope_ok(compact):
            return {**receipt, "stage": "scope"}, None
        if isinstance(spec.grader, NoGrader) or (compact.get("reference") or {}).get("reference_ok") is False:
            return {**receipt, "stage": "broken_task"}, None
        if agentic.resolve_shell_tool(spec, agentic.ShellToolConfig()) is None:
            return {**receipt, "stage": "unsupported_harness"}, None
        conversation = compact["messages"]
        recorded = raw["conversations"][-1]["messages"]
        budget = continuation_budget(raw, family)
        deployment = agentic.daytona_deployment(ttl_minutes=BIG_MOCHI_TRIAL_TTL_MINUTES)
        first_sample = (
            None
            if early_proof
            else run.repair_row(
                compact,
                endpoint,
                spec,
                steering="",
                round4=True,
                deployment=deployment,
                min_reasoning_chars=deepseek_continue.BLOCK1_MIN_REASONING_CHARS,
                pivot_guidance=PIVOT_GUIDANCE,
                budget=budget,
            )
        )
        late = (
            Cut(**{key: first_sample.cut[key] for key in ("turn", "char_offset", "failure_type", "analysis", "quote")})
            if first_sample and first_sample.cut
            else None
        )
        points = rewind_points(conversation, recorded, late)
        if early_proof:
            points = deque((rung, cut) for rung, cut in points if rung == 4)
        trials = [{"rung": 1, "stage": first_sample.stage or "cut"}] if first_sample and not late else []
        while points:
            rung, cut = points.popleft()
            for sample in (1, 2):
                if first_sample is not None and cut == late:
                    result, first_sample = first_sample, None
                else:
                    result = run.repair_row(
                        compact,
                        endpoint,
                        spec,
                        steering="",
                        round4=True,
                        deployment=deployment,
                        min_reasoning_chars=deepseek_continue.BLOCK1_MIN_REASONING_CHARS,
                        forced_cut=cut,
                        pivot_guidance=(
                            PIVOT_GUIDANCE + " " + FIRST_DECISION_RETRY if rung == 4 and sample == 2 else PIVOT_GUIDANCE
                        ),
                        budget=budget,
                    )
                grade = result.grade or {}
                stage = result.stage or "grade"
                trial = {
                    "rung": rung,
                    "cut_turn": cut.turn,
                    "sample": sample,
                    "stage": stage,
                    "reward": grade.get("reward"),
                }
                trials.append(trial)
                if result.validation:
                    trial["validation"] = result.validation
                if result.detail:
                    trial["detail"] = result.detail[:500]
                if grade:
                    trial["grade_status"] = grade.get("status")
                    if grade.get("reason"):
                        trial["grade_reason"] = str(grade["reason"])[:500]
                if result.replay:
                    trial["replay"] = {
                        key: result.replay.get(key)
                        for key in ("recorded", "replayed", "mismatch_count", "normalized_count")
                    }
                if stage == "replay":
                    points = rewind_before_mismatch(points, result.replay or {}, conversation, recorded)
                    break
                if result.status != "running" or grade.get("reward") != 1.0:
                    if grade.get("status") == "grading_error":
                        trial["stage"] = "grader_error"
                        trial["detail"] = str(grade.get("reason") or "grader error")[:500]
                    continue
                try:
                    joined = assemble.assemble_one(raw, {**candidate, **asdict(result), "model": endpoint.model})
                except ValueError as error:
                    trial.update(stage="assembly:rejected", detail=str(error)[:200])
                    continue
                if joined["assembly"] != "joined":
                    trial.update(stage=f"assembly:{joined['assembly']}", detail=joined["reason"])
                    continue
                joined["continuation"].pop("prompt_tail_ids", None)
                joined.pop("trace_text")
                joined.update(repair_version="block1-agentic-rewind-v3", quality_version=block1.QUALITY_VERSION)
                if not block1.admissible(joined) or agentic.post_cut_shell_probe(joined["messages"], cut.turn):
                    trial["stage"] = "checkpoint_validation"
                    continue
                kept_turns = sum(entry["role"] == "assistant" for entry in conversation[: cut.turn])
                all_turns = sum(entry["role"] == "assistant" for entry in conversation)
                kept_tokens = (
                    sum(entry["response_tokens"] for entry in conversation[: cut.turn]) + joined["cut"]["token_offset"]
                )
                total_tokens = sum(entry["response_tokens"] for entry in conversation)
                rewind = {
                    "rung": rung,
                    "cut_turn": cut.turn,
                    "mochi_turn_share": kept_turns / all_turns,
                    "mochi_response_token_share": kept_tokens / total_tokens,
                    "samples_used": len(trials),
                }
                joined["continuation"]["rewind"] = rewind
                receipt.update(rewind, stage="accepted", trials=trials)
                trial["stage"] = "accepted"
                return receipt, joined
        return {**receipt, "stage": trials[-1]["stage"] if trials else "cut", "trials": trials}, None
    except (FileNotFoundError, StopIteration) as error:
        logger.warning("missing archived input for %s (%s)", receipt["rollout_id"], type(error).__name__)
        return {**receipt, "stage": "archive_missing"}, None
    except Exception as error:
        logger.warning("agentic repair failed for %s (%s)", receipt["rollout_id"], type(error).__name__)
        return {**receipt, "stage": f"error:{type(error).__name__}"}, None


def summarize(cohort: list[dict], lane: str) -> None:
    """Report acceptance by family and rung and the remaining causes."""
    receipts = {
        row["rollout_id"]: row
        for path in common.StoragePath(f"{block1.ROOT}/{lane}/receipts/*.jsonl.gz").glob()
        for row in common.jsonl_gz(str(path))
    }
    accepted = Counter((row["family"], row["rung"]) for row in receipts.values() if row["stage"] == "accepted")
    rejected = Counter((row["family"], row["stage"]) for row in receipts.values() if row["stage"] != "accepted")
    for row in cohort:
        if row["rollout_id"] not in receipts:
            rejected[row["family"], "task_cap"] += 1
    validation = Counter(
        (row["family"], trial["rung"], reason)
        for row in receipts.values()
        for trial in row.get("trials", [])
        if trial["stage"] == "validate"
        for reason in trial.get("validation", {}).get("reasons", [trial.get("detail", "unrecorded")])
    )
    summary = {
        "attempted": len(receipts),
        "accepted_by_family": {
            family: sum(count for (accepted_family, _), count in accepted.items() if accepted_family == family)
            for family in sorted({row["family"] for row in cohort})
        },
        "accepted_by_family_and_rung": {
            f"{family}/rung-{rung}": count for (family, rung), count in sorted(accepted.items())
        },
        "rejected": {f"{family}/{stage}": count for (family, stage), count in sorted(rejected.items())},
        "broken_task_ids": sorted({row["task_id"] for row in receipts.values() if row["stage"] == "broken_task"}),
        "validate_reasons": [(*key, count) for key, count in sorted(validation.items())],
        "traces_with_full_context": sum(
            any(trial["stage"] == "context_full" for trial in row.get("trials", ())) for row in receipts.values()
        ),
    }
    common.StoragePath(f"{block1.ROOT}/{lane}/rewind-summary.json").write_text(json.dumps(summary))
    print("BLOCK1_AGENTIC_REWIND", json.dumps(summary), flush=True)


def proof_cohort(cohort: list[dict], approved: frozenset[str], per_family: int) -> list[dict]:
    """Select distinct reviewed tasks, favoring tasks with a full-credit archived Mochi run."""
    candidates = [
        row for row in cohort if row["rollout_id"] in approved and row["family"] in {"swe_rebench", "taskforge"}
    ]
    tasks = {row["task_id"] for row in candidates}
    successes = Counter(
        row["task_id"]
        for row in common.read_table(prepare.ATTEMPTS, columns=["task_id"], filters=[("reward", "=", 1.0)]).to_pylist()
        if row["task_id"] in tasks
    )
    receipts = {
        row["rollout_id"]: row
        for path in common.StoragePath(f"{block1.ROOT}/agentic-rewind-pilot-v2/receipts/*.jsonl.gz").glob()
        for row in common.jsonl_gz(str(path))
    }
    ranking = {"validate": 0, "continue": 1, "grader_error": 2}
    picked = []
    for family in ("taskforge", "swe_rebench"):
        by_task = {}
        ranked = sorted(
            (row for row in candidates if row["family"] == family),
            key=lambda row: (
                -successes[row["task_id"]],
                ranking.get(receipts[row["rollout_id"]]["stage"], 3),
                row["rollout_id"],
            ),
        )
        for row in ranked:
            by_task.setdefault(row["task_id"], row)
        picked.extend(list(by_task.values())[:per_family])
    print(
        "AGENTIC_PROOF_DRAW",
        json.dumps(
            [
                {
                    "family": row["family"],
                    "rollout_id": row["rollout_id"],
                    "task_id": row["task_id"],
                    "full_credit_archived": successes[row["task_id"]],
                }
                for row in picked
            ]
        ),
        flush=True,
    )
    return picked


def full_block(
    rows: list[dict],
    cohort: list[dict],
    approved: frozenset[str],
    reviewed_tasks: dict[str, list[str]],
    references: dict,
    *,
    pilot: str,
    lane: str,
    workers: int,
    excluded_pilot_rollouts: frozenset[str] = frozenset(),
    recover_from: str | None = None,
) -> None:
    """Fill the sandbox allocation from reviewed tasks after a successful frozen rerun."""
    families = {row["family"] for row in cohort}
    summary = json.loads(common.StoragePath(f"{block1.ROOT}/{pilot}/rewind-summary.json").read_text())
    seed = list(block1.accepted_rows([pilot]))
    pilot_counts = Counter(row["family"] for row in seed)
    if summary["attempted"] != len(cohort) or pilot_counts != summary["accepted_by_family"]:
        raise ValueError("the pilot summary does not match its checked checkpoints")
    if pilot_counts.keys() != families or any(row["rollout_id"] not in approved for row in seed):
        raise ValueError("the frozen pilot must have an approved acceptance from each sandbox family")

    pilot_seed_ids = {row["rollout_id"] for row in seed}
    if not excluded_pilot_rollouts <= pilot_seed_ids:
        raise ValueError("review exclusions must identify accepted pilot rows")
    seed = [
        row
        for row in seed
        if row["rollout_id"] not in excluded_pilot_rollouts
        and not TRANSCRIPT_INDEX.search(row.get("rewrite") or "")
        and not agentic.post_cut_shell_probe(row.get("messages", []), row.get("cut", {}).get("turn", 0))
    ]
    pilot_counts = Counter(row["family"] for row in seed)
    recovered = []
    rejected_recovery = Counter()
    if recover_from:
        for row in block1.accepted_rows([recover_from]):
            if row["rollout_id"] in pilot_seed_ids:
                continue
            if agentic.post_cut_shell_probe(row["messages"], row["cut"]["turn"]):
                rejected_recovery[row["family"]] += 1
                continue
            recovered.append(row)

    if reviewed_tasks.keys() != families or any(not tasks for tasks in reviewed_tasks.values()):
        raise ValueError("reviewed task IDs are required for all sandbox families")
    reviewed = {(family, task_id) for family, task_ids in reviewed_tasks.items() for task_id in task_ids}
    pool_tasks = {(row["family"], row["task_id"]) for row in rows}
    if not reviewed <= pool_tasks:
        raise ValueError("reviewed task IDs must match their family in the frozen pool")
    pilot_ids = {row["rollout_id"] for row in cohort}
    candidates = block1.candidate_order(
        [
            row
            for row in rows
            if (row["family"], row["task_id"]) in reviewed
            and row["task_id"] not in block1.INVALID_TASKS
            and row["rollout_id"] not in pilot_ids
        ]
    )
    limits = block1.slots(rows, families, SANDBOX_PLACES)
    # The pilot oversamples TaskForge, so its accepted repairs can fill more than its pool-share allocation.
    fixed = {family: count for family, count in pilot_counts.items() if count > limits[family]}
    if fixed:
        remaining = block1.slots(rows, families - fixed.keys(), SANDBOX_PLACES - sum(fixed.values()))
        limits = {**remaining, **fixed}
    print(
        "BLOCK1_AGENTIC_SCALE",
        json.dumps(
            {
                "pilot": pilot,
                "seed": pilot_counts,
                "recovered": Counter(row["family"] for row in recovered),
                "rejected_recovery": rejected_recovery,
                "excluded_seed_rollouts": sorted(pilot_seed_ids - {row["rollout_id"] for row in seed}),
                "limits": limits,
                "candidates": len(candidates),
            }
        ),
        flush=True,
    )
    seed.extend(recovered)
    seed_path = f"{block1.ROOT}/{lane}/accepted/0000.jsonl.gz"
    if common.StoragePath(seed_path).exists():
        if {row["rollout_id"] for row in common.jsonl_gz(seed_path)} != {row["rollout_id"] for row in seed}:
            raise ValueError("the existing full block started with a different reviewed pilot seed")
    else:
        block1.write_rows(seed_path, seed)
    block1.repair_lane(
        lane,
        candidates,
        limits,
        workers,
        references,
        repair_candidate=partial(
            try_trace,
            approved=frozenset(row["rollout_id"] for row in candidates),
            reviewed_maintenance=True,
        ),
        total_limit=SANDBOX_PLACES,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--approved", type=Path, required=True)
    parser.add_argument("--lane", default=LANE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--proof-per-family", type=int)
    mode.add_argument("--scale-from")
    parser.add_argument("--reviewed-tasks", type=Path)
    parser.add_argument("--pilot-exclusions", type=Path)
    parser.add_argument("--recover-from")
    args = parser.parse_args()
    if args.scale_from and (args.reviewed_tasks is None or args.lane in {LANE, args.scale_from}):
        parser.error("scaling requires --reviewed-tasks and a separate checkpoint lane")
    if args.recover_from and (not args.scale_from or args.recover_from in {args.lane, args.scale_from}):
        parser.error("recovery requires scaling from a distinct, finished checkpoint lane")
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    configure_coreweave_s3()
    rows = block1.pool_rows()
    cohort = block1_machine_audit.agentic_cohort(rows)
    approved = frozenset(json.loads(args.approved.read_text()))
    if not approved or not approved <= {row["rollout_id"] for row in cohort}:
        raise ValueError("reviewed rollout IDs must belong to the frozen 90-trace cohort")
    references = {row["task_id"]: row for row in json.loads((block1.INPUTS / "reference_grades.json").read_text())}
    if args.scale_from:
        full_block(
            rows,
            cohort,
            approved,
            json.loads(args.reviewed_tasks.read_text()),
            references,
            pilot=args.scale_from,
            lane=args.lane,
            workers=args.workers,
            recover_from=args.recover_from,
            excluded_pilot_rollouts=(
                frozenset(json.loads(args.pilot_exclusions.read_text())) if args.pilot_exclusions else frozenset()
            ),
        )
        return
    if args.proof_per_family is not None:
        if args.proof_per_family < 1 or args.lane == LANE:
            parser.error("proofs require a positive size and a separate checkpoint lane")
        cohort = proof_cohort(cohort, approved, args.proof_per_family)
    block1.repair_lane(
        args.lane,
        cohort,
        dict(Counter(row["family"] for row in cohort)),
        args.workers,
        references,
        repair_candidate=partial(try_trace, approved=approved, early_proof=args.proof_per_family is not None),
        checkpoint_size=1 if args.proof_per_family is not None else block1.CHECKPOINT,
    )
    summarize(cohort, args.lane)


if __name__ == "__main__":
    main()
