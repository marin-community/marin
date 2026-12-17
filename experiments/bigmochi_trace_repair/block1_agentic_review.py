# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit persisted rewind receipts and package accepted sandbox repairs for review."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.bigmochi_trace_repair import (
    agentic,
    assemble,
    block1,
    block1_agentic,
    common,
    deepseek_continue,
    run,
    sample,
)
from experiments.bigmochi_trace_repair.repair import thinking_prefix

PILOT = "agentic-rewind-pilot"
REVIEW = "block-01-agentic-early-12"


def receipt_evidence(row: dict, candidate: dict) -> dict:
    trials = row.get("trials", [])
    last = trials[-1]
    raw, compact, _ = block1.extract(candidate, {})
    recorded = raw["conversations"][-1]["messages"]
    messages = compact["messages"]
    first = next((i for i, entry in enumerate(messages) if entry.get("thinking")), None)
    first_call = next((i for i, entry in enumerate(messages) if agentic.calls_of(entry)), None)
    first_cut = None if first is None else block1_agentic.early_cut(messages, recorded, first, "first_reasoning")
    return {
        "rollout_id": row["rollout_id"],
        "family": row["family"],
        "rung": last["rung"],
        "cut_turn": last.get("cut_turn"),
        "detail": last.get("detail"),
        "graded": last.get("reward") is not None,
        "replay": last.get("replay"),
        "attempted_rungs": [trial["rung"] for trial in trials],
        "first_reasoning": first,
        "first_command": first_call,
        "first_cut_exists": first_cut is not None,
        "first_assistant": next((i for i, entry in enumerate(messages) if entry.get("role") == "assistant"), None),
    }


def first_turn_probe(row: dict, endpoint: common.Endpoint, *, guided: bool = False) -> dict:
    """Sample the old prompt at the first decision and apply its guards without executing any tool."""
    identity = {key: row[key] for key in ("family", "rollout_id")}
    with common.text_candidate_budget(360):
        try:
            raw, compact, spec = block1.extract(row, {})
            if not block1.scope_ok(compact, machine=True):
                return {**identity, "stage": "scope"}
            conversation = compact["messages"]
            recorded = raw["conversations"][-1]["messages"]
            cut = next(
                (cut for rung, cut in block1_agentic.rewind_points(conversation, recorded, None) if rung == 4), None
            )
            if cut is None:
                return {**identity, "stage": "cut"}
            pivot = run.prepare_pivot(
                compact,
                endpoint,
                "",
                round4=True,
                forced_cut=cut,
                pivot_samples=1,
                extra_guidance=block1_agentic.PIVOT_GUIDANCE,
            )
            if pivot.status != "running":
                return {**identity, "stage": pivot.stage}
            history = [agentic.history_message(entry) for entry in conversation[: cut.turn]]
            prompt = "\n".join(entry["content"] for entry in history if entry["role"] in {"user", "system"})
            prefix = thinking_prefix(conversation[cut.turn], cut.char_offset) + pivot.rewrite
            if guided:
                history = agentic.with_system_instruction(history, agentic.FIRST_TOOL_REASONING_GUIDANCE)
            generated = deepseek_continue.complete(
                endpoint, history, prefix, tools=agentic.tool_schema(spec), context_limit=agentic.SERVING_CONTEXT_LIMIT
            )
            shell = agentic.resolve_shell_tool(spec, agentic.ShellToolConfig())
            reply = deepseek_continue.parse_tool_answer(generated.text)
            calls = agentic.checked_calls(reply, shell, spec, 0)
            issues = agentic.turn_validation_issues(
                prompt,
                generated.reasoning,
                reply.get("content") or "",
                calls,
                row["family"],
                screened=True,
                min_reasoning_chars=deepseek_continue.BLOCK1_MIN_REASONING_CHARS,
            )
            return {
                **identity,
                "stage": "validate" if issues else "gate_pass",
                "rung": 4,
                "reasons": issues,
                "reasoning_chars": len(generated.reasoning.strip()),
                "tool_call_count": len(calls),
            }
        except (AssertionError, IndexError, KeyError, TypeError, ValueError, RuntimeError, TimeoutError) as error:
            return {**identity, "stage": type(error).__name__}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--guided", action="store_true")
    parser.add_argument("--per-family", type=int)
    parser.add_argument("--lane", default=PILOT)
    parser.add_argument("--review", default=REVIEW)
    parser.add_argument("--expected-accepted", type=int, default=12)
    parser.add_argument("--expected-validate", type=int, default=63)
    parser.add_argument("--checkpoint-count", type=int)
    parser.add_argument("--skip-first", type=int, default=0)
    args = parser.parse_args()
    if args.skip_first < 0 or (args.checkpoint_count is not None and args.checkpoint_count < 1):
        parser.error("sample counts must be nonnegative and a checkpoint sample must be nonempty")
    if args.checkpoint_count is not None and (args.probe or args.skip_first):
        parser.error("a checkpoint sample cannot be combined with a probe or --skip-first")
    configure_coreweave_s3()
    cohort = {row["rollout_id"]: row for row in block1.pool_rows()}
    receipts = [
        row
        for path in common.StoragePath(f"{block1.ROOT}/{args.lane}/receipts/*.jsonl.gz").glob()
        for row in common.jsonl_gz(str(path))
    ]
    if args.checkpoint_count is not None:
        verified_ids = {row["rollout_id"] for row in receipts if row["stage"] == "accepted"}
        checkpoint = sorted(
            (row for row in block1.accepted_rows([args.lane]) if row["rollout_id"] in verified_ids),
            key=lambda row: (row["accepted_at"], row["rollout_id"]),
        )
        if len(checkpoint) < args.checkpoint_count:
            raise ValueError(f"found only {len(checkpoint)} accepted rows with checkpoint receipts")
        chosen = checkpoint[: args.checkpoint_count]
        for row in chosen:
            evidence = {key: row[key] for key in ("family", "rollout_id")}
            print("AGENTIC_TERMINAL", json.dumps({**evidence, "stage": "accepted"}), flush=True)
        write_review(cohort, chosen, args)
        return
    rejected = sorted(
        (row for row in receipts if row["stage"] == "validate"), key=lambda row: (row["family"], row["rollout_id"])
    )
    receipt_ids = {row["rollout_id"] for row in receipts}
    if len(receipts) != 90 or len(receipt_ids) != 90 or len(rejected) != args.expected_validate:
        raise ValueError(f"found {len(receipts)} receipts and {len(rejected)} terminal validation failures")
    if args.probe:
        endpoints = common.read_endpoints()
        priority = [
            row
            for family in ("swe_rebench", "taskforge")
            for row in [candidate for candidate in rejected if candidate["family"] == family][: args.per_family]
        ]
        with ThreadPoolExecutor(max_workers=12) as executor:
            pending = [
                executor.submit(
                    first_turn_probe, cohort[row["rollout_id"]], endpoints[i % len(endpoints)], guided=args.guided
                )
                for i, row in enumerate(priority)
            ]
            for future in as_completed(pending):
                print("AGENTIC_VALIDATE_PROBE", json.dumps(future.result()), flush=True)
        return
    if args.lane != PILOT:
        for row in receipts:
            terminal = (row.get("trials") or [{}])[-1]
            evidence = {
                key: terminal.get(key)
                for key in (
                    "rung",
                    "cut_turn",
                    "detail",
                    "validation",
                    "reward",
                    "grade_status",
                    "grade_reason",
                    "replay",
                )
            }
            print(
                "AGENTIC_TERMINAL",
                json.dumps({**{k: row[k] for k in ("family", "rollout_id", "stage")}, **evidence}),
                flush=True,
            )
    package_and_audit(cohort, receipts, rejected, args)


def package_and_audit(cohort: dict, receipts: list[dict], rejected: list[dict], args: argparse.Namespace) -> None:
    accepted = sorted(block1.accepted_rows([args.lane]), key=lambda row: (row["accepted_at"], row["rollout_id"]))
    checked_ids = {row["rollout_id"] for row in accepted}
    accepted_ids = {row["rollout_id"] for row in receipts if row["stage"] == "accepted"}
    if len(accepted) != args.expected_accepted or accepted_ids != checked_ids:
        raise ValueError(f"found {len(accepted)} accepted rows and {len(accepted_ids)} accepted receipts")
    if args.skip_first > len(accepted):
        raise ValueError(f"cannot skip {args.skip_first} of {len(accepted)} accepted rows")
    if chosen := accepted[args.skip_first :]:
        write_review(cohort, chosen, args)
    if args.lane != PILOT:
        return
    with ThreadPoolExecutor(max_workers=16) as executor:
        items = list(executor.map(receipt_evidence, rejected, (cohort[row["rollout_id"]] for row in rejected)))
    validation_trials = Counter(
        (row["family"], trial["rung"], trial.get("detail") or "unrecorded")
        for row in receipts
        for trial in row.get("trials", [])
        if trial["stage"] == "validate"
    )
    print(
        "AGENTIC_OLD_VALIDATION",
        json.dumps([(*key, count) for key, count in sorted(validation_trials.items())]),
        flush=True,
    )
    for item in items:
        print("AGENTIC_OLD_RECEIPT", json.dumps(item), flush=True)


def write_review(cohort: dict, accepted: list[dict], args: argparse.Namespace) -> None:
    """Package accepted repairs with independently checked archive cut evidence."""
    by_family = defaultdict(list)
    for row in accepted:
        row["trace_text"] = assemble.trace_text(row["messages"])
        row["original_cut"] = {
            **block1.checker_cut_evidence(row, cohort[row["rollout_id"]]),
            **row["continuation"]["rewind"],
        }
        by_family[row["family"]].append(row)
    sample.write_sample(
        accepted,
        argparse.Namespace(round=args.review, version=args.lane, extra_version=[], seed=None),
        by_family,
    )


if __name__ == "__main__":
    main()
