# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare Block 1 agentic guards on archived full-credit trajectories without running tools."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.bigmochi_trace_repair import agentic, block1, block1_machine_audit, common, prepare, quality
from experiments.bigmochi_trace_repair.repair import check_machine_pivot, machine_evidence_issues, thinking_prefix


def check(row: dict) -> dict:
    raw, compact, _ = block1.extract(row, {})
    messages = compact["messages"]
    prompt = "\n".join(str(entry.get("content") or "") for entry in messages if entry["role"] in {"system", "user"})
    turns = [entry for entry in messages if entry["role"] == "assistant"]
    snippets = [str(turn.get("thinking") or "") + "\n" + str(turn.get("content") or "") for turn in turns]
    checks = [agentic.probes_grader(call["arguments"]) for turn in turns for call in agentic.calls_of(turn)]
    return {
        "family": row["family"],
        "task_id": row["task_id"],
        "rollout_id": row["rollout_id"],
        "grader_reward": raw["attempt"]["reward"],
        "tool_calls": len(checks),
        "protected_path": any(checks),
        "editorial_old": any(quality.LEAK.search(text) or quality.EDITORIAL.search(text) for text in snippets),
        "editorial_new": any(quality.editorial_leak(prompt, text, row["family"]) for text in snippets),
        "first_reasoning_chars": len(str(turns[0].get("thinking") or "").strip()) if turns else 0,
        "trajectory_reasoning_chars": sum(len(str(turn.get("thinking") or "").strip()) for turn in turns),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grounding-review", action="store_true")
    parser.add_argument("--verify-proofs", nargs="+")
    args = parser.parse_args()
    configure_coreweave_s3()
    cohort = block1_machine_audit.agentic_cohort(block1.pool_rows())
    approved = set(json.loads((block1.INPUTS / "block1-agentic-approved.json").read_text()))
    reviewed = {row["task_id"]: row["family"] for row in cohort if row["rollout_id"] in approved}
    if args.verify_proofs:
        verify_proofs(args.verify_proofs, {row["rollout_id"]: row for row in cohort})
        return
    if args.grounding_review:
        grounding_review({row["rollout_id"]: row for row in cohort if row["rollout_id"] in approved})
        return
    success = common.read_table(prepare.ATTEMPTS, filters=[("reward", "=", 1.0)]).to_pylist()
    selected = defaultdict(list)
    seen = Counter()
    for row in sorted(success, key=lambda row: row["rollout_id"]):
        if (family := reviewed.get(row["task_id"])) and seen[row["task_id"]] < 2 and len(selected[family]) < 30:
            selected[family].append(row)
            seen[row["task_id"]] += 1
    print("AGENTIC_CONTROL_DRAW", json.dumps({family: len(rows) for family, rows in selected.items()}), flush=True)
    with ThreadPoolExecutor(max_workers=16) as executor:
        pending = {executor.submit(check, row): row for rows in selected.values() for row in rows}
        for future in as_completed(pending):
            row = pending[future]
            try:
                item = future.result()
            except (ValueError, OSError, KeyError) as error:
                item = {"family": row["family"], "task_id": row["task_id"], "error": type(error).__name__}
            print("AGENTIC_CONTROL", json.dumps(item), flush=True)


def grounding_review(candidates: dict[str, dict]) -> None:
    """Recheck both CalibForge samples without disclosing reviewer verdicts to the model."""
    endpoints = common.read_endpoints()
    rows = [row for lane in ("agentic-rewind-pilot", "agentic-rewind-pilot-v2") for row in block1.accepted_rows([lane])]
    with ThreadPoolExecutor(max_workers=12) as executor:
        pending = {
            executor.submit(grounding_result, row, candidates[row["rollout_id"]], endpoints[index % len(endpoints)]): row
            for index, row in enumerate(rows)
        }
        for future in as_completed(pending):
            print("AGENTIC_GROUNDING_CONTROL", json.dumps(future.result()), flush=True)


def grounding_result(row: dict, candidate: dict, endpoint: common.Endpoint) -> dict:
    result = {
        "rollout_id": row["rollout_id"],
        "version": row["repair_version"],
        "rung": row["continuation"]["rewind"]["rung"],
    }
    with common.text_candidate_budget(180):
        try:
            _, compact, _ = block1.extract(candidate, {})
            cut = row["cut"]
            conversation = compact["messages"]
            prefix = thinking_prefix(conversation[cut["turn"]], cut["char_offset"])
            check_machine_pivot(endpoint, conversation, cut["turn"], prefix, row["rewrite"])
        except (ValueError, RuntimeError, TimeoutError) as error:
            return {**result, "status": "reject", "reason": str(error)[:150]}
    return {**result, "status": "pass"}


def verify_proofs(lanes: list[str], candidates: dict[str, dict]) -> None:
    """Verify actual full-credit accepted rows against their immutable Mochi evidence."""
    for lane in lanes:
        prefix = f"{block1.ROOT}/{lane}"
        receipts = [
            row
            for path in common.StoragePath(f"{prefix}/receipts/*.jsonl.gz").glob()
            for row in common.jsonl_gz(str(path))
        ]
        for row in receipts:
            last = row.get("trials", [])[-1] if row.get("trials") else {}
            print(
                "AGENTIC_PROOF_RECEIPT",
                json.dumps(
                    {
                        "lane": lane,
                        "family": row["family"],
                        "task_id": row["task_id"],
                        "rollout_id": row["rollout_id"],
                        "stage": row["stage"],
                        "detail": last.get("detail"),
                        "validation": last.get("validation"),
                        "reward": last.get("reward"),
                    }
                ),
                flush=True,
            )
        for row in block1.accepted_rows([lane]):
            candidate = candidates[row["rollout_id"]]
            _, compact, _ = block1.extract(candidate, {})
            evidence = block1.checker_cut_evidence(row, candidate)
            issues = machine_evidence_issues(compact["messages"], row["cut"]["turn"], row["rewrite"])
            assert row["grade"]["reward"] == 1.0 and not issues
            assert row["continuation"]["reasoning_chars"] >= 500
            assert row["continuation"]["rewind"]["rung"] == 4 and row["replay"]["recorded"] == 0
            print(
                "AGENTIC_VERIFIED_PROOF",
                json.dumps(
                    {
                        "lane": lane,
                        "family": row["family"],
                        "task_id": row["task_id"],
                        "rollout_id": row["rollout_id"],
                        "reward": row["grade"]["reward"],
                        "rung": 4,
                        "exact_kept_token_ids": evidence["exact_kept_token_ids"],
                        "continued_reasoning_chars": row["continuation"]["reasoning_chars"],
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
