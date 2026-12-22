# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Extract a representative rollout trace subset from SkyRL FineStore and upload to a private HF dataset repo."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from finestore.rl.run_records import run_records_root
from finestore.store import ReadView
from huggingface_hub import HfApi
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.snowball_doom_audit import (
    MINIMUM_OCCURRENCES,
    _extract_from_messages,
    _grade_passed,
    _load_domain_map,
    exact_tail_loop,
)

DEFAULT_REPO_ID = "open-athena/snowball-arm-a-doom-rlvr-traces"


def _load_eval_traces(
    export_root: str,
    *,
    step_filter: int | None,
    domain_map: dict[str, str],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Load eval rollouts keyed by ``(evaluation, task_id)`` for one step."""
    view = ReadView(run_records_root(export_root))
    conv_by_rollout: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in view.iter_rows("rollout_conversations"):
        conv_by_rollout[str(row["rollout_id"])].append(row)

    out: dict[tuple[str, str], dict[str, Any]] = {}
    for row in view.iter_rows("rollout_attempts"):
        evaluation = row.get("evaluation")
        if not evaluation:
            continue
        step = int(row.get("evaluation_step") if row.get("evaluation_step") is not None else row.get("policy_step") or 0)
        if step_filter is not None and step != step_filter:
            continue
        tid = str(row.get("task_id") or "")
        convs = sorted(
            conv_by_rollout.get(str(row["rollout_id"]), ()),
            key=lambda c: int(c.get("conversation_index") or 0),
        )
        token_ids: list[int] | None = None
        response_text: str | None = None
        prompt_text: str | None = None
        if convs:
            msgs = convs[-1].get("messages")
            if isinstance(msgs, str):
                try:
                    msgs = json.loads(msgs)
                except json.JSONDecodeError:
                    msgs = []
            if isinstance(msgs, list):
                user_parts = []
                for entry in msgs:
                    if isinstance(entry, dict):
                        inner = entry.get("message")
                        if isinstance(inner, dict) and str(inner.get("role") or "").lower() == "user":
                            content = inner.get("content")
                            if isinstance(content, str) and content:
                                user_parts.append(content)
                prompt_text = "\n".join(user_parts) if user_parts else None
            token_ids, response_text = _extract_from_messages(convs[-1].get("messages"), None)

        budget = 32768 if "32k" in str(evaluation).lower() else 16384
        max_period = budget // MINIMUM_OCCURRENCES
        loop_info = (
            exact_tail_loop(token_ids, max_period_tokens=max_period, tail_tokens=budget)
            if token_ids is not None
            else None
        )
        out[(str(evaluation), tid)] = {
            "task_id": tid,
            "evaluation": str(evaluation),
            "domain": domain_map.get(tid, "all"),
            "step": step,
            "budget": budget,
            "prompt": prompt_text,
            "response": response_text,
            "response_tokens": len(token_ids) if token_ids is not None else None,
            "stop_reason": row.get("stop_reason"),
            "passed": _grade_passed(row.get("grades")),
            "tail_loop": loop_info is not None,
            "tail_loop_period": loop_info[0] if loop_info is not None else None,
            "tail_loop_occurrences": loop_info[1] if loop_info is not None else None,
        }
    return out


def _select_paired_subset(
    before: dict[tuple[str, str], dict[str, Any]],
    after: dict[tuple[str, str], dict[str, Any]],
    *,
    max_fixed: int = 12,
    max_still_looping: int = 8,
    max_clean: int = 6,
    max_new_loops: int = 4,
) -> list[dict[str, Any]]:
    """Select paired before/after examples spanning fixed loops, persistent loops, new loops, and clean passes."""
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for key in sorted(before.keys() & after.keys()):
        b = before[key]
        a = after[key]
        if b["tail_loop"] and not a["tail_loop"]:
            cat = "fixed_loop"
        elif b["tail_loop"] and a["tail_loop"]:
            cat = "persistent_loop"
        elif not b["tail_loop"] and a["tail_loop"]:
            cat = "new_loop"
        else:
            cat = "clean_non_loop"
        buckets[cat].append(
            {
                "category": cat,
                "task_id": b["task_id"],
                "evaluation": b["evaluation"],
                "domain": b["domain"],
                "budget": b["budget"],
                "prompt": b["prompt"],
                "before": {
                    k: b[k]
                    for k in (
                        "step",
                        "response",
                        "response_tokens",
                        "stop_reason",
                        "passed",
                        "tail_loop",
                        "tail_loop_period",
                        "tail_loop_occurrences",
                    )
                },
                "after": {
                    k: a[k]
                    for k in (
                        "step",
                        "response",
                        "response_tokens",
                        "stop_reason",
                        "passed",
                        "tail_loop",
                        "tail_loop_period",
                        "tail_loop_occurrences",
                    )
                },
            }
        )
    selected: list[dict[str, Any]] = []
    for cat, limit in (
        ("fixed_loop", max_fixed),
        ("persistent_loop", max_still_looping),
        ("new_loop", max_new_loops),
        ("clean_non_loop", max_clean),
    ):
        selected.extend(buckets[cat][:limit])
    return selected


def _select_single_subset(
    traces: dict[tuple[str, str], dict[str, Any]],
    *,
    per_domain_loops: int = 3,
    per_domain_clean: int = 2,
) -> list[dict[str, Any]]:
    by_dom_loop: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_dom_clean: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for key in sorted(traces):
        rec = traces[key]
        if rec["tail_loop"]:
            by_dom_loop[rec["domain"]].append({**rec, "category": "loop"})
        else:
            by_dom_clean[rec["domain"]].append({**rec, "category": "non_loop"})
    selected: list[dict[str, Any]] = []
    for dom in sorted(by_dom_loop.keys() | by_dom_clean.keys()):
        selected.extend(by_dom_loop[dom][:per_domain_loops])
        selected.extend(by_dom_clean[dom][:per_domain_clean])
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--s3-output-root", default=None, help="If set, write traces to S3 instead of HF Hub")
    parser.add_argument("--stage-folder", required=True, help="Folder inside repo, e.g. stage1-math-v3")
    parser.add_argument("--before-export-root", required=True)
    parser.add_argument("--before-step", type=int, default=-1)
    parser.add_argument("--after-export-root", default=None)
    parser.add_argument("--after-step", type=int, default=None)
    parser.add_argument("--cohort-parquet", action="append", default=[])
    parser.add_argument("--readme-text", default=None)
    args = parser.parse_args()

    domain_map = _load_domain_map(args.cohort_parquet)
    before = _load_eval_traces(args.before_export_root, step_filter=args.before_step, domain_map=domain_map)
    print(f"Loaded {len(before)} before traces from {args.before_export_root}", flush=True)

    if args.after_export_root:
        after = _load_eval_traces(args.after_export_root, step_filter=args.after_step, domain_map=domain_map)
        print(f"Loaded {len(after)} after traces from {args.after_export_root}", flush=True)
        paired = _select_paired_subset(before, after)
        filename = "paired_traces.jsonl"
        records = paired
    else:
        records = _select_single_subset(before)
        filename = "traces.jsonl"

    path_in_repo = f"{args.stage_folder.strip('/')}/{filename}"
    if args.s3_output_root:
        dest = StoragePath(f"{args.s3_output_root.rstrip('/')}/{path_in_repo}")
        with dest.open("w", encoding="utf-8") as handle:
            for rec in records:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Uploaded {len(records)} records to {dest}", flush=True)
        if args.readme_text:
            readme_dest = StoragePath(f"{args.s3_output_root.rstrip('/')}/README.md")
            readme_dest.write_text(args.readme_text)
        return 0

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=True, exist_ok=True)

    with TemporaryDirectory(prefix="doom-traces-") as tmp:
        out_path = Path(tmp) / filename
        with out_path.open("w", encoding="utf-8") as handle:
            for rec in records:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
        api.upload_file(
            path_or_fileobj=str(out_path),
            path_in_repo=path_in_repo,
            repo_id=args.repo_id,
            repo_type="dataset",
            commit_message=f"Upload {len(records)} representative traces for {args.stage_folder}",
        )
        print(
            f"Uploaded {len(records)} records to https://huggingface.co/datasets/{args.repo_id}/blob/main/{path_in_repo}",
            flush=True,
        )

        if args.readme_text:
            readme_path = Path(tmp) / "README.md"
            readme_path.write_text(args.readme_text, encoding="utf-8")
            api.upload_file(
                path_or_fileobj=str(readme_path),
                path_in_repo="README.md",
                repo_id=args.repo_id,
                repo_type="dataset",
                commit_message=f"Update README provenance for {args.stage_folder}",
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
