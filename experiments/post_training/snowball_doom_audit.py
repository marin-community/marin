# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit dumped FTPO evaluation traces using #9691's exact ``tail_loop`` detector per domain.

Computes exact periodic tail-loop counts (``minimum_occurrences=8``, ``max_period_tokens=budget // 8``),
conservative upper bounds (``UB = confirmed + unassessed``), length-stop rates, pass rates,
and #9691 per-domain acceptance (``<5%`` for ``N < 50`` and ``<2%`` for ``N >= 50``), plus
the #134 five-word shingle repeat diagnostic for cross-checking.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import pyarrow.parquet as pq
from finestore.rl.run_records import run_records_root
from finestore.store import ReadView
from rigging.filesystem.storage_path import StoragePath
from transformers import AutoTokenizer

from experiments.post_training.snowball_rl import MODEL_ID, MODEL_REVISION

MINIMUM_OCCURRENCES = 8
SHINGLE_SIZE = 5
SHINGLE_MIN_OCCURRENCES = 3
SHINGLE_MIN_REPEAT_FRACTION = 0.90
SUFFIX_WORD_WINDOWS = (256, 1024, 4096, 8192)


def exact_tail_loop(
    token_ids: list[int],
    *,
    max_period_tokens: int,
    minimum_occurrences: int = MINIMUM_OCCURRENCES,
    tail_tokens: int | None = None,
) -> tuple[int, int] | None:
    """Detect an exact periodic suffix repeating ``>= minimum_occurrences`` times to the end.

    Matches ``skyrl_train.trajectory_runners.trajectory_reward_shaping.tail_loop`` semantics:
    returns ``(period, occurrences)`` for the shortest period in ``[1, max_period_tokens]``
    whose final ``period * minimum_occurrences`` tokens are exact copies of the trailing period.
    """
    seq = token_ids[-tail_tokens:] if tail_tokens is not None and len(token_ids) > tail_tokens else token_ids
    n = len(seq)
    max_p = min(max_period_tokens, n // minimum_occurrences)
    if max_p < 1:
        return None
    for period in range(1, max_p + 1):
        # Fast check: verify the required trailing repetitions match seq[n - period : n].
        tail = seq[n - period : n]
        matched = True
        for k in range(2, minimum_occurrences + 1):
            if seq[n - k * period : n - (k - 1) * period] != tail:
                matched = False
                break
        if matched:
            occ = minimum_occurrences
            while (occ + 1) * period <= n and seq[n - (occ + 1) * period : n - occ * period] == tail:
                occ += 1
            return period, occ
    return None


def has_five_word_tail_loop(text: str) -> bool:
    """Flag a 256-, 1024-, 4096-, or 8192-word suffix when >=90% of its 5-word shingles occur >=3 times."""
    words = text.split()
    if len(words) < SHINGLE_SIZE:
        return False
    for window in SUFFIX_WORD_WINDOWS:
        if len(words) < window:
            continue
        tail = words[-window:]
        total = len(tail) - SHINGLE_SIZE + 1
        if total <= 0:
            continue
        shingles = Counter(zip(*(tail[offset:] for offset in range(SHINGLE_SIZE)), strict=False))
        repeated = sum(count for count in shingles.values() if count >= SHINGLE_MIN_OCCURRENCES)
        if repeated / total >= SHINGLE_MIN_REPEAT_FRACTION:
            return True
    return False


@dataclass
class DomainMetrics:
    total: int = 0
    tail_loops: int = 0
    shingle_loops: int = 0
    length_stops: int = 0
    passes: int = 0
    unassessed: int = 0

    @property
    def tail_loop_ub(self) -> int:
        return self.tail_loops + self.unassessed

    @property
    def tail_loop_rate(self) -> float:
        return self.tail_loops / self.total if self.total else 0.0

    @property
    def tail_loop_ub_rate(self) -> float:
        return self.tail_loop_ub / self.total if self.total else 0.0

    @property
    def threshold(self) -> float:
        return 0.05 if self.total < 50 else 0.02

    @property
    def meets_9691_gate(self) -> bool:
        return self.total > 0 and self.tail_loop_ub_rate < self.threshold

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "tail_loops": self.tail_loops,
            "unassessed": self.unassessed,
            "tail_loop_ub": self.tail_loop_ub,
            "tail_loop_rate": round(self.tail_loop_rate, 4),
            "tail_loop_ub_rate": round(self.tail_loop_ub_rate, 4),
            "threshold": self.threshold,
            "meets_9691_gate": self.meets_9691_gate,
            "shingle_loops": self.shingle_loops,
            "shingle_loop_rate": round(self.shingle_loops / self.total, 4) if self.total else 0.0,
            "length_stops": self.length_stops,
            "length_stop_rate": round(self.length_stops / self.total, 4) if self.total else 0.0,
            "passes": self.passes,
            "pass_rate": round(self.passes / self.total, 4) if self.total else 0.0,
        }


def _response_text(row: dict[str, Any]) -> str | None:
    for key in ("response", "output", "assistant_response", "text"):
        value = row.get(key)
        if isinstance(value, str):
            return value
    messages = row.get("messages") or row.get("conversation")
    if isinstance(messages, list):
        assistant = [m.get("content", "") for m in messages if isinstance(m, dict) and m.get("role") == "assistant"]
        if assistant:
            return "\n".join(str(chunk) for chunk in assistant)
    return None


def _response_token_ids(row: dict[str, Any], tokenizer: Any | None) -> list[int] | None:
    for key in ("response_token_ids", "output_token_ids", "completion_token_ids", "response_ids"):
        value = row.get(key)
        if isinstance(value, list) and all(isinstance(x, int) for x in value):
            return value
    text = _response_text(row)
    if text is None or tokenizer is None:
        return None
    return list(tokenizer.encode(text, add_special_tokens=False))


def _task_id(row: dict[str, Any]) -> str | None:
    for key in ("task_id", "id", "uid", "prompt_id"):
        val = row.get(key)
        if isinstance(val, str) and val:
            return val
    meta = row.get("metadata") or row.get("extra_info")
    if isinstance(meta, dict):
        for key in ("task_id", "id"):
            val = meta.get(key)
            if isinstance(val, str) and val:
                return val
    return None


def _is_length_stop(row: dict[str, Any]) -> bool:
    reason = row.get("stop_reason") or row.get("finish_reason")
    return str(reason).lower() == "length"


def _is_pass(row: dict[str, Any]) -> bool:
    verification = row.get("verification")
    if isinstance(verification, dict) and verification.get("passed") is not None:
        return bool(verification["passed"])
    score = row.get("score") if row.get("score") is not None else row.get("reward")
    return isinstance(score, (int, float)) and float(score) >= 0.99


def _load_domain_map(cohort_parquets: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for uri in cohort_parquets:
        with StoragePath(uri).open("rb") as handle:
            table = pq.read_table(handle, columns=["task_spec", "family"])
        for row in table.to_pylist():
            task_id = json.loads(row["task_spec"])["id"]
            mapping[task_id] = str(row["family"])
    return mapping


def audit_jsonl(
    uri: str,
    *,
    budget: int,
    domain_map: dict[str, str],
    tokenizer: Any | None,
) -> dict[str, Any]:
    max_period = budget // MINIMUM_OCCURRENCES
    overall = DomainMetrics()
    by_domain: dict[str, DomainMetrics] = defaultdict(DomainMetrics)

    with StoragePath(uri).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            tid = _task_id(row)
            domain = domain_map.get(tid, str(row.get("family") or row.get("data_source") or "all")) if tid else "all"
            buckets = (overall, by_domain[domain])
            for bucket in buckets:
                bucket.total += 1
            text = _response_text(row)
            token_ids = _response_token_ids(row, tokenizer)
            if token_ids is None or row.get("server_error") or row.get("exception_type"):
                for bucket in buckets:
                    bucket.unassessed += 1
            else:
                if exact_tail_loop(token_ids, max_period_tokens=max_period, tail_tokens=budget) is not None:
                    for bucket in buckets:
                        bucket.tail_loops += 1
                if text is not None and has_five_word_tail_loop(text):
                    for bucket in buckets:
                        bucket.shingle_loops += 1
            if _is_length_stop(row):
                for bucket in buckets:
                    bucket.length_stops += 1
            if _is_pass(row):
                for bucket in buckets:
                    bucket.passes += 1

    return {
        "uri": uri,
        "budget": budget,
        "max_period_tokens": max_period,
        "overall": overall.to_dict(),
        "by_domain": {k: v.to_dict() for k, v in sorted(by_domain.items())},
        "all_domains_pass_9691": all(v.meets_9691_gate for v in by_domain.values()) and overall.total > 0,
    }


def _extract_from_messages(messages: Any, tokenizer: Any | None) -> tuple[list[int] | None, str | None]:
    """Extract exact vLLM ``response_token_ids`` and text from ``RolloutConversation.messages``."""
    if isinstance(messages, str):
        try:
            messages = json.loads(messages)
        except json.JSONDecodeError:
            return (list(tokenizer.encode(messages, add_special_tokens=False)) if tokenizer else None), messages
    if not isinstance(messages, list):
        return None, None
    token_chunks: list[int] = []
    text_chunks: list[str] = []
    has_token_ids = False
    for entry in messages:
        if not isinstance(entry, dict):
            continue
        generation = entry.get("generation")
        if isinstance(generation, dict):
            tids = generation.get("response_token_ids")
            if isinstance(tids, list) and tids:
                token_chunks.extend(int(x) for x in tids)
                has_token_ids = True
            rtext = generation.get("response_text")
            if isinstance(rtext, str) and rtext:
                text_chunks.append(rtext)
        inner = entry.get("message")
        if isinstance(inner, dict) and str(inner.get("role") or "").lower() == "assistant":
            content = inner.get("content")
            if isinstance(content, str) and content:
                text_chunks.append(content)
    text = "\n".join(text_chunks) if text_chunks else None
    if has_token_ids:
        return token_chunks, text
    if text is not None and tokenizer is not None:
        return list(tokenizer.encode(text, add_special_tokens=False)), text
    return None, text


def _grade_passed(grades: Any) -> bool:
    if isinstance(grades, str):
        try:
            grades = json.loads(grades)
        except json.JSONDecodeError:
            return False
    if isinstance(grades, list):
        for g in grades:
            if isinstance(g, dict):
                if g.get("passed") is True:
                    return True
                score = g.get("score")
                if isinstance(score, (int, float)) and float(score) >= 0.99:
                    return True
    if isinstance(grades, dict):
        if grades.get("passed") is True:
            return True
        score = grades.get("score")
        if isinstance(score, (int, float)) and float(score) >= 0.99:
            return True
    return False


def audit_run_records(
    export_root: str,
    *,
    domain_map: dict[str, str],
    tokenizer: Any | None = None,
    attempt_id: str | None = None,
    expected_counts: dict[str, dict[str, int]] | None = None,
) -> list[dict[str, Any]]:
    """Audit evaluation rollouts in a SkyRL Finestore ``export_root`` grouped by (attempt, step, evaluation)."""
    view = ReadView(run_records_root(export_root))
    conv_by_rollout: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in view.iter_rows("rollout_conversations"):
        if attempt_id and row.get("attempt_id") != attempt_id:
            continue
        conv_by_rollout[str(row["rollout_id"])].append(row)

    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in view.iter_rows("rollout_attempts"):
        aid = str(row.get("attempt_id") or "")
        if attempt_id and aid != attempt_id:
            continue
        evaluation = row.get("evaluation")
        if not evaluation:
            continue
        step = int(row.get("evaluation_step") if row.get("evaluation_step") is not None else row.get("policy_step") or 0)
        grouped[(aid, step, str(evaluation))].append(row)

    results: list[dict[str, Any]] = []
    for (aid, step, evaluation), rows in sorted(grouped.items()):
        budget = 32768 if "32k" in evaluation.lower() else 16384
        max_period = budget // MINIMUM_OCCURRENCES
        overall = DomainMetrics()
        by_domain: dict[str, DomainMetrics] = defaultdict(DomainMetrics)
        seen_by_domain: Counter[str] = Counter()
        for row in rows:
            tid = str(row.get("task_id") or "")
            domain = domain_map.get(tid, "all")
            seen_by_domain[domain] += 1
            buckets = (overall, by_domain[domain])
            for bucket in buckets:
                bucket.total += 1
            convs = sorted(
                conv_by_rollout.get(str(row["rollout_id"]), ()),
                key=lambda c: int(c.get("conversation_index") or 0),
            )
            token_ids: list[int] | None = None
            text: str | None = None
            if convs:
                token_ids, text = _extract_from_messages(convs[-1].get("messages"), tokenizer)
            if token_ids is None or row.get("failure") is not None:
                for bucket in buckets:
                    bucket.unassessed += 1
            else:
                if exact_tail_loop(token_ids, max_period_tokens=max_period, tail_tokens=budget) is not None:
                    for bucket in buckets:
                        bucket.tail_loops += 1
                if text is not None and has_five_word_tail_loop(text):
                    for bucket in buckets:
                        bucket.shingle_loops += 1
            if str(row.get("stop_reason") or "").lower() == "length":
                for bucket in buckets:
                    bucket.length_stops += 1
            if _grade_passed(row.get("grades")):
                for bucket in buckets:
                    bucket.passes += 1

        # Add any missing cohort tasks (dropped/unattempted) as unassessed in #9691 conservative UB!
        eval_key = "panel32k" if "32k" in evaluation.lower() else "math16k"
        if expected_counts and eval_key in expected_counts:
            for domain, expected_n in expected_counts[eval_key].items():
                missing = max(0, expected_n - seen_by_domain[domain])
                if missing:
                    for bucket in (overall, by_domain[domain]):
                        bucket.total += missing
                        bucket.unassessed += missing

        results.append(
            {
                "attempt_id": aid,
                "step": step,
                "evaluation": evaluation,
                "budget": budget,
                "max_period_tokens": max_period,
                "overall": overall.to_dict(),
                "by_domain": {k: v.to_dict() for k, v in sorted(by_domain.items())},
                "all_domains_pass_9691": all(v.meets_9691_gate for v in by_domain.values()) and overall.total > 0,
            }
        )
    return results


def _load_expected_counts(cohort_parquets: list[str]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for uri in cohort_parquets:
        key = "panel32k" if "panel32k" in uri.lower() else "math16k"
        with StoragePath(uri).open("rb") as handle:
            table = pq.read_table(handle, columns=["family"])
        counts[key] = dict(Counter(str(r["family"]) for r in table.to_pylist()))
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-root", required=True, help="S3 or local exports root (run_dir/exports)")
    parser.add_argument(
        "--cohort-parquet", action="append", default=[], help="Cohort parquet(s) for task_id->family map"
    )
    parser.add_argument("--attempt-id", default=None, help="Optional attempt_id filter")
    parser.add_argument(
        "--budget", type=int, default=None, help="Override budget for legacy JSONL mode (default: 32768 if '32k')"
    )
    parser.add_argument(
        "--no-tokenizer", action="store_true", help="Skip loading HF tokenizer if response_token_ids are present"
    )
    args = parser.parse_args()

    domain_map = _load_domain_map(args.cohort_parquet)
    expected_counts = _load_expected_counts(args.cohort_parquet)
    tokenizer = None
    if not args.no_tokenizer:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)

    results = audit_run_records(
        args.export_root,
        domain_map=domain_map,
        tokenizer=tokenizer,
        attempt_id=args.attempt_id,
        expected_counts=expected_counts,
    )
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
