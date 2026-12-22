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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-root", required=True, help="S3 or local exports root containing dumped_evals/")
    parser.add_argument(
        "--cohort-parquet", action="append", default=[], help="Cohort parquet(s) for task_id->family map"
    )
    parser.add_argument(
        "--budget", type=int, default=None, help="Override budget (default: 32768 if '32k' in filename else 16384)"
    )
    parser.add_argument(
        "--no-tokenizer", action="store_true", help="Skip loading HF tokenizer if response_token_ids are present"
    )
    args = parser.parse_args()

    domain_map = _load_domain_map(args.cohort_parquet)
    tokenizer = None
    if not args.no_tokenizer:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)

    root = StoragePath(args.export_root.rstrip("/")) / "dumped_evals"
    files = sorted(str(p) for p in root.glob("**/*.jsonl"))
    results = []
    for uri in files:
        lower = uri.lower()
        budget = args.budget if args.budget is not None else (32768 if "32k" in lower else 16384)
        results.append(audit_jsonl(uri, budget=budget, domain_map=domain_map, tokenizer=tokenizer))
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
