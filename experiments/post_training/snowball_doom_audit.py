# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit dumped FTPO evaluation traces with the #134 five-word repeat rule and length-stop rate."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from typing import Any

from rigging.filesystem.storage_path import StoragePath

SHINGLE_SIZE = 5
MIN_OCCURRENCES = 3
MIN_REPEAT_FRACTION = 0.90
SUFFIX_WORD_WINDOWS = (256, 1024, 4096, 8192)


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
        repeated = sum(count for count in shingles.values() if count >= MIN_OCCURRENCES)
        if repeated / total >= MIN_REPEAT_FRACTION:
            return True
    return False


@dataclass(frozen=True)
class AuditSummary:
    step: int
    total: int
    loops: int
    length_stops: int
    passes: int
    unassessed: int

    @property
    def loop_rate(self) -> float:
        return self.loops / self.total if self.total else 0.0

    @property
    def length_stop_rate(self) -> float:
        return self.length_stops / self.total if self.total else 0.0

    @property
    def pass_rate(self) -> float:
        return self.passes / self.total if self.total else 0.0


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


def _is_length_stop(row: dict[str, Any]) -> bool:
    reason = row.get("stop_reason") or row.get("finish_reason")
    return str(reason).lower() == "length"


def _is_pass(row: dict[str, Any]) -> bool:
    verification = row.get("verification")
    if isinstance(verification, dict) and verification.get("passed") is not None:
        return bool(verification["passed"])
    score = row.get("score") if row.get("score") is not None else row.get("reward")
    return isinstance(score, (int, float)) and float(score) >= 0.99


def audit_jsonl(uri: str, step: int) -> AuditSummary:
    total = loops = length_stops = passes = unassessed = 0
    with StoragePath(uri).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            total += 1
            text = _response_text(row)
            if text is None or row.get("server_error") or row.get("exception_type"):
                unassessed += 1
            elif has_five_word_tail_loop(text):
                loops += 1
            if _is_length_stop(row):
                length_stops += 1
            if _is_pass(row):
                passes += 1
    return AuditSummary(
        step=step,
        total=total,
        loops=loops,
        length_stops=length_stops,
        passes=passes,
        unassessed=unassessed,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-root", required=True, help="S3 or local exports root containing dumped_evals/")
    args = parser.parse_args()
    root = StoragePath(args.export_root.rstrip("/")) / "dumped_evals"
    files = sorted(str(p) for p in root.glob("**/*.jsonl"))
    rows = []
    for uri in files:
        name = uri.rsplit("/", 1)[-1]
        step = -1
        for part in uri.split("/"):
            if part.startswith("step_") or part.startswith("global_step_"):
                digits = part.rsplit("_", 1)[-1]
                if digits.isdigit():
                    step = int(digits)
        summary = audit_jsonl(uri, step)
        rows.append(
            {
                "file": name,
                "uri": uri,
                "step": summary.step,
                "total": summary.total,
                "loops": summary.loops,
                "loop_rate": round(summary.loop_rate, 4),
                "length_stops": summary.length_stops,
                "length_stop_rate": round(summary.length_stop_rate, 4),
                "passes": summary.passes,
                "pass_rate": round(summary.pass_rate, 4),
                "unassessed": summary.unassessed,
            }
        )
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
