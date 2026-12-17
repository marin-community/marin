# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Summarize recorded loss costs and compare covered lease steps."""

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import median

from .analysis_funnel import Stage, StageOutcome, Volume
from .analysis_records import Reason, RolloutFate
from .analysis_stats import describe

_WINDOW = 8
_LIMIT = 6
_MIN_ACT_LOSSES = 5
_LENGTH_WATCH = 0.05
_LENGTH_ACT = 0.10


@dataclass
class Cost:
    rollouts: int = 0
    tokens: int = 0
    token_count: int = 0
    seconds: float = 0.0
    timed: int = 0

    def add(self, row: RolloutFate) -> None:
        self.rollouts += 1
        if row.response_tokens is not None:
            self.tokens += row.response_tokens
            self.token_count += 1
        elapsed = row.elapsed_seconds
        if elapsed is not None and isfinite(elapsed) and elapsed >= 0:
            self.seconds += elapsed
            self.timed += 1

    def record(self) -> dict:
        return {
            "rollouts": self.rollouts,
            "tokens": self.tokens,
            "token_count": self.token_count,
            "seconds": self.seconds if self.timed else None,
            "timed": self.timed,
        }


def _contributors(counts: Counter, totals: Counter) -> list[dict]:
    return [
        {"name": name, "rollouts": count, "generated": totals[name]}
        for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0] or ""))
    ]


def _decision_evidence(outcome: StageOutcome, rows: Sequence[RolloutFate]) -> dict:
    if (kind := outcome.timeout_kind) is not None:
        scoped = [row for row in rows if row.timeout_kind is kind]
        limits = [
            value for row in scoped if (value := row.timeout_limit_seconds) is not None and isfinite(value) and value > 0
        ]
        deadline = describe(row.timeout_elapsed_seconds for row in scoped)
        attempt = describe(row.elapsed_seconds for row in rows)
        return {
            "limits": sorted(set(limits)),
            "limit_count": len(limits),
            "deadline_p90": deadline["p90"],
            "deadline_count": deadline["count"],
            "attempt_p90": attempt["p90"],
            "attempt_count": attempt["count"],
        }
    if outcome.reason == Reason.STALE:
        lag = describe(
            row.disposition_step - row.step
            for row in rows
            if row.disposition_step is not None and row.step is not None and row.disposition_step >= row.step
        )
        return {"rejection_p90": lag["p90"], "rejection_count": lag["count"]}
    if outcome.reason == Reason.BELOW_MINIMUM_GROUP_SIZE:
        sizes = describe(row.group_size for row in rows)
        return {"median_group_size": sizes["median"], "group_size_count": sizes["count"]}
    return {}


@dataclass(frozen=True)
class Windows:
    covered: dict[int, int]
    resume: int | None
    recent_start: int

    @classmethod
    def from_steps(cls, steps: Sequence[dict], boundaries: Sequence[int]) -> "Windows":
        last = steps[-1]["step"] if steps else 0
        covered = {row["step"]: row["evidenced"][0] for row in steps if not row["low_coverage"] and row["evidenced"][0]}
        return cls(covered, max((step for step in boundaries if step <= last), default=None), last - _WINDOW + 1)

    def rate(self, counts: Mapping[int, int], start: int, end: int | None = None) -> float | None:
        steps = [step for step in self.covered if step >= start and (end is None or step < end)]
        total = sum(self.covered[step] for step in steps)
        return sum(counts.get(step, 0) for step in steps) / total if total else None

    def compare(self, counts: Mapping[int, int]) -> dict:
        resume = self.resume
        return {
            "before": self.rate(counts, resume - _WINDOW, resume) if resume is not None else None,
            "after": self.rate(counts, resume, resume + _WINDOW) if resume is not None else None,
            "recent": self.rate(counts, self.recent_start),
        }

    def verdict(self, counts: Mapping[int, int], recent: float | None) -> dict:
        baseline_end = self.recent_start if self.resume is None else min(self.resume, self.recent_start)
        baseline = [counts.get(step, 0) / total for step, total in self.covered.items() if step < baseline_end]
        losses = sum(counts.get(step, 0) for step in self.covered if step >= self.recent_start)
        recent_rollouts = sum(total for step, total in self.covered.items() if step >= self.recent_start)
        evidence = {
            "baseline_steps": len(baseline),
            "recent_losses": losses,
            "recent_rollouts": recent_rollouts,
            "min_act_losses": _MIN_ACT_LOSSES,
        }
        if recent is None or len(baseline) < 4:
            return evidence | {"level": "watch"}
        typical = median(baseline)
        spread = max(0.01, 1.4826 * median(abs(rate - typical) for rate in baseline))
        watch_above = typical + 1.5 * spread
        act_above = typical + 3 * spread
        act_at = max(2 * typical, typical + 0.03) if self.resume is None or self.recent_start >= self.resume else None
        act = recent > act_above or (act_at is not None and recent >= act_at)
        level = "act" if act and losses >= _MIN_ACT_LOSSES else "watch" if act or recent > watch_above else "ok"
        return evidence | {
            "level": level,
            "median": typical,
            "spread": spread,
            "watch_above": watch_above,
            "act_above": act_above,
            "act_at": act_at,
        }


def summarize_findings(
    rows: Sequence[RolloutFate],
    outcomes: Mapping[tuple[str, str], StageOutcome],
    steps: Sequence[dict],
    boundaries: Sequence[int],
    length_stops: int,
) -> dict:
    windows = Windows.from_steps(steps, boundaries)
    costs: dict[StageOutcome, Cost] = defaultdict(Cost)
    gap_cost = Cost()
    reason_steps: dict[StageOutcome, dict[int, Volume]] = defaultdict(lambda: defaultdict(Volume))
    decision_rows: dict[StageOutcome, dict[str | None, list[RolloutFate]]] = defaultdict(lambda: defaultdict(list))
    totals: list[Counter] = [Counter(), Counter()]
    contributors: list[dict[StageOutcome, Counter]] = [defaultdict(Counter), defaultdict(Counter)]
    matrix_counts: list[dict[str | None, Counter]] = [defaultdict(Counter), defaultdict(Counter)]
    matrix_costs: list[Counter] = [Counter(), Counter()]
    for row in rows:
        outcome = outcomes[row.attempt_id, row.rollout_id]
        for total, name in zip(totals, (row.source, row.family), strict=True):
            total[name] += 1
        if outcome.stage is Stage.TRAINED:
            continue
        costs[outcome].add(row)
        missing = outcome.missing_record
        if missing:
            gap_cost.add(row)
        elif row.step is not None:
            reason_steps[outcome][row.step].add(row.response_tokens or 0)
        if outcome.timeout_kind is not None or outcome.reason in {Reason.STALE, Reason.BELOW_MINIMUM_GROUP_SIZE}:
            decision_rows[outcome][row.source].append(row)
        for index, name in enumerate((row.source, row.family)):
            contributors[index][outcome][name] += 1
            matrix_counts[index][name]["missing" if missing else outcome.stage] += 1
            if not missing:
                matrix_costs[index][name] += row.response_tokens or 0

    length_rate = length_stops / len(rows) if rows else 0.0
    length_verdict = {
        "rate": length_rate,
        "level": "act" if length_rate >= _LENGTH_ACT else "watch" if length_rate >= _LENGTH_WATCH else "ok",
        "reference": "length",
    }
    issues = {}
    missing_records = []
    timeout_counts = {row["step"]: row["generation_timeouts"][0] for row in steps if "generation_timeouts" in row}
    trends = {"generation_timeouts": windows.compare(timeout_counts)}
    ranked_costs = {}
    for outcome, cost in costs.items():
        stage, reason = outcome
        sources = _contributors(contributors[0][outcome], totals[0])
        record = {
            "stage": stage,
            "reason": reason,
            **cost.record(),
            "sources": sources,
            "families": _contributors(contributors[1][outcome], totals[1])[:3],
        }
        if outcome.missing_record:
            missing_records.append(record)
            continue
        counts = {step: volume.rollouts for step, volume in reason_steps[outcome].items()}
        trend = windows.compare(counts)
        verdict = length_verdict if reason == "length" else windows.verdict(counts, trend["recent"])
        primary_source = next((row["name"] for row in sources if row["name"] is not None), None)
        evidence = _decision_evidence(outcome, decision_rows.get(outcome, {}).get(primary_source, ()))
        issues[reason] = record | {"trend": trend, "verdict": verdict, "decision": evidence}
        trends[reason] = trend
        ranked_costs[reason] = (cost, verdict["level"] == "act")

    changes = []
    for key, trend in trends.items():
        before, after = trend["before"], trend["after"]
        if before is not None and after is not None and after > before:
            changes.append((after - before, key, trend))
    biggest = max(changes, default=None, key=lambda change: change[0])
    change = None
    if biggest:
        _, key, trend = biggest
        change = {"key": key, **trend}
        if key in issues:
            issue = issues[key]
            outcome = StageOutcome(issue["stage"], key)
            change["points"] = {step: value.pair() for step, value in reason_steps[outcome].items()}

    def ranked(metric: Callable[[Cost], float | None]) -> list[str]:
        def sort_key(reason: str) -> tuple:
            cost, act = ranked_costs[reason]
            value = metric(cost)
            return (not act, value is None, -(value or 0), -cost.rollouts, reason)

        return sorted(ranked_costs, key=sort_key)[:_LIMIT]

    matrix = {
        group: [
            {"name": name, "generated": total[name], "tokens": token_cost[name], "cells": counts[name]}
            for name in sorted(total, key=lambda name: (-token_cost[name], -total[name], name or ""))
        ]
        for group, total, counts, token_cost in zip(
            ("source", "family"), totals, matrix_counts, matrix_costs, strict=True
        )
    }
    return {
        "issues": issues,
        "ranked": {
            "tokens": ranked(lambda cost: cost.tokens if cost.token_count else None),
            "rollouts": ranked(lambda cost: cost.rollouts),
            "seconds": ranked(lambda cost: cost.seconds if cost.timed else None),
        },
        "missing": gap_cost.record() | {"reasons": missing_records},
        "matrix": matrix,
        "resume": windows.resume,
        "window": _WINDOW,
        "change": change,
        "length_stop": length_verdict,
    }
