# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Summarize recorded loss costs and compare covered lease steps."""

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import median

from .analysis_funnel import CellKey, Cost, Stage, StageCell, StageOutcome, Volume
from .analysis_records import Reason, RolloutFate
from .analysis_stats import describe

_WINDOW = 8
_MIN_ACT_LOSSES = 5
_MIN_LARGE_SOURCE = 500
_LARGE_SOURCE_RATE = 0.50
_LENGTH_WATCH = 0.05
_LENGTH_ACT = 0.10


def _contributors(counts: Mapping[str | None, Volume], totals: Mapping[str | None, Volume]) -> list[dict]:
    average = sum(volume.rollouts for volume in counts.values()) / sum(volume.rollouts for volume in totals.values())
    return [
        {
            "name": name,
            "rollouts": volume.rollouts,
            "generated": totals[name].rollouts,
            "tokens": volume.tokens,
            "generated_tokens": totals[name].tokens,
        }
        for name, volume in sorted(
            counts.items(),
            key=lambda item: (average * totals[item[0]].rollouts - item[1].rollouts, -item[1].rollouts, item[0] or ""),
        )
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
        covered = {row["step"]: row["generated"][0] for row in steps if not row["low_coverage"] and row["evidenced"][0]}
        return cls(covered, max((step for step in boundaries if step <= last), default=None), last - _WINDOW + 1)

    def rate(self, counts: Mapping[int, int], start: int, end: int | None = None) -> tuple[float | None, int]:
        steps = [step for step in self.covered if step >= start and (end is None or step < end)]
        total = sum(self.covered[step] for step in steps)
        return (sum(counts.get(step, 0) for step in steps) / total if total else None, len(steps))

    def compare(self, counts: Mapping[int, int]) -> dict:
        resume = self.resume
        recent, recent_steps = self.rate(counts, self.recent_start)
        before, before_steps = self.rate(counts, resume - _WINDOW, resume) if resume is not None else (None, 0)
        after, after_steps = self.rate(counts, resume, resume + _WINDOW) if resume is not None else (None, 0)
        return {
            "before": before,
            "before_steps": before_steps,
            "after": after,
            "after_steps": after_steps,
            "recent": recent,
            "recent_steps": recent_steps,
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
            return evidence | {"level": "watch", "trend": "no_baseline"}
        typical = median(baseline)
        spread = max(0.01, 1.4826 * median(abs(rate - typical) for rate in baseline))
        watch_above = typical + 1.5 * spread
        act_above = typical + 3 * spread
        act_at = max(2 * typical, typical + 0.03) if self.resume is None or self.recent_start >= self.resume else None
        act = recent > act_above or (act_at is not None and recent >= act_at)
        level = "act" if act and losses >= _MIN_ACT_LOSSES else "watch" if act or recent > watch_above else "ok"
        return evidence | {
            "level": level,
            "trend": {"act": "spiking", "watch": "rising", "ok": "steady"}[level],
            "median": typical,
            "spread": spread,
            "watch_above": min(watch_above, 1.0),
            "act_above": min(act_above, 1.0),
            "act_at": min(act_at, 1.0) if act_at is not None and act_at <= 1.0 else None,
        }


def summarize_findings(
    cells: Mapping[CellKey, StageCell],
    steps: Sequence[dict],
    boundaries: Sequence[int],
    length_stops: int,
) -> dict:
    windows = Windows.from_steps(steps, boundaries)
    costs: dict[StageOutcome, Cost] = defaultdict(Cost)
    gap_cost = Cost()
    reason_steps: dict[StageOutcome, dict[int, Volume]] = defaultdict(lambda: defaultdict(Volume))
    decision_rows: dict[StageOutcome, dict[str | None, list[RolloutFate]]] = defaultdict(lambda: defaultdict(list))
    totals: list[dict[str | None, Volume]] = [defaultdict(Volume), defaultdict(Volume)]
    contributors: list[dict[StageOutcome, dict[str | None, Volume]]] = [
        defaultdict(lambda: defaultdict(Volume)),
        defaultdict(lambda: defaultdict(Volume)),
    ]
    matrix_counts: list[dict[str | None, Counter]] = [defaultdict(Counter), defaultdict(Counter)]
    matrix_costs: list[Counter] = [Counter(), Counter()]
    for (step, source, family, outcome), cell in cells.items():
        cost = cell.cost
        for total, name in zip(totals, (source, family), strict=True):
            total[name].add(cost.tokens, cost.rollouts)
        if outcome.stage is Stage.TRAINED:
            continue
        costs[outcome].merge(cost)
        missing = outcome.missing_record
        if missing:
            gap_cost.merge(cost)
        elif step is not None:
            reason_steps[outcome][step].add(cost.tokens, cost.rollouts)
        if cell.decision_rows:
            decision_rows[outcome][source].extend(cell.decision_rows)
        for index, name in enumerate((source, family)):
            contributors[index][outcome][name].add(cost.tokens, cost.rollouts)
            matrix_counts[index][name]["missing" if missing else outcome.stage] += cost.rollouts
            if not missing:
                matrix_costs[index][name] += cost.tokens

    generated = sum(volume.rollouts for volume in totals[0].values())
    length_rate = length_stops / generated if generated else 0.0
    length_verdict: dict = {
        "rate": length_rate,
        "level": "act" if length_rate >= _LENGTH_ACT else "watch" if length_rate >= _LENGTH_WATCH else "ok",
        "reference": "length",
        "trend": "size",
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
        verdict: dict = length_verdict if reason == "length" else windows.verdict(counts, trend["recent"])
        large_source = next(
            (
                part
                for part in sources
                if part["name"] is not None
                and part["generated"] >= _MIN_LARGE_SOURCE
                and part["rollouts"] / part["generated"] >= _LARGE_SOURCE_RATE
            ),
            None,
        )
        if large_source:
            verdict = verdict | {
                "large_source": large_source,
                "level": "watch" if verdict["level"] == "ok" else verdict["level"],
            }
        primary_source = next((row["name"] for row in sources if row["name"] is not None), None)
        evidence = _decision_evidence(outcome, decision_rows.get(outcome, {}).get(primary_source, ()))
        issues[reason] = record | {"trend": trend, "verdict": verdict, "decision": evidence}
        trends[reason] = trend
        ranked_costs[reason] = (cost, {"act": 0, "watch": 1, "ok": 2}[verdict["level"]])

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
            cost, urgency = ranked_costs[reason]
            value = metric(cost)
            return (urgency, value is None, -(value or 0), -cost.rollouts, reason)

        return sorted(ranked_costs, key=sort_key)

    matrix = {
        group: [
            {"name": name, "generated": total[name].rollouts, "tokens": token_cost[name], "cells": counts[name]}
            for name in sorted(total, key=lambda name: (-token_cost[name], -total[name].rollouts, name or ""))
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
