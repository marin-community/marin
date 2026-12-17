# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Aggregate observed rollouts before returning data to the browser."""

from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Sequence
from math import floor, isfinite, sqrt
from statistics import fmean, median
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from .analysis_records import Fate, RolloutFate, UpdateHealth

_GROUP_FIELDS = {
    "source": "source",
    "family": "family",
    "task": "task_id",
    "group": "group_id",
    "stop": "stop_reason",
    "reason": "fate_reason",
    "timeout": "timeout_kind",
    "lag": "lag_bucket",
}
type Grouping = Literal["source", "family", "task", "group", "stop", "reason", "timeout", "lag"]
type Sort = Literal["label", "count", "trained", "no_signal", "dropped", "reward", "length", "p90", "timeouts", "lag"]


class Selection(BaseModel):
    model_config = ConfigDict(frozen=True)

    first: int | None = None
    last: int | None = None
    start_ms: int | None = None
    end_ms: int | None = None
    source: str | None = None
    family: str | None = None
    group_by: Grouping = "family"
    sort: Sort = "count"
    descending: bool = True

    @model_validator(mode="after")
    def ordered_bounds(self):
        if self.first is not None and self.last is not None and self.first > self.last:
            raise ValueError("The first step must be at or before the last step.")
        if self.start_ms is not None and self.end_ms is not None and self.start_ms >= self.end_ms:
            raise ValueError("The start time must be before the end time.")
        return self

    def includes_step(self, step: int | None, timestamp: int | None) -> bool:
        return (
            (self.first is None or (step is not None and step >= self.first))
            and (self.last is None or (step is not None and step <= self.last))
            and (self.start_ms is None or (timestamp is not None and timestamp >= self.start_ms))
            and (self.end_ms is None or (timestamp is not None and timestamp < self.end_ms))
        )

    def includes_rollout(
        self, row: RolloutFate, timestamps: dict[tuple[str | None, int | None], int], *, consumed: bool = False
    ) -> bool:
        step = row.consume_step if consumed else row.step
        timestamp = timestamps.get((row.attempt_id, step)) if consumed else row.finished_at_ms
        return (
            (self.source is None or row.source == self.source)
            and (self.family is None or row.family == self.family)
            and (not consumed or step is not None)
            and self.includes_step(step, timestamp)
        )


def _percentile(numbers: list[float], fraction: float) -> float:
    index = fraction * (len(numbers) - 1)
    left = floor(index)
    return numbers[left] + (numbers[min(left + 1, len(numbers) - 1)] - numbers[left]) * (index - left)


def describe(values: Iterable[float | None]) -> dict:
    numbers = sorted(value for value in values if value is not None and isfinite(value))
    if not numbers:
        return {"count": 0, "mean": None, "median": None, "p90": None, "p99": None, "max": None}
    return {
        "count": len(numbers),
        "mean": fmean(numbers),
        "median": median(numbers),
        "p90": _percentile(numbers, 0.9),
        "p99": _percentile(numbers, 0.99),
        "max": numbers[-1],
    }


def wilson(successes: int, observations: int) -> tuple[float, float] | None:
    if not observations:
        return None
    z = 1.959963984540054
    fraction = successes / observations
    scale = 1 + z * z / observations
    center = fraction + z * z / (2 * observations)
    radius = z * sqrt((fraction * (1 - fraction) + z * z / (4 * observations)) / observations)
    return max(0, (center - radius) / scale), min(1, (center + radius) / scale)


def total(values: Iterable[int | None]) -> int | None:
    numbers = list(values)
    return sum(value for value in numbers if value is not None) if all(value is not None for value in numbers) else None


def observed_tokens(rows: Sequence[RolloutFate]) -> int | None:
    counts = [row.response_tokens for row in rows if row.response_tokens is not None]
    return sum(counts) if counts else None


def yield_for(rows: Sequence[RolloutFate]) -> float | None:
    generated = total(row.response_tokens for row in rows)
    if not generated or any(row.fate is None for row in rows):
        return None
    trained = total(row.loss_tokens for row in rows if row.fate == Fate.TRAINED)
    return trained / generated if trained is not None else None


def group_value(row: RolloutFate, field: Grouping) -> str | None:
    return getattr(row, _GROUP_FIELDS[field])


def fate_counts(rows: Sequence[RolloutFate]) -> dict:
    counts = Counter(row.fate or "unclassified" for row in rows)
    no_signal = Counter(row.fate_reason for row in rows if row.fate == Fate.NO_SIGNAL)
    drops = Counter(row.fate_reason or "other" for row in rows if row.fate == Fate.DROPPED)
    gaps = Counter(row.classification_gap or "no_disposition" for row in rows if row.fate is None)
    return {
        "count": len(rows),
        "fates": dict(counts),
        "no_signal": dict(no_signal),
        "drops": dict(drops.most_common()),
        "gaps": dict(gaps.most_common()),
    }


def worst_sources(rows: Sequence[RolloutFate]) -> dict:
    counts = defaultdict(Counter)
    for row in rows:
        if row.source:
            counts[row.source][row.fate or "unclassified"] += 1
    result = {}
    for fate in (Fate.DROPPED, Fate.NO_SIGNAL):
        candidates = [(source, mix[fate], mix.total()) for source, mix in counts.items() if mix[fate]]
        if candidates:
            name, count, total_count = max(candidates, key=lambda candidate: (candidate[1] / candidate[2], candidate[1]))
            result[fate] = {"source": name, "count": count, "total": total_count}
    return result


def slice_rows(rows: Sequence[RolloutFate], selection: Selection, *, offset: int, limit: int) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[group_value(row, selection.group_by)].append(row)

    def metric(label, group):
        sort = selection.sort
        if sort == "label":
            return label
        if sort == "count":
            return len(group)
        if sort in {"trained", "no_signal", "dropped"}:
            return sum(row.fate == sort for row in group) / len(group)
        if sort == "timeouts":
            return sum(row.timeout_kind is not None for row in group) / len(group)
        if sort == "reward":
            return describe(row.reward_raw for row in group)["mean"]
        if sort == "lag":
            return describe(row.lag for row in group)["mean"]
        return describe(row.response_tokens for row in group)["median" if sort == "length" else "p90"]

    order = [(metric(label, group), label) for label, group in groups.items()]
    selected = [
        label
        for _, label in sorted(
            (item for item in order if item[0] is not None), key=lambda item: item[0], reverse=selection.descending
        )
    ]
    selected.extend(label for value, label in order if value is None)
    slices = []
    for label in selected[offset : offset + limit]:
        group = groups[label]
        mix = fate_counts(group)
        lengths = describe(row.response_tokens for row in group)
        timeout_kinds = Counter(row.timeout_kind for row in group if row.timeout_kind)
        slices.append(
            {
                "label": label,
                **mix,
                "share": len(group) / len(rows),
                "interval": wilson(len(group), len(rows)),
                "fate_intervals": {fate: wilson(mix["fates"].get(fate, 0), len(group)) for fate in Fate},
                "yield": yield_for(group),
                "reward": describe(row.reward_raw for row in group),
                "length": lengths,
                "p90": lengths["p90"],
                "lag": describe(row.lag for row in group),
                "timeouts": timeout_kinds.total(),
                "timeout_interval": wilson(timeout_kinds.total(), len(group)),
                "timeout_kinds": dict(timeout_kinds.most_common()),
                "elapsed": describe(row.elapsed_seconds for row in group),
            }
        )

    return {"total": len(groups), "rows": slices}


def by_step(rows: Sequence[RolloutFate]) -> list[dict]:
    steps = defaultdict(list)
    for row in rows:
        if row.step is not None:
            steps[row.step].append(row)
    output = []
    for step, rollouts in sorted(steps.items()):
        groups = defaultdict(list)
        for row in rollouts:
            groups[row.fate_reason or row.fate or "unclassified"].append(row)
        output.append(
            {
                "step": step,
                "generated": len(rollouts),
                "generated_tokens": total(row.response_tokens for row in rollouts),
                "recorded_tokens": observed_tokens(rollouts),
                "response_coverage": sum(row.response_tokens is not None for row in rollouts),
                "length_stops": sum(row.stop_reason == "length" for row in rollouts),
                "gaps": dict(
                    Counter(row.classification_gap or "no_disposition" for row in rollouts if row.fate is None)
                ),
                "fates": {
                    name: {
                        "count": len(group),
                        "response_tokens": observed_tokens(group),
                        "loss_tokens": total(row.loss_tokens for row in group),
                        "interval": wilson(len(group), len(rollouts)),
                    }
                    for name, group in groups.items()
                },
                "yield": yield_for(rollouts),
                "lags": dict(Counter(row.lag_bucket for row in rollouts if row.lag_bucket is not None)),
            }
        )
    return output


def stop_matrix(rows: Sequence[RolloutFate]) -> dict:
    matrix = defaultdict(Counter)
    totals = Counter()
    steps = defaultdict(Counter)
    for row in rows:
        if row.step is not None:
            stop = row.stop_reason or "unrecorded"
            matrix[row.source][stop] += 1
            totals[stop] += 1
            steps[row.step][stop] += 1
    return {
        "columns": [key for key, count in totals.most_common()],
        "rows": [
            {"source": source, "count": counts.total(), "counts": dict(counts)}
            for source, counts in sorted(matrix.items(), key=lambda item: -item[1].total())
        ],
        "steps": [
            {"step": step, "count": counts.total(), "counts": dict(counts)} for step, counts in sorted(steps.items())
        ],
    }


def stops_by_step(rows: Sequence[RolloutFate]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        if row.step is not None and (row.stop_reason is not None or row.timeout_kind is not None):
            groups[row.step, row.source, row.stop_reason, row.timeout_kind, row.timeout_limit_seconds].append(row)
    return [
        {
            "step": step,
            "source": source,
            "stop": stop,
            "timeout": timeout,
            "limit": limit,
            "count": len(group),
            "elapsed": describe(row.timeout_elapsed_seconds for row in group),
            "attempt_elapsed": describe(row.elapsed_seconds for row in group),
            "loops": (
                dict(sum((Counter(row.loop_hits or {}) for row in group), Counter()))
                if any(row.loop_hits is not None for row in group)
                else None
            ),
        }
        for (step, source, stop, timeout, limit), group in sorted(groups.items(), key=lambda item: item[0][0])
    ]


def with_robust_grad(updates: Sequence[UpdateHealth], *, window: int = 20) -> list[UpdateHealth]:
    history = deque(maxlen=window)
    result = []
    for row in updates:
        value = row.raw_grad_norm
        center = mad = z = None
        if value is not None and isfinite(value):
            if len(history) >= 5:
                center = median(history)
                mad = median(abs(sample - center) for sample in history)
                z = 0.6744897501960817 * (value - center) / mad if mad else None
            history.append(value)
        result.append(
            row.model_copy(update={"grad_norm_median_window": center, "grad_norm_mad_window": mad, "grad_norm_z": z})
        )
    return result
