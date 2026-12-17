# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Aggregate observed rollouts before returning data to the browser."""

from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Sequence
from math import floor, isfinite, sqrt
from statistics import fmean, median
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from .analysis_records import RolloutFate, UpdateHealth, canonical_source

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
type Sort = Literal["label", "count", "trained", "losses", "reward", "length", "p90", "timeouts", "lag"]
type StopGroup = Literal[
    "finished", "length", "total_turn_timeout", "error", "max_turns", "repetition", "other", "unrecorded"
]
_STOP_GROUPS: tuple[StopGroup, ...] = (
    "finished",
    "length",
    "total_turn_timeout",
    "error",
    "max_turns",
    "repetition",
    "other",
    "unrecorded",
)


def stop_group(reason: str | None) -> StopGroup:
    if reason in ("stop", "done", "finished"):
        return "finished"
    if reason in ("repetition", "repeat_stall", "loop"):
        return "repetition"
    if not reason or reason == "unrecorded":
        return "unrecorded"
    return reason if reason in ("length", "total_turn_timeout", "error", "max_turns") else "other"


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

    @field_validator("source")
    @classmethod
    def canonical_source_filter(cls, value: str | None) -> str | None:
        return canonical_source(value) if value is not None else None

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


def group_value(row: RolloutFate, field: Grouping) -> str | None:
    return getattr(row, _GROUP_FIELDS[field])


def fate_gap(row: RolloutFate, live_edge: tuple[str, int] | None) -> str:
    gap = row.classification_gap or "no_disposition"
    if (
        live_edge
        and gap == "no_disposition"
        and row.attempt_id == live_edge[0]
        and row.step is not None
        and row.step > live_edge[1]
    ):
        return "in_flight"
    return gap


def slice_rows(
    rows: Sequence[RolloutFate],
    selection: Selection,
    classify: Callable[[RolloutFate], tuple[str, str]],
    *,
    stages: dict[str | None, Counter[str]] | None = None,
    offset: int,
    limit: int,
) -> dict:
    groups = defaultdict(list)
    stage_counts = defaultdict(Counter, stages or {})
    for row in rows:
        if selection.group_by == "reason":
            stage, name = classify(row)
            stage_counts[name][stage] += 1
        else:
            name = group_value(row, selection.group_by)
        groups[name].append(row)

    def counts(label, group):
        if label not in stage_counts:
            stage_counts[label] = Counter(classify(row)[0] for row in group)
        return stage_counts[label]

    def metric(label, group):
        sort = selection.sort
        if sort == "label":
            return label
        if sort == "count":
            return len(group)
        if sort == "trained":
            return counts(label, group)["trained"] / len(group)
        if sort == "losses":
            stages = counts(label, group)
            return (len(group) - stages["trained"] - stages["unknown"]) / len(group)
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
        lengths = describe(row.response_tokens for row in group)
        timeouts = sum(row.timeout_kind is not None for row in group)
        slices.append(
            {
                "label": label,
                "count": len(group),
                "stages": counts(label, group),
                "share": len(group) / len(rows),
                "interval": wilson(len(group), len(rows)),
                "reward": describe(row.reward_raw for row in group),
                "length": lengths,
                "p90": lengths["p90"],
                "lag": describe(row.lag for row in group),
                "timeouts": timeouts,
                "timeout_interval": wilson(timeouts, len(group)),
                "elapsed": describe(row.elapsed_seconds for row in group),
            }
        )
    return {"total": len(groups), "rows": slices}


def counts_by_step(rows: Sequence[RolloutFate]) -> dict[int, Counter[StopGroup]]:
    steps: dict[int, Counter[StopGroup]] = defaultdict(Counter)
    for row in rows:
        if row.step is not None:
            steps[row.step][stop_group(row.stop_reason)] += 1
    return dict(sorted(steps.items()))


def bins_by_step(
    steps: dict[int, Counter[StopGroup]],
    bounds: tuple[int, int],
    bars: int,
) -> tuple[int, dict[tuple[int, int], Counter[StopGroup]]]:
    start, end = bounds
    size = max(1, (end - start + bars) // bars)
    bins: dict[tuple[int, int], Counter[StopGroup]] = defaultdict(Counter)
    for step, counts in steps.items():
        first = start + (step - start) // size * size
        bins[first, min(first + size - 1, end)].update(counts)
    return size, dict(bins)


def stop_matrix(rows: Sequence[RolloutFate]) -> dict:
    matrix = defaultdict(Counter)
    totals = Counter()
    for row in rows:
        if row.step is not None:
            stop = stop_group(row.stop_reason)
            matrix[row.source][stop] += 1
            totals[stop] += 1

    def unfinished(counts):
        return (counts.total() - counts["finished"] - counts["unrecorded"]) / counts.total()

    columns = [group for group in _STOP_GROUPS if totals[group]]
    return {
        "columns": columns,
        "heat_max": {
            group: max(counts[group] / counts.total() for counts in matrix.values())
            for group in columns
            if group not in ("finished", "unrecorded")
        },
        "rows": [
            {"source": source, "count": counts.total(), "counts": dict(counts)}
            for source, counts in sorted(
                matrix.items(), key=lambda item: (unfinished(item[1]), item[1].total()), reverse=True
            )
        ],
    }


def stop_chart(bins: dict[tuple[int, int], Counter[StopGroup]]) -> list[dict]:
    steps = []
    for (first, last), bucket in bins.items():
        recorded = bucket.total() - bucket["unrecorded"]
        if recorded:
            steps.append(
                {
                    "first": first,
                    "last": last,
                    "count": recorded,
                    "counts": {key: value for key, value in bucket.items() if key != "unrecorded"},
                }
            )
    return steps


def stops_by_step(rows: Sequence[RolloutFate]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        if row.step is not None and row.timeout_kind is not None:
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
                dict(Counter(hit for row in group for hit in row.loop_hits or ()))
                if any(row.loop_hits is not None for row in group)
                else None
            ),
        }
        for (step, source, stop, timeout, limit), group in sorted(groups.items(), key=lambda item: -item[0][0])
    ]


class UpdateHealthPoint(UpdateHealth):
    grad_norm_median_window: float | None = None
    grad_norm_mad_window: float | None = None
    grad_norm_z: float | None = None


def with_robust_grad(updates: Sequence[UpdateHealth], *, window: int = 20) -> list[UpdateHealthPoint]:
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
            UpdateHealthPoint(
                **row.model_dump(), grad_norm_median_window=center, grad_norm_mad_window=mad, grad_norm_z=z
            )
        )
    return result
