# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Aggregate observed rollouts before returning data to the browser."""

from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from math import floor, isfinite, sqrt
from statistics import fmean, median
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from .analysis_records import Fate, Reason, RolloutFate, UpdateHealth, canonical_source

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


def fate_key(row: RolloutFate) -> str:
    if row.fate is Fate.DROPPED:
        return row.fate_reason or Reason.OTHER
    return row.fate_reason or row.fate or "unclassified"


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


def fate_counts(rows: Sequence[RolloutFate], live_edge: tuple[str, int] | None = None) -> dict:
    counts = Counter(row.fate or "unclassified" for row in rows)
    no_signal = Counter(row.fate_reason for row in rows if row.fate == Fate.NO_SIGNAL)
    drops = Counter(row.fate_reason or "other" for row in rows if row.fate == Fate.DROPPED)
    gaps = Counter(fate_gap(row, live_edge) for row in rows if row.fate is None)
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


@dataclass
class LeaseCounts:
    fates: Counter[str] = field(default_factory=Counter)
    tokens: Counter[str] = field(default_factory=Counter)
    gaps: Counter[str] = field(default_factory=Counter)
    stops: Counter[StopGroup] = field(default_factory=Counter)
    response_coverage: int = 0
    trained_tokens: int | None = 0

    def add(self, other: "LeaseCounts") -> None:
        self.fates.update(other.fates)
        self.tokens.update(other.tokens)
        self.gaps.update(other.gaps)
        self.stops.update(other.stops)
        self.response_coverage += other.response_coverage
        self.trained_tokens = (
            None
            if self.trained_tokens is None or other.trained_tokens is None
            else self.trained_tokens + other.trained_tokens
        )


def counts_by_step(rows: Sequence[RolloutFate], live_edge: tuple[str, int] | None) -> dict[int, LeaseCounts]:
    steps = defaultdict(LeaseCounts)
    for row in rows:
        if row.step is None:
            continue
        bucket = steps[row.step]
        reason = fate_key(row)
        bucket.fates[reason] += 1
        bucket.stops[stop_group(row.stop_reason)] += 1
        if row.response_tokens is not None:
            bucket.tokens[reason] += row.response_tokens
            bucket.response_coverage += 1
        if row.fate is None:
            bucket.gaps[fate_gap(row, live_edge)] += 1
        if row.fate is Fate.TRAINED and bucket.trained_tokens is not None:
            bucket.trained_tokens = None if row.loss_tokens is None else bucket.trained_tokens + row.loss_tokens
    return dict(sorted(steps.items()))


def bins_by_step(
    steps: dict[int, LeaseCounts], bounds: tuple[int, int], bars: int
) -> tuple[int, dict[tuple[int, int], LeaseCounts]]:
    start, end = bounds
    size = max(1, (end - start + bars) // bars)
    bins = defaultdict(LeaseCounts)
    for step, bucket in steps.items():
        first = start + (step - start) // size * size
        bins[first, min(first + size - 1, end)].add(bucket)
    return size, dict(bins)


def fate_chart(bins: dict[tuple[int, int], LeaseCounts], drops: Sequence[str]) -> dict:
    categories = {
        "trained": [Fate.TRAINED],
        "all_pass": [Reason.ALL_PASS],
        "all_fail": [Reason.ALL_FAIL, Reason.ALL_EQUAL, Fate.NO_SIGNAL],
        **{key: [key] for key in drops[:2]},
        "other_dropped": drops[2:],
        "unclassified": ["unclassified"],
    }
    output = []
    present = set()
    for (first, last), bucket in bins.items():
        counts, tokens = bucket.fates, bucket.tokens
        totals = counts.total(), tokens.total()
        starts = [0, 0]
        segments = {}
        for name, keys in categories.items():
            if not any(counts[key] for key in keys):
                continue
            segment: dict[str, list[float | int] | dict[str, int]] = {}
            for i, (unit, counter) in enumerate((("rollouts", counts), ("tokens", tokens))):
                n = sum(counter[key] for key in keys)
                extent = (starts[i], starts[i] + n)
                starts[i] = extent[1]
                segment[unit] = [*(value / totals[i] if totals[i] else 0 for value in extent), n]
                if len(keys) > 1:
                    segment[unit + "_split"] = {key: counter[key] for key in keys if counter[key]}
            segments[name] = segment
            present.add(name)
        output.append(
            {
                "first": first,
                "last": last,
                "rollouts": totals[0],
                "tokens": totals[1],
                "segments": segments,
                "yield": (
                    bucket.trained_tokens / totals[1]
                    if bucket.trained_tokens is not None
                    and totals[1]
                    and bucket.response_coverage == totals[0]
                    and not bucket.gaps
                    else None
                ),
                "gaps": dict(bucket.gaps),
                "response_coverage": bucket.response_coverage,
            }
        )
    return {
        "categories": {key: keys for key, keys in categories.items() if key in present},
        "bins": output,
    }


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


def stop_chart(bins: dict[tuple[int, int], LeaseCounts]) -> list[dict]:
    steps = []
    for (first, last), bucket in bins.items():
        recorded = bucket.stops.total() - bucket.stops["unrecorded"]
        if recorded:
            steps.append(
                {
                    "first": first,
                    "last": last,
                    "count": recorded,
                    "counts": {key: value for key, value in bucket.stops.items() if key != "unrecorded"},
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
        for (step, source, stop, timeout, limit), group in sorted(groups.items(), key=lambda item: item[0][0])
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
