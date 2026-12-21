# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Materialize per-preset tracker views from published attempt evidence."""

import json
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import UTC, datetime, time, timedelta
from typing import NotRequired, TypedDict

from finestore.rl.rl_progress import (
    CONTROL_COUNT,
    GB200_H100_EQUIVALENT,
    AttemptSummary,
    completed_controls,
    config_values,
    iris_window_seconds,
    is_main_control,
)

_H100_EQUIVALENT = {"H100": 1.0, "GB200": GB200_H100_EQUIVALENT}
# Earlier records carry the raw launch configuration. Current attempts carry the gate's comparison values.
_ARCHIVED_IDENTITY = re.compile(
    r"^(?:run|artifacts|iris\.(?:job_name|wandb_entity|priority)|ray\.(?:rendezvous_dir|log_dir)|"
    r"skyrl\.runtime\.(?:run_id|attempt_id|model|iris_job_id|coordinator_iris_job_id|"
    r"run_index|input_artifacts|tokenizer_source)|"
    r"skyrl\.trainer\.(?:run_name|ckpt_path|export_path|grader_report_dir|dump_grader_report)|"
    r"skyrl\.generator\.trajectory_retention\.(?:run_id|output_path))(?:\.|$)"
)
_TRAINER_TIME = "trainer_seconds"
_PHASE_TIME_PREFIX = "step_seconds/"
_AttemptKey = tuple[str, str]


class _Week(TypedDict):
    outcomes: defaultdict[str, list[float | None]]
    measured_runs: int
    inference_activity: NotRequired[defaultdict[str, float]]


class _TrendPoint(TypedDict):
    value: float
    comparability: str | None
    initial: NotRequired[float]
    gain: NotRequired[float]
    band: NotRequired[tuple[float, float, int]]
    noise: NotRequired[float]
    truncation: NotRequired[float]


def configuration_changes(before: dict, after: dict) -> list[tuple] | None:
    """Return leaf paths and values where two recorded configurations disagree."""
    left, right = before.get("comparison_config"), after.get("comparison_config")
    if left is None or right is None:
        raw_left, raw_right = before.get("launch_config"), after.get("launch_config")
        if raw_left is None or raw_right is None:
            return None
        left, right = (
            {key: value for key, value in config_values(config).items() if not _ARCHIVED_IDENTITY.match(key)}
            for config in (raw_left, raw_right)
        )
    return [
        (key, left.get(key), right.get(key), key in left, key in right)
        for key in sorted(left.keys() | right.keys())
        if key not in left
        or key not in right
        or json.dumps(left[key], sort_keys=True) != json.dumps(right[key], sort_keys=True)
    ]


def _key(row: dict) -> _AttemptKey:
    return row["run_id"], row["attempt_id"]


def _coordinate(point: dict) -> str:
    return "/".join(
        part for part in (point["suite"], point.get("panel"), point.get("benchmark"), point["metric"]) if part
    )


def _scores(row: dict, final: bool) -> dict[str, tuple[float, str | None, int]]:
    results = {}
    step = row.get("result_step") if final else 0
    for point in row.get("evals", ()):
        if (value := point.get("value")) is None or point.get("eligible") is False:
            continue
        selected_step, benchmark = point["step"], point.get("benchmark")
        if not benchmark and point["metric"] not in ("mean", "family_mean", "benchmark_mean"):
            continue
        scored, expected = point.get("n_scored"), point.get("n_expected")
        if not benchmark and expected and scored is not None and scored < expected:
            continue
        if step is None:
            if row["status"] != "running" or benchmark:
                continue
        elif selected_step != step or (benchmark and not benchmark.startswith("family/")):
            continue
        key = _coordinate(point)
        if key not in results or results[key][2] <= selected_step:
            results[key] = value, point.get("comparability"), selected_step
    elapsed, updates = row.get("elapsed_excluding_eval_seconds"), row.get("optimizer_steps")
    if final:
        scope, version = row.get("timing_scope"), row.get("preset_version")
        protocol = json.dumps([version, scope, updates]) if version and scope and updates else None
        if row["status"] == "succeeded" and elapsed is not None and updates:
            results[_TRAINER_TIME] = (elapsed / updates, protocol, 0)
        diagnostics = row.get("diagnostics") or {}
        for phase, seconds in diagnostics.get("step_seconds", {}).items():
            results[_PHASE_TIME_PREFIX + phase] = (seconds, protocol, 0)
        if activity := diagnostics.get("inference_activity"):
            results["inference_idle_share"] = (
                activity["idle_seconds"] / activity["ready_seconds"],
                "vllm-ready-seconds",
                0,
            )
    return results


def tracker_points(row: dict) -> dict[str, tuple[float, str | None]]:
    """Project summary measurements with the same identity used by the full trend."""
    return {
        metric: (value, protocol)
        for metric, (value, protocol, _) in _scores(row, final=True).items()
        if "/family/" not in metric and not metric.startswith(_PHASE_TIME_PREFIX)
    }


def chain(attempts: dict[str, dict], head: str) -> list[tuple[dict, int | None]]:
    """Walk the checkpoint ancestry with inclusive resume bounds."""
    seen = set()
    lineage = []
    through_step = None
    while head in attempts and head not in seen:
        seen.add(head)
        row = attempts[head]
        lineage.append((row, through_step))
        parent = row.get("resumed_from")
        if parent is None:
            break
        through_step = parent["step"] if through_step is None else min(through_step, parent["step"])
        head = parent["attempt_id"]
    return lineage


def _day(row: dict) -> str | None:
    return row.get("completed_at") or row.get("started_at") or row.get("run_date")


def _week(date: datetime) -> str:
    return (date.date() - timedelta(days=date.weekday())).isoformat()


def _reservation_weeks(row: dict, hours: float, terminal: str):
    if not (duration := iris_window_seconds(row.get("started_at"), row.get("completed_at"))):
        yield terminal, hours
        return
    cursor, finish = (datetime.fromisoformat(row[field]) for field in ("started_at", "completed_at"))
    while cursor < finish:
        week = _week(cursor)
        boundary = datetime.combine(datetime.fromisoformat(week).date() + timedelta(days=7), time.min, UTC)
        end = min(finish, boundary)
        yield week, hours * (end - cursor).total_seconds() / duration
        cursor = end


def _weekly_resources(rows: list[dict], controls: list[dict], measurements: dict[_AttemptKey, dict]) -> dict:
    weeks: defaultdict[str, _Week] = defaultdict(
        lambda: _Week(outcomes=defaultdict(lambda: [0.0, None]), measured_runs=0)
    )
    storage = set()
    kept_bytes = 0
    activity_totals = defaultdict(float)
    for row in sorted(rows, key=lambda row: _day(row) or "", reverse=True):
        if row["status"] == "running":
            continue
        diagnostics = row.get("diagnostics") or {}
        root, size = row.get("artifact_uri"), diagnostics.get("storage_bytes")
        if root and size is not None and root not in storage:
            storage.add(root)
            kept_bytes += size
        if not (date := _day(row)):
            continue
        terminal = _week(datetime.fromisoformat(date))
        week = weeks[terminal]
        if activity := diagnostics.get("inference_activity"):
            weekly_activity = week.setdefault("inference_activity", defaultdict(float))
            for key, seconds in activity.items():
                weekly_activity[key] += seconds
                activity_totals[key] += seconds
        reason = diagnostics.get("failure")
        outcome = row["status"]
        if outcome == "failed" and reason in {"preempted", "cancelled"}:
            outcome = reason
        counts = week["outcomes"][outcome]
        counts[0] = (counts[0] or 0) + 1
        compute = row.get("compute") or {}
        hours = compute.get("reserved_gpu_hours")
        factor = _H100_EQUIVALENT.get(compute.get("accelerator", ""))
        if hours is not None and factor is not None:
            week["measured_runs"] += 1
            for reservation_week, reserved in _reservation_weeks(row, hours * factor, terminal):
                entry = weeks[reservation_week]["outcomes"][outcome]
                entry[1] = (entry[1] or 0) + reserved
    medians = defaultdict(list)
    for row in controls:
        compute = row.get("compute") or {}
        if (factor := _H100_EQUIVALENT.get(compute.get("accelerator"))) is not None:
            for key in ("training_gpu_hours", "reserved_gpu_hours"):
                if (hours := compute.get(key)) is not None:
                    medians[key].append(hours * factor)
        for key, (value, _, _) in measurements[_key(row)].items():
            if key == _TRAINER_TIME or key.startswith(_PHASE_TIME_PREFIX):
                medians[key].append(value)
        if (size := (row.get("diagnostics") or {}).get("storage_bytes")) is not None:
            medians["kept_bytes"].append(size)
    summary: dict[str, object] = {
        key: statistics.median(values) for key, values in medians.items() if not key.startswith(_PHASE_TIME_PREFIX)
    }
    summary["step_seconds"] = {
        key.removeprefix(_PHASE_TIME_PREFIX): statistics.median(values)
        for key, values in medians.items()
        if key.startswith(_PHASE_TIME_PREFIX)
    }
    reserved = [
        (status, hours)
        for week in weeks.values()
        for status, (_, hours) in week["outcomes"].items()
        if hours is not None
    ]
    if total := sum(hours for _, hours in reserved):
        summary["failed_reserved_share"] = sum(hours for status, hours in reserved if status == "failed") / total
    return {
        "weeks": dict(weeks),
        "kept_bytes": kept_bytes if storage else None,
        "listed_roots": len(storage),
        "summary": summary,
        **({"inference_activity": activity_totals} if activity_totals else {}),
    }


def preset_view(rows: list[dict], read_configs: Callable[[set[_AttemptKey]], dict[_AttemptKey, dict]]) -> dict:
    """Project the current controls and per-attempt diagnostics for one preset."""
    main = [row for row in rows if is_main_control(AttemptSummary.model_construct(**row))]
    main_keys = {_key(row) for row in main}
    controls = completed_controls(AttemptSummary.model_construct(**row) for row in main)
    cohorts = defaultdict(list)
    for control in controls:
        cohorts[control.preset_version].append((control.run_id, control.attempt_id))
    measurements = {_key(row): _scores(row, final=True) for row in rows}
    bands = {}
    for version, keys in cohorts.items():
        if version is None:
            continue
        comparable = defaultdict(list)
        for key in keys[:CONTROL_COUNT]:
            for metric, (value, protocol, _) in measurements[key].items():
                if protocol is not None:
                    comparable[metric, protocol].append(value)
        for (metric, protocol), values in comparable.items():
            if len(values) == CONTROL_COUNT:
                bands[version, metric, protocol] = (statistics.mean(values), statistics.stdev(values), len(values))

    history = sorted(
        (
            row
            for row in rows
            if row.get("preset_version") and row.get("branch") and (row["branch"] != "main" or _key(row) in main_keys)
        ),
        key=lambda row: row.get("started_at") or _day(row) or "",
    )
    transitions = {}
    main_versions = {}
    previous = {}
    for after in history:
        branch = after["branch"]
        before = previous.get(branch) or main_versions.get(after.get("base_preset_version"))
        previous[branch] = after
        if branch == "main":
            main_versions[after["preset_version"]] = after
        if before is None or before["preset_version"] == after["preset_version"]:
            continue
        transitions[_key(after)] = before
    markers = {}
    if transitions:
        configs = read_configs(transitions.keys() | {_key(row) for row in transitions.values()})
        for key, before in transitions.items():
            markers[key] = {
                "previous": before.get("commit"),
                "changes": configuration_changes(configs.get(_key(before), {}), configs.get(key, {})),
            }

    trend = []
    for row in rows:
        key = _key(row)
        truncations = {
            (_coordinate(point), point["step"]): point["truncated"]
            for point in row.get("evals", ())
            if point.get("truncated") is not None
        }
        version = row.get("base_preset_version") if row.get("branch") != "main" else row.get("preset_version")
        initial = _scores(row, final=False)
        points = {}
        for metric, (value, protocol, step) in measurements[key].items():
            point = _TrendPoint(value=value, comparability=protocol)
            ref = initial.get(metric)
            if step > 0 and ref and (ref[1] is None or ref[1] == protocol):
                point["initial"] = ref[0]
                point["gain"] = value - ref[0]
            if band := bands.get((version, metric, protocol)):
                point["band"] = band
                if band[1] > 0:
                    point["noise"] = (value - band[0]) / band[1]
            if (truncation := truncations.get((metric, step))) is not None:
                point["truncation"] = truncation
            points[metric] = point
        if points or key in markers:
            trend.append((*key, points, markers.get(key)))
    latest = max(
        (row for row in main if row.get("preset_version")),
        key=lambda row: row.get("started_at") or _day(row) or "",
        default=None,
    )
    failed: dict[str, int] = defaultdict(int)
    for row in main:
        if row["status"] == "failed" and row.get("preset_version"):
            failed[row["preset_version"]] += 1
    finished = [
        seconds
        for row in main
        if row["status"] == "succeeded"
        and (seconds := iris_window_seconds(row.get("started_at"), row.get("completed_at")))
    ]
    normal = timedelta(seconds=2 * statistics.median(finished)) if len(finished) >= 2 else None
    overdue = (
        [
            (
                row["label"],
                *_key(row),
                (datetime.fromisoformat(row["started_at"]) + normal).isoformat(),
            )
            for row in main
            if row["status"] == "running" and row.get("started_at")
        ]
        if normal is not None
        else []
    )
    version = latest["preset_version"] if latest else None
    current = set(cohorts[version][:CONTROL_COUNT]) if version else set()
    attempts = {row["attempt_id"]: row for row in rows}
    ambiguous = {key for key, count in Counter(row["attempt_id"] for row in rows).items() if count > 1}
    for key in ambiguous:
        attempts.pop(key)
    parents = {row["resumed_from"]["attempt_id"] for row in attempts.values() if row.get("resumed_from")}
    series = [
        [
            {
                **{
                    key: member.get(key)
                    for key in (
                        "attempt_id",
                        "run_id",
                        "native_run_id",
                        "label",
                        "started_at",
                        "run_date",
                        "completed_at",
                        "compute",
                        "status",
                        "resumed_from",
                        "result_step",
                    )
                },
                "through_step": bound,
                "evals": [point for point in member.get("evals", ()) if not point.get("benchmark")],
            }
            for member, bound in chain(attempts, row["attempt_id"])
        ]
        for row in sorted(attempts.values(), key=lambda item: item.get("started_at") or _day(item) or "", reverse=True)
        if row["attempt_id"] not in parents
    ]
    return {
        "trend": trend,
        "series": series,
        "resources": {
            **_weekly_resources(rows, [row for row in main if _key(row) in current], measurements),
            "control_version": version,
            "control_count": len(current),
        },
        "health": {
            "version": version,
            "succeeded": {version: len(keys) for version, keys in cohorts.items() if version},
            "failed": failed,
            "stale_after": overdue,
        },
    }
