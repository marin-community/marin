# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Materialize per-preset tracker views from published attempt evidence."""

import json
import statistics
from collections import defaultdict
from datetime import UTC, datetime, time, timedelta

from finestore.rl.rl_progress import AttemptSummary, completed_controls

_H100_EQUIVALENT = {"H100": 1.0, "GB200": 2.5}
_CONTROL_COUNT = 5
_RECORDED_IDENTITY = (
    "skyrl.runtime.",
    "skyrl.trainer.run_name",
    "skyrl.trainer.ckpt_path",
    "skyrl.trainer.export_path",
    "skyrl.trainer.grader_report_dir",
    "skyrl.generator.trajectory_retention.run_id",
    "skyrl.generator.trajectory_retention.output_path",
)


def configuration_changes(before: dict | None, after: dict | None) -> list[tuple] | None:
    """Return leaf paths and values where two recorded configurations disagree."""
    if before is None or after is None:
        return None

    def leaves(value, prefix=""):
        if isinstance(value, dict) and value:
            for key, child in value.items():
                yield from leaves(child, f"{prefix}.{key}".lstrip("."))
        else:
            yield prefix, value

    left, right = dict(leaves(before)), dict(leaves(after))
    return [
        (key, left.get(key), right.get(key), key in left, key in right)
        for key in sorted(left.keys() | right.keys())
        if key not in left
        or key not in right
        or json.dumps(left[key], sort_keys=True) != json.dumps(right[key], sort_keys=True)
    ]


def _config_for_version(config: dict | None) -> dict | None:
    if config is None:
        return None
    candidate = {key: config[key] for key in ("skyrl", "inputs", "evaluation") if key in config}
    if iris := config.get("iris"):
        candidate["iris"] = {name: iris[name] for name in ("allocation", "cluster", "role_topology") if name in iris}
    return candidate


def _key(row: dict) -> tuple[str, str]:
    return row["run_id"], row["attempt_id"]


def _coordinate(score: dict) -> str:
    return f"{score['profile']}/{score['statistic']}"


def _scores(row: dict, final: bool) -> dict[str, tuple[float, str | None, int]]:
    results = {
        _coordinate(score): (value, score.get("comparability"), score["step"])
        for evaluation in row.get("evaluations", ())
        if (score := evaluation.get("evaluation_score"))
        and (value := evaluation.get("run")) is not None
        and (score["final"] if final else score["step"] == 0)
    }
    elapsed, updates = row.get("elapsed_excluding_eval_seconds"), row.get("optimizer_steps")
    if final and not results and row["status"] == "succeeded" and elapsed and updates:
        results["Trainer seconds per optimizer update"] = (elapsed / updates, f"{row['timing_scope']}/{updates}", 0)
    return results


def _day(row: dict) -> str | None:
    return row.get("completed_at") or row.get("started_at") or row.get("run_date")


def _week(date: datetime) -> str:
    return (date.date() - timedelta(days=date.weekday())).isoformat()


def _reservation_weeks(row: dict, hours: float, terminal: str):
    if not row.get("started_at") or not row.get("completed_at"):
        yield terminal, hours
        return
    start, finish = (datetime.fromisoformat(row[field]) for field in ("started_at", "completed_at"))
    duration = (finish - start).total_seconds()
    if duration <= 0:
        yield terminal, hours
        return
    cursor = start
    while cursor < finish:
        week = _week(cursor)
        boundary = datetime.combine(datetime.fromisoformat(week).date() + timedelta(days=7), time.min, UTC)
        end = min(finish, boundary)
        yield week, hours * (end - cursor).total_seconds() / duration
        cursor = end


def _weekly_resources(rows: list[dict]) -> dict:
    weeks = defaultdict(lambda: defaultdict(float))
    storage = set()
    kept_bytes = 0
    for row in sorted(rows, key=lambda row: _day(row) or "", reverse=True):
        if row["status"] == "running":
            continue
        facts = row.get("diagnostics") or {}
        root, size = row.get("artifact_uri"), facts.get("storage_bytes")
        if root and size is not None and root not in storage:
            storage.add(root)
            kept_bytes += size
        if not (date := _day(row)):
            continue
        terminal = _week(datetime.fromisoformat(date))
        week = weeks[terminal]
        reason = facts.get("failure") or "unknown"
        outcome = row["status"]
        if outcome == "failed" and reason in {"preempted", "cancelled"}:
            outcome = reason
        week[outcome + " runs"] += 1
        compute = row.get("compute") or {}
        hours = compute.get("reserved_gpu_hours")
        factor = _H100_EQUIVALENT.get(compute.get("accelerator", ""))
        if hours is not None and factor is not None:
            for reservation_week, reserved in _reservation_weeks(row, hours * factor, terminal):
                weeks[reservation_week][outcome + " hours"] += reserved
                weeks[reservation_week]["measured runs"] += 1
        if facts.get("inference_idle_seconds") is not None and facts.get("inference_observed_seconds"):
            week["idle seconds"] += facts["inference_idle_seconds"]
            week["observed seconds"] += facts["inference_observed_seconds"]
    return {"weeks": dict(weeks), "kept_bytes": kept_bytes if storage else None, "listed_roots": len(storage)}


def preset_view(rows: list[dict]) -> dict:
    """Project the current controls and per-attempt diagnostics for one preset."""
    controls = completed_controls(AttemptSummary.model_construct(**row) for row in rows if row.get("is_control"))
    cohorts = defaultdict(list)
    for control in controls:
        cohorts[control.preset_version].append((control.run_id, control.attempt_id))
    measurements = {_key(row): _scores(row, final=True) for row in rows}
    bands = {}
    for version, keys in cohorts.items():
        if version is None:
            continue
        comparable = defaultdict(list)
        for key in keys:
            for metric, (value, protocol, _) in measurements[key].items():
                if protocol is not None and len(values := comparable[metric, protocol]) < _CONTROL_COUNT:
                    values.append(value)
        for (metric, protocol), values in comparable.items():
            if len(values) >= 2:
                bands[version, metric, protocol] = (statistics.mean(values), statistics.stdev(values), len(values))

    history = sorted(
        (
            row
            for row in rows
            if row.get("preset_version") and row.get("branch") and (row["branch"] != "main" or row.get("is_control"))
        ),
        key=lambda row: row.get("started_at") or _day(row) or "",
    )
    markers = {}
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
        changes = configuration_changes(
            _config_for_version(before.get("launch_config")), _config_for_version(after.get("launch_config"))
        )
        markers[_key(after)] = {
            "previous": before.get("commit"),
            "keys": (
                [change[0] for change in changes if not change[0].startswith(_RECORDED_IDENTITY)]
                if changes is not None
                else None
            ),
        }

    trend = []
    for row in rows:
        key = _key(row)
        facts = row.get("diagnostics") or {}
        version = row.get("base_preset_version") if row.get("branch") != "main" else row.get("preset_version")
        initial = _scores(row, final=False)
        points = {}
        for metric, (value, protocol, step) in measurements[key].items():
            point: dict[str, float | str | tuple[float, float, int] | None] = {}
            if "/family/" in metric:
                point.update(value=value, comparability=protocol)
            ref = initial.get(metric)
            if step > 0 and ref and (ref[1] is None or ref[1] == protocol):
                point["initial"] = ref[0]
                point["gain"] = value - ref[0]
            if band := bands.get((version, metric, protocol)):
                point["band"] = band
                if band[1] > 0:
                    point["noise"] = (value - band[0]) / band[1]
            if (truncation := facts.get("truncation", {}).get(str(step))) is not None:
                point["truncation"] = truncation
            if point:
                points[metric] = point
        timing = facts.get("step_seconds")
        if points or key in markers or timing:
            trend.append((*key, points, markers.get(key), timing))
    main = [row for row in rows if row.get("is_control") and row.get("branch") == "main" and row.get("dirty") is False]
    latest = max((row for row in main if row.get("preset_version")), key=lambda row: _day(row) or "", default=None)
    finished = [
        seconds
        for row in main
        if row["status"] == "succeeded"
        and row.get("started_at")
        and row.get("completed_at")
        and (
            seconds := (
                datetime.fromisoformat(row["completed_at"]) - datetime.fromisoformat(row["started_at"])
            ).total_seconds()
        )
        > 0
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
    return {
        "trend": trend,
        "resources": _weekly_resources(rows),
        "health": {
            "version": latest["preset_version"] if latest else None,
            "succeeded": {version: len(keys) for version, keys in cohorts.items() if version},
            "stale_after": overdue,
        },
    }
