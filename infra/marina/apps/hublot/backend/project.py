# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project Finelog records onto the fields used by Hublot."""

import hashlib
import json
import math
import re
from typing import Any

from .queries import CAPACITY_EVENT, CONFIG_EVENT, GPU_METRICS, GRADING_METRICS
from .query_contract import (
    ATTRIBUTE_FIELDS,
    BODY_FIELDS,
    CUMULATIVE_NAMES,
    DRIVER_LINE_PATTERNS,
    DRIVER_TIMESTAMP,
    SNAPSHOT_NAMES,
)

_CONFIG_FIELDS = (
    "mini_batch_size",
    "max_staleness_steps",
    "generation_workers",
    "policy_nodes",
    "policy_gpus_per_node",
    "policy_tp",
    "policy_pp",
    "policy_cp",
    "policy_ep",
    "strategy",
)
_SOURCE_FIELDS = ("cluster", "service", "run_id", "job_id", "execution_uid", "region", "node_name", "process_index")
_ANSI_COLOR = re.compile(r"\x1b\[[0-9;]*m")
_LOG_TIME = re.compile(DRIVER_TIMESTAMP)
_DRIVER_FACT = re.compile("|".join(DRIVER_LINE_PATTERNS))


def _object(raw: str | None) -> dict[str, Any] | None:
    try:
        value = json.loads(raw) if raw else None
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _scalars(values: dict[str, Any], fields: tuple[str, ...]) -> dict[str, str | int | float | bool]:
    return {
        key: value
        for key in fields
        if isinstance((value := values.get(key)), (str, int, float))
        and (not isinstance(value, float) or math.isfinite(value))
    }


def _stable_count(row: dict[str, Any]) -> int | None:
    value = row["min_value"]
    if value is None or value != row["max_value"]:
        return None
    return int(value) if 0 < value < 2**53 and int(value) == value else None


def run_facts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Collect run settings from the scoped overview read."""
    configuration = None
    counts: dict[str, int | None] = dict.fromkeys((*GPU_METRICS.values(), "bufferCapacity"))
    separate_grading = False
    for row in rows:
        name, metric = row["name"], row["metric"]
        if name == CONFIG_EVENT:
            if row["configurations"] == 1:
                configuration = _scalars(_object(row["configuration"]) or {}, _CONFIG_FIELDS)
        elif name == CAPACITY_EVENT:
            counts["bufferCapacity"] = _stable_count(row)
        elif metric in GPU_METRICS:
            counts[GPU_METRICS[metric]] = _stable_count(row)
        elif metric in GRADING_METRICS:
            separate_grading = True
    return {
        "configuration": configuration,
        "runSettings": {**counts, "separateGrading": separate_grading},
    }


def response_activity(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Expose only the last complete family summary or worker coverage."""
    if not rows:
        return None
    row = rows[0]
    body = _object(row["body_json"]) or {}
    workers, reporting = body.get("workers"), body.get("reporting")
    if not isinstance(workers, int) or not isinstance(reporting, int) or not 0 <= reporting <= workers or workers <= 0:
        return None
    sample = {"timestamp_ms": row["timestamp_ms"], "workers": workers, "reporting": reporting}
    if reporting != workers:
        return sample
    encoded = body.get("families")
    families = _object(encoded) if isinstance(encoded, str) and len(encoded) <= 4096 else None
    if families is None or len(families) > 25:
        return None
    readings = []
    for name, pair in families.items():
        if not isinstance(pair, list) or len(pair) != 2 or any(type(n) is not int or n < 0 for n in pair) or not pair[0]:
            return None
        readings.append({"family": name, "count": pair[0], "oldest_ms": pair[1]})
    return {**sample, "families": readings}


def _series_id(key: tuple) -> str:
    # A delta may encounter engines in a different order than the initial window.
    return hashlib.blake2b(json.dumps(key).encode(), digest_size=12).hexdigest()


def telemetry_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Preserve the full source and engine-label distinctions without returning their raw metadata.
    origins: dict[tuple, str] = {}
    series_ids: dict[tuple, str] = {}
    output = []
    for row in rows:
        attributes = _object(row["attributes_json"]) or {}
        resource_text = row["resource_attributes_json"]
        resource_data = _object(resource_text)
        # Keep unreadable resource labels distinct so their counters are not merged.
        resource = json.dumps(resource_data, sort_keys=True) if resource_data is not None else resource_text or "{}"
        origin = (*(row[key] for key in _SOURCE_FIELDS), resource)
        if origin not in origins:
            origins[origin] = _series_id(origin)
        source = origins[origin]
        name = row["name"]
        measurement = {
            "name": name,
            "source": source,
            "seq": row["seq"],
            "timestamp_ms": row["timestamp_ms"],
            "value": row["value"] if row["value"] is not None and math.isfinite(row["value"]) else None,
            "attributes_json": _scalars(attributes, ATTRIBUTE_FIELDS),
            "body_json": _scalars(_object(row["body_json"]) or {}, BODY_FIELDS),
        }
        if name in CUMULATIVE_NAMES or name in SNAPSHOT_NAMES:
            if name in SNAPSHOT_NAMES:
                attributes.pop("step", None)
            labels = json.dumps(attributes, sort_keys=True)
            key = (source, labels)
            if key not in series_ids:
                series_ids[key] = _series_id(key)
            measurement["engineSeries"] = series_ids[key]
        output.append(measurement)
    return output


def driver_facts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    facts = []
    for row in rows:
        line = _ANSI_COLOR.sub("", row["line"])
        match = _DRIVER_FACT.search(line)
        if match is None:
            continue
        stamp = _LOG_TIME.search(line)
        prefix = stamp.group() + " " if stamp else ""
        facts.append({"key": row["key"], "epoch_ms": row["epoch_ms"], "seq": row["seq"], "line": prefix + match.group()})
    return facts
