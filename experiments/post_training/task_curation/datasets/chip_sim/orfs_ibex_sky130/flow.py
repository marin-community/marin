# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reading an OpenROAD-flow-scripts run's reports and scoring its PPA against the task's targets.

ORFS writes one log per stage under ``logs/<platform>/<design>/<variant>`` and the final timing and
area summary to ``6_report.log``; KLayout writes a ``.lyrdb`` DRC database and netgen a LVS log. The
functions here turn those files into the timing, area and power numbers the reward uses — total
negative slack is reported beside them, not scored — plus the DRC and LVS verdicts. The converter
states the targets and the grader applies them, so both read one definition.
"""

from __future__ import annotations

import re

DESIGN_DIRECTORY = "chip_layout_task"
"""The design directory the grader writes the task's configuration into, below the platform."""
TIMING_WEIGHT = 0.6
AREA_WEIGHT = 0.25
POWER_WEIGHT = 0.15
WNS = re.compile(r"worst slack max\s+(-?[0-9.]+)")
TNS = re.compile(r"tns max\s+(-?[0-9.eE+]+)")
AREA = re.compile(r"Design area\s+([0-9.]+)\s+u\^2")
POWER = re.compile(r"Total power\s+([0-9.eE+-]+)")
LYRDB_ITEM = re.compile(r"<item\b")
LVS_MATCH = "Circuits match uniquely"


class FlowError(RuntimeError):
    """A flow run did not produce the reports the score needs."""


def final_metrics(log: str) -> dict[str, float]:
    """The timing, area and power summary of a completed ``6_report`` run."""
    metrics: dict[str, float] = {}
    if match := WNS.search(log):
        metrics["wns_ns"] = float(match.group(1))
    if match := TNS.search(log):
        metrics["tns_ns"] = float(match.group(1))
    if match := AREA.search(log):
        metrics["area_um2"] = float(match.group(1))
    if match := POWER.search(log):
        metrics["power_mw"] = float(match.group(1)) * 1e3
    missing = sorted({"wns_ns", "tns_ns", "area_um2", "power_mw"} - set(metrics))
    if missing:
        raise FlowError(f"The final report has no {missing}")
    return metrics


def drc_violations(report: str) -> int:
    """The number of items in a KLayout ``.lyrdb`` database."""
    return len(LYRDB_ITEM.findall(report))


def lvs_matches(log: str) -> bool:
    """Whether netgen reported a unique circuit match."""
    return LVS_MATCH in log


def score(metrics: dict[str, float], targets: dict[str, float], period_ns: float) -> tuple[float, dict[str, float]]:
    """Timing, area and power ratios: timing degrades over the first fifth of the period, then 0."""
    slack = metrics["wns_ns"]
    timing = min(1.0, max(0.0, 1.0 + slack / (0.2 * period_ns))) if slack < 0 else 1.0
    area = min(1.0, targets["area_um2"] / metrics["area_um2"]) if metrics["area_um2"] else 0.0
    power = min(1.0, targets["power_mw"] / metrics["power_mw"]) if metrics["power_mw"] else 0.0
    ratios = {"timing": timing, "area": area, "power": power}
    total = TIMING_WEIGHT * timing + AREA_WEIGHT * area + POWER_WEIGHT * power
    return total, ratios
