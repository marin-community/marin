# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reading an OpenROAD-flow-scripts run's reports and scoring its PPA against the task's targets.

ORFS writes one log per stage under ``logs/<platform>/<design>/<variant>`` and the final timing and
area summary across ``6_report.log`` and ``reports/<platform>/<design>/<variant>/6_finish.rpt``;
KLayout writes a ``.lyrdb`` DRC database and netgen a LVS log. The
functions here turn those files into the timing, area and power numbers the reward uses — total
negative slack is reported beside them, not scored — plus the DRC and LVS verdicts. The converter
states the targets and the grader applies them, so both read one definition.
"""

from __future__ import annotations

import math
import re

DESIGN_DIRECTORY = "chip_layout_task"
"""The design directory the grader writes the task's configuration into, below the platform."""
TIMING_WEIGHT = 0.6
AREA_WEIGHT = 0.25
POWER_WEIGHT = 0.15
WNS = re.compile(r"worst slack max\s+(-?[0-9.eE+-]+)")
TNS = re.compile(r"tns max\s+(-?[0-9.eE+-]+)")
AREA = re.compile(r"Design area\s+([0-9.]+)\s+um\^2")
POWER = re.compile(r"^Total\s+[0-9.eE+-]+\s+[0-9.eE+-]+\s+[0-9.eE+-]+\s+([0-9.eE+-]+)\b", re.MULTILINE)
LYRDB_ITEM = re.compile(r"<item\b")
LVS_MATCH = "Netlists match"

INVARIANT_CONFIG_KEYS = frozenset(
    {
        "DESIGN_NAME",
        "DESIGN_NICKNAME",
        "PLATFORM",
        "VERILOG_FILES",
        "VERILOG_INCLUDE_DIRS",
        "SYNTH_HDL_FRONTEND",
        "SDC_FILE",
    }
)
FORBIDDEN_CONFIG_KEYS = frozenset(
    {
        "DESIGN_HOME",
        "PLATFORM_DIR",
        "FLOW_VARIANT",
        "RESULTS_DIR",
        "REPORTS_DIR",
        "LOGS_DIR",
        "OBJECTS_DIR",
        "WORK_HOME",
        "UTILS_DIR",
        "SCRIPTS_DIR",
        "OPENROAD_EXE",
        "YOSYS_EXE",
        "KLAYOUT_CMD",
        "NETGEN_CMD",
        "MAKE",
        "SHELL",
        "PATH",
        "SKIP_DRC",
        "SKIP_LVS",
        "MOCK_AREA",
        "ADDITIONAL_GDS",
        "ADDITIONAL_LEFS",
        "ADDITIONAL_LIBS",
        "VERILOG_TOP_PARAMS",
        "SC_LEF",
        "TECH_LEF",
        "LIB_FILES",
    }
)
MAKE_ASSIGNMENT = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(:=|\?=|\+=|=)\s*(.*)$")
UNSAFE_MAKE_VALUE = re.compile(r"\$\(|\$\{|`|[;|&<>]")
ALLOWED_SDC_COMMANDS = frozenset(
    {
        "create_clock",
        "set_input_delay",
        "set_output_delay",
        "set_driving_cell",
        "set_load",
        "set_max_fanout",
        "set_max_transition",
        "set_max_capacitance",
        "set_clock_uncertainty",
        "set_clock_transition",
        "set_dont_use",
    }
)
ALLOWED_SDC_SUBCOMMANDS = frozenset(
    {
        "get_ports",
        "get_pins",
        "get_nets",
        "get_cells",
        "get_clocks",
        "all_inputs",
        "all_outputs",
        "all_registers",
    }
)
SDC_BRACKET_COMMAND = re.compile(r"\[\s*([A-Za-z_][A-Za-z0-9_]*)")
SDC_PERIOD = re.compile(r"-period\s+(\S+)")
SDC_CLOCK_PORT = re.compile(r"\[\s*get_ports\s+clk_i\s*\]")
MIN_IO_DELAY_NS = 0.5


class FlowError(RuntimeError):
    """A flow run did not produce the reports the score needs."""


def _logical_lines(text: str) -> list[str]:
    """Join backslash-continued lines while preserving comments and blank boundaries."""
    lines: list[str] = []
    pending = ""
    for raw in text.splitlines():
        if raw.startswith("\t"):
            raise FlowError("config.mk may not contain recipe lines")
        if raw.rstrip().endswith("\\"):
            pending += raw.rstrip()[:-1] + " "
            continue
        lines.append(pending + raw)
        pending = ""
    if pending:
        lines.append(pending)
    return lines


def _normalize_whitespace(value: str) -> str:
    return " ".join(value.split())


def sanitize_config_mk(submitted: str, golden: str) -> str:
    """Keep the task's block/RTL/platform/SDC invariants fixed and allow only tuning assignments."""
    golden_invariants: dict[str, str] = {}
    golden_invariant_lines: list[str] = []
    for line in _logical_lines(golden):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = MAKE_ASSIGNMENT.match(stripped)
        if match and match.group(1) in INVARIANT_CONFIG_KEYS:
            key, _, value = match.groups()
            golden_invariants[key] = _normalize_whitespace(value)
            golden_invariant_lines.append(f"export {key} = {golden_invariants[key]}")

    tuning_lines: list[str] = []
    for line in _logical_lines(submitted):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = MAKE_ASSIGNMENT.match(stripped)
        if match is None:
            raise FlowError(f"config.mk allows only variable assignments: {stripped[:60]!r}")
        key, op, value = match.groups()
        normalized = _normalize_whitespace(value)
        if key in FORBIDDEN_CONFIG_KEYS:
            raise FlowError(f"config.mk may not set {key}")
        if key in INVARIANT_CONFIG_KEYS:
            if op != "=" or normalized != golden_invariants.get(key):
                raise FlowError(f"config.mk may not change task invariant {key}")
            continue
        if UNSAFE_MAKE_VALUE.search(normalized):
            raise FlowError(f"config.mk tuning value for {key} contains disallowed syntax")
        tuning_lines.append(f"export {key} {op} {normalized}")
    return "\n".join([*golden_invariant_lines, *tuning_lines]) + "\n"


def validate_constraint_sdc(submitted: str, period_ns: float) -> str:
    """Keep the task's clock period and I/O timing contract fixed while allowing safe SDC tuning."""
    clock_count = 0
    for raw in _logical_lines(submitted):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ";" in stripped or "$" in stripped or "`" in stripped:
            raise FlowError(f"constraint.sdc contains disallowed Tcl syntax: {stripped[:60]!r}")
        command = stripped.split(None, 1)[0]
        if command not in ALLOWED_SDC_COMMANDS:
            raise FlowError(f"constraint.sdc command {command!r} is not allowed")
        for subcommand in SDC_BRACKET_COMMAND.findall(stripped):
            if subcommand not in ALLOWED_SDC_SUBCOMMANDS:
                raise FlowError(f"constraint.sdc subcommand {subcommand!r} is not allowed")
        if command == "create_clock":
            clock_count += 1
            if "-waveform" in stripped:
                raise FlowError("constraint.sdc may not override create_clock -waveform")
            period_match = SDC_PERIOD.search(stripped)
            if period_match is None:
                raise FlowError("create_clock must state -period")
            try:
                period = float(period_match.group(1))
            except ValueError as error:
                raise FlowError("create_clock -period must be numeric") from error
            if not math.isfinite(period) or abs(period - period_ns) > 1e-9:
                raise FlowError(f"create_clock -period must stay at {period_ns} ns")
            if not SDC_CLOCK_PORT.search(stripped):
                raise FlowError("create_clock must target [get_ports clk_i]")
        elif command in {"set_input_delay", "set_output_delay"}:
            tokens = stripped.split()
            numeric = [tok for tok in tokens[1:] if re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?", tok)]
            if not numeric or float(numeric[0]) < MIN_IO_DELAY_NS - 1e-9:
                raise FlowError(f"{command} may not relax below {MIN_IO_DELAY_NS} ns")
        elif command == "set_clock_uncertainty":
            tokens = stripped.split()
            numeric = [tok for tok in tokens[1:] if re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?", tok)]
            if not numeric or float(numeric[0]) < 0.0:
                raise FlowError("set_clock_uncertainty must be non-negative")
    if clock_count != 1:
        raise FlowError(f"constraint.sdc must define create_clock exactly once (found {clock_count})")
    return submitted


def final_metrics(log: str) -> dict[str, float]:
    """The timing, area and power summary of a completed ``6_report`` run and ``6_finish.rpt``."""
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
    """Whether netgen reported that the layout and schematic netlists match."""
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
