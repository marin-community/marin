# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""AnalogGym sizing variables, the ngspice testbench rewrite, and the measured specifications.

AnalogGym states a circuit's design variables as ``.param`` lines and measures it with an ngspice
``.control`` block that writes ``wrdata`` files. This module parses the variables, rewrites the
testbench's repository-relative includes to the grader's working directory and the installed sky130
kit, reads the measurement files, and scores a sizing against its targets. The converter and the
grader share every definition here.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

SIZES_FILE = "/app/sizes.json"
MIN_DIMENSION = 0.15
"""Microns; the smallest width or length any sky130 device accepts in these tests."""
MAX_DIMENSION = 100.0
MAX_MULTIPLIER = 2000


class SizingError(ValueError):
    """A sizing or a measurement does not have the expected shape."""


@dataclass(frozen=True)
class Variable:
    name: str
    value: float
    kind: str
    """``multiplier`` for device multiplicities, ``current`` for the bias current, else ``dimension``."""


@dataclass(frozen=True)
class Spec:
    """One target: ``min`` for at-least, ``max`` for at-most, with its unit for the prompt."""

    name: str
    kind: str
    target: float
    unit: str


def parse_variables(text: str) -> tuple[Variable, ...]:
    """Read the ``.param name=value`` entries of a released or submitted sizing."""
    variables: list[Variable] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.lower().startswith(".param"):
            continue
        for token in stripped.split()[1:]:
            if "=" not in token:
                continue
            name, _, raw = token.partition("=")
            variables.append(Variable(name.strip(), float(raw), _kind(name)))
    if not variables:
        raise SizingError("The sizing declares no .param values")
    return tuple(variables)


def _kind(name: str) -> str:
    lowered = name.lower()
    if lowered.startswith("m_") or lowered.endswith("_m") or "_m_" in lowered:
        return "multiplier"
    if "current" in lowered:
        return "current"
    return "dimension"


def render_variables(values: dict[str, float]) -> str:
    """Write a sizing as one ``.param`` line per value."""
    return "".join(f".param {name}={value:.6g}\n" for name, value in sorted(values.items()))


def validate_sizing(text: str, variables: tuple[Variable, ...]) -> dict[str, float]:
    """Read the submitted JSON sizing, requiring every declared variable exactly once."""
    try:
        submitted = json.loads(text)
    except json.JSONDecodeError as error:
        raise SizingError("The sizing is not valid JSON") from error
    if not isinstance(submitted, dict):
        raise SizingError("The sizing must be a JSON object of variable names to numbers")
    expected = {variable.name.lower(): variable for variable in variables}
    values: dict[str, float] = {}
    for name, raw in submitted.items():
        variable = expected.get(str(name).lower())
        if variable is None:
            raise SizingError(f"{name} is not a design variable of this circuit")
        if not isinstance(raw, (int, float)) or isinstance(raw, bool) or not math.isfinite(float(raw)):
            raise SizingError(f"{name} must be a finite number")
        value = float(raw)
        if variable.kind == "dimension" and not MIN_DIMENSION <= value <= MAX_DIMENSION:
            raise SizingError(f"{name} must lie between {MIN_DIMENSION} and {MAX_DIMENSION} um")
        if variable.kind == "multiplier" and not 1.0 <= value <= MAX_MULTIPLIER:
            raise SizingError(f"{name} must lie between 1 and {MAX_MULTIPLIER}")
        if variable.kind == "current" and not 1e-9 <= value <= 1e-2:
            raise SizingError(f"{name} must lie between 1 nA and 10 mA")
        values[variable.name] = round(value) if variable.kind == "multiplier" else value
    missing = sorted(set(expected) - {name.lower() for name in values})
    if missing:
        raise SizingError(f"The sizing omits {len(missing)} variables, starting with {missing[0]}")
    return values


def rewrite_testbench(
    testbench: str,
    netlist: str,
    variables: str,
    pdk_ngspice: str | None = None,
) -> str:
    """Point a released testbench at the grader's netlist, sizing and installed sky130 kit.

    The released testbench includes its circuit, its sizing and four kit files through
    repository-relative paths under ``../simulations`` and ``../mosfet_model``. The grader places
    the circuit and sizing beside the testbench and provides the kit through the mounted
    ``mosfet_model`` tree, so those includes keep their paths unless ``pdk_ngspice`` is given for
    the worker copy. The device-parameter include at the end of the ``.control`` block only feeds
    diagnostic ``let`` values and is dropped.
    """
    lines: list[str] = []
    for line in testbench.splitlines():
        stripped = line.strip()
        if stripped.startswith(".include"):
            target = stripped.split(None, 1)[1] if len(stripped.split(None, 1)) > 1 else ""
            name = target.rsplit("/", 1)[-1]
            if name.endswith("_vars.spice"):
                lines.append(f".include {variables}")
                continue
            if name.endswith("_dev_params.spice"):
                continue
            if name.endswith((".txt", ".spice", ".cir")) and "sky130_pdk" not in target:
                lines.append(f".include {netlist}")
                continue
            if "mosfet_model" in target:
                if pdk_ngspice is not None:
                    stripped = stripped.replace("../mosfet_model/sky130_pdk/libs.tech/ngspice", pdk_ngspice)
                lines.append(stripped)
                continue
        lines.append(line)
    return "\n".join(lines) + "\n"


def parse_wrdata(text: str) -> list[float]:
    """The values of a one-row ``wrdata`` file, which writes a scale column before each vector."""
    values: list[float] = []
    for line in text.splitlines():
        numbers = [float(token) for token in line.split()]
        if numbers:
            values.extend(numbers[1::2])
    return values


def read_measurements(topology: str, files: dict[str, str]) -> dict[str, float]:
    """Compute the graded specifications from the released testbench's measurement files."""
    if topology == "amp":
        ac = parse_wrdata(_required(files, "AMP_NMCF_ACDC_AC"))
        gbw_pm = parse_wrdata(_required(files, "AMP_NMCF_ACDC_GBW_PM"))
        dc = parse_wrdata(_required(files, "AMP_NMCF_ACDC_DC"))
        if len(ac) < 4 or len(gbw_pm) < 2 or len(dc) < 2:
            raise SizingError("An AMP measurement file has fewer columns than the testbench writes")
        return {
            "gain_db": abs(ac[3]),
            "ugbw_hz": abs(gbw_pm[0]),
            "phase_margin_deg": 180.0 + gbw_pm[1],
            "psrr_db": abs(ac[1]),
            "power_mw": abs(dc[1]),
        }
    maximum = parse_wrdata(_required(files, "LDO_TB_ACDC_PSRR_dcgain_maxload"))
    loop = parse_wrdata(_required(files, "LDO_TB_ACDC_GBW_PM_maxload"))
    dc = parse_wrdata(_required(files, "LDO_TB_ACDC_LR_Power_vos"))
    dropout = _dropout(_required(files, "LDO_TB_Vdrop_maxload"))
    if len(maximum) < 2 or len(loop) < 2 or len(dc) < 2:
        raise SizingError("An LDO measurement file has fewer columns than the testbench writes")
    return {
        "gain_db": abs(maximum[1]),
        "ugbw_hz": abs(loop[0]),
        "phase_margin_deg": 180.0 + loop[1],
        "psrr_db": abs(maximum[0]),
        "power_mw": abs(dc[1]) * 1e3,
        "dropout_v": dropout,
    }


def _required(files: dict[str, str], name: str) -> str:
    if name not in files:
        raise SizingError(f"The simulation did not write {name}")
    return files[name]


def _dropout(text: str) -> float:
    """The smallest input-output voltage difference at which the output stays in regulation."""
    rows = [[float(token) for token in line.split()] for line in text.splitlines() if line.split()]
    if not rows:
        raise SizingError("The dropout sweep is empty")
    sweep = [(row[0], row[1]) for row in rows if len(row) >= 2]
    reference = min(point[1] for point in sweep[-5:])
    regulated = [point for point in sweep if point[1] >= 0.99 * reference]
    if not regulated:
        raise SizingError("The dropout sweep has no regulated output")
    return max(0.0, min(point[0] - point[1] for point in regulated))


def score(measurements: dict[str, float], specs: tuple[Spec, ...]) -> tuple[float, dict[str, float]]:
    """Mean of the per-spec ratios: at least the target, or at most it, each capped at 1."""
    ratios: dict[str, float] = {}
    for spec in specs:
        measured = measurements.get(spec.name)
        if measured is None or not math.isfinite(measured):
            ratios[spec.name] = 0.0
            continue
        if spec.kind == "min":
            ratio = measured / spec.target if spec.target else 0.0
        else:
            ratio = spec.target / measured if measured else 1.0
        ratios[spec.name] = min(1.0, max(0.0, ratio))
    return sum(ratios.values()) / len(specs), ratios
