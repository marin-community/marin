#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade an AnalogGym analog sizing by simulating it with ngspice on the sky130 kit.

The task ships the released circuit netlist, testbench and sizing variables in ``/tests/config.json``
and the submission names a value for each variable in ``/app/sizes.json``. The grader writes the
sizing, points the released testbench at it and at the installed sky130 kit, runs ngspice, and reads
the measurement files the released ``.control`` block writes. Each specification contributes its
target-attainment ratio (``measured / target`` for ``min`` specs, ``target / measured`` for ``max``
specs), capped at one; a sizing whose simulation fails scores 0. The last line of standard output is
the reward.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/tests")

from sizing import (
    SIZES_FILE,
    SizingError,
    Spec,
    Variable,
    read_measurements,
    render_variables,
    rewrite_testbench,
    score,
    validate_sizing,
)

CONFIG = Path("/tests/config.json")
WORK = Path("/tmp/analoggym")
NGSPICE_TIMEOUT = 900


def _variables(config: dict) -> tuple[Variable, ...]:
    return tuple(Variable(item["name"], float(item["value"]), item["kind"]) for item in config["variables"])


def _specs(config: dict) -> tuple[Spec, ...]:
    return tuple(Spec(item["name"], item["kind"], float(item["target"]), item["unit"]) for item in config["specs"])


def _pdk_ngspice(config: dict) -> Path:
    root = os.environ.get("PDK_ROOT") or config["pdk_root"]
    return Path(root) / "sky130A/libs.tech/ngspice"


def _write_workspace(config: dict, sizing: dict[str, float]) -> Path:
    simulations = WORK / "simulations"
    if WORK.exists():
        shutil.rmtree(WORK)
    simulations.mkdir(parents=True)
    (simulations / "circuit.txt").write_text(config["netlist"], encoding="utf-8")
    (simulations / "vars.spice").write_text(render_variables(sizing), encoding="utf-8")
    (simulations / "tb.cir").write_text(
        rewrite_testbench(config["testbench"], "circuit.txt", "vars.spice"), encoding="utf-8"
    )
    model = WORK / "mosfet_model/sky130_pdk/libs.tech"
    model.mkdir(parents=True)
    (model / "ngspice").symlink_to(_pdk_ngspice(config))
    return simulations


def _simulate(simulations: Path) -> str:
    completed = subprocess.run(
        ["ngspice", "-b", "tb.cir"],
        cwd=simulations,
        capture_output=True,
        text=True,
        timeout=NGSPICE_TIMEOUT,
    )
    log = completed.stdout + completed.stderr
    if completed.returncode != 0:
        raise SizingError(f"ngspice exited {completed.returncode}: {log[-1500:]}")
    return log


def grade(config: dict) -> tuple[float, dict]:
    variables = _variables(config)
    specs = _specs(config)
    path = Path(SIZES_FILE)
    if not path.is_file():
        return 0.0, {"reason": f"{path} does not exist"}
    try:
        sizing = validate_sizing(path.read_text(encoding="utf-8"), variables)
        simulations = _write_workspace(config, sizing)
        log = _simulate(simulations)
        files = {
            name: (simulations / name).read_text(encoding="utf-8")
            for name in config["measurements"]
            if (simulations / name).is_file()
        }
        measurements = read_measurements(config["topology"], files)
    except SizingError as error:
        return 0.0, {"reason": str(error)}
    except subprocess.TimeoutExpired:
        return 0.0, {"reason": f"ngspice did not finish within {NGSPICE_TIMEOUT} s"}
    reward, ratios = score(measurements, specs)
    return reward, {"measurements": measurements, "ratios": ratios, "ngspice_tail": log.splitlines()[-5:]}


def main() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    reward, report = grade(config)
    print(json.dumps(report, sort_keys=True, default=float))
    print(f"{reward:.6f}")


if __name__ == "__main__":
    main()
