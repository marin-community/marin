#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade an ORFS place-and-route submission on the sky130 kit.

The task ships one ibex block's flow configuration and constraints in ``/tests/config.json`` and asks
the agent for ``/app/design/config.mk`` and ``/app/design/constraint.sdc``. The grader copies the
installed OpenROAD-flow-scripts tree, writes the task's design from the shipped golden configuration,
overlays the submission, and runs ``finish``, ``drc`` and ``lvs``. The reward is 0 unless the flow
completes with zero DRC violations and a unique LVS match; when all three pass, it is the weighted
sum of timing slack, cell area and total power against the task's targets. The design's RTL is
restored from the image, so a submission cannot change the circuit's function. The last line is the
reward.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/tests")

from flow import (
    DESIGN_DIRECTORY,
    FlowError,
    drc_violations,
    final_metrics,
    lvs_matches,
    sanitize_config_mk,
    score,
    validate_constraint_sdc,
)

CONFIG = Path("/tests/config.json")
SUBMISSION = Path("/app/design")
WORK = Path("/tmp/orfs-work")
ORFS = Path("/opt/orfs")
NICKNAME = DESIGN_DIRECTORY
VARIANT = "task"
FLOW_TIMEOUT = 6300
"""Below the grader limit, so a long run is scored 0 with a reason instead of killed."""


def _overlay(config: dict) -> tuple[Path, Path]:
    """A writable copy of the flow with the task's design and the submitted configuration."""
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    flow = WORK / "flow"
    shutil.copytree(ORFS / "flow", flow, symlinks=True)
    # ORFS flow/Makefile resolves OPENROAD_EXE and YOSYS_EXE under $(FLOW_HOME)/../tools/install.
    (WORK / "tools").symlink_to(ORFS / "tools")
    design = flow / "designs/sky130hd" / NICKNAME
    design.mkdir(parents=True)
    (design / "config.mk").write_text(config["config_mk"], encoding="utf-8")
    (design / "constraint.sdc").write_text(config["constraint_sdc"], encoding="utf-8")
    submitted_mk = SUBMISSION / "config.mk"
    if submitted_mk.is_file():
        (design / "config.mk").write_text(
            sanitize_config_mk(submitted_mk.read_text(encoding="utf-8"), config["config_mk"]),
            encoding="utf-8",
        )
    submitted_sdc = SUBMISSION / "constraint.sdc"
    if submitted_sdc.is_file():
        (design / "constraint.sdc").write_text(
            validate_constraint_sdc(submitted_sdc.read_text(encoding="utf-8"), float(config["period_ns"])),
            encoding="utf-8",
        )
    return flow, design / "config.mk"


def _run(flow: Path, design_config: Path) -> subprocess.CompletedProcess:
    environment = dict(os.environ)
    environment["PATH"] = (
        f"{ORFS}/flow:{ORFS}/tools/install/OpenROAD/bin:{ORFS}/tools/install/yosys/bin:"
        f"{ORFS}/.venv/bin:{environment.get('PATH', '')}"
    )
    return subprocess.run(
        [
            "make",
            f"DESIGN_CONFIG={design_config}",
            f"FLOW_VARIANT={VARIANT}",
            f"NUM_CORES={os.cpu_count() or 2}",
            "finish",
            "drc",
            "lvs",
        ],
        cwd=flow,
        capture_output=True,
        text=True,
        timeout=FLOW_TIMEOUT,
        env=environment,
    )


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def _reports(flow: Path, platform: str) -> dict[str, str]:
    variant = VARIANT
    logs = flow / "logs" / platform / NICKNAME / variant
    reports = flow / "reports" / platform / NICKNAME / variant
    return {
        "log": _read(logs / "6_report.log"),
        "report": _read(reports / "6_finish.rpt"),
        "drc": _read(reports / "6_drc.lyrdb") or _read(logs / "5_route_drc.log"),
        "lvs": _read(logs / "6_lvs.log") or _read(logs / "lvs.log"),
        "gds": str(flow / "results" / platform / NICKNAME / variant / "6_final.gds"),
    }


def grade(config: dict) -> tuple[float, dict]:
    if not (SUBMISSION / "config.mk").is_file() and not (SUBMISSION / "constraint.sdc").is_file():
        return 0.0, {"reason": f"{SUBMISSION} has no config.mk or constraint.sdc"}
    try:
        flow, design_config = _overlay(config)
        completed = _run(flow, design_config)
    except (FlowError, UnicodeDecodeError) as error:
        return 0.0, {"reason": str(error)}
    except subprocess.TimeoutExpired:
        return 0.0, {"reason": f"the flow did not finish within {FLOW_TIMEOUT} s"}
    platform = config["platform"]
    reports = _reports(flow, platform)
    report = {
        "returncode": completed.returncode,
        "stdout_tail": completed.stdout.splitlines()[-20:],
        "stderr_tail": completed.stderr.splitlines()[-10:],
        "gds": Path(reports["gds"]).is_file(),
    }
    if completed.returncode != 0 or not Path(reports["gds"]).is_file():
        report["reason"] = "the place-and-route flow did not finish"
        return 0.0, report
    violations = drc_violations(reports["drc"]) if reports["drc"] else None
    matched = lvs_matches(reports["lvs"]) if reports["lvs"] else None
    report.update({"drc_violations": violations, "lvs_match": matched})
    if not violations == 0 or matched is not True:
        report["reason"] = "DRC and LVS must both pass"
        return 0.0, report
    try:
        metrics = final_metrics(reports["log"] + "\n" + reports["report"])
    except FlowError as error:
        report["reason"] = str(error)
        return 0.0, report
    reward, ratios = score(metrics, config["targets"], float(config["period_ns"]))
    report.update({"metrics": metrics, "ratios": ratios})
    return reward, report


def main() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    reward, report = grade(config)
    print(json.dumps(report, sort_keys=True, default=float))
    print(f"{reward:.6f}")


if __name__ == "__main__":
    main()
