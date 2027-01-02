#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recompute a MuJoCo observable for one task and score the submitted number.

``/tests/config.json`` holds the task's public contract: the MJCF model text, the initial joint
state, the constant control input, the step count, and the observable to read afterwards. The
grader compiles and steps that model with MuJoCo (the version this environment pins), reads the
observable, then awards one when the reply's number is within the contract's tolerance and zero
otherwise. The expected value is never stored, so only a submission produced by the same simulation
can pass.
"""

import contextlib
import json
import sys
from pathlib import Path

import mujoco

sys.path.insert(0, "/tests")

from submission import observable_reward, submitted_value

CONFIG = Path("/tests/config.json")
ANSWER = Path("/app/answer.txt")


def _object_id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    identifier = mujoco.mj_name2id(model, kind, name)
    if identifier < 0:
        raise ValueError(f"The contract names no {kind.name} {name!r}")
    return identifier


def _joint_values(values: object) -> list[float]:
    if isinstance(values, int | float):
        return [float(values)]
    if isinstance(values, list) and all(isinstance(value, int | float) for value in values):
        return [float(value) for value in values]
    raise ValueError(f"Joint state must be a number or a list of numbers, not {values!r}")


def _set_initial_state(model: mujoco.MjModel, data: mujoco.MjData, initial: dict) -> None:
    for name, values in initial.get("qpos", {}).items():
        address = int(model.jnt_qposadr[_object_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)])
        sequence = _joint_values(values)
        data.qpos[address : address + len(sequence)] = sequence
    for name, values in initial.get("qvel", {}).items():
        address = int(model.jnt_dofadr[_object_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)])
        sequence = _joint_values(values)
        data.qvel[address : address + len(sequence)] = sequence


def read_observable(model: mujoco.MjModel, data: mujoco.MjData, observable: dict) -> float:
    """The scalar a contract's observable names, read from the simulated state."""
    kind, name = observable["kind"], observable["name"]
    if kind == "qpos":
        address = int(model.jnt_qposadr[_object_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)])
        return float(data.qpos[address + int(observable.get("index", 0))])
    if kind == "qvel":
        address = int(model.jnt_dofadr[_object_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)])
        return float(data.qvel[address + int(observable.get("index", 0))])
    if kind == "site":
        site = _object_id(model, mujoco.mjtObj.mjOBJ_SITE, name)
        return float(data.site_xpos[site][int(observable["axis"])])
    if kind == "body":
        body = _object_id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        return float(data.xpos[body][int(observable["axis"])])
    raise ValueError(f"Unknown observable kind {kind!r}")


def simulate(contract: dict) -> float:
    """Step the contract's model and return its observable value."""
    model = mujoco.MjModel.from_xml_string(contract["model_xml"])
    data = mujoco.MjData(model)
    _set_initial_state(model, data, contract["initial"])
    controls = {
        _object_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name): float(value)
        for name, value in contract.get("control", {}).items()
    }
    mujoco.mj_forward(model, data)
    for _ in range(int(contract["steps"])):
        for actuator, value in controls.items():
            data.ctrl[actuator] = value
        mujoco.mj_step(model, data)
    return read_observable(model, data, contract["observable"])


def main() -> int:
    out = sys.stdout
    contract = json.loads(CONFIG.read_text())["contract"]
    reply = ANSWER.read_text(errors="replace") if ANSWER.is_file() else ""
    with contextlib.redirect_stdout(sys.stderr):
        expected = simulate(contract)
        submitted = submitted_value(reply)
    print(observable_reward(submitted, expected, float(contract["tolerance"])), file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
