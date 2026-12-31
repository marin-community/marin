#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Solve one MuJoCo task the way a solver would and write its reply.

The golden control runs this in the task's own environment: it compiles the published MJCF model,
steps it under the published control program, reads the observable, and writes the reply the prompt
asks for to the answer path. It shares no code with the grader, so an agreement between the two is
evidence that the published contract reproduces the observable rather than one implementation
agreeing with itself.
"""

import json
import sys
from pathlib import Path

import mujoco


def _identifier(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    identifier = mujoco.mj_name2id(model, kind, name)
    if identifier < 0:
        raise SystemExit(f"Model names no {kind.name} {name!r}")
    return identifier


def _write_state(model: mujoco.MjModel, data: mujoco.MjData, initial: dict) -> None:
    for name, values in initial.get("qpos", {}).items():
        joint = _identifier(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        sequence = values if isinstance(values, list) else [values]
        address = model.jnt_qposadr[joint]
        for offset, value in enumerate(sequence):
            data.qpos[address + offset] = value
    for name, values in initial.get("qvel", {}).items():
        joint = _identifier(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        sequence = values if isinstance(values, list) else [values]
        address = model.jnt_dofadr[joint]
        for offset, value in enumerate(sequence):
            data.qvel[address + offset] = value


def observable(contract: dict) -> float:
    model = mujoco.MjModel.from_xml_string(contract["model_xml"])
    data = mujoco.MjData(model)
    _write_state(model, data, contract["initial"])
    drives = [
        (_identifier(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name), value)
        for name, value in contract.get("control", {}).items()
    ]
    mujoco.mj_forward(model, data)
    for _ in range(int(contract["steps"])):
        for actuator, value in drives:
            data.ctrl[actuator] = value
        mujoco.mj_step(model, data)
    observable = contract["observable"]
    index = int(observable.get("index", 0))
    if observable["kind"] == "qpos":
        joint = _identifier(model, mujoco.mjtObj.mjOBJ_JOINT, observable["name"])
        return float(data.qpos[model.jnt_qposadr[joint] + index])
    if observable["kind"] == "qvel":
        joint = _identifier(model, mujoco.mjtObj.mjOBJ_JOINT, observable["name"])
        return float(data.qvel[model.jnt_dofadr[joint] + index])
    axis = int(observable["axis"])
    if observable["kind"] == "site":
        return float(data.site_xpos[_identifier(model, mujoco.mjtObj.mjOBJ_SITE, observable["name"])][axis])
    if observable["kind"] == "body":
        return float(data.xpos[_identifier(model, mujoco.mjtObj.mjOBJ_BODY, observable["name"])][axis])
    raise SystemExit(f"Unknown observable {observable['kind']!r}")


def main(argv: list[str]) -> int:
    contract = json.loads(Path(argv[1]).read_text())["contract"]
    value = observable(contract)
    Path(argv[2]).write_text(json.dumps({"value": value}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
