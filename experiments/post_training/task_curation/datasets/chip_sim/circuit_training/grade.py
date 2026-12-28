#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade a macro placement against the released circuit_training netlist.

The task ships the netlist's macros, ports and nets in ``/tests/config.json`` together with the cost
of the shelf packing (``baseline``) and of the reference placement (``target``). The submission at
``/app/placement.csv`` names a lower-left corner for every movable macro. The reward is the fraction
of the baseline-to-reference improvement the placement keeps: an illegal or worse-than-shelf
placement scores 0, and a placement at least as good as the reference scores 1. The last line of
standard output is the reward.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, "/tests")

from placement import Macro, Netlist, NetlistError, Pin, Port, cost, parse_placement, reward  # noqa: E402

CONFIG = Path("/tests/config.json")
PLACEMENT = Path("/app/placement.csv")


def _netlist(config: dict) -> Netlist:
    return Netlist(
        design=config["design"],
        width=float(config["canvas"][0]),
        height=float(config["canvas"][1]),
        macros=tuple(Macro(item["name"], float(item["width"]), float(item["height"])) for item in config["macros"]),
        ports=tuple(Port(item["name"], float(item["x"]), float(item["y"])) for item in config["ports"]),
        pins=tuple(
            Pin(item["name"], item["macro"], float(item["dx"]), float(item["dy"])) for item in config["pins"]
        ),
        nets=tuple((source, target, float(weight)) for source, target, weight in config["nets"]),
    )


def grade(config: dict) -> tuple[float, dict]:
    netlist = _netlist(config)
    baseline = float(config["baseline"])
    target = float(config["target"])
    if not target < baseline:
        raise ValueError("The reference placement is not better than the shelf baseline")
    if not PLACEMENT.is_file():
        return 0.0, {"reason": f"{PLACEMENT} does not exist"}
    try:
        placement = parse_placement(PLACEMENT.read_text(encoding="utf-8"), netlist)
        measured = cost(netlist, placement, tuple(float(weight) for weight in config["weights"]))
    except NetlistError as error:
        return 0.0, {"reason": str(error)}
    return reward(measured.total, baseline, target), measured.as_dict()


def main() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    reward, report = grade(config)
    print(json.dumps(report, sort_keys=True))
    print(f"{reward:.6f}")


if __name__ == "__main__":
    main()
