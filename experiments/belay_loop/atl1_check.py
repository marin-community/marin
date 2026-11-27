# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Same-commit CPU check for node atl1 (no training, no store writes).

1. Control: atl's own dispatch check on atl_cells.json, which should reproduce r11931 (all 18 configs pass).
2. atl1's 6 cells through the same check (ATL_CELLS=atl1_cells.json): exact configs, Adam x1, realized AIR C.
3. The read's tag resolution (atl1_read with LAD_WAIT_H=0): every cell and ctl resolves to a distinct index tag.
4. Lint of the new files (reported, not gating).

    JAX_PLATFORMS=cpu ARM_MODULE=experiments.belay_loop.atl1_check bash experiments/belay_loop/arm.sh cpu
"""

import json
import os
import re
import subprocess
import sys

from experiments.belay_loop import speedrun_arm as sa

NEW_FILES = ["experiments/belay_loop/atl1_read.py", "experiments/belay_loop/atl1_check.py",
             "experiments/belay_loop/atl1_cells.json", "experiments/belay_loop/atl_check.py"]  # fmt: skip


INDEX = "s3://marin-us-east-04a/kaiyuew/research-loop/index-atl-j13772"


def run_check(manifest: str) -> dict:
    out = sa.run_dir() / "result.json"
    out.unlink(missing_ok=True)
    env = {**os.environ, "ATL_CELLS": manifest}
    proc = subprocess.run([sys.executable, "-m", "experiments.belay_loop.atl_check"], env=env)
    if proc.returncode != 0 or not out.exists():
        return {"dispatch_check_pass": 0, "cells_checked": 0, "exit": proc.returncode}
    res = json.loads(out.read_text())
    return {**res["metrics"], "cells": res["cells"]}


def main() -> None:
    lint = subprocess.run(["./infra/pre-commit.py", *NEW_FILES]).returncode
    atl = run_check("experiments/belay_loop/atl_cells.json")
    atl1 = run_check("experiments/belay_loop/atl1_cells.json")
    env = {**os.environ, "LAD_WAIT_H": "0", "LAD_INDEX": INDEX}
    dry = subprocess.run([sys.executable, "-m", "experiments.belay_loop.atl1_read"], env=env, capture_output=True,
                         text=True)  # fmt: skip
    print(dry.stdout[-4000:], dry.stderr[-4000:], sep="\n", flush=True)
    m = re.search(r"^\{\n.*?^\}$", dry.stdout, re.S | re.M)
    tags = json.loads(m.group(0)) if m else {}
    want = {c["name"] for c in json.loads(open("experiments/belay_loop/atl1_cells.json").read())["arms"]}
    want |= {"d768-ctl", "d1024-ctl", "d1280-ctl"}
    tags_ok = set(tags) == want and len(set(tags.values())) == len(tags)
    atl1_tags = {c["name"]: c["checkpoint_path"] for c in atl1.get("cells", [])}
    metrics = {
        "dispatch_check_pass": int(atl["dispatch_check_pass"] == 1 and atl1["dispatch_check_pass"] == 1),
        "control_atl_cells_checked": atl["cells_checked"],
        "atl1_cells_checked": atl1["cells_checked"],
        "read_tags_ok": int(tags_ok),
        "lint_ok": int(lint == 0),
    }
    result = {"metrics": metrics, "state": {}, "cost": 0.0, "tracking_url": "", "tags": tags,
              "atl1_checkpoint_paths": atl1_tags, "atl1_cells": atl1.get("cells", [])}  # fmt: skip
    (sa.run_dir() / "result.json").write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps(metrics))
    sys.exit(0 if metrics["dispatch_check_pass"] and tags_ok else 1)


if __name__ == "__main__":
    main()
