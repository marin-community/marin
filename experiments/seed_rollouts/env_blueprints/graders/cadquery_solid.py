# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score a CadQuery answer by the solid it builds, against the geometry the source's own script has.

The source's verifier is what its own reference script measures: the row's ``meta.check`` carries the
volume and the axis-aligned bounding box of the part the reference script builds. The answer's script is
executed with CadQuery in the environment the model worked in, the same measurement is taken, and both
must agree within a relative tolerance. A script that raises, builds nothing, or measures differently
scores zero, which is the loop the environment exists for: the model builds and measures its own part.

The reference script itself stays in the verifier's hidden resources and is never read by the candidate.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

FENCED = re.compile(r"```(?:python|py)?\n(.*?)```", re.DOTALL)
VOLUME_TOLERANCE = 0.10
BBOX_TOLERANCE = 0.10
MEASURE_TIMEOUT = 900
RUNNER = """\
import json
import sys

import cadquery as cq

namespace = {}
try:
    exec(compile(open("model.py").read(), "model.py", "exec"), namespace)
except Exception as error:
    print(json.dumps({"error": f"{type(error).__name__}: {error}"}))
    sys.exit(0)
shape = next((namespace[key] for key in ("result", "part", "model", "solid") if key in namespace), None)
if shape is None:
    print(json.dumps({"error": "the script defines no result, part, model, or solid"}))
    sys.exit(0)
try:
    solid = shape.val() if hasattr(shape, "val") else shape
    box = solid.BoundingBox()
    print(
        json.dumps(
            {
                "volume_mm3": float(solid.Volume()),
                "bbox_mm": [box.xmin, box.ymin, box.zmin, box.xmax, box.ymax, box.zmax],
            }
        )
    )
except Exception as error:
    print(json.dumps({"error": f"measure {type(error).__name__}: {error}"}))
"""


def extract(answer: str) -> str | None:
    """The answer's CadQuery script: its last fenced python block, else the whole reply."""
    blocks = [block for block in FENCED.findall(answer) if "cadquery" in block or "cq." in block]
    if blocks:
        return blocks[-1].strip()
    return answer.strip() if "cq." in answer else None


def measure(code: str, workdir: Path) -> dict:
    """Run a CadQuery script and return the solid's volume and bounding box, or its error."""
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "model.py").write_text(code)
    (workdir / "runner.py").write_text(RUNNER)
    try:
        result = subprocess.run(
            ["python3", "runner.py"],
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=MEASURE_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return {"error": "timed out building the solid"}
    for line in reversed([line for line in result.stdout.splitlines() if line.strip()]):
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return {"error": (result.stderr or result.stdout or "no output")[-600:]}


def relative_difference(left: float, right: float) -> float:
    """The relative gap between two measurements, with a zero reference compared absolutely."""
    if right == 0:
        return 0.0 if left == 0 else 1.0
    return abs(left - right) / abs(right)


def score(answer: str, config: dict, workdir: Path) -> tuple[float, dict]:
    """The answer's reward and the detail the verdict records."""
    reference = config.get("check") or {}
    expected_volume = reference.get("volume_mm3")
    expected_bbox = reference.get("bbox_mm")
    if expected_volume is None or not expected_bbox:
        raise RuntimeError("the task's check contract needs the reference volume and bounding box")
    code = extract(answer)
    if code is None:
        return 0.0, {"reason": "no_script"}
    got = measure(code, workdir / "candidate")
    if "error" in got:
        return 0.0, {"reason": "does_not_build", "error": got["error"][-400:]}
    volume_gap = relative_difference(float(got["volume_mm3"]), float(expected_volume))
    bbox_gap = max(relative_difference(float(got["bbox_mm"][index]), float(expected_bbox[index])) for index in range(6))
    passed = volume_gap <= VOLUME_TOLERANCE and bbox_gap <= BBOX_TOLERANCE
    return (1.0 if passed else 0.0), {
        "reason": "geometry_matches" if passed else "geometry_differs",
        "volume_mm3": round(float(got["volume_mm3"]), 3),
        "expected_volume_mm3": float(expected_volume),
        "volume_gap": round(volume_gap, 4),
        "bbox_gap": round(bbox_gap, 4),
    }


def main() -> None:
    """Read the grader's configuration and the staged answer, then write the reward on stdout."""
    config = json.loads(os.environ["VERIFY_TASK_CONFIG"])
    answer_path = Path(config.get("answer_path", "/workspace/answer.txt"))
    text = answer_path.read_text(errors="replace") if answer_path.is_file() else ""
    with tempfile.TemporaryDirectory(prefix="cad-grade-") as scratch:
        reward, detail = score(text, config, Path(scratch))
    print(json.dumps(detail, sort_keys=True))
    print(f"{reward:.4f}")


if __name__ == "__main__":
    sys.exit(main())
