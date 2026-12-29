# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score an SVG answer against the constraints its prompt states.

The answer must carry one SVG element that ``rsvg-convert`` rasterizes on the configured canvas, must
not use a ``<text>`` element when the prompt forbids text, and must draw something: a document that
rasterizes to an empty canvas does not count. Grading runs as a script in the agent's own machine, so it
needs only ``rsvg-convert`` and Pillow from the environment.

The answer file is the task's own declaration: the grader reads ``answer_path`` from
``VERIFY_TASK_CONFIG`` and names no fallback, so it can never read a workspace file the prompt did not
ask for.
"""

import io
import json
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

SVG = re.compile(r"<svg\b.*?</svg>", re.DOTALL | re.IGNORECASE)
FENCED = re.compile(r"```(?:svg|xml|html)?\n(.*?)```", re.DOTALL)
INK_SIZE = 64
DEFAULT_MIN_INK = 0.02
CANVAS_TOLERANCE = 1.05
RENDER_TIMEOUT = 120


def extract(answer: str) -> str | None:
    """The answer's SVG element, from a fenced block first and the whole reply second."""
    for candidate in [*FENCED.findall(answer), answer]:
        found = SVG.search(candidate)
        if found:
            return found.group(0).strip()
    return None


def canvas(svg: str) -> tuple[float, float] | None:
    """The drawing's declared canvas, from ``width``/``height`` in user units or the ``viewBox``."""
    try:
        root = ET.fromstring(svg)
    except ET.ParseError:
        return None
    numbers = re.findall(r"-?\d+(?:\.\d+)?", root.get("viewBox", ""))
    if len(numbers) == 4:
        return float(numbers[2]), float(numbers[3])
    width = re.findall(r"-?\d+(?:\.\d+)?", root.get("width", ""))
    height = re.findall(r"-?\d+(?:\.\d+)?", root.get("height", ""))
    if width and height:
        return float(width[0]), float(height[0])
    return None


def render(svg: str, workdir: Path) -> bytes | None:
    """Rasterize an SVG with ``rsvg-convert``, or None when it does not render."""
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "figure.svg").write_text(svg)
    result = subprocess.run(
        ["rsvg-convert", "-o", "figure.png", "figure.svg"],
        cwd=workdir,
        capture_output=True,
        timeout=RENDER_TIMEOUT,
    )
    raster = workdir / "figure.png"
    if result.returncode != 0 or not raster.is_file():
        return None
    return raster.read_bytes()


def ink_fraction(raster: bytes) -> float:
    """The share of the downscaled canvas that the drawing paints at least half opaque."""
    with Image.open(io.BytesIO(raster)) as image:
        pixels = list(image.convert("RGBA").resize((INK_SIZE, INK_SIZE)).getdata())
    return sum(1 for pixel in pixels if pixel[3] >= 128) / len(pixels)


def evaluate(svg: str, raster: bytes, config: dict) -> tuple[float, dict]:
    """The answer's reward and detail, from its SVG text and the raster it produced."""
    if config.get("forbid_text") and re.search(r"<text\b", svg, re.IGNORECASE):
        return 0.0, {"reason": "text_in_drawing"}
    ink = ink_fraction(raster)
    threshold = float(config.get("min_ink", DEFAULT_MIN_INK))
    if ink < threshold:
        return 0.0, {"reason": "blank_drawing", "ink": round(ink, 4), "min_ink": threshold}
    return 1.0, {"reason": "drawing_present", "ink": round(ink, 4)}


def score(answer: str, config: dict, workdir: Path) -> tuple[float, dict]:
    """The answer's reward and the detail the verdict records."""
    svg = extract(answer)
    if svg is None:
        return 0.0, {"reason": "no_svg"}
    declared = canvas(svg)
    if declared is None:
        return 0.0, {"reason": "no_canvas"}
    expected = config.get("canvas")
    if expected and not all(abs(declared[index] - expected[index]) <= CANVAS_TOLERANCE for index in (0, 1)):
        return 0.0, {"reason": "wrong_canvas", "canvas": list(declared), "expected": expected}
    raster = render(svg, workdir)
    if raster is None:
        return 0.0, {"reason": "does_not_render"}
    return evaluate(svg, raster, config)


def answer_file(config: dict) -> Path:
    """The file the task declares as its answer.

    A config that declares none is a malformed task: the grader has no declared file to read, and
    inventing one would grade a path the prompt never named.
    """
    declared = config.get("answer_path")
    if not isinstance(declared, str) or not declared.startswith("/"):
        raise ValueError(f"the grader config declares no absolute answer_path, got {declared!r}")
    return Path(declared)


def main() -> None:
    """Read the grader's configuration and the declared answer, then write the reward on stdout."""
    config = json.loads(os.environ["VERIFY_TASK_CONFIG"])
    answer_path = answer_file(config)
    text = answer_path.read_text(errors="replace") if answer_path.is_file() else ""
    with tempfile.TemporaryDirectory(prefix="svg-grade-") as scratch:
        reward, detail = score(text, config, Path(scratch))
    print(json.dumps(detail, sort_keys=True))
    print(f"{reward:.4f}")


if __name__ == "__main__":
    sys.exit(main())
