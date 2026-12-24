# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score an SVG answer by rendering it in the environment that exists for SVG tasks.

The answer must carry one SVG element that ``rsvg-convert`` rasterizes. When the row's grader carries
the source's reference drawing, the two rasters are compared and the answer must be at least as similar
as the configured threshold; when it carries only the reference's canvas, the drawing must fill that
canvas without text, which is the constraint such prompts state. Grading runs as a script in the agent's
own machine, so it needs only ``rsvg-convert`` and Pillow from the environment.
"""

import gzip
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

try:
    from PIL import Image
except ImportError:  # The environment that runs this grader provides Pillow.
    Image = None

SVG = re.compile(r"<svg\b.*?</svg>", re.DOTALL | re.IGNORECASE)
FENCED = re.compile(r"```(?:svg|xml|html)?\n(.*?)```", re.DOTALL)
COMPARE_SIZE = 64
DEFAULT_MIN_SIMILARITY = 0.75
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


def render(svg: str, workdir: Path, name: str) -> bytes | None:
    """Rasterize an SVG with ``rsvg-convert``, or None when it does not render."""
    directory = workdir / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "figure.svg").write_text(svg)
    result = subprocess.run(
        ["rsvg-convert", "-o", "figure.png", "figure.svg"],
        cwd=directory,
        capture_output=True,
        timeout=RENDER_TIMEOUT,
    )
    raster = directory / "figure.png"
    if result.returncode != 0 or not raster.is_file():
        return None
    return raster.read_bytes()


def similarity(left: bytes, right: bytes) -> float:
    """Compare color and coverage on pixels drawn by either downscaled raster."""
    if Image is None:
        raise RuntimeError("Pillow is required to compare renders")

    def pixels(data: bytes) -> list[tuple[int, int, int, int]]:
        with Image.open(io.BytesIO(data)) as image:
            return list(image.convert("RGBa").resize((COMPARE_SIZE, COMPARE_SIZE)).getdata())

    differences = [
        max(abs(a - b) for a, b in zip(first, second, strict=True))
        for first, second in zip(pixels(left), pixels(right), strict=True)
        if first[3] or second[3]
    ]
    return 1.0 - sum(differences) / (255 * len(differences)) if differences else 0.0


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
    raster = render(svg, workdir, "candidate")
    if raster is None:
        return 0.0, {"reason": "does_not_render"}
    if config.get("forbid_text") and re.search(r"<text\b", svg, re.IGNORECASE):
        return 0.0, {"reason": "text_in_drawing"}
    reference_svg = config.get("reference")
    if reference_path := config.get("reference_path"):
        with gzip.open(reference_path, "rt") as handle:
            reference_svg = handle.read()
    if not reference_svg:
        return 1.0, {"reason": "renders", "canvas": list(declared)}
    if config.get("exact_markup"):
        matches = ET.canonicalize(svg, strip_text=True) == ET.canonicalize(reference_svg, strip_text=True)
        return float(matches), {"reason": "markup_matches" if matches else "markup_differs"}
    reference = render(reference_svg, workdir, "reference")
    if reference is None:
        raise RuntimeError("the task's reference SVG does not render, so the task is malformed")
    value = similarity(raster, reference)
    threshold = float(config.get("min_similarity", DEFAULT_MIN_SIMILARITY))
    return (1.0 if value >= threshold else 0.0), {
        "reason": "render_matches" if value >= threshold else "render_differs",
        "similarity": round(value, 4),
        "threshold": threshold,
    }


def main() -> None:
    """Read the grader's configuration and the staged answer, then write the reward on stdout."""
    config = json.loads(os.environ["VERIFY_TASK_CONFIG"])
    answer_path = Path(config.get("answer_path", "/app/answer.txt"))
    text = answer_path.read_text(errors="replace") if answer_path.is_file() else ""
    with tempfile.TemporaryDirectory(prefix="svg-grade-") as scratch:
        reward, detail = score(text, config, Path(scratch))
    print(json.dumps(detail, sort_keys=True))
    print(f"{reward:.4f}")


if __name__ == "__main__":
    sys.exit(main())
