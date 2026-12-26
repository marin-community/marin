# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score a LaTeX or TikZ answer by compiling it and comparing its render with the reference's.

The pool row's grader carries the source's own reference: the upstream ``output`` LaTeX of an
English-to-LaTeX row, or the upstream TikZ of a text-to-TikZ row. Both are compiled here, in the
environment that exists for this source, and the two first pages are rasterized and compared. A
candidate that does not compile scores zero, which is the signal the environment was built for: the
model compiles its own answer before it submits.

Grading runs as a script in the agent's own machine, so it needs only the environment's toolchain:
``pdflatex`` for the document and ``pdftoppm`` for the raster.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    from PIL import Image
except ImportError:  # The environment that runs this grader provides Pillow.
    Image = None

FENCED = re.compile(r"```(?:latex|tex|tikz)?\n(.*?)```", re.DOTALL)
DOCUMENT_CLASS = re.compile(r"\\documentclass")
TIKZ = re.compile(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", re.DOTALL)
PREAMBLE = (
    "\\documentclass{article}\n"
    "\\pagestyle{empty}\n"
    "\\usepackage{tikz}\n"
    "\\usepackage{tkz-euclide}\n"
    "\\usetikzlibrary{arrows.meta,positioning,calc,intersections,through}\n"
    "\\usepackage{amsmath,amssymb,bm}\n"
)
RASTER_DPI = 72
COMPARE_SIZE = 64
DEFAULT_MIN_SIMILARITY = 0.75
COMPILE_TIMEOUT = 120


def extract(answer: str, form: str) -> str:
    """The candidate's LaTeX: its last fenced block, else the whole answer with math delimiters removed."""
    blocks = FENCED.findall(answer)
    if blocks:
        body = blocks[-1].strip()
    elif form == "figure":
        found = TIKZ.search(answer)
        body = found.group(0).strip() if found else answer.strip()
    else:
        body = answer.strip()
    if DOCUMENT_CLASS.search(body):
        return body
    body = body.strip().strip("$").strip()
    body = re.sub(r"^\\\[|\\\]$", "", body).strip()
    return body


DOCUMENT_BODY = re.compile(r"\\begin\{document\}(.*?)\\end\{document\}", re.DOTALL)


def document(body: str, form: str) -> str:
    """The compilable document a candidate or reference body becomes, under this environment's preamble."""
    if DOCUMENT_CLASS.search(body):
        found = DOCUMENT_BODY.search(body)
        if found is not None:
            body = found.group(1).strip()
        else:
            body = "\n".join(
                line for line in body.splitlines() if not line.strip().startswith("\\documentclass")
            ).strip()
    if form == "figure":
        return f"{PREAMBLE}\\begin{{document}}\n{body}\n\\end{{document}}\n"
    # A display block, so a piecewise definition's cases and line breaks compile as the answer writes them.
    return f"{PREAMBLE}\\begin{{document}}\n\\[{body}\\]\n\\end{{document}}\n"


def compile_to_png(source: str, workdir: Path, name: str) -> bytes | None:
    """Compile a document and return its first page as a PNG, or None when it does not compile."""
    directory = workdir / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "answer.tex").write_text(source)
    compiled = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "answer.tex"],
        cwd=directory,
        capture_output=True,
        timeout=COMPILE_TIMEOUT,
    )
    pdf = directory / "answer.pdf"
    if compiled.returncode != 0 or not pdf.is_file():
        return None
    subprocess.run(
        ["pdftoppm", "-r", str(RASTER_DPI), "-gray", "-png", "-singlefile", "answer.pdf", "page"],
        cwd=directory,
        capture_output=True,
        timeout=COMPILE_TIMEOUT,
        check=False,
    )
    raster = directory / "page.png"
    return raster.read_bytes() if raster.is_file() else None


def similarity(left: bytes, right: bytes) -> float:
    """One minus the mean absolute difference of two rasters as downscaled grayscale, in [0, 1]."""
    if Image is None:
        raise RuntimeError("Pillow is required to compare renders")

    def grayscale(data: bytes) -> list[int]:
        with tempfile.NamedTemporaryFile(suffix=".png") as handle:
            handle.write(data)
            handle.flush()
            with Image.open(handle.name) as image:
                gray = image.convert("L")
                # A page carries the drawing inside margins, so both sides are cropped to their ink.
                bounds = gray.point(lambda value: 255 - value).getbbox()
                cropped = gray.crop(bounds) if bounds else gray
                return list(cropped.resize((COMPARE_SIZE, COMPARE_SIZE)).getdata())

    first, second = grayscale(left), grayscale(right)
    difference = sum(abs(a - b) for a, b in zip(first, second, strict=True)) / len(first)
    return 1.0 - difference / 255.0


def score(answer: str, config: dict, workdir: Path) -> tuple[float, dict]:
    """The answer's reward and the detail the verdict records."""
    form = config.get("form", "figure")
    body = extract(answer, form)
    if not body:
        return 0.0, {"reason": "no_latex"}
    if body.startswith(("\\begin{document}",)):
        return 0.0, {"reason": "document_without_class"}
    candidate = compile_to_png(document(body, form), workdir, "candidate")
    if candidate is None:
        return 0.0, {"reason": "does_not_compile"}
    reference_source = config.get("reference")
    if not reference_source or config.get("compile_only"):
        return 1.0, {"reason": "compiles"}
    reference = compile_to_png(document(reference_source.strip(), form), workdir, "reference")
    if reference is None:
        raise RuntimeError("the task's reference LaTeX does not compile, so the task is malformed")
    value = similarity(candidate, reference)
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
    with tempfile.TemporaryDirectory(prefix="latex-grade-") as scratch:
        reward, detail = score(text, config, Path(scratch))
    print(json.dumps(detail, sort_keys=True))
    print(f"{reward:.4f}")


if __name__ == "__main__":
    if shutil.which("pdflatex") is None:
        raise SystemExit("pdflatex is not on PATH, so the grading machine is not this task's environment")
    sys.exit(main())
