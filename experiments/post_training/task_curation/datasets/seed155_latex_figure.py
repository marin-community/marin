# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score a LaTeX or TikZ answer by compiling it and comparing its render with the reference's.

The pool row's grader carries the source's own reference: the upstream ``output`` LaTeX of an
English-to-LaTeX row, or the upstream TikZ of a text-to-TikZ row. Both are compiled here, in the
environment that exists for this source, and the two first pages are rasterized and compared.

Grading runs as a script in the agent's own machine, so it needs only the environment's toolchain:
``pdflatex`` for the document and ``pdftoppm`` for the raster. This file is shipped verbatim as that
script; it imports nothing from Marin and reads its configuration from ``VERIFY_TASK_CONFIG``.

The grader always scores: a document that does not compile, a compile that exceeds its time limit, an
answer with no figure, and a reference the environment cannot compile all score ``0.0`` with a reason
instead of exiting nonzero. Only a missing ``pdflatex`` is an environment failure, which exits
nonzero so the runtime reports infrastructure rather than a zero.

The answer file is the task's own declaration: the grader reads ``answer_path`` from
``VERIFY_TASK_CONFIG`` and names no fallback, so it can never read a workspace file the prompt did not
ask for.
"""

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

FENCED = re.compile(r"```(?:latex|tex|tikz)?\n(.*?)```", re.DOTALL)
DOCUMENT_CLASS = re.compile(r"\\documentclass")
FIGURE_ENVIRONMENT = re.compile(
    r"\\begin\{(?P<figure>tikzpicture|tikzcd|circuitikz|axis|semilogxaxis|semilogyaxis|loglogaxis|polaraxis|picture)\}"
    r".*?\\end\{(?P=figure)\}",
    re.DOTALL,
)
FIGURE_START = re.compile(
    r"\\begin\{(?P<figure>tikzpicture|tikzcd|circuitikz|axis|semilogxaxis|semilogyaxis|loglogaxis|polaraxis|picture)\}"
)
PREAMBLE = (
    "\\documentclass{article}\n"
    "\\pagestyle{empty}\n"
    "\\usepackage{tikz}\n"
    "\\usepackage{tkz-euclide}\n"
    "\\usetikzlibrary{arrows.meta,positioning,calc,intersections,through}\n"
    "\\usepackage{amsmath,amssymb,bm}\n"
)
PGFPLOTS = frozenset({"axis", "semilogxaxis", "semilogyaxis", "loglogaxis", "polaraxis"})
FIGURE_PACKAGES = {
    "tikzcd": "\\usepackage{tikz-cd}\n",
    "circuitikz": "\\usepackage{circuitikz}\n",
    "pgfplots": "\\usepackage{pgfplots}\n\\pgfplotsset{compat=1.18}\n",
}
FIGURE = "figure"
RASTER_DPI = 72
COMPARE_SIZE = 64
DEFAULT_MIN_SIMILARITY = 0.75
COMPILE_TIMEOUT = 120


def whole_document(text: str) -> str:
    """A document with the prose a reply wrapped around it removed."""
    start = DOCUMENT_CLASS.search(text)
    assert start is not None
    end = text.find("\\end{document}", start.end())
    return text[start.start() : end + len("\\end{document}")] if end != -1 else text[start.start() :]


def extract(answer: str, form: str) -> str:
    """The candidate's LaTeX: its last fenced block, else its own document, else its figure."""
    blocks = FENCED.findall(answer)
    body = blocks[-1].strip() if blocks else answer.strip()
    if DOCUMENT_CLASS.search(body):
        return whole_document(body)
    if not blocks and form == FIGURE:
        found = FIGURE_ENVIRONMENT.search(body)
        body = found.group(0).strip() if found else body
    body = body.strip().strip("$").strip()
    return re.sub(r"^\\\[|\\\]$", "", body).strip()


def figure_environments(body: str) -> set[str]:
    """The figure environments a document draws with, including one nested in another."""
    return {match.group("figure") for match in FIGURE_START.finditer(body)}


def preamble(body: str) -> str:
    """The standard preamble plus the package an answer's own figure family needs."""
    environments = figure_environments(body)
    extra = FIGURE_PACKAGES["tikzcd"] if "tikzcd" in environments else ""
    extra += FIGURE_PACKAGES["circuitikz"] if "circuitikz" in environments else ""
    extra += FIGURE_PACKAGES["pgfplots"] if environments & PGFPLOTS else ""
    return f"{PREAMBLE}{extra}"


def document(body: str, form: str) -> str:
    """The compilable document a candidate or reference body becomes, under this environment's preamble.

    A body that declares its own document class is compiled exactly as its author wrote it, so the
    libraries and packages a reference or an answer declares are the ones that decide its render.
    Only a bare body is wrapped in the standard preamble.
    """
    if DOCUMENT_CLASS.search(body):
        return body if body.endswith("\n") else f"{body}\n"
    if form == FIGURE:
        return f"{preamble(body)}\\begin{{document}}\n{body}\n\\end{{document}}\n"
    # A display block, so a piecewise definition's cases and line breaks compile as the answer writes them.
    return f"{PREAMBLE}\\begin{{document}}\n\\[{body}\\]\n\\end{{document}}\n"


def compile_to_png(source: str, workdir: Path, name: str) -> bytes | None:
    """Compile a document and return its first page as a PNG, or None when it does not compile."""
    directory = workdir / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "answer.tex").write_text(source)
    try:
        compiled = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "answer.tex"],
            cwd=directory,
            capture_output=True,
            timeout=COMPILE_TIMEOUT,
            # A document that reads from the terminal sees end of input instead of waiting for it.
            stdin=subprocess.DEVNULL,
        )
        pdf = directory / "answer.pdf"
        if compiled.returncode != 0 or not pdf.is_file():
            return None
        subprocess.run(
            ["pdftoppm", "-r", str(RASTER_DPI), "-gray", "-png", "-singlefile", "answer.pdf", "page"],
            cwd=directory,
            capture_output=True,
            timeout=COMPILE_TIMEOUT,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return None
    raster = directory / "page.png"
    return raster.read_bytes() if raster.is_file() else None


def similarity(left: bytes, right: bytes) -> float | None:
    """One minus the mean absolute difference of two rasters as downscaled grayscale, in [0, 1]."""

    def grayscale(data: bytes) -> bytes | None:
        try:
            with Image.open(io.BytesIO(data)) as image:
                gray = image.convert("L")
                # A page carries the drawing inside margins, so both sides are cropped to their ink.
                bounds = gray.point(lambda value: 255 - value).getbbox()
                cropped = gray.crop(bounds) if bounds else gray
                return cropped.resize((COMPARE_SIZE, COMPARE_SIZE)).tobytes()
        except (OSError, ValueError):
            return None

    first, second = grayscale(left), grayscale(right)
    if first is None or second is None:
        return None
    difference = sum(abs(a - b) for a, b in zip(first, second, strict=True)) / len(first)
    return 1.0 - difference / 255.0


def score(answer: str, config: dict, workdir: Path) -> tuple[float, dict]:
    """The answer's reward and the detail the verdict records."""
    form = config.get("form", FIGURE)
    body = extract(answer, form)
    if not body:
        return 0.0, {"reason": "no_latex"}
    if body.startswith(("\\begin{document}",)):
        return 0.0, {"reason": "document_without_class"}
    reference_source = str(config.get("reference") or "").strip()
    # A task whose own reference draws a TikZ figure is answered by drawing one; prose that happens to
    # typeset is not an answer, and it would otherwise match a sparse reference on ink alone.
    if form == FIGURE and figure_environments(reference_source) and not figure_environments(body):
        return 0.0, {"reason": "no_tikz_figure"}
    candidate = compile_to_png(document(body, form), workdir, "candidate")
    if candidate is None:
        return 0.0, {"reason": "does_not_compile"}
    if not reference_source or config.get("compile_only"):
        return 1.0, {"reason": "compiles"}
    reference = compile_to_png(document(reference_source, form), workdir, "reference")
    if reference is None:
        return 0.0, {"reason": "reference_does_not_compile"}
    value = similarity(candidate, reference)
    if value is None:
        return 0.0, {"reason": "unreadable_render"}
    threshold = float(config.get("min_similarity", DEFAULT_MIN_SIMILARITY))
    return (1.0 if value >= threshold else 0.0), {
        "reason": "render_matches" if value >= threshold else "render_differs",
        "similarity": round(value, 4),
        "threshold": threshold,
    }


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
    with tempfile.TemporaryDirectory(prefix="latex-grade-") as scratch:
        reward, detail = score(text, config, Path(scratch))
    print(json.dumps(detail, sort_keys=True))
    print(f"{reward:.4f}")


if __name__ == "__main__":
    if shutil.which("pdflatex") is None:
        raise SystemExit("pdflatex is not on PATH, so the grading machine is not this task's environment")
    sys.exit(main())
