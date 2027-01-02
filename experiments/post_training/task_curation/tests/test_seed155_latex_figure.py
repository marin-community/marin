# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The shipped Praha TikZ grader scores every answer, and reports a task or toolchain defect instead."""

import io
import json
import subprocess
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from experiments.post_training.task_curation.datasets import seed155_latex_figure as grader

REFERENCE = (
    "\\documentclass[border=5pt]{standalone}\n"
    "\\usepackage{tikz}\n"
    "\\usetikzlibrary{arrows.meta}\n"
    "\\begin{document}\n"
    "\\begin{tikzpicture}\n\\draw[black, thin] (0,0) rectangle (4,1.5);\n\\end{tikzpicture}\n"
    "\\end{document}"
)
FIGURE = {"form": "figure", "reference": REFERENCE, "min_similarity": 0.75}


def raster(kind: str) -> bytes:
    """A white page carrying one shape, rendered as a PNG: a filled box or a stack of horizontal bars."""
    image = Image.new("L", (64, 64), 255)
    draw = ImageDraw.Draw(image)
    if kind == "box":
        draw.rectangle([10, 10, 40, 40], fill=0)
    else:
        for top in (10, 25, 40, 55):
            draw.rectangle([5, top, 60, top + 4], fill=0)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_document_keeps_an_authored_preamble():
    document = grader.document(REFERENCE, "figure")
    assert document.startswith("\\documentclass[border=5pt]{standalone}")
    assert "\\usetikzlibrary{arrows.meta}" in document


def test_document_wraps_a_bare_figure_in_the_standard_preamble():
    document = grader.document("\\begin{tikzpicture}\\draw (0,0) -- (1,1);\\end{tikzpicture}", "figure")
    assert document.startswith(grader.PREAMBLE)
    assert document.endswith("\\end{document}\n")


@pytest.mark.parametrize(
    "figure, package",
    [
        ("\\begin{tikzcd} A \\arrow[r] & B \\end{tikzcd}", "\\usepackage{tikz-cd}"),
        ("\\begin{circuitikz}\\draw (0,0) to[R] (2,0);\\end{circuitikz}", "\\usepackage{circuitikz}"),
        ("\\begin{semilogxaxis}\\addplot coordinates {(1,1)};\\end{semilogxaxis}", "\\usepackage{pgfplots}"),
        (
            "\\begin{tikzpicture}\\begin{axis}\\addplot coordinates {(1,1)};\\end{axis}\\end{tikzpicture}",
            "\\usepackage{pgfplots}",
        ),
    ],
)
def test_document_offers_a_bare_figure_the_package_its_family_needs(figure, package):
    document = grader.document(figure, "figure")
    assert package in document
    assert document.startswith(grader.PREAMBLE)


def test_document_wraps_a_notation_answer_as_display_math():
    document = grader.document("x^2 + y^2 = z^2", "notation")
    assert "\\[x^2 + y^2 = z^2\\]" in document


def test_extract_prefers_the_last_fenced_block():
    answer = "```latex\n\\begin{tikzpicture}\\draw (0,0);\\end{tikzpicture}\n```\ntrailing notes"
    assert grader.extract(answer, "figure") == "\\begin{tikzpicture}\\draw (0,0);\\end{tikzpicture}"


def test_extract_takes_the_tikz_figure_out_of_unfenced_prose():
    assert grader.extract("Here it is:\n\\begin{tikzpicture}\\draw (0,0);\\end{tikzpicture}\nDone.", "figure") == (
        "\\begin{tikzpicture}\\draw (0,0);\\end{tikzpicture}"
    )


def test_extract_keeps_an_answer_without_a_figure_as_written():
    answer = "Here is the finished figure."
    assert grader.extract(answer, "figure") == answer


def test_extract_keeps_the_whole_document_an_answer_authored():
    answer = "Here it is:\n" + REFERENCE + "\nDone."
    assert grader.extract(answer, "figure") == REFERENCE


def test_extract_keeps_the_preamble_of_a_fenced_document():
    document = "```latex\n" + REFERENCE + "\n```"
    assert grader.extract(document, "figure") == REFERENCE


def test_score_reports_a_malformed_reference_as_zero_without_raising(monkeypatch, tmp_path):
    pages = {"candidate": raster("box"), "reference": None}
    monkeypatch.setattr(grader, "compile_to_png", lambda source, workdir, name: pages[name])
    reward, detail = grader.score(REFERENCE, FIGURE, tmp_path)
    assert (reward, detail["reason"]) == (0.0, "reference_does_not_compile")


def test_score_reports_an_uncompilable_answer_as_zero(monkeypatch, tmp_path):
    monkeypatch.setattr(grader, "compile_to_png", lambda source, workdir, name: None)
    reward, detail = grader.score(REFERENCE, FIGURE, tmp_path)
    assert (reward, detail["reason"]) == (0.0, "does_not_compile")


def test_score_reports_a_prose_answer_to_a_figure_task_as_zero(monkeypatch, tmp_path):
    def fail_compile(source, workdir, name):
        pytest.fail("an answer without a TikZ figure is not compiled")

    monkeypatch.setattr(grader, "compile_to_png", fail_compile)
    reward, detail = grader.score("A rectangle with two arrows pointing up from its top edge.", FIGURE, tmp_path)
    assert (reward, detail["reason"]) == (0.0, "no_tikz_figure")


def test_score_accepts_a_tikzcd_answer_to_a_tikzcd_task(monkeypatch, tmp_path):
    page = raster("box")
    reference = (
        "\\documentclass[border=5pt]{standalone}\n\\begin{document}\n\\begin{tikzcd} A \\end{tikzcd}\n\\end{document}"
    )
    config = {"form": "figure", "reference": reference, "min_similarity": 0.75}
    monkeypatch.setattr(grader, "compile_to_png", lambda source, workdir, name: page)
    reward, detail = grader.score("\\begin{tikzcd} A \\end{tikzcd}", config, tmp_path)
    assert (reward, detail["reason"]) == (1.0, "render_matches")


def test_score_does_not_demand_a_figure_when_the_reference_has_none(monkeypatch, tmp_path):
    page = raster("box")
    config = {"form": "figure", "reference": "\\documentclass{article}\n\\begin{document}\nlabel\n\\end{document}"}
    monkeypatch.setattr(grader, "compile_to_png", lambda source, workdir, name: page)
    reward, detail = grader.score(config["reference"], config, tmp_path)
    assert (reward, detail["reason"]) == (1.0, "render_matches")


def test_score_rewards_an_answer_whose_render_matches_the_reference(monkeypatch, tmp_path):
    page = raster("box")
    monkeypatch.setattr(grader, "compile_to_png", lambda source, workdir, name: page)
    reward, detail = grader.score(REFERENCE, FIGURE, tmp_path)
    assert (reward, detail["reason"]) == (1.0, "render_matches")


def test_score_rejects_an_answer_whose_render_differs_from_the_reference(monkeypatch, tmp_path):
    pages = {"candidate": raster("box"), "reference": raster("bars")}
    monkeypatch.setattr(grader, "compile_to_png", lambda source, workdir, name: pages[name])
    reward, detail = grader.score(REFERENCE, FIGURE, tmp_path)
    assert (reward, detail["reason"]) == (0.0, "render_differs")


def test_compile_to_png_reports_a_compiler_timeout_as_no_render(monkeypatch, tmp_path):
    def time_out(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="pdflatex", timeout=grader.COMPILE_TIMEOUT)

    monkeypatch.setattr(subprocess, "run", time_out)
    assert grader.compile_to_png(REFERENCE, tmp_path, "candidate") is None


def test_similarity_reports_an_undecodable_raster_as_none():
    assert grader.similarity(b"not a png", b"not a png") is None


def test_the_grader_reads_only_the_declared_answer_path(monkeypatch):
    """The shipped script names no fallback file, so it cannot read a path the prompt never asked for."""
    assert grader.answer_file({"answer_path": "/workspace/answer.txt"}) == Path("/workspace/answer.txt")
    monkeypatch.setenv("VERIFY_TASK_CONFIG", json.dumps({"form": "figure"}))
    with pytest.raises(ValueError, match="answer_path"):
        grader.main()
