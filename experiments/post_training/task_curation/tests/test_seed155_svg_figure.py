# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior of the shipped crawlshark SVG grader: stated constraints only."""

import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from experiments.post_training.task_curation.datasets import seed155_diagrams
from experiments.post_training.task_curation.datasets import seed155_svg_figure as svg_grader

CAMEL = '<svg xmlns="http://www.w3.org/2000/svg" width="480" height="360"><path d="M0 0 L480 360"/></svg>'
TEXT_CAMEL = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="480" height="360">'
    '<text x="10" y="20">camel</text><path d="M0 0 L480 360"/></svg>'
)


def raster(*, drawn: bool) -> bytes:
    """A 64x64 PNG that either paints a subject or stays empty."""
    image = Image.new("RGBA", (svg_grader.INK_SIZE, svg_grader.INK_SIZE), (0, 0, 0, 0))
    if drawn:
        ImageDraw.Draw(image).ellipse((8, 8, 56, 56), fill=(32, 96, 64, 255))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_blank_drawing_fails_even_on_the_right_canvas():
    reward, detail = svg_grader.evaluate(CAMEL, raster(drawn=False), {"forbid_text": False})

    assert reward == 0.0
    assert detail["reason"] == "blank_drawing"
    assert detail["ink"] == 0.0


def test_drawing_on_the_canvas_passes_without_a_reference_to_match():
    reward, detail = svg_grader.evaluate(CAMEL, raster(drawn=True), {"forbid_text": False, "min_ink": 0.02})

    assert reward == 1.0
    assert detail["reason"] == "drawing_present"
    assert detail["ink"] > 0.4


def test_text_fails_when_the_prompt_forbids_it_and_passes_when_it_does_not():
    forbidden, forbidden_detail = svg_grader.evaluate(TEXT_CAMEL, raster(drawn=True), {"forbid_text": True})
    allowed, allowed_detail = svg_grader.evaluate(TEXT_CAMEL, raster(drawn=True), {"forbid_text": False})

    assert (forbidden, forbidden_detail["reason"]) == (0.0, "text_in_drawing")
    assert (allowed, allowed_detail["reason"]) == (1.0, "drawing_present")


def test_canvas_reads_viewbox_first_then_width_and_height():
    assert svg_grader.canvas('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 240"/>') == (320.0, 240.0)
    assert svg_grader.canvas('<svg xmlns="http://www.w3.org/2000/svg" width="480pt" height="360pt"/>') == (480.0, 360.0)
    assert svg_grader.canvas("<svg>unparsable") is None


def test_off_canvas_and_missing_svg_fail_before_any_render(tmp_path):
    wrong, wrong_detail = svg_grader.score(CAMEL, {"canvas": [100.0, 100.0]}, workdir=tmp_path)
    missing, missing_detail = svg_grader.score("no drawing here", {}, workdir=tmp_path)

    assert (wrong, wrong_detail["reason"]) == (0.0, "wrong_canvas")
    assert (missing, missing_detail["reason"]) == (0.0, "no_svg")


@pytest.mark.skipif(shutil.which("rsvg-convert") is None, reason="the rasterizer is not installed on this host")
def test_the_shipped_script_scores_the_staged_answer(tmp_path):
    """Run the grader text the TaskSpec ships, as the harness runs it."""
    drawing = tmp_path / "drawing.svg"
    drawing.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="480" height="360">'
        '<rect x="40" y="40" width="200" height="160" fill="#2a6f4f"/></svg>'
    )
    environment = {
        **os.environ,
        "VERIFY_TASK_CONFIG": json.dumps(
            {"answer_path": str(drawing), "canvas": [480.0, 360.0], "forbid_text": True, "min_ink": 0.02}
        ),
    }
    completed = subprocess.run(
        [sys.executable, "-c", seed155_diagrams.CRAWLSHARK_GRADER_SOURCE],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )

    assert json.loads(completed.stdout.splitlines()[0])["reason"] == "drawing_present"
    assert completed.stdout.splitlines()[1] == "1.0000"


def test_the_shipped_script_reads_only_the_declared_answer_path(monkeypatch):
    """A config without the task's own answer path is a malformed task, not a different file to read."""
    assert svg_grader.answer_file({"answer_path": "/workspace/drawing.svg"}) == Path("/workspace/drawing.svg")
    monkeypatch.setenv("VERIFY_TASK_CONFIG", json.dumps({"canvas": [480.0, 360.0]}))
    with pytest.raises(ValueError, match="answer_path"):
        svg_grader.main()
