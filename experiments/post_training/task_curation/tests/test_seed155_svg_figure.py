# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior of the shipped crawlshark SVG grader: stated constraints first, then the pinned judge."""

import io
import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from verifyit.spec import render_spec, spec_to_table

from experiments.post_training.task_curation.datasets import seed155_diagrams
from experiments.post_training.task_curation.datasets import seed155_svg_figure as svg_grader
from experiments.post_training.task_curation.datasets import seed155_svg_vl_judge as svg_vl_judge

CAMEL = '<svg xmlns="http://www.w3.org/2000/svg" width="480" height="360"><path d="M0 0 L480 360"/></svg>'
DRAWN = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="480" height="360">'
    '<path d="M20 300 Q120 120 260 280 L400 300" fill="none" stroke="#2a6f4f" stroke-width="60"/></svg>'
)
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


class JudgeServer(ThreadingHTTPServer):
    """Record Chat Completions requests to a local judge and answer each with ``reply``."""

    requests: list[dict]
    reply: str


class JudgeHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        server: JudgeServer = self.server  # pyrefly: ignore[bad-assignment]
        server.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        choice = {"index": 0, "message": {"role": "assistant", "content": server.reply}, "finish_reason": "stop"}
        body = json.dumps({"id": "chatcmpl-fixture", "object": "chat.completion", "choices": [choice]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *_args: object) -> None:
        pass


@pytest.fixture
def judge_server():
    server = JudgeServer(("127.0.0.1", 0), JudgeHandler)
    server.requests = []
    server.reply = ""
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def endpoint(server: JudgeServer) -> svg_grader.JudgeEndpoint:
    return svg_grader.JudgeEndpoint(f"http://127.0.0.1:{server.server_port}/v1", "fixture-key", svg_vl_judge.JUDGE_MODEL)


def contract(prompt: str = "Draw a camel facing left.") -> dict:
    return spec_to_table(svg_vl_judge.judge_spec(prompt))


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
def test_a_failed_precheck_never_reaches_the_judge(tmp_path, judge_server):
    """The deterministic checks stay preconditions: a forbidden text element answers without a judge call."""
    reward, detail = svg_grader.score(TEXT_CAMEL, {"forbid_text": True}, tmp_path, contract(), endpoint(judge_server))

    assert (reward, detail["reason"]) == (0.0, "text_in_drawing")
    assert judge_server.requests == []


@pytest.mark.skipif(shutil.which("rsvg-convert") is None, reason="the rasterizer is not installed on this host")
@pytest.mark.parametrize(("reply", "reward"), [("1. The camel is there.\nPASS", 1.0), ("1. No camel.\nFAIL", 0.0)])
def test_a_rendered_drawing_goes_to_the_judge_and_maps_its_verdict(tmp_path, judge_server, reply, reward):
    judge_server.reply = reply
    drawing = DRAWN

    score, detail = svg_grader.score(drawing, {"forbid_text": True}, tmp_path, contract(), endpoint(judge_server))

    assert (score, detail["reason"]) == (reward, f"judge_{'pass' if reward else 'fail'}")
    assert detail["judge"]["label"] == ("PASS" if reward else "FAIL")
    request = judge_server.requests[-1]
    assert request["model"] == svg_vl_judge.JUDGE_MODEL
    assert request["temperature"] == 0.0
    content = request["messages"][-1]["content"]
    assert content[0]["type"] == "text"
    assert "Draw a camel facing left." in content[0]["text"]
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert request["messages"][0]["role"] == "system"


@pytest.mark.skipif(shutil.which("rsvg-convert") is None, reason="the rasterizer is not installed on this host")
def test_a_judge_that_answers_without_a_verdict_is_an_infrastructure_failure(tmp_path, judge_server):
    judge_server.reply = "The drawing looks like a camel."

    with pytest.raises(svg_grader.JudgeUnavailable):
        svg_grader.score(DRAWN, {"forbid_text": True}, tmp_path, contract(), endpoint(judge_server))


@pytest.mark.skipif(shutil.which("rsvg-convert") is None, reason="the rasterizer is not installed on this host")
def test_an_unreachable_judge_is_an_infrastructure_failure(tmp_path):
    unreachable = svg_grader.JudgeEndpoint("http://127.0.0.1:9/v1", "unused", svg_vl_judge.JUDGE_MODEL)

    with pytest.raises(svg_grader.JudgeUnavailable):
        svg_grader.score(DRAWN, {"forbid_text": True}, tmp_path, contract(), unreachable)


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


def stage(tmp_path: Path, monkeypatch, drawing: Path, judge_server, *, require_judge: bool = True) -> Path:
    """Write the contract the runtime stages and the environment it supplies to the grading command."""
    contract = tmp_path / "judge.toml"
    contract.write_text(render_spec(svg_vl_judge.judge_spec("Draw a camel facing left.")))
    monkeypatch.setattr(svg_grader, "JUDGE_SPEC_PATH", contract)
    monkeypatch.setenv(
        "VERIFY_TASK_CONFIG",
        json.dumps(
            {
                "answer_path": str(drawing),
                "canvas": [480.0, 360.0],
                "forbid_text": True,
                "min_ink": 0.02,
                "prompt": "Draw a camel facing left.",
                "require_judge": require_judge,
            }
        ),
    )
    monkeypatch.setenv("VERIFYIT_JUDGE_BASE_URL", f"http://127.0.0.1:{judge_server.server_port}/v1")
    monkeypatch.setenv("VERIFYIT_JUDGE_API_KEY", "fixture-key")
    monkeypatch.setenv("VERIFYIT_JUDGE_MODEL", svg_vl_judge.JUDGE_MODEL)
    return contract


@pytest.mark.skipif(shutil.which("rsvg-convert") is None, reason="the rasterizer is not installed on this host")
def test_the_script_reads_the_staged_contract_and_scores_through_the_judge(tmp_path, monkeypatch, judge_server, capsys):
    judge_server.reply = "1. A camel stands in the frame.\nPASS"
    drawing = tmp_path / "drawing.svg"
    drawing.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="480" height="360">'
        '<rect x="40" y="40" width="200" height="160" fill="#2a6f4f"/></svg>'
    )
    stage(tmp_path, monkeypatch, drawing, judge_server)

    assert svg_grader.main() is None

    lines = capsys.readouterr().out.splitlines()
    assert json.loads(lines[0])["reason"] == "judge_pass"
    assert lines[1] == "1.0000"
    assert judge_server.requests[-1]["model"] == svg_vl_judge.JUDGE_MODEL


def test_a_task_that_declares_a_judge_without_a_contract_fails_closed(tmp_path, monkeypatch, judge_server, capsys):
    drawing = tmp_path / "drawing.svg"
    drawing.write_text(DRAWN)
    stage(tmp_path, monkeypatch, drawing, judge_server)
    missing = tmp_path / "absent.toml"
    monkeypatch.setattr(svg_grader, "JUDGE_SPEC_PATH", missing)

    with pytest.raises(SystemExit) as exit_info:
        svg_grader.main()

    assert exit_info.value.code == 1
    assert json.loads(capsys.readouterr().out.splitlines()[0])["reason"] == "judge_unavailable"
    assert judge_server.requests == []


def test_the_shipped_script_reads_only_the_declared_answer_path(monkeypatch):
    """A config without the task's own answer path is a malformed task, not a different file to read."""
    assert svg_grader.answer_file({"answer_path": "/workspace/drawing.svg"}) == Path("/workspace/drawing.svg")
    monkeypatch.setenv("VERIFY_TASK_CONFIG", json.dumps({"canvas": [480.0, 360.0]}))
    with pytest.raises(ValueError, match="answer_path"):
        svg_grader.main()
