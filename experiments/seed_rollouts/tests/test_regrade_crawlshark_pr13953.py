# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for PR #13953 crawlshark/text-to-svg transcript recovery, scoring, and overlay merge."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.seed_rollouts import regrade_crawlshark_pr13953 as mod


def test_extract_prompt_and_svg_replays_write_and_edit_tools() -> None:
    transcript = [
        {
            "role": "user",
            "content": (
                "Draw a red square with no text.\n\n"
                "Use a 480 by 360 unit SVG canvas. Save the finished SVG at `/workspace/drawing.svg`."
            ),
        },
        {
            "role": "assistant",
            "content": "Creating SVG.",
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {
                        "name": "write",
                        "arguments": json.dumps(
                            {
                                "path": "/workspace/drawing.svg",
                                "content": '<svg xmlns="http://www.w3.org/2000/svg" width="480" height="360"></svg>',
                            }
                        ),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        {
            "role": "assistant",
            "content": "Adding shape.",
            "tool_calls": [
                {
                    "id": "c2",
                    "function": {
                        "name": "edit",
                        "arguments": json.dumps(
                            {
                                "path": "/workspace/drawing.svg",
                                "edits": [
                                    {
                                        "oldText": "</svg>",
                                        "newText": '<rect x="10" y="10" width="200" height="200" fill="#c0392b"/></svg>',
                                    }
                                ],
                            }
                        ),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "ok"},
    ]
    prompt, svg, src = mod.extract_prompt_and_svg(json.dumps(transcript))
    assert src == "transcript_tool_replay"
    assert svg is not None and '<rect x="10"' in svg
    cfg = mod.config_from_prompt(prompt)
    assert cfg["canvas"] == [480.0, 360.0]
    assert cfg["forbid_text"] is True
    assert cfg["min_ink"] == 0.02


def test_extract_prompt_and_svg_captures_read_output_after_python_bash() -> None:
    generated_svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200"><circle cx="100" cy="100" r="80" fill="#0072b2"/></svg>'
    transcript = [
        {"role": "user", "content": "Draw a blue circle.\n\nUse a 200 by 200 unit SVG canvas."},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "c1", "function": {"name": "bash", "arguments": json.dumps({"command": "python3 gen.py"})}},
                {"id": "c2", "function": {"name": "read", "arguments": json.dumps({"path": "/workspace/drawing.svg"})}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "wrote /workspace/drawing.svg"},
        {"role": "tool", "tool_call_id": "c2", "content": generated_svg},
    ]
    prompt, svg, src = mod.extract_prompt_and_svg(json.dumps(transcript))
    assert src == "tool_read_output"
    assert svg == generated_svg
    cfg = mod.config_from_prompt(prompt)
    assert cfg["canvas"] == [200.0, 200.0]
    assert cfg["forbid_text"] is False


def test_python_preview_bash_does_not_clobber_written_svg() -> None:
    real_svg = '<svg xmlns="http://www.w3.org/2000/svg" width="480" height="360" viewBox="0 0 480 360"><rect width="480" height="360" fill="#eee"/></svg>'
    transcript = [
        {"role": "user", "content": "Draw a duck.\n\nUse a 480 by 360 unit SVG canvas."},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {"name": "write", "arguments": json.dumps({"path": "/workspace/drawing.svg", "content": real_svg})},
                },
                {
                    "id": "c2",
                    "function": {
                        "name": "bash",
                        "arguments": json.dumps(
                            {
                                "command": "cd /workspace && python3 - <<'PY'\ns=open('drawing.svg').read()\nsvg=f'''<svg width=\"300\" height=\"200\"><path d=\"{d}\"/></svg>'''\nPY"
                            }
                        ),
                    },
                },
                {
                    "id": "c3",
                    "function": {"name": "read", "arguments": json.dumps({"path": "/workspace/drawing.svg", "offset": 100, "limit": 50})},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        {"role": "tool", "tool_call_id": "c2", "content": "ok"},
        {"role": "tool", "tool_call_id": "c3", "content": "<svg width='10' height='10'></svg>"},
    ]
    _, svg, src = mod.extract_prompt_and_svg(json.dumps(transcript))
    assert src == "transcript_tool_replay"
    assert svg == real_svg


def test_replay_workspace_recovers_python_generated_svg() -> None:
    transcript = [
        {"role": "user", "content": "Draw a star.\n\nUse a 480 by 360 unit SVG canvas."},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {
                        "name": "bash",
                        "arguments": json.dumps(
                            {
                                "command": (
                                    "cat > /workspace/gen.py << 'EOF'\n"
                                    "svg = '<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"480\" height=\"360\">"
                                    "<rect width=\"480\" height=\"360\" fill=\"#225588\"/></svg>'\n"
                                    "open('/workspace/drawing.svg', 'w').write(svg)\n"
                                    "EOF\n"
                                    "python3 /workspace/gen.py"
                                )
                            }
                        ),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": ""},
    ]
    _, static_svg, src = mod.extract_prompt_and_svg(json.dumps(transcript))
    assert static_svg is None and src == "no_svg_found"
    replayed = mod.replay_workspace_for_svg(json.dumps(transcript))
    assert replayed is not None
    assert mod.svg_canvas(replayed) == (480.0, 360.0)


def test_replay_workspace_recovers_write_generate_py_with_hardcoded_workspace() -> None:
    transcript = [
        {"role": "user", "content": "Draw an isometric diorama.\n\nUse a 960 by 650 unit SVG canvas."},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {
                        "name": "write",
                        "arguments": json.dumps(
                            {
                                "path": "/workspace/generate.py",
                                "content": (
                                    'svg = \'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="650">'
                                    '<rect width="960" height="650" fill="#123456"/></svg>\'\n'
                                    'open("/workspace/drawing.svg", "w").write(svg)\n'
                                ),
                            }
                        ),
                    },
                },
                {
                    "id": "c2",
                    "function": {"name": "bash", "arguments": json.dumps({"command": "python3 /workspace/generate.py"})},
                },
            ],
        },
    ]
    replayed = mod.replay_workspace_for_svg(json.dumps(transcript))
    assert replayed is not None
    assert mod.svg_canvas(replayed) == (960.0, 650.0)


def test_evaluate_svg_enforces_forbid_text_and_min_ink() -> None:
    import io
    from PIL import Image

    buf_drawn = io.BytesIO()
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    for x in range(20):
        for y in range(20):
            img.putpixel((x, y), (0, 114, 178, 255))
    img.save(buf_drawn, format="PNG")
    drawn_png = buf_drawn.getvalue()

    buf_blank = io.BytesIO()
    Image.new("RGBA", (64, 64), (0, 0, 0, 0)).save(buf_blank, format="PNG")
    blank_png = buf_blank.getvalue()

    svg_no_text = '<svg width="64" height="64"><rect width="20" height="20"/></svg>'
    svg_with_text = '<svg width="64" height="64"><text x="5" y="10">hi</text></svg>'

    r1, d1 = mod.evaluate_svg(svg_no_text, drawn_png, {"forbid_text": True, "min_ink": 0.02})
    assert r1 == 1.0 and d1["reason"] == "drawing_present"

    r2, d2 = mod.evaluate_svg(svg_with_text, drawn_png, {"forbid_text": True, "min_ink": 0.02})
    assert r2 == 0.0 and d2["reason"] == "text_in_drawing"

    r3, d3 = mod.evaluate_svg(svg_with_text, drawn_png, {"forbid_text": False, "min_ink": 0.02})
    assert r3 == 1.0 and d3["reason"] == "drawing_present"

    r4, d4 = mod.evaluate_svg(svg_no_text, blank_png, {"forbid_text": False, "min_ink": 0.02})
    assert r4 == 0.0 and d4["reason"] == "blank_drawing"


def test_publish_merged_overlay_preserves_other_sources(tmp_path: Path) -> None:
    chat_root = tmp_path / "chat"
    prev_dir = chat_root / "grade_overlays" / "prev-rel"
    prev_dir.mkdir(parents=True)
    prev_rows = [
        {
            "source": "nvidia/Nemotron-Math-Proofs-v3-RL",
            "teacher": "deepseek-v4.1-flash-1214",
            "shard_id": "s1",
            "pool_task_key": "m:1",
            "task_id": "m:1",
            "canonical_grade": 1.0,
            "canonical_outcome": "graded",
            "canonical_error_class": None,
            "superseded_grade": 0.0,
            "superseded_outcome": "graded",
            "current_base_grade": 0.0,
            "current_base_outcome": "graded",
            "current_stop_reason": "stop",
            "current_completion_tokens": 100,
            "match_status": "exact",
            "mode": "chat",
            "current_parquet_path": None,
            "current_row_index": None,
            "current_parquet_mtime": None,
        }
    ]
    pq.write_table(pa.Table.from_pylist(prev_rows), prev_dir / "grades.parquet")
    (chat_root / "grade_overlays" / "current.json").write_text(
        json.dumps({"release": "prev-rel", "rows": 1, "sha256": "deadbeef"})
    )

    new_records = mod.build_overlay_records(
        [
            {
                "source": mod.SOURCE_NAME,
                "teacher": "amazon-ergo-1.0",
                "shard_id": "cs1",
                "pool_task_key": "crawlshark_text_to_svg:1",
                "task_id": "crawlshark_text_to_svg:1",
                "grade": 0.0,
                "outcome": "graded",
                "new_grade": 1.0,
                "new_outcome": "graded",
                "new_error_class": None,
                "stop_reason": "stop",
                "completion_tokens": 250,
                "parquet_path": "s3://bucket/cs1.parquet",
                "row_index": 3,
                "parquet_mtime": 1700000000.0,
            }
        ]
    )
    pointer = mod.publish_merged_overlay(
        nonagentic_root=str(chat_root),
        new_records=new_records,
        overlay_release="merged-rel",
    )
    assert pointer["rows"] == 2
    assert pointer["crawlshark_rows"] == 1
    merged_tbl = pq.read_table(chat_root / "grade_overlays" / "merged-rel" / "grades.parquet")
    sources = set(merged_tbl.column("source").to_pylist())
    assert sources == {"nvidia/Nemotron-Math-Proofs-v3-RL", mod.SOURCE_NAME}
