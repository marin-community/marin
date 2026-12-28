# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""In-region regrade of all #155 crawlshark/text-to-svg rollouts with the PR #13953 grader.

Uses the exact grader semantics from draft PR marin-community/marin#13953
(commit 1f47dc69dd8875f78f07f979873003fd866fe5ae, branch benfeuer/atlas-audit-text-to-svg):
  - One SVG element that ``rsvg-convert`` rasterizes on the prompt-declared canvas
  - No ``<text>`` element when the prompt forbids text (``TEXT_PROHIBITION``)
  - Not blank: ``ink_fraction >= 0.02`` on a 64x64 RGBA downscale

Never modifies or deletes original rollout parquets or original grades. Writes immutable
regrade audit files under ``<agentic_root>/regrades/<release>/`` and optionally merges
exact agentic attempt overlay rows into ``<nonagentic_root>/grade_overlays/current.json``.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import logging
import os
import re
import subprocess
import tempfile
import time
import warnings
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.seed_rollouts.hublot.store import (
    DEFAULT_AGENTIC_ROOT,
    DEFAULT_NONAGENTIC_ROOT,
    GRADE_OVERLAY_ATTEMPT_COLUMNS,
    GRADE_OVERLAY_COLUMNS,
    _list_parquet_versions,
    normalize_teacher,
)

logger = logging.getLogger("regrade_crawlshark_pr13953")

GRADER_PR = "marin-community/marin#13953"
GRADER_COMMIT = "1f47dc69dd8875f78f07f979873003fd866fe5ae"
SOURCE_NAME = "crawlshark/text-to-svg"
DEFAULT_RELEASE = "crawlshark-pr13953-1f47dc69"

# ── Exact PR #13953 grader logic (seed155_svg_figure.py + seed155_diagrams.py) ──

SVG_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL | re.IGNORECASE)
FENCED_RE = re.compile(r"```(?:svg|xml|html)?\n(.*?)```", re.DOTALL)
TEXT_PROHIBITION = re.compile(r"(?i)\bno\b[^.]{0,80}\btext\b|\bwithout\s+(?:any\s+)?text\b")
CANVAS_PROMPT_RE = re.compile(r"Use a (\d+(?:\.\d+)?) by (\d+(?:\.\d+)?) unit SVG canvas")
INK_SIZE = 64
DEFAULT_MIN_INK = 0.02
CANVAS_TOLERANCE = 1.05
RENDER_TIMEOUT = 120


def extract_svg(answer: str) -> str | None:
    """The answer's SVG element, from a fenced block first and the whole reply second."""
    for candidate in [*FENCED_RE.findall(answer), answer]:
        found = SVG_RE.search(candidate)
        if found:
            return found.group(0).strip()
    return None


def svg_canvas(svg: str) -> tuple[float, float] | None:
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


def render_svg(svg: str, workdir: Path) -> bytes | None:
    """Rasterize an SVG with ``rsvg-convert``, or None when it does not render."""
    workdir.mkdir(parents=True, exist_ok=True)
    svg_path = workdir / "figure.svg"
    png_path = workdir / "figure.png"
    svg_path.write_text(svg, encoding="utf-8", errors="replace")
    if png_path.exists():
        png_path.unlink()
    try:
        result = subprocess.run(
            ["rsvg-convert", "-o", "figure.png", "figure.svg"],
            cwd=workdir,
            capture_output=True,
            timeout=RENDER_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return None
    if result.returncode != 0 or not png_path.is_file():
        return None
    return png_path.read_bytes()


def ink_fraction(raster: bytes) -> float:
    """The share of the downscaled canvas that the drawing paints at least half opaque."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with Image.open(io.BytesIO(raster)) as image:
            pixels = list(image.convert("RGBA").resize((INK_SIZE, INK_SIZE)).getdata())
    return sum(1 for pixel in pixels if pixel[3] >= 128) / len(pixels)


def evaluate_svg(svg: str, raster: bytes, config: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """The answer's reward and detail, from its SVG text and the raster it produced."""
    if config.get("forbid_text") and re.search(r"<text\b", svg, re.IGNORECASE):
        return 0.0, {"reason": "text_in_drawing"}
    ink = ink_fraction(raster)
    threshold = float(config.get("min_ink", DEFAULT_MIN_INK))
    if ink < threshold:
        return 0.0, {"reason": "blank_drawing", "ink": round(ink, 4), "min_ink": threshold}
    return 1.0, {"reason": "drawing_present", "ink": round(ink, 4)}


def score_svg_pr13953(answer: str, config: dict[str, Any], workdir: Path) -> tuple[float, dict[str, Any]]:
    """Exact PR #13953 ``seed155_svg_figure.score`` semantics."""
    svg = extract_svg(answer)
    if svg is None:
        return 0.0, {"reason": "no_svg"}
    declared = svg_canvas(svg)
    if declared is None:
        return 0.0, {"reason": "no_canvas"}
    expected = config.get("canvas")
    if expected and not all(abs(declared[index] - expected[index]) <= CANVAS_TOLERANCE for index in (0, 1)):
        return 0.0, {"reason": "wrong_canvas", "canvas": list(declared), "expected": expected}
    raster = render_svg(svg, workdir)
    if raster is None:
        return 0.0, {"reason": "does_not_render"}
    return evaluate_svg(svg, raster, config)


def install_rasterizer() -> None:
    if subprocess.run(["sh", "-c", "command -v rsvg-convert"], capture_output=True).returncode == 0:
        return
    logger.info("Installing librsvg2-bin (rsvg-convert)...")
    subprocess.run(["apt-get", "update"], check=True, capture_output=True)
    subprocess.run(
        ["apt-get", "install", "-y", "--no-install-recommends", "librsvg2-bin"],
        check=True,
        capture_output=True,
    )


# ── Transcript parsing & /workspace/drawing.svg reconstruction ────────────────


def _is_drawing_svg_path(path: Any) -> bool:
    if not isinstance(path, str):
        return False
    norm = path.strip().replace("\\", "/")
    return norm in ("/workspace/drawing.svg", "drawing.svg", "./drawing.svg", "workspace/drawing.svg") or norm.endswith(
        "/drawing.svg"
    )


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return ""


def _parse_tool_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            return {}
    return {}


def extract_prompt_and_svg(transcript_raw: Any) -> tuple[str, str | None, str]:
    """Extract user prompt and reconstruct the agent's final ``/workspace/drawing.svg``.

    Returns ``(prompt, svg_answer_or_none, answer_source)``.
    """
    if isinstance(transcript_raw, str):
        try:
            messages = json.loads(transcript_raw)
        except ValueError:
            return "", None, "invalid_transcript"
    elif isinstance(transcript_raw, list):
        messages = transcript_raw
    else:
        return "", None, "empty_transcript"

    if not isinstance(messages, list):
        return "", None, "invalid_transcript"

    prompt = ""
    current_file: str | None = None
    last_bash_svg: str | None = None
    last_read_svg: str | None = None
    last_file_event: str | None = None  # "write_edit" | "bash" | "read"
    read_call_ids: set[str] = set()
    assistant_texts: list[str] = []

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        text = _flatten_content(msg.get("content"))

        if role == "user" and not prompt and text.strip():
            prompt = text.strip()
            continue

        if role == "assistant":
            if text.strip():
                assistant_texts.append(text)
            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                name = str(tc.get("name") or fn.get("name") or "").lower()
                args = _parse_tool_args(tc.get("arguments") if "arguments" in tc else fn.get("arguments"))
                tc_id = str(tc.get("id") or "")

                path = args.get("path") or args.get("file_path") or args.get("target_file")
                if name in ("write", "write_file", "create_file", "save_file") and _is_drawing_svg_path(path):
                    content = args.get("content")
                    if isinstance(content, str):
                        current_file = content
                        last_file_event = "write_edit"
                elif name in ("edit", "edit_file", "str_replace", "replace_file_content") and _is_drawing_svg_path(path):
                    if current_file is not None:
                        edits = args.get("edits")
                        if isinstance(edits, list):
                            for ed in edits:
                                if not isinstance(ed, dict):
                                    continue
                                old = ed.get("oldText") or ed.get("old_string") or ed.get("target") or ed.get("old")
                                new = ed.get("newText") if "newText" in ed else (
                                    ed.get("new_string") if "new_string" in ed else (
                                        ed.get("replacement") if "replacement" in ed else ed.get("new")
                                    )
                                )
                                if isinstance(old, str) and isinstance(new, str) and old in current_file:
                                    current_file = current_file.replace(old, new, 1)
                                    last_file_event = "write_edit"
                        else:
                            old = args.get("oldText") or args.get("old_string") or args.get("target")
                            new = args.get("newText") if "newText" in args else (
                                args.get("new_string") if "new_string" in args else args.get("replacement")
                            )
                            if isinstance(old, str) and isinstance(new, str) and old in current_file:
                                current_file = current_file.replace(old, new, 1)
                                last_file_event = "write_edit"
                elif name in ("read", "read_file", "view_file") and _is_drawing_svg_path(path):
                    # Ignore partial reads (offset/limit) so a slice never overwrites the full SVG.
                    offset = args.get("offset")
                    limit = args.get("limit")
                    is_partial = (offset is not None and int(offset) > 1) or (limit is not None)
                    if tc_id and not is_partial:
                        read_call_ids.add(tc_id)
                elif name in ("bash", "shell", "exec", "run_command"):
                    cmd = str(args.get("command") or args.get("cmd") or "")
                    if "drawing.svg" in cmd:
                        # Only extract SVG from bash if it is a direct shell heredoc/redirect writing drawing.svg,
                        # never from a Python preview script containing f-string templates like <path d="{d}"/>.
                        is_direct_shell_write = bool(
                            re.search(r"(?:cat\s*<<|tee\s+|>\s*)(?:[^\n]*?)drawing\.svg", cmd)
                        ) and not re.search(r"\bpython3?\b", cmd.split("<<", 1)[0])
                        if is_direct_shell_write:
                            svg_in_cmd = extract_svg(cmd)
                            if svg_in_cmd is not None and svg_canvas(svg_in_cmd) is not None:
                                last_bash_svg = svg_in_cmd
                                current_file = svg_in_cmd
                                last_file_event = "bash"
                        if tc_id and re.search(r"\bcat\b[^\n]*drawing\.svg", cmd):
                            read_call_ids.add(tc_id)

        elif role == "tool":
            tc_id = str(msg.get("tool_call_id") or "")
            if tc_id and tc_id in read_call_ids:
                svg_in_out = extract_svg(text)
                if svg_in_out is not None:
                    last_read_svg = svg_in_out
                    last_file_event = "read"

    if last_file_event == "read" and last_read_svg is not None:
        return prompt, last_read_svg, "tool_read_output"
    if current_file is not None and extract_svg(current_file) is not None:
        return prompt, current_file, "transcript_tool_replay"
    if last_read_svg is not None:
        return prompt, last_read_svg, "tool_read_output"
    if last_bash_svg is not None:
        return prompt, last_bash_svg, "bash_command_svg"

    for text in reversed(assistant_texts):
        if extract_svg(text) is not None:
            return prompt, text, "assistant_message"

    return prompt, None, "no_svg_found"


def config_from_prompt(prompt: str) -> dict[str, Any]:
    """Derive exact PR #13953 grader config from the crawlshark user prompt."""
    # Strip the standard CRAWLSHARK_PROMPT suffix before checking TEXT_PROHIBITION
    # (the suffix itself never matches TEXT_PROHIBITION, but stripping keeps it identical to convert_crawlshark).
    task_body = prompt.split("\n\nUse a ", 1)[0]
    m = CANVAS_PROMPT_RE.search(prompt)
    expected_canvas = [float(m.group(1)), float(m.group(2))] if m else None
    return {
        "answer_path": "/workspace/drawing.svg",
        "canvas": expected_canvas,
        "forbid_text": TEXT_PROHIBITION.search(task_body) is not None,
        "min_ink": DEFAULT_MIN_INK,
    }


def _apply_edits(current: str, args: dict[str, Any]) -> str:
    edits = args.get("edits")
    if isinstance(edits, list):
        for ed in edits:
            if not isinstance(ed, dict):
                continue
            old = ed.get("oldText") or ed.get("old_string") or ed.get("target") or ed.get("old")
            new = ed.get("newText") if "newText" in ed else (
                ed.get("new_string") if "new_string" in ed else (
                    ed.get("replacement") if "replacement" in ed else ed.get("new")
                )
            )
            if isinstance(old, str) and isinstance(new, str) and old in current:
                current = current.replace(old, new, 1)
        return current
    old = args.get("oldText") or args.get("old_string") or args.get("target")
    new = args.get("newText") if "newText" in args else (
        args.get("new_string") if "new_string" in args else args.get("replacement")
    )
    if isinstance(old, str) and isinstance(new, str) and old in current:
        current = current.replace(old, new, 1)
    return current


def replay_workspace_for_svg(transcript_raw: Any) -> str | None:
    """Replay write/edit/bash tool calls in an isolated temp workspace to recover /workspace/drawing.svg.

    Used as a fallback when the agent generated drawing.svg via a Python script or shell
    post-processing (e.g. gen.py / build.py / sed) rather than a single write(drawing.svg).
    """
    if isinstance(transcript_raw, str):
        try:
            messages = json.loads(transcript_raw)
        except ValueError:
            return None
    elif isinstance(transcript_raw, list):
        messages = transcript_raw
    else:
        return None
    if not isinstance(messages, list):
        return None

    tool_calls: list[tuple[str, dict[str, Any]]] = []
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            name = str(tc.get("name") or fn.get("name") or "").lower()
            args = _parse_tool_args(tc.get("arguments") if "arguments" in tc else fn.get("arguments"))
            if name in ("write", "write_file", "create_file", "save_file", "edit", "edit_file", "str_replace", "replace_file_content", "bash", "shell", "exec", "run_command"):
                tool_calls.append((name, args))

    if not tool_calls:
        return None

    with tempfile.TemporaryDirectory(prefix="crawlshark-ws-") as tmp:
        ws = (Path(tmp) / "workspace").resolve()
        ws.mkdir(parents=True, exist_ok=True)
        ws_str = str(ws)
        clean_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": ws_str}

        def _resolve_ws_path(raw_path: Any) -> Path | None:
            if not isinstance(raw_path, str) or not raw_path.strip():
                return None
            p_str = raw_path.strip().replace("\\", "/")
            if p_str.startswith("/workspace/"):
                rel = p_str[len("/workspace/") :]
            elif p_str == "/workspace":
                return None
            elif not p_str.startswith("/"):
                rel = p_str.lstrip("./")
            else:
                return None
            candidate = (ws / rel).resolve()
            if not str(candidate).startswith(ws_str):
                return None
            return candidate

        for name, args in tool_calls:
            if name in ("write", "write_file", "create_file", "save_file"):
                target = _resolve_ws_path(args.get("path") or args.get("file_path") or args.get("filePath") or args.get("target_file"))
                content = args.get("content")
                if target is not None and isinstance(content, str):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    # Rewrite hardcoded /workspace paths inside helper scripts (e.g. generate.py) to the temp workspace.
                    if target.suffix in (".py", ".sh"):
                        content = content.replace("/workspace", ws_str)
                    target.write_text(content, encoding="utf-8", errors="replace")
            elif name in ("edit", "edit_file", "str_replace", "replace_file_content"):
                target = _resolve_ws_path(args.get("path") or args.get("file_path") or args.get("filePath") or args.get("target_file"))
                if target is not None and target.is_file():
                    updated = _apply_edits(target.read_text(encoding="utf-8", errors="replace"), args)
                    if target.suffix in (".py", ".sh"):
                        updated = updated.replace("/workspace", ws_str)
                    target.write_text(updated, encoding="utf-8", errors="replace")
            elif name in ("bash", "shell", "exec", "run_command"):
                cmd = str(args.get("command") or args.get("cmd") or "")
                if not cmd.strip():
                    continue
                # Skip read-only inspection / preview-only commands that don't mutate files.
                stripped = cmd.strip()
                if re.match(r"^(ls|find|which|command\s+-v|file|identify|grep|wc|head|tail)\b", stripped) and ">" not in stripped and "python" not in stripped:
                    continue
                rewritten = cmd.replace("/workspace", ws_str)
                try:
                    subprocess.run(
                        ["bash", "-c", rewritten],
                        cwd=ws,
                        env=clean_env,
                        capture_output=True,
                        timeout=15,
                    )
                except Exception:
                    continue

        drawing = ws / "drawing.svg"
        if drawing.is_file():
            text = drawing.read_text(encoding="utf-8", errors="replace")
            if extract_svg(text) is not None:
                return text
    return None


def _grade_batch(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Grade a batch of crawlshark rows in one worker process using rsvg-convert."""
    out: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="crawlshark-regrade-") as tmp:
        workdir = Path(tmp)
        for item in batch:
            prompt, svg_answer, answer_source = extract_prompt_and_svg(item["transcript"])
            cfg = config_from_prompt(prompt)

            old_grade = item["grade"]
            old_outcome = item["outcome"]
            old_error = item["error_class"]
            comp_tokens = int(item["completion_tokens"] or 0)

            # Pure pre-attempt infra errors with no model output stay ungraded (no attempt to grade).
            if svg_answer is None and old_grade is None and old_outcome == "infra_error" and comp_tokens == 0:
                out.append(
                    {
                        **{k: v for k, v in item.items() if k != "transcript"},
                        "prompt": prompt,
                        "answer_source": answer_source,
                        "forbid_text": cfg["forbid_text"],
                        "expected_canvas": json.dumps(cfg["canvas"]),
                        "new_grade": None,
                        "new_outcome": old_outcome,
                        "new_error_class": old_error,
                        "new_reason": "infra_error_no_attempt",
                        "new_detail_json": json.dumps({"reason": "infra_error_no_attempt"}),
                        "ink": None,
                        "svg_preview": None,
                    }
                )
                continue

            reward, detail = score_svg_pr13953(svg_answer or "", cfg, workdir)
            # If static extraction missed a Python-generated or shell-mutated drawing.svg,
            # replay the agent's workspace tool calls in an isolated temp dir to recover it.
            if reward == 0.0 and detail.get("reason") in ("no_svg", "no_canvas", "wrong_canvas", "does_not_render"):
                replayed_svg = replay_workspace_for_svg(item["transcript"])
                if replayed_svg is not None:
                    r_rep, d_rep = score_svg_pr13953(replayed_svg, cfg, workdir)
                    if r_rep > reward or detail.get("reason") == "no_svg":
                        svg_answer = replayed_svg
                        answer_source = "workspace_replay"
                        reward, detail = r_rep, d_rep

            out.append(
                {
                    **{k: v for k, v in item.items() if k != "transcript"},
                    "prompt": prompt,
                    "answer_source": answer_source,
                    "forbid_text": cfg["forbid_text"],
                    "expected_canvas": json.dumps(cfg["canvas"]),
                    "new_grade": float(reward),
                    "new_outcome": "graded",
                    "new_error_class": None,
                    "new_reason": str(detail.get("reason") or ""),
                    "new_detail_json": json.dumps(detail, sort_keys=True),
                    "ink": detail.get("ink"),
                    "svg_preview": (extract_svg(svg_answer or "") or "")[:600] if svg_answer else None,
                }
            )
    return out


def _read_crawlshark_parquet(path: StoragePath, *, mtime: float | None = None) -> list[dict[str, Any]]:
    if mtime is None:
        mtime = path.mtime().timestamp()
    file_shard_id = path.name.removesuffix(".parquet")
    wanted = (
        "pool_task_key",
        "task_id",
        "source",
        "teacher_repo",
        "shard_id",
        "stop_reason",
        "outcome",
        "grade",
        "error_class",
        "completion_tokens",
        "turns",
        "transcript",
    )
    with path.open("rb") as stream:
        pf = pq.ParquetFile(stream)
        avail = set(pf.schema_arrow.names)
        cols = [c for c in wanted if c in avail]
        tbl = pf.read(columns=cols)
    n = tbl.num_rows
    if n == 0:
        return []
    data = {c: tbl.column(c).to_pylist() for c in cols}
    rows: list[dict[str, Any]] = []
    path_str = str(path)
    for i in range(n):
        src = str(data.get("source", [""] * n)[i] or "")
        if src != SOURCE_NAME:
            continue
        sid = str(data.get("shard_id", [file_shard_id] * n)[i] or file_shard_id)
        teacher = normalize_teacher(data.get("teacher_repo", [None] * n)[i], sid)
        task_id = str(data.get("task_id", [""] * n)[i] or "")
        pool_task_key = str(data.get("pool_task_key", [task_id] * n)[i] or task_id)
        rows.append(
            {
                "source": src,
                "teacher": teacher,
                "shard_id": sid,
                "pool_task_key": pool_task_key,
                "task_id": task_id,
                "stop_reason": data.get("stop_reason", [None] * n)[i],
                "outcome": data.get("outcome", [None] * n)[i],
                "grade": data.get("grade", [None] * n)[i],
                "error_class": data.get("error_class", [None] * n)[i],
                "completion_tokens": data.get("completion_tokens", [None] * n)[i],
                "turns": data.get("turns", [None] * n)[i],
                "transcript": data.get("transcript", [None] * n)[i],
                "parquet_path": path_str,
                "row_index": i,
                "parquet_mtime": mtime,
            }
        )
    return rows


def list_parquet_mtimes(agentic_root: str) -> dict[str, float]:
    """Return exact millisecond-precision S3 LIST mtimes matching Hublot's indexed_files.mtime."""
    rdir = StoragePath(agentic_root) / "rollouts"
    return {str(p): mtime for p, _size, mtime in _list_parquet_versions(rdir)}


def discover_crawlshark_parquets(agentic_root: str) -> list[StoragePath]:
    """Find all rollout parquets for crawlshark/text-to-svg (filename match + latest manifest shards)."""
    root = StoragePath(agentic_root)
    rdir = root / "rollouts"
    all_parquets = [p for p in rdir.ls() if str(p).endswith(".parquet")]
    by_name = {p.name: p for p in all_parquets}

    selected: dict[str, StoragePath] = {}
    for p in all_parquets:
        if "crawlshark" in p.name.lower() or "text_to_svg" in p.name.lower() or "text-to-svg" in p.name.lower():
            selected[p.name] = p

    # Also check latest manifest.v*.parquet for any crawlshark shards whose filename didn't contain 'crawlshark'
    # (e.g., v66-graphics-* shards!).
    versioned: list[tuple[int, StoragePath]] = []
    for p in root.ls():
        m = re.match(r"^manifest\.v(\d+)\.parquet$", p.name)
        if m:
            versioned.append((int(m.group(1)), p))
    if versioned:
        versioned.sort(key=lambda x: x[0])
        latest_manifest = versioned[-1][1]
        logger.info("Scanning latest agentic manifest %s for crawlshark shards...", latest_manifest)
        with latest_manifest.open("rb") as f:
            tbl = pq.read_table(f, columns=["shard_id", "source"])
        sids = tbl.column("shard_id").to_pylist()
        srcs = tbl.column("source").to_pylist()
        for sid, src in zip(sids, srcs, strict=True):
            if src == SOURCE_NAME:
                fname = f"{sid}.parquet"
                if fname in by_name:
                    selected[fname] = by_name[fname]
                # Also catch split children (shard_id--s*.parquet)
                prefix = f"{sid}--s"
                for name, p in by_name.items():
                    if name.startswith(prefix):
                        selected[name] = p

    # Also catch any graphics shards (e.g. v66-graphics-*) just in case superseded shards exist
    for name, p in by_name.items():
        if "graphics" in name.lower():
            selected[name] = p

    return [selected[k] for k in sorted(selected)]


def build_overlay_records(regraded: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert regrade rows into exact Hublot agentic grade_overlay records."""
    records: list[dict[str, Any]] = []
    for r in regraded:
        if r["new_grade"] is None:
            continue
        records.append(
            {
                "source": r["source"],
                "teacher": r["teacher"],
                "shard_id": r["shard_id"],
                "pool_task_key": r["pool_task_key"],
                "task_id": r["task_id"],
                "canonical_grade": r["new_grade"],
                "canonical_outcome": r["new_outcome"],
                "canonical_error_class": r["new_error_class"],
                "superseded_grade": r["grade"],
                "superseded_outcome": r["outcome"],
                "current_base_grade": r["grade"],
                "current_base_outcome": r["outcome"],
                "current_stop_reason": r["stop_reason"],
                "current_completion_tokens": r["completion_tokens"],
                "match_status": "exact",
                "mode": "agentic",
                "current_parquet_path": r["parquet_path"],
                "current_row_index": int(r["row_index"]),
                "current_parquet_mtime": float(r["parquet_mtime"]),
            }
        )
    return records


def publish_merged_overlay(
    *,
    nonagentic_root: str,
    new_records: list[dict[str, Any]],
    overlay_release: str,
) -> dict[str, Any]:
    """Merge new crawlshark overlay records with existing current.json overlay without deleting other sources."""
    overlay_dir = StoragePath(nonagentic_root) / "grade_overlays"
    current_path = overlay_dir / "current.json"
    existing_records: list[dict[str, Any]] = []
    prev_release = None
    if current_path.exists():
        prev_pointer = json.loads(current_path.read_text())
        prev_release = prev_pointer["release"]
        prev_parquet = overlay_dir / prev_release / "grades.parquet"
        prev_table = pq.read_table(io.BytesIO(prev_parquet.read_bytes()))
        all_cols = (*GRADE_OVERLAY_COLUMNS, *GRADE_OVERLAY_ATTEMPT_COLUMNS)
        for row in prev_table.to_pylist():
            if row.get("source") == SOURCE_NAME:
                continue
            normalized = {col: row.get(col) for col in all_cols}
            if not normalized.get("mode"):
                normalized["mode"] = "chat"
            existing_records.append(normalized)
        logger.info(
            "Loaded %d existing non-crawlshark overlay rows from %s",
            len(existing_records),
            prev_release,
        )

    merged = existing_records + new_records
    schema = pa.schema(
        [
            ("source", pa.string()),
            ("teacher", pa.string()),
            ("shard_id", pa.string()),
            ("pool_task_key", pa.string()),
            ("task_id", pa.string()),
            ("canonical_grade", pa.float64()),
            ("canonical_outcome", pa.string()),
            ("canonical_error_class", pa.string()),
            ("superseded_grade", pa.float64()),
            ("superseded_outcome", pa.string()),
            ("current_base_grade", pa.float64()),
            ("current_base_outcome", pa.string()),
            ("current_stop_reason", pa.string()),
            ("current_completion_tokens", pa.int64()),
            ("match_status", pa.string()),
            ("mode", pa.string()),
            ("current_parquet_path", pa.string()),
            ("current_row_index", pa.int64()),
            ("current_parquet_mtime", pa.float64()),
        ]
    )
    table = pa.Table.from_pylist(merged, schema=schema)
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="zstd")
    payload = buf.getvalue()
    sha256 = hashlib.sha256(payload).hexdigest()

    dest_parquet = overlay_dir / overlay_release / "grades.parquet"
    dest_parquet.write_bytes(payload)
    pointer = {
        "release": overlay_release,
        "rows": len(merged),
        "sha256": sha256,
        "previous_release": prev_release,
        "updated_at": datetime.now(UTC).isoformat(),
        "crawlshark_grader_pr": GRADER_PR,
        "crawlshark_grader_commit": GRADER_COMMIT,
        "crawlshark_rows": len(new_records),
    }
    current_path.write_text(json.dumps(pointer, indent=2) + "\n")
    logger.info("Published merged overlay %s (%d total rows, %d crawlshark, sha256=%s)", overlay_release, len(merged), len(new_records), sha256)
    return pointer


def summarize_results(regraded: list[dict[str, Any]]) -> dict[str, Any]:
    by_teacher: dict[str, dict[str, Any]] = {}
    reasons = collections.Counter()
    answer_sources = collections.Counter()
    ungraded_reasons = collections.Counter()
    transitions = collections.Counter()
    pass_to_fail_breakdown = collections.Counter()

    for r in regraded:
        t = r["teacher"]
        tb = by_teacher.setdefault(
            t,
            {
                "rows": 0,
                "old_graded": 0,
                "old_pass": 0,
                "new_graded": 0,
                "new_pass": 0,
                "still_ungraded": 0,
            },
        )
        tb["rows"] += 1
        old_g = r["grade"]
        new_g = r["new_grade"]
        if old_g is not None:
            tb["old_graded"] += 1
            if old_g > 0:
                tb["old_pass"] += 1
        if new_g is not None:
            tb["new_graded"] += 1
            if new_g > 0:
                tb["new_pass"] += 1
        else:
            tb["still_ungraded"] += 1
            ungraded_reasons[f"{r['outcome']}|{r['error_class']}|{r['new_reason']}"] += 1

        old_lbl = "ungraded" if old_g is None else ("pass" if old_g > 0 else "fail")
        new_lbl = "ungraded" if new_g is None else ("pass" if new_g > 0 else "fail")
        transitions[f"{old_lbl}->{new_lbl}"] += 1
        if old_lbl == "pass" and new_lbl == "fail":
            pass_to_fail_breakdown[f"{r['new_reason']}|{r['answer_source']}"] += 1
        reasons[r["new_reason"]] += 1
        answer_sources[r["answer_source"]] += 1

    for tb in by_teacher.values():
        tb["old_pass_rate"] = round(tb["old_pass"] / tb["old_graded"], 4) if tb["old_graded"] else None
        tb["new_pass_rate"] = round(tb["new_pass"] / tb["new_graded"], 4) if tb["new_graded"] else None

    total_old_graded = sum(tb["old_graded"] for tb in by_teacher.values())
    total_old_pass = sum(tb["old_pass"] for tb in by_teacher.values())
    total_new_graded = sum(tb["new_graded"] for tb in by_teacher.values())
    total_new_pass = sum(tb["new_pass"] for tb in by_teacher.values())
    total_ungraded = sum(tb["still_ungraded"] for tb in by_teacher.values())

    # Collect 5 deterministic hand-check samples: 3 fail->pass flips, 2 new fails (different reasons).
    sorted_rows = sorted(regraded, key=lambda x: (x["pool_task_key"], x["teacher"], x["shard_id"]))
    samples: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for predicate, limit in (
        (lambda x: x["grade"] == 0.0 and x["new_grade"] == 1.0, 3),
        (lambda x: x["new_grade"] == 0.0 and x["new_reason"] == "text_in_drawing", 1),
        (lambda x: x["new_grade"] == 0.0 and x["new_reason"] in ("blank_drawing", "wrong_canvas", "does_not_render", "no_svg"), 2),
        (lambda x: x["grade"] is None and x["new_grade"] is not None, 1),
    ):
        picked = 0
        for r in sorted_rows:
            if picked >= limit:
                break
            if r["pool_task_key"] in seen_keys:
                continue
            if predicate(r):
                seen_keys.add(r["pool_task_key"])
                samples.append(
                    {
                        "pool_task_key": r["pool_task_key"],
                        "teacher": r["teacher"],
                        "shard_id": r["shard_id"],
                        "old_grade": r["grade"],
                        "old_outcome": r["outcome"],
                        "new_grade": r["new_grade"],
                        "new_reason": r["new_reason"],
                        "ink": r["ink"],
                        "forbid_text": r["forbid_text"],
                        "expected_canvas": r["expected_canvas"],
                        "answer_source": r["answer_source"],
                        "prompt": (r["prompt"] or "")[:400],
                        "svg_preview": (r["svg_preview"] or "")[:400],
                    }
                )
                picked += 1

    return {
        "source": SOURCE_NAME,
        "grader_pr": GRADER_PR,
        "grader_commit": GRADER_COMMIT,
        "total_rows": len(regraded),
        "old_graded": total_old_graded,
        "old_pass": total_old_pass,
        "old_pass_rate": round(total_old_pass / total_old_graded, 4) if total_old_graded else None,
        "new_graded": total_new_graded,
        "new_pass": total_new_pass,
        "new_pass_rate": round(total_new_pass / total_new_graded, 4) if total_new_graded else None,
        "still_ungraded": total_ungraded,
        "ungraded_reasons": dict(ungraded_reasons),
        "transitions": dict(transitions),
        "pass_to_fail_breakdown": dict(pass_to_fail_breakdown),
        "new_reason_counts": dict(reasons),
        "answer_sources": dict(answer_sources),
        "by_teacher": dict(sorted(by_teacher.items())),
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agentic-root", default=DEFAULT_AGENTIC_ROOT)
    parser.add_argument("--nonagentic-root", default=DEFAULT_NONAGENTIC_ROOT)
    parser.add_argument("--release", default=DEFAULT_RELEASE)
    parser.add_argument("--workers", type=int, default=max(1, min(16, os.cpu_count() or 8)))
    parser.add_argument("--publish-overlay", action="store_true", help="Merge regrade rows into grade_overlays/current.json")
    parser.add_argument("--max-pass-to-fail", type=int, default=50, help="Guardrail: refuse to publish overlay if pass->fail exceeds this count")
    parser.add_argument("--overlay-release", default=None, help="Release name under grade_overlays/ (defaults to timestamped release)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    started = time.monotonic()

    install_rasterizer()
    configure_coreweave_s3()

    parquets = discover_crawlshark_parquets(args.agentic_root)
    parquet_mtimes = list_parquet_mtimes(args.agentic_root)
    logger.info("Discovered %d candidate parquets under %s", len(parquets), args.agentic_root)

    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = {
            pool.submit(_read_crawlshark_parquet, p, mtime=parquet_mtimes.get(str(p))): p
            for p in parquets
        }
        for fut in as_completed(futs):
            p = futs[fut]
            rows = fut.result()
            if rows:
                all_rows.extend(rows)
    logger.info("Loaded %d crawlshark/text-to-svg rollout rows in %.1fs", len(all_rows), time.monotonic() - started)

    batch_size = max(1, (len(all_rows) + args.workers * 4 - 1) // (args.workers * 4))
    batches = [all_rows[i : i + batch_size] for i in range(0, len(all_rows), batch_size)]

    regraded: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_grade_batch, b) for b in batches]
        done_batches = 0
        for fut in as_completed(futs):
            regraded.extend(fut.result())
            done_batches += 1
            if done_batches % 8 == 0 or done_batches == len(batches):
                logger.info("Graded %d/%d batches (%d rows, %.1fs)", done_batches, len(batches), len(regraded), time.monotonic() - started)

    summary = summarize_results(regraded)
    summary["wall_seconds"] = round(time.monotonic() - started, 2)
    summary["completed_at"] = datetime.now(UTC).isoformat()

    out_dir = StoragePath(args.agentic_root) / "regrades" / args.release
    audit_rows = [
        {
            "source": r["source"],
            "teacher": r["teacher"],
            "shard_id": r["shard_id"],
            "pool_task_key": r["pool_task_key"],
            "task_id": r["task_id"],
            "parquet_path": r["parquet_path"],
            "row_index": int(r["row_index"]),
            "parquet_mtime": float(r["parquet_mtime"]),
            "stop_reason": r["stop_reason"],
            "completion_tokens": r["completion_tokens"],
            "turns": r["turns"],
            "old_grade": r["grade"],
            "old_outcome": r["outcome"],
            "old_error_class": r["error_class"],
            "new_grade": r["new_grade"],
            "new_outcome": r["new_outcome"],
            "new_error_class": r["new_error_class"],
            "new_reason": r["new_reason"],
            "new_detail_json": r["new_detail_json"],
            "ink": r["ink"],
            "forbid_text": bool(r["forbid_text"]),
            "expected_canvas": r["expected_canvas"],
            "answer_source": r["answer_source"],
            "grader_pr": GRADER_PR,
            "grader_commit": GRADER_COMMIT,
        }
        for r in regraded
    ]
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(audit_rows), buf, compression="zstd")
    audit_path = out_dir / "regrade_results.parquet"
    audit_path.write_bytes(buf.getvalue())

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("Wrote immutable regrade audit to %s and %s", audit_path, summary_path)

    if args.publish_overlay:
        p2f_count = int(summary["transitions"].get("pass->fail", 0))
        if p2f_count > args.max_pass_to_fail:
            raise RuntimeError(
                f"Refusing to publish overlay: pass->fail={p2f_count} exceeds guardrail {args.max_pass_to_fail} "
                f"(breakdown={summary['pass_to_fail_breakdown']})"
            )
        overlay_rel = args.overlay_release or f"atlas-crawlshark-13953-{datetime.now(UTC).strftime('%Y%m%d-%H%M')}"
        overlay_records = build_overlay_records(regraded)
        pointer = publish_merged_overlay(
            nonagentic_root=args.nonagentic_root,
            new_records=overlay_records,
            overlay_release=overlay_rel,
        )
        summary["published_overlay"] = pointer
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    print("REGRADE_SUMMARY " + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
