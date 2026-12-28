# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rerun the shipped #155 SVG graders on the frozen sample, in region.

For every frozen row this job writes the agent's captured answer to the answer path the task ships, then
runs the task's own grader (`python3 -c <shipped source>`, its shipped `VERIFY_TASK_CONFIG`, cwd and
timeout) and records the verdict and detail. It also runs three controls per row: the reference drawing
as the answer (the oracle a correct drawing must pass), a translated and a recolored copy of the
reference (how much geometric and color drift the metric tolerates), and another task's reference as a
wrong drawing. `rsvg-convert` is installed here so the rasterizer matches the task image.
"""

import collections
import gzip
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

import fsspec
from rigging.filesystem.s3_compat import configure_coreweave_s3

SAMPLES = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/audit-text-to-svg/20261228/samples.jsonl"
RESULTS = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/audit-text-to-svg/20261228/grades.jsonl"
WORKSPACE = Path("/workspace")
TESTS = Path("/tests")
ANSWER = WORKSPACE / "drawing.svg"
REFERENCE = TESTS / "reference.svg.gz"
DETAIL = re.compile(r'\{.*?"reason".*?\}')
SCORE_LINE = re.compile(r"^(-?\d+(?:\.\d+)?)$")
TRANSLATE = "translate(9.6 7.2)"
RECOLOR = "#7a2f8f"


def install_rasterizer() -> None:
    if subprocess.run(["sh", "-c", "command -v rsvg-convert"], capture_output=True).returncode == 0:
        return
    subprocess.run(["apt-get", "update"], check=True, capture_output=True)
    subprocess.run(
        ["apt-get", "install", "-y", "--no-install-recommends", "librsvg2-bin"], check=True, capture_output=True
    )


def wrap(svg: str, transform: str) -> str:
    """Apply one transform to a whole drawing by wrapping its body."""
    opening = svg.find(">", svg.lower().find("<svg"))
    closing = svg.lower().rfind("</svg>")
    if opening < 0 or closing < 0:
        return svg
    return f'{svg[: opening + 1]}<g transform="{transform}">{svg[opening + 1 : closing]}</g>{svg[closing:]}'


def recolor(svg: str) -> str:
    return re.sub(r'(fill|stroke)="(#[0-9a-fA-F]{3,8}|[a-zA-Z]+)"', rf'\1="{RECOLOR}"', svg)


def run_grader(record: dict, answer_text: str, reference_svg: str | None) -> dict:
    spec = record.get("spec") or {}
    grader = spec.get("grader") or {}
    argv = grader.get("argv") or []
    if grader.get("kind") != "script" or len(argv) < 3:
        return {"replayed": False, "reason": f"grader kind {grader.get('kind')!r} has no script argv"}
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    TESTS.mkdir(parents=True, exist_ok=True)
    ANSWER.write_text(answer_text)
    if reference_svg is not None:
        REFERENCE.write_bytes(gzip.compress(reference_svg.encode(), mtime=0))
    elif REFERENCE.exists():
        REFERENCE.unlink()
    environment = {**os.environ, **{key: str(value) for key, value in (grader.get("env") or {}).items()}}
    try:
        result = subprocess.run(
            list(argv),
            cwd=grader.get("cwd") or "/workspace",
            env=environment,
            capture_output=True,
            text=True,
            timeout=float(grader.get("timeout") or 1800.0),
        )
    except subprocess.TimeoutExpired:
        return {"replayed": True, "timed_out": True, "reason": "timeout"}
    stdout, stderr = result.stdout[-4000:], result.stderr[-2000:]
    detail = None
    reward = None
    for line in stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("{"):
            try:
                detail = json.loads(stripped)
            except ValueError:
                continue
        score = SCORE_LINE.match(stripped)
        if score:
            reward = float(score.group(1))
    return {
        "replayed": True,
        "exit_code": result.returncode,
        "reward": reward,
        "reason": (detail or {}).get("reason"),
        "detail": detail,
        "stdout": stdout,
        "stderr": stderr,
        "answer_bytes": len(answer_text),
    }


def pick_answer(record: dict) -> dict | None:
    """The most complete SVG the agent wrote, ignoring the TaskSpec's own grader text."""
    candidates = [
        candidate
        for candidate in record.get("answer_candidates") or []
        if "rsvg-convert" not in candidate["text"]
        and "grader" not in candidate["where"]
        and "argv" not in candidate["where"]
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda candidate: candidate["length"])


def main() -> None:
    install_rasterizer()
    configure_coreweave_s3()
    filesystem = fsspec.filesystem("s3")
    with filesystem.open(SAMPLES.removeprefix("s3://"), "rb") as handle:
        records = [json.loads(line) for line in handle.read().decode().splitlines() if line.strip()]
    print(f"rows={len(records)}", flush=True)
    references = {
        record["task_id"]: (record.get("spec") or {}).get("reference_svg")
        for record in records
        if record["source"] == "crawlshark_text_to_svg" and (record.get("spec") or {}).get("reference_svg")
    }
    results = []
    for record in records:
        spec = record.get("spec") or {}
        reference = spec.get("reference_svg")
        answer = pick_answer(record)
        entry = {
            "index": record["index"],
            "task_id": record["task_id"],
            "source": record.get("source") or record["task_id"].split(":", 1)[0],
            "teacher": record["teacher"],
            "recorded_score": record["score"],
            "recorded_pass": record["pass"],
            "recorded_graded": record.get("graded", record["score"] is not None),
            "recorded_grading": record["grading"],
            "stop_reason": record["stop_reason"],
            "outcome": record["outcome"],
            "prompt": (spec.get("prompt") or "")[:400],
            "prompt_chars": len(spec.get("prompt") or ""),
            "grader_env": (spec.get("grader") or {}).get("env"),
            "grader_source_chars": len(((spec.get("grader") or {}).get("argv") or ["", "", ""])[2] or ""),
            "reference_chars": len(reference or ""),
            "answer_source": (
                None
                if answer is None
                else {"where": answer["where"], "blob": answer["blob"], "length": answer["length"]}
            ),
            "output": (record.get("output") or "")[:600],
            "has_answer": answer is not None,
        }
        if answer is not None:
            replay = run_grader(record, answer["text"], reference)
            entry["replay"] = replay
        if record["source"] == "crawlshark_text_to_svg" and reference:
            entry["oracle"] = run_grader(record, reference, reference)
            if record["index"] % 5 == 0:
                entry["translated"] = run_grader(record, wrap(reference, TRANSLATE), reference)
                entry["recolored"] = run_grader(record, recolor(reference), reference)
                other = next(
                    (value for key, value in references.items() if key != record["task_id"]),
                    None,
                )
                if other:
                    entry["wrong_drawing"] = run_grader(record, other, reference)
            ANSWER.unlink(missing_ok=True)
        results.append(entry)
        print(
            "ROW "
            + json.dumps(
                {
                    "index": entry["index"],
                    "teacher": entry["teacher"],
                    "recorded": entry["recorded_score"],
                    "reason": (entry.get("replay") or {}).get("reason"),
                    "reward": (entry.get("replay") or {}).get("reward"),
                    "similarity": ((entry.get("replay") or {}).get("detail") or {}).get("similarity"),
                    "oracle": ((entry.get("oracle") or {}).get("detail") or {}).get("similarity"),
                    "answer": entry["answer_source"],
                }
            ),
            flush=True,
        )
    with filesystem.open(RESULTS.removeprefix("s3://"), "wb") as handle:
        handle.write(("\n".join(json.dumps(result) for result in results) + "\n").encode())
    print_report(results)


def print_report(results: list[dict]) -> None:
    crawlshark = [entry for entry in results if entry["source"] == "crawlshark_text_to_svg"]
    reasons = collections.Counter(
        (entry.get("replay") or {}).get("reason") or ("no_answer" if not entry["has_answer"] else "no_reason")
        for entry in crawlshark
    )
    replay_reason = collections.Counter((entry.get("replay") or {}).get("reason") or "none" for entry in crawlshark)
    oracle = [entry for entry in crawlshark if entry.get("oracle", {}).get("reward") is not None]
    oracle_reasons = collections.Counter(entry["oracle"].get("reason") for entry in oracle)
    similarities = [
        (entry.get("replay") or {}).get("detail", {}).get("similarity")
        for entry in crawlshark
        if ((entry.get("replay") or {}).get("detail") or {}).get("similarity") is not None
    ]
    failures = [
        (entry.get("replay") or {}).get("detail", {}).get("similarity")
        for entry in crawlshark
        if not entry["recorded_pass"] and ((entry.get("replay") or {}).get("detail") or {}).get("similarity") is not None
    ]
    passes = [
        (entry.get("replay") or {}).get("detail", {}).get("similarity")
        for entry in crawlshark
        if entry["recorded_pass"] and ((entry.get("replay") or {}).get("detail") or {}).get("similarity") is not None
    ]
    perturbed = {
        name: [
            entry[name].get("detail", {}).get("similarity")
            for entry in crawlshark
            if entry.get(name, {}).get("detail", {}).get("similarity") is not None
        ]
        for name in ("oracle", "translated", "recolored", "wrong_drawing")
    }
    agreement = [
        entry
        for entry in crawlshark
        if entry.get("replay", {}).get("reward") is not None
        and (entry["replay"]["reward"] == 1.0) == bool(entry["recorded_pass"])
    ]
    summary = {
        "rows": len(results),
        "crawlshark_rows": len(crawlshark),
        "recorded_pass": sum(1 for entry in crawlshark if entry["recorded_pass"]),
        "reason_counts": dict(reasons),
        "oracle_rows": len(oracle),
        "oracle_passes": sum(1 for entry in oracle if entry["oracle"]["reward"] == 1.0),
        "oracle_reasons": {str(key): value for key, value in oracle_reasons.items()},
        "replay_agreement": len(agreement),
        "similarity_failures": {
            "n": len(failures),
            "median": statistics.median(failures) if failures else None,
            "p90": statistics.quantiles(failures, n=10)[-1] if len(failures) >= 10 else None,
            "max": max(failures) if failures else None,
        },
        "similarity_passes": {
            "n": len(passes),
            "median": statistics.median(passes) if passes else None,
            "min": min(passes) if passes else None,
        },
        "perturbation_medians": {
            name: statistics.median(values) if values else None for name, values in perturbed.items()
        },
    }
    print("GRADE_SUMMARY " + json.dumps(summary, indent=1))
    print(f"WROTE {RESULTS}")


if __name__ == "__main__":
    sys.exit(main())
