# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run each released row's own shipped grader over its reference and over adversarial answers.

The job installs exactly the packages the task's environment Dockerfile installs, so a nonzero exit
here is the runtime's ``Grader command failed: exited, exit=1``. Every answer must come back with
exit 0 and a numeric reward, and the row's own reference must score ``1.0``.
"""

import argparse
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from experiments.post_training.task_curation.datasets import seed155_latex_figure as repaired
from experiments.post_training.task_curation.scripts.repair_datikz_toolchain import install_environment
from experiments.post_training.task_curation.scripts.repair_release_common import hugging_face_token

CASE_TIMEOUT = 400
CHILD_ENV_NAMES = ("PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR")
"""The parent variables a row's shipped grader inherits.

The grader source comes from the row, so it runs with an allowlisted environment instead of this
process's own: the Hugging Face token this verifier downloads with must never reach row-provided code.
"""

MINIMAL_VALID = "\\begin{tikzpicture}\n\\draw[black, thin] (0,0) rectangle (2,1);\n\\end{tikzpicture}"
BARE_FIGURES = {
    "bare_tikzcd": "\\begin{tikzcd}\n0 \\arrow[r] & J \\arrow[r] & A\n\\end{tikzcd}",
    "bare_circuitikz": (
        "\\begin{circuitikz}\n\\draw (0,0) to[V, l=$E$] (0,3);\n\\draw (0,3) to[R, l=$R$] (3,3);\n\\end{circuitikz}"
    ),
    "bare_axis": (
        "\\begin{tikzpicture}\n\\begin{axis}[width=6cm]\n\\addplot coordinates {(0,0) (1,1) (2,0)};\n"
        "\\end{axis}\n\\end{tikzpicture}"
    ),
}
ADVERSARIAL = {
    "empty": "",
    "prose": "Here is the diagram. I drew a rectangle with two arrows pointing up from its top edge.",
    "truncated_tikz": "\\begin{tikzpicture}\n\\draw (0,0) rectangle (4,1.5);\n\\draw[-{Stealth",
    "invalid_tikz": (
        "\\begin{tikzpicture}\n\\draw[black, thin] (0,0) rectangle (4,1.5);\n\\draw (1,1.5) -- ;\n\\end{tikzpicture}"
    ),
    "multi_page": (
        "\\documentclass{article}\n\\usepackage{tikz}\n\\begin{document}\n"
        "\\begin{tikzpicture}\\draw (0,0) -- (1,1);\\end{tikzpicture}\n\\newpage\nPage two.\n\\end{document}"
    ),
    "reads_stdin": "\\documentclass{article}\n\\begin{document}\n\\read0 to\\answer \\answer\n\\end{document}",
}
HANGING = (
    "\\documentclass{standalone}\n\\begin{document}\n\\count255=0\n"
    "\\loop\\advance\\count255 by 1\\ifnum\\count255<2000000000 \\repeat\n\\end{document}"
)


def sample_rows(repo: str, revision: str, limit: int, token: str) -> list[dict[str, Any]]:
    path = hf_hub_download(repo_id=repo, filename="tasks.parquet", revision=revision, repo_type="dataset", token=token)
    batch = next(pq.ParquetFile(path).iter_batches(batch_size=limit, columns=["task_id", "task_spec"]))
    return [json.loads(spec) for spec in batch.column("task_spec").to_pylist()]


def reference_of(spec: dict[str, Any]) -> str:
    return json.loads(spec["grader"]["env"]["VERIFY_TASK_CONFIG"]).get("reference") or ""


def child_environment(grader_env: dict[str, str], config: dict[str, Any]) -> dict[str, str]:
    """The grader's declared environment over an allowlist of parent variables."""
    return {
        **{name: os.environ[name] for name in CHILD_ENV_NAMES if name in os.environ},
        **grader_env,
        "VERIFY_TASK_CONFIG": json.dumps(config),
    }


def run_grader(spec: dict[str, Any], answer: str) -> dict[str, Any]:
    """Run the row's shipped grader over one answer, exactly as the runtime invokes it."""
    grader = spec["grader"]
    with tempfile.TemporaryDirectory(prefix="datikz-verify-") as scratch:
        directory = Path(scratch)
        answer_path = directory / "answer.txt"
        answer_path.write_text(answer)
        config = json.loads(grader["env"]["VERIFY_TASK_CONFIG"])
        config["answer_path"] = str(answer_path)
        env = child_environment(grader["env"], config)
        try:
            completed = subprocess.run(
                list(grader["argv"]),
                cwd=directory,
                env=env,
                capture_output=True,
                text=True,
                timeout=CASE_TIMEOUT,
                stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired:
            return {"exit": None, "timed_out": True, "reward": None, "reason": "case_timeout"}
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    reason: str | None = None
    reward: float | None = None
    if len(lines) >= 2:
        try:
            reason = json.loads(lines[-2]).get("reason")
            reward = float(lines[-1])
        except (ValueError, TypeError):
            reason = None
    return {
        "exit": completed.returncode,
        "timed_out": False,
        "reward": reward,
        "reason": reason if completed.returncode == 0 else completed.stderr[-300:],
    }


def case_answers(spec: dict[str, Any]) -> dict[str, str]:
    return {"reference": reference_of(spec), "minimal_valid": MINIMAL_VALID, **BARE_FIGURES, **ADVERSARIAL}


def preamble_check() -> None:
    """Compile one bare answer per figure family through the repaired grader in this workspace."""
    with tempfile.TemporaryDirectory(prefix="datikz-preamble-") as scratch:
        for name, body in {"minimal_valid": MINIMAL_VALID, **BARE_FIGURES}.items():
            directory = Path(scratch)
            raster = repaired.compile_to_png(repaired.document(body, repaired.FIGURE), directory, name)
            log = directory / name / "answer.log"
            error = None
            if raster is None and log.is_file():
                error = next(
                    (line for line in log.read_text(errors="replace").splitlines() if line.startswith("!")), None
                )
            print(
                json.dumps({"event": "preamble", "case": name, "compiles": raster is not None, "error": error}),
                flush=True,
            )


def verify(args: argparse.Namespace, token: str) -> None:
    versions = install_environment()
    print(json.dumps({"event": "environment", "versions": versions}), flush=True)
    if args.preamble_check:
        preamble_check()
    if args.rows == 0:
        return
    sampled = sample_rows(args.repo, args.revision, args.rows, token)
    work = [(case, spec) for spec in sampled for case in case_answers(spec)]
    work += [("hanging_loop", spec) for spec in sampled[: args.hanging_rows]]
    crashes = 0
    scores = {"reference_positive": 0, "reference_total": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            (
                case,
                spec,
                pool.submit(run_grader, spec, (HANGING if case == "hanging_loop" else case_answers(spec)[case])),
            )
            for case, spec in work
        ]
        for case, spec, future in futures:
            outcome = future.result()
            # A grader that exits nonzero, or that exits zero without a numeric reward, is a failure.
            failed = outcome["exit"] != 0 or outcome["reward"] is None
            crashes += failed
            if case == "reference":
                scores["reference_total"] += 1
                scores["reference_positive"] += (outcome["reward"] or 0.0) > 0.0
            print(
                json.dumps({"event": "case", "case": case, "task_id": spec["id"], "failed": failed, **outcome}),
                flush=True,
            )
    print(json.dumps({"event": "summary", "cases": len(work), "crashes": crashes, **scores}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="")
    parser.add_argument("--revision", default="")
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--hanging-rows", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--preamble-check", action="store_true")
    args = parser.parse_args()
    verify(args, hugging_face_token())


if __name__ == "__main__":
    main()
