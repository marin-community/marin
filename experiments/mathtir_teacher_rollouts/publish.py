# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish one release of the math_tir teacher rollouts as a private dataset, with its card.

The parquet is assembled in the cluster; this runs on the host that holds the Hugging Face write token,
and it never prints the token.
"""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

CARD = """\
# math_tir teacher rollouts

Teacher rollouts on every task of one released math_tir corpus, kept without rejection sampling: each
rollout is stored with the grade it earned.

## Source

- Release: `{source_repo}` @ `{source_revision}` (1,401 tasks)
- Each row of the release carries a TaskCompendium spec: a Python Jupyter session on a task machine
  (`nemotron-agent:ns_tools_simple_agent`, one `stateful_python_code_exec` tool with a 10 s per-call
  limit), a boxed-answer instruction, and a verifyit math grader.

## Teacher

- Model: `{model}` (revision `{model_revision}`), served by vLLM from the Marin model catalog with
  tensor parallelism 8 on H100s, `max_model_len` {context_window}.
- Chat completions with the server's reasoning and tool parsers; thinking enabled at effort max.

## Sampling

- {attempts_per_task} attempts per task, one fresh task machine per attempt, seeds derived from the task
  and attempt index (recorded per row).
- temperature {temperature}, top_p {top_p}, no output cap below the served window, no turn limit and no
  wall-clock deadline; an attempt ends on the model's own stop, the served context, or a tool-call limit.

## Counts

- Tasks: {tasks}; attempts: {attempts} ({graded} graded)
- Solve rate over attempts: {solve_rate:.3f}; solve@{attempts_per_task} over tasks: {solve_at_8:.3f}
- Attempts with tool calls: {attempts_with_tool_calls}; mean tool calls per attempt: {tool_calls_per_attempt:.2f}
- Length stops: {length_stops}; completion tokens: {completion_tokens}; prompt tokens: {prompt_tokens}
- Tasks no attempt solved: {unsolved}; they are kept in the data, and listed in the campaign report.

## Fields

`messages` (the conversation the grader read, with reasoning and tool calls), `conversations` (every
conversation of the attempt with per-turn usage and stop reason), `tool_definitions`, `grade_status`,
`grade_reward`, `stop_reason`, `turns`, `tool_calls`, `prompt_tokens`, `completion_tokens`, `sampling`,
`server`, `metrics`, `failure`, `task_id`, `task_sha256`, `attempt`, `started_at`, `duration_seconds`,
`commit`.

## Provenance

- Producer: `experiments/mathtir_teacher_rollouts` at commit `{commit}`
- Jobs: {jobs}
- Region: data stored and assembled in the cw-rno2a bucket; this copy is the release artifact.
"""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def card(report: dict[str, Any], source: dict[str, str]) -> str:
    return CARD.format(
        source_repo=source["repo"],
        source_revision=source["revision"],
        model=report["models"][0] if report["models"] else "",
        model_revision=source["model_revision"],
        context_window=source["context_window"],
        attempts_per_task=source["attempts_per_task"],
        temperature=source["temperature"],
        top_p=source["top_p"],
        jobs=", ".join(report["jobs"]),
        commit=", ".join(report["commits"]),
        **{
            key: report[key]
            for key in (
                "tasks",
                "attempts",
                "graded_attempts",
                "solve_rate",
                "solve_at_8",
                "attempts_with_tool_calls",
                "tool_calls_per_attempt",
                "length_stops",
                "completion_tokens",
                "prompt_tokens",
                "unsolved_tasks",
            )
        },
        unsolved=len(report["unsolved_tasks"]),
    )


def publish(parquet: Path, report: dict[str, Any], source: dict[str, str], repo: str) -> str:
    """Upload the parquet and its card to a private dataset, verify the bytes, and return the revision."""
    token = os.environ.get("HF_WRITE_TOKEN")
    if not token:
        raise SystemExit("HF_WRITE_TOKEN is not set")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo, repo_type="dataset", private=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mathtir-publish-") as directory:
        staging = Path(directory)
        shutil.copyfile(parquet, staging / "rollouts.parquet")
        (staging / "README.md").write_text(card(report, source))
        api.upload_folder(
            repo_id=repo,
            repo_type="dataset",
            folder_path=str(staging),
            commit_message="math_tir teacher rollouts release",
        )
        revision = api.dataset_info(repo, token=token).sha
        local = file_sha256(parquet)
        fetched = hf_hub_download(repo, "rollouts.parquet", repo_type="dataset", revision=revision, token=token)
        remote = file_sha256(Path(fetched))
        if local != remote:
            raise RuntimeError(f"read-back differs: local {local}, remote {remote}")
    return revision


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--repo", default="open-athena/mathtir-teacher-rollouts-20261217")
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    source = {
        "repo": "open-athena/nemotron-ultra-rlvr1-math-tir-qc-20261215-v4",
        "revision": "285b929a0b84c38bb227d3b0707fde1798cf7fe6",
        "model_revision": "08c8657f02291e11b6f6b63e0e16014f8e748518",
        "context_window": 262_144,
        "attempts_per_task": 8,
        "temperature": 1.0,
        "top_p": 1.0,
    }
    revision = publish(args.parquet, report, source, args.repo)
    print(f"published {args.repo} @ {revision}")


if __name__ == "__main__":
    main()
