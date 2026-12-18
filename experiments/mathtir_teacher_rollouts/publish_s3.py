# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish the campaign's release as a private dataset from inside the region.

The release objects are read in region and uploaded without passing through a laptop. The Hugging Face
token comes from the job's own secret mount; this module never prints it.
"""

import argparse
import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import HfApi
from rigging.filesystem.storage_path import StoragePath

from experiments.mathtir_teacher_rollouts import common

logger = logging.getLogger(__name__)

REPO = "open-athena/mathtir-teacher-rollouts-20261217"
SOURCE_REPO = "open-athena/nemotron-ultra-rlvr1-math-tir-qc-20261215-v4"
SOURCE_REVISION = "285b929a0b84c38bb227d3b0707fde1798cf7fe6"
MODEL_REVISION = "08c8657f02291e11b6f6b63e0e16014f8e748518"
COPY_BLOCK = 8 << 20
RELEASE_FILES = {
    "rollouts.parquet": "rollouts.parquet",
    "chat/rollouts.parquet": "chat-rollouts.parquet",
    "unsolved-tasks.csv": "unsolved-tasks.csv",
    "report.json": "report.json",
}
CARD = """\
# math_tir teacher rollouts (2026-12-17)

{attempts:,} teacher rollouts on the {tasks:,} tasks of one released math_tir corpus. Every attempt is kept
with the grade it earned; nothing was rejected or filtered.

## Source corpus

- `{source_repo}` @ `{source_revision}`: {tasks:,} tasks, released under CC-BY-4.0.
- Each task carries a boxed-answer instruction, one stateful Python tool (`stateful_python_code_exec`,
  10 s per call) on a task machine, and a verifyit math grader.

## Teacher and harness

- Model `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `{model_revision}`, served with vLLM (tensor parallelism 8
  on eight H100s per replica, 262,144-token window) and reached through chat completions with the server's
  reasoning and tool parsers.
- Marin's RolloutEngine with the shell harness and the `nemotron-agent:ns_tools_simple_agent` provider:
  one persistent Jupyter session per attempt on a fresh task machine, tools and observations in the chat.
- {attempts_per_task} attempts per task, temperature {temperature}, top_p {top_p}, thinking on at effort
  max, no turn limit and no wall-clock deadline, the tool's own 10 s limit, one seed per attempt.

## Files

- `rollouts.parquet`: one row per attempt ({attempts:,}) with every conversation, thinking, tool call and
  observation, the grade and grader status, sampling settings, server, timings and provenance.
- `chat-rollouts.parquet`: the same rollouts as Harmony chat documents ({chat_rows:,}; one attempt has an
  empty assistant turn that cannot be rendered).
- `unsolved-tasks.csv`: the {unsolved:,} tasks no attempt solved, kept in the data.
- `report.json`: the campaign counts, including every unsolved task with its stop reasons.

## Counts

| Metric | Value |
| --- | ---: |
| Tasks | {tasks:,} |
| Attempts | {attempts:,} |
| Attempts with a grade | {graded_attempts:,} |
| Solved attempts | {solves:,} ({solve_rate:.1%} of attempts) |
| Tasks solved at least once (solve@{attempts_per_task}) | {tasks_solved:,} ({solve_at_8:.1%}) |
| Tasks solved by 0 attempts | {unsolved:,} |
| Mean solves per task | {mean_solves:.2f} |
| Attempts that used the tool | {attempts_with_tool_calls:,} |
| Tool calls | {tool_calls_total:,} ({tool_calls_per_attempt:.2f} per attempt) |
| Model turns per attempt | {turns_per_attempt:.2f} |
| Median attempt duration | {median_seconds:.0f} s |
| Completion tokens | {completion_tokens:,} |
| Prompt tokens | {prompt_tokens:,} |

Solves per task: {solve_table}.

## Length stops

{attempts_ending_on_length:,} attempts ({length_share:.1%}) ended at the {token_budget:,}-token budget on the
262,144-token window while still working: they are the honest long attempts, not loops, and ten were read to
confirm it. They are kept and marked with `ended_on_length` and `has_length_turn`, and their
`grade_status` is `submission_failure` because the last turn was still a tool call, so a training mix can
drop them.

## License

The task text is CC-BY-4.0 from the source release; these rollouts are released under CC-BY-4.0.
"""


def card(report: dict[str, Any], chat_rows: int) -> str:
    solves = report["tasks_per_solve_count"]
    length_share = report["attempts_ending_on_length"] / report["attempts"]
    return CARD.format(
        source_repo=SOURCE_REPO,
        source_revision=SOURCE_REVISION,
        model_revision=MODEL_REVISION,
        attempts_per_task=common.ATTEMPTS_PER_TASK,
        temperature=common.TEMPERATURE,
        top_p=common.TOP_P,
        token_budget=common.MAX_TOTAL_TOKENS,
        chat_rows=chat_rows,
        tasks_solved=report["tasks_solved"],
        mean_solves=report["mean_solves_per_task"],
        median_seconds=report["median_attempt_seconds"],
        length_share=length_share,
        solve_table=", ".join(f"{count}: {total}" for count, total in solves.items()),
        unsolved=report["tasks_with_zero_solves"],
        **{
            key: report[key]
            for key in (
                "tasks",
                "attempts",
                "graded_attempts",
                "solves",
                "solve_rate",
                "solve_at_8",
                "attempts_with_tool_calls",
                "tool_calls_total",
                "tool_calls_per_attempt",
                "turns_per_attempt",
                "attempts_ending_on_length",
                "completion_tokens",
                "prompt_tokens",
            )
        },
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(COPY_BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def stage(output: str, staging: Path) -> dict[str, int]:
    """Copy the release objects into the staging folder and report their sizes."""
    sizes: dict[str, int] = {}
    for source, name in RELEASE_FILES.items():
        target = staging / name
        with StoragePath(f"{output.rstrip('/')}/{source}").open("rb") as handle, target.open("wb") as sink:
            while block := handle.read(COPY_BLOCK):
                sink.write(block)
        sizes[name] = target.stat().st_size
    return sizes


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[publish] %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=common.OUTPUT)
    parser.add_argument("--repo", default=REPO)
    args = parser.parse_args()
    if not os.environ.get("HF_TOKEN_PATH") and not os.environ.get("HF_TOKEN"):
        raise SystemExit("no Hugging Face token in the job environment")
    with tempfile.TemporaryDirectory(prefix="mathtir-publish-") as directory:
        staging = Path(directory)
        sizes = stage(args.output, staging)
        report = json.loads((staging / "report.json").read_text())
        chat_rows = pq.ParquetFile(staging / "chat-rollouts.parquet").metadata.num_rows
        (staging / "README.md").write_text(card(report, chat_rows))
        logger.info("staged %s", json.dumps(sizes, sort_keys=True))
        api = HfApi()
        api.create_repo(repo_id=args.repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(
            repo_id=args.repo,
            repo_type="dataset",
            folder_path=str(staging),
            commit_message="math_tir teacher rollouts release",
        )
        revision = api.dataset_info(args.repo).sha
        names = [*sizes, "README.md"]
        remote = {
            info.path: info for info in api.get_paths_info(args.repo, names, repo_type="dataset", revision=revision)
        }
        for name in names:
            local = staging / name
            info = remote.get(name)
            if info is None or info.size != local.stat().st_size:
                raise RuntimeError(f"{name} uploaded as {info}, not {local.stat().st_size} bytes")
            if info.lfs is not None and info.lfs.sha256 != file_sha256(local):
                raise RuntimeError(f"{name} uploaded with another sha256")
    logger.info("published %s @ %s", args.repo, revision)
    print(f"PUBLISHED {args.repo} {revision}", flush=True)


if __name__ == "__main__":
    main()
