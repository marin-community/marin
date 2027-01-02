# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit released Praha TikZ references through the repaired grader inside its own toolchain.

For every audited row this compiles the row's own reference twice: through the released grader's
logic, which discards an authored preamble and re-wraps the body in a fixed one, and through the
repaired logic, which compiles an authored document as written. A row whose reference fails under
the released logic is a row whose candidate, if it compiles, crashed the released grader.
"""

import argparse
import json
import multiprocessing
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.datasets import seed155_latex_figure as repaired
from experiments.post_training.task_curation.scripts.repair_datikz_toolchain import (
    BASE_REPO,
    BASE_REVISION,
    install_environment,
)
from experiments.post_training.task_curation.scripts.repair_release_common import hugging_face_token

DOCUMENT_BODY = re.compile(r"\\begin\{document\}(.*?)\\end\{document\}", re.DOTALL)
BATCH_ROWS = 2000


def released_document(body: str, form: str) -> str:
    """The released grader's document: an authored body loses its preamble and gets the fixed one."""
    if repaired.DOCUMENT_CLASS.search(body):
        found = DOCUMENT_BODY.search(body)
        if found is not None:
            body = found.group(1).strip()
        else:
            body = "\n".join(
                line for line in body.splitlines() if not line.strip().startswith("\\documentclass")
            ).strip()
    if form == repaired.FIGURE:
        return f"{repaired.PREAMBLE}\\begin{{document}}\n{body}\n\\end{{document}}\n"
    return f"{repaired.PREAMBLE}\\begin{{document}}\n\\[{body}\\]\n\\end{{document}}\n"


def audit_row(payload: tuple[str, str]) -> dict[str, Any]:
    """Compile one row's reference under both the released and the repaired document logic."""
    task_id, task_spec = payload
    spec = json.loads(task_spec)
    config = json.loads(spec["grader"]["env"]["VERIFY_TASK_CONFIG"])
    reference = str(config.get("reference") or "")
    form = config.get("form", repaired.FIGURE)
    with tempfile.TemporaryDirectory(prefix="datikz-audit-") as scratch:
        directory = Path(scratch)
        released = repaired.compile_to_png(released_document(reference, form), directory, "released")
        fixed = repaired.compile_to_png(repaired.document(reference, form), directory, "fixed")
    return {
        "task_id": task_id,
        "has_figure": bool(repaired.figure_environments(reference)),
        "released_compiles": released is not None,
        "fixed_compiles": fixed is not None,
        "empty_reference": not reference.strip(),
    }


def audit(args: argparse.Namespace, token: str) -> None:
    versions = install_environment()
    print(json.dumps({"event": "environment", "versions": versions}), flush=True)
    path = hf_hub_download(
        repo_id=BASE_REPO, filename="tasks.parquet", revision=BASE_REVISION, repo_type="dataset", token=token
    )
    parquet = pq.ParquetFile(path)
    totals = {"rows": 0, "released_failures": 0, "fixed_failures": 0, "no_figure": 0, "empty_reference": 0}
    failures: list[dict[str, Any]] = []
    started = time.monotonic()
    stop = args.limit or parquet.metadata.num_rows
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        batches = parquet.iter_batches(batch_size=BATCH_ROWS, columns=["task_id", "task_spec"])
        for batch in batches:
            payloads = list(zip(batch.column("task_id").to_pylist(), batch.column("task_spec").to_pylist(), strict=True))
            payloads = payloads[: stop - totals["rows"]]
            for outcome in pool.imap_unordered(audit_row, payloads, chunksize=4):
                totals["rows"] += 1
                totals["released_failures"] += not outcome["released_compiles"]
                totals["fixed_failures"] += not outcome["fixed_compiles"]
                totals["no_figure"] += not outcome["has_figure"]
                totals["empty_reference"] += outcome["empty_reference"]
                if not outcome["fixed_compiles"]:
                    failures.append(outcome)
            elapsed = max(time.monotonic() - started, 1.0)
            print(
                json.dumps(
                    {
                        "event": "progress",
                        **totals,
                        "elapsed_seconds": round(elapsed),
                        "rows_per_second": round(totals["rows"] / elapsed, 1),
                    }
                ),
                flush=True,
            )
            if totals["rows"] >= stop:
                break
    report = {
        "repo": BASE_REPO,
        "revision": BASE_REVISION,
        "totals": totals,
        "failures": failures,
    }
    StoragePath(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps({"event": "done", "output": args.output, **totals, "failures": failures[:50]}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    audit(args, hugging_face_token())


if __name__ == "__main__":
    main()
