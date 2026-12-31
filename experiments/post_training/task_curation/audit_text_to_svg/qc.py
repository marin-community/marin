# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SAMPLE QC of the repaired crawlshark SVG tasks, in region: conversion, controls and the judge.

Draws a seeded sample of the pinned upstream rows, converts them through the shipped
``convert_crawlshark``, and checks that every converted task carries the pinned judge contract, that
the source's own reference drawing passes the shipped prechecks and the judge (the oracle), that
another row's reference drawing fails the judge (the discrimination control), and what the shipped
preconditions make of an empty, a text-bearing and an off-canvas submission: the first two answer
without a judge call, and a text element reaches the judge only when the prompt allows text.

The provider key arrives as the ``TOGETHER_API_KEY`` secret file Iris mounts into the job.
"""

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from taskcompendium.convert.answers import ImportRejection
from taskcompendium.models import Source
from verifyit.spec import spec_to_table

from experiments.post_training.task_curation.audit_text_to_svg.grade import install_rasterizer
from experiments.post_training.task_curation.datasets import seed155_diagrams
from experiments.post_training.task_curation.datasets import seed155_svg_figure as svg_figure
from experiments.post_training.task_curation.datasets import seed155_svg_vl_judge as svg_vl_judge

OUTPUT = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/audit-text-to-svg/20261228/source-qc/"
JUDGE_BASE_URL = "https://api.together.ai/v1"
JUDGE_SECRET = "TOGETHER_API_KEY"
SEED = 20261228
SHARDS = 4
ROWS_PER_SHARD = 6
WORKERS = 8
SAMPLE_COLUMNS = ["id", "prompt", "svg"]
CONTROL_CANVAS = 8.0


def upstream_files() -> list[str]:
    """The pinned upstream train parquet files, in a stable order."""
    names = [
        name
        for name in list_repo_files(
            seed155_diagrams.CRAWLSHARK, revision=seed155_diagrams.CRAWLSHARK_PIN, repo_type="dataset"
        )
        if name.endswith("train.parquet")
    ]
    if not names:
        raise ValueError("the pinned upstream revision carries no train.parquet")
    return sorted(names)


def sample_rows(files: list[str], rows_per_shard: int, shards: int) -> list[dict]:
    """A seeded sample of upstream rows, read one row group per shard."""
    random.Random(SEED).shuffle(files)
    rows = []
    for name in files[:shards]:
        path = hf_hub_download(
            seed155_diagrams.CRAWLSHARK,
            name,
            revision=seed155_diagrams.CRAWLSHARK_PIN,
            repo_type="dataset",
        )
        records = pq.ParquetFile(path).read_row_group(0, columns=SAMPLE_COLUMNS).to_pylist()
        random.Random(f"{SEED}-{name}").shuffle(records)
        rows.extend({**record, "shard": name} for record in records[:rows_per_shard])
    return rows


def convert(row: dict):
    """One upstream row through the shipped conversion."""
    source = Source(
        dataset=seed155_diagrams.CRAWLSHARK,
        revision=seed155_diagrams.CRAWLSHARK_PIN,
        row=f"{row['shard']}:{row['id']}",
        importer_revision=seed155_diagrams.RELEASE_VERSION,
    )
    raw = type("Row", (), {"id": f"crawlshark-text-to-svg-{row['id']}", "source": source})()
    raw.data = row
    return seed155_diagrams.convert_crawlshark(raw, None)


def grade(endpoint, contract: dict, answer: str, config: dict, workdir: Path) -> dict:
    """The shipped prechecks and judge for one answer."""
    try:
        reward, detail = svg_figure.score(answer, config, workdir, contract, endpoint)
    except svg_figure.JudgeUnavailable as error:
        return {"reward": None, "reason": "judge_unavailable", "error": str(error)}
    return {"reward": reward, "reason": detail["reason"], "label": (detail.get("judge") or {}).get("label")}


def text_answer(reference: str) -> str:
    """A copy of the drawing with a text element inside the root element."""
    opening = reference.find(">", reference.lower().find("<svg"))
    if opening < 0:
        return reference
    return f'{reference[: opening + 1]}<text x="1" y="1">label</text>{reference[opening + 1 :]}'


def controls(endpoint, task, contract: dict, reference: str) -> list[dict]:
    """The submissions the preconditions must answer on their own, without a judge call."""
    config = json.loads(task.grader.env["VERIFY_TASK_CONFIG"])
    cases = {
        "empty": "",
        "text": text_answer(reference),
        "off_canvas": (
            '<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{CONTROL_CANVAS}" height="{CONTROL_CANVAS}"><rect width="4" height="4"/></svg>'
        ),
    }
    results = []
    for name, answer in cases.items():
        workdir = Path(f"/tmp/qc-control-{task.id.replace(':', '-')}-{name}")
        result = grade(endpoint, contract, answer, config, workdir)
        results.append({"case": name, "forbid_text": bool(config["forbid_text"]), **result})
    return results


def judge_sample(index: int, row: dict, task, other_row: dict, other_task, endpoint) -> dict:
    """The oracle and discrimination verdicts for one sampled row."""
    config = json.loads(task.grader.env["VERIFY_TASK_CONFIG"])
    contract = spec_to_table(task.grader.judge)
    return {
        "task_id": task.id,
        "prompt": str(row["prompt"])[:400],
        "oracle": grade(endpoint, contract, row["svg"], config, Path(f"/tmp/qc-oracle-{index}")),
        "foreign_reference": {
            **grade(endpoint, contract, other_row["svg"], config, Path(f"/tmp/qc-foreign-{index}")),
            "from_task": other_task.id,
        },
        "controls": controls(endpoint, task, contract, row["svg"]),
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=OUTPUT)
    parser.add_argument("--shards", type=int, default=SHARDS)
    parser.add_argument("--rows-per-shard", type=int, default=ROWS_PER_SHARD)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    arguments = parse_args(sys.argv[1:] if argv is None else argv)
    install_rasterizer()
    rows = sample_rows(upstream_files(), arguments.rows_per_shard, arguments.shards)
    converted = [(row, convert(row)) for row in rows]
    rejected = [(row, task) for row, task in converted if isinstance(task, ImportRejection)]
    tasks = [(row, task) for row, task in converted if not isinstance(task, ImportRejection)]
    print(
        "SAMPLE "
        + json.dumps(
            {
                "rows": len(rows),
                "converted": len(tasks),
                "rejected": len(rejected),
                "reject_reasons": [task.reason for _, task in rejected],
            }
        ),
        flush=True,
    )
    without_judge = [task.id for _, task in tasks if task.grader.judge is None]
    if without_judge:
        raise ValueError(f"converted tasks without a judge contract: {without_judge}")
    endpoint = svg_figure.JudgeEndpoint(JUDGE_BASE_URL, require_secret(JUDGE_SECRET), svg_vl_judge.JUDGE_MODEL)
    print(f"judge={svg_vl_judge.judge_pin()}", flush=True)
    print(f"judge_catalog_weights={svg_vl_judge.judge_catalog_weights()}", flush=True)

    def one(item: tuple[int, tuple[dict, object]]) -> dict:
        index, (row, task) = item
        other_row, other_task = tasks[(index + 1) % len(tasks)]
        return judge_sample(index, row, task, other_row, other_task, endpoint)

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        results = list(executor.map(one, enumerate(tasks)))
    oracle_passes = sum(1 for result in results if result["oracle"]["reward"] == 1.0)
    foreign_fails = sum(1 for result in results if result["foreign_reference"]["reward"] == 0.0)
    control_reasons: dict[str, int] = {}
    for result in results:
        for control in result["controls"]:
            key = f"{control['case']}:{control['reason']}"
            control_reasons[key] = control_reasons.get(key, 0) + 1
    forbidden = [
        control
        for result in results
        for control in result["controls"]
        if control["case"] == "text" and control["forbid_text"]
    ]
    allowed = [
        control
        for result in results
        for control in result["controls"]
        if control["case"] == "text" and not control["forbid_text"]
    ]
    summary = {
        "judge": svg_vl_judge.judge_pin(),
        "judge_catalog_weights": svg_vl_judge.judge_catalog_weights(),
        "sampled_rows": len(rows),
        "converted": len(tasks),
        "rejected": len(rejected),
        "oracle_rows": len(results),
        "oracle_passes": oracle_passes,
        "foreign_rows": len(results),
        "foreign_fails": foreign_fails,
        "control_reasons": dict(sorted(control_reasons.items())),
        "text_prohibition": {
            "tasks_that_forbid_text": len(forbidden),
            "rejected_as_text": sum(1 for control in forbidden if control["reason"] == "text_in_drawing"),
            "tasks_that_allow_text": len(allowed),
            "judged_when_allowed": sum(1 for control in allowed if control["label"]),
        },
        "oracle_failures": [
            {"task_id": result["task_id"], "reason": result["oracle"]["reason"]}
            for result in results
            if result["oracle"]["reward"] != 1.0
        ],
        "foreign_passes": [
            {"task_id": result["task_id"], "from_task": result["foreign_reference"]["from_task"]}
            for result in results
            if result["foreign_reference"]["reward"] == 1.0
        ],
    }
    root = StoragePath(arguments.output)
    (root / "results.jsonl").write_bytes(("\n".join(json.dumps(result) for result in results) + "\n").encode())
    (root / "summary.json").write_bytes(json.dumps(summary, indent=1).encode())
    print("QC_SUMMARY " + json.dumps(summary, indent=1), flush=True)
    print(f"WROTE {arguments.output}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
