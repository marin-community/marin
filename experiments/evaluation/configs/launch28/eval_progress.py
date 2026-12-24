# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Report trial-row progress for the running December-policy evaluations.

Run as an in-region CPU job: ``python -m experiments.evaluation.configs.launch28.eval_progress``.
Reads ``results/data/evaluation_attempts`` through object storage, counts distinct
``(task_id, trial)`` attempts per running evaluation, and prints ``done/total`` plus a rough rate.
"""

import datetime

import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

EVALS_ROOT = "s3://marin-us-east-02a/marin/evals"
TOTALS = {
    "arc-agi-2": 334,
    "ds-1000": 200,
    "facts-grounding-v2": 856,
    "frontierscience-olympiad": 100,
    "frontierscience-research": 60,
    "genomeqa": 5200,
    "gpqa-diamond": 594,
    "ifbench": 300,
    "imo-answerbench": 1596,
    "imo-proofbench": 240,
    "livecodebench": 1055,
    "longbench-v2": 503,
    "mrcr": 2400,
    "multichallenge": 266,
    "ot-tblite": 300,
    "pdbthink": 264,
    "physics-verified": 602,
    "simpleqa-verified": 1000,
    "supergpqa-2500": 2500,
    "swebench-multilingual": 100,
    "swebench-pro-hard": 51,
    "swebench-science": 118,
    "tb2": 267,
}
MODELS = {
    "sft": "mochi-sft-step400407",
    "l27": "mochi-launch27-step50",
    "control": "mochi-rl-loop-judge-control-step50",
    "treatment": "mochi-rl-loop-judge-treatment-step50",
    "closure": "mochi-rl-closure-compiler-treatment-step50",
    "l28": "mochi-launch28-step24",
}
RUNNING = {
    "sft": ["genomeqa", "livecodebench", "supergpqa-2500"],
    "l27": ["genomeqa", "livecodebench", "supergpqa-2500"],
    "control": ["imo-answerbench", "genomeqa", "livecodebench", "longbench-v2", "supergpqa-2500"],
    "treatment": ["imo-answerbench", "genomeqa", "livecodebench", "mrcr", "supergpqa-2500"],
    "closure": ["imo-answerbench", "genomeqa", "frontierscience-research", "supergpqa-2500"],
    "l28": ["imo-answerbench", "genomeqa", "livecodebench", "supergpqa-2500"],
}
LABEL = "9a1d22952b8a"


def count_attempts(record: StoragePath) -> tuple[int, int, datetime.datetime | None, datetime.datetime | None]:
    attempts = record / "results" / "data" / "evaluation_attempts"
    keys: set[tuple[str, int]] = set()
    files: list[datetime.datetime] = []
    if not attempts.exists():
        return 0, 0, None, None
    for directory, _, names in attempts.walk():
        for name in names:
            if not name.endswith(".parquet"):
                continue
            files.append((directory / name).mtime())
            with (directory / name).open("rb") as handle:
                table = pq.read_table(handle, columns=["task_id", "trial"])
            for task_id, trial in zip(
                table.column("task_id").to_pylist(), table.column("trial").to_pylist(), strict=True
            ):
                keys.add((str(task_id), int(trial)))
    if not files:
        return 0, 0, None, None
    return len(keys), len(files), min(files), max(files)


def main() -> None:
    configure_coreweave_s3()
    root = StoragePath(EVALS_ROOT)
    listing = [p for p in root.ls() if p.name.startswith("policy-marin-2026-12-10-")]
    for model, evaluations in RUNNING.items():
        token = MODELS[model]
        for evaluation in evaluations:
            prefix = f"policy-marin-2026-12-10-{token}-{evaluation}-"
            hits = [p for p in listing if p.name.startswith(prefix) and f"-{LABEL}" in p.name]
            if not hits:
                print(f"{model}\t{evaluation}\tNO_RECORD")
                continue
            record = sorted(hits, key=lambda p: p.name)[-1]
            done, files, first, last = count_attempts(record)
            total = TOTALS.get(evaluation, 0)
            rate = ""
            eta = ""
            if first and last and last > first and done:
                hours = (last - first).total_seconds() / 3600
                rate = f"{done / hours:.0f}/h"
                remaining = max(total - done, 0)
                eta = f"{remaining / (done / hours):.1f}h"
            window = f"first={first:%H:%M}\tlast={last:%H:%M}" if first and last else "first=None\tlast=None"
            print(f"{model}\t{evaluation}\t{done}/{total}\t{files} files\t{rate}\teta={eta}\t{window}")


if __name__ == "__main__":
    main()
