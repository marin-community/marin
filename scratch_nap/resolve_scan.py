"""Per-task resolve outcomes of every swebench-pro-200 pipeline run under an evals root (scratch).

Writes one row per (run, task): mean reward over the task's graded trials and the trial count, plus each run's
record.json for provenance (policy, model config).

Usage: python -m scratch_nap.resolve_scan <evals root> <out dir>
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fsspec
import pandas as pd
from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3

MARKER = "-swebench-pro-200-"


def scan(root: str, run: str) -> tuple[str, str, list[dict]]:
    base = f"{root.rstrip('/')}/{run}"
    with fsspec.open(f"{base}/record.json", "r") as f:
        record = f.read()
    samples = ReadView(f"{base}/results").scan("samples", columns=["doc_id", "trial_id", "metrics", "grading"]).to_pylist()
    rows = []
    for s in samples:
        reward = dict(s["metrics"]).get("reward") if s["metrics"] else None
        rows.append({"run": run, "task": s["doc_id"], "trial_id": s["trial_id"], "reward": reward})
    return run, record, rows


def main() -> None:
    root, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    configure_coreweave_s3()
    fs, path = fsspec.core.url_to_fs(root)
    runs = sorted(p.rstrip("/").rsplit("/", 1)[-1] for p in fs.ls(path, detail=False))
    runs = [r for r in runs if r.startswith("pipeline-") and MARKER in r]
    print(len(runs), "runs")

    def safe(run: str):
        try:
            return scan(root, run)
        except Exception as error:  # a run without results yet is reported, not fatal
            return run, None, repr(error)

    rows = []
    with ThreadPoolExecutor(12) as pool:
        for run, record, result in pool.map(safe, runs):
            if record is None:
                print("FAILED", run, result[:200])
                continue
            (out / f"{run}.record.json").write_text(record)
            rows.extend(result)
            print(run, len(result))
    pd.DataFrame(rows).to_csv(out / "resolve_trials.csv", index=False)


if __name__ == "__main__":
    main()
