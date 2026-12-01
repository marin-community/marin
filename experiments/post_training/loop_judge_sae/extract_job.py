# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Iris entrypoint for the loop-judge SAE extraction job (mochi-sae-gemma-residual).

Runs inside the job after the default uv sync of the branch workspace. Reads the
serialized unsupervised trace corpus from regional S3 (marin-rno2a), extracts
windowed residual-stream activations at the requested layers, and writes one
.npz per layer + meta.json back to S3.

The serialize.py output ({trace_id, text} JSONL of all 1,164 archived rows) is
produced locally on the Mac from the replay tree (tiny, text-only) and
uploaded before this job runs; this job therefore only tokenizes and forwards
through the model. Residuals stay in-region per the coordinator ruling.
"""

import argparse
import shutil
from pathlib import Path

from rigging.filesystem.buckets import filesystem_for


def _copy_from_s3(url: str, local: Path) -> Path:
    fs, path = filesystem_for(url)
    print(f"downloading {url} -> {local}", flush=True)
    fs.get(path, str(local))
    return local


def _copy_to_s3(local: Path, url: str) -> None:
    fs, path = filesystem_for(url)
    print(f"uploading {local} -> {url}", flush=True)
    fs.put(str(local), path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Loop-judge SAE extraction (Iris job)")
    parser.add_argument("--traces-url", required=True,
                        help="full s3:// URL of the serialized traces JSONL")
    parser.add_argument("--out-prefix", required=True,
                        help="full s3:// URL prefix for layer npz outputs")
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--layers", type=int, nargs="+", default=[15, 25])
    parser.add_argument("--max-window", type=int, default=8192)
    parser.add_argument("--stride", type=int, default=6144)
    parser.add_argument("--sample-every", type=int, default=64)
    parser.add_argument("--batch-windows", type=int, default=4)
    parser.add_argument("--local-dir", default="/tmp/sae_extract")
    args = parser.parse_args()

    local = Path(args.local_dir)
    if local.exists():
        shutil.rmtree(local)
    local.mkdir(parents=True, exist_ok=True)
    traces_local = _copy_from_s3(args.traces_url, local / "traces.jsonl")

    from experiments.post_training.loop_judge_sae.extract import extract

    extract(traces_local, args.model, args.layers, local / "out",
            args.max_window, args.stride, args.sample_every, args.batch_windows)
    for path in sorted((local / "out").iterdir()):
        _copy_to_s3(path, f"{args.out_prefix.rstrip('/')}/{path.name}")
    print("extraction job complete", flush=True)


if __name__ == "__main__":
    main()
