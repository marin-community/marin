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

Resumability (r1 post-mortem: a mid-run timeout lost the whole run because
outputs were end-only): every 25-trace shard uploads to
{out-prefix}/shards/ the moment it completes, and shards already present are
re-downloaded and skipped, so a restart only recomputes the lost tail. Final
outputs merge locally and upload to {out-prefix}/layer_<n>.npz + meta.json.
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
    parser.add_argument("--traces-url", required=True, help="full s3:// URL of the serialized traces JSONL")
    parser.add_argument("--out-prefix", required=True, help="full s3:// URL prefix for layer npz outputs")
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--layers", type=int, nargs="+", default=[15, 25])
    parser.add_argument("--max-window", type=int, default=8192)
    parser.add_argument("--stride", type=int, default=6144)
    parser.add_argument("--sample-every", type=int, default=64)
    parser.add_argument("--batch-windows", type=int, default=4)
    parser.add_argument(
        "--max-batch-tokens", type=int, default=16384, help="padded positions per forward (memory bound)"
    )
    parser.add_argument(
        "--device-map",
        action="store_true",
        help="shard the model across all visible GPUs via accelerate device_map=auto "
        "(required for FP8 checkpoints larger than one GPU, e.g. GLM-5.3-Flash)",
    )
    parser.add_argument("--local-dir", default="/tmp/sae_extract")
    args = parser.parse_args()

    local = Path(args.local_dir)
    if local.exists():
        shutil.rmtree(local)
    local.mkdir(parents=True, exist_ok=True)
    traces_local = _copy_from_s3(args.traces_url, local / "traces.jsonl")

    prefix = args.out_prefix.rstrip("/")
    shard_dir = local / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    fs, remote_shards = filesystem_for(f"{prefix}/shards/")
    remote_names = []
    try:
        remote_names = [entry.rsplit("/", 1)[-1] for entry in fs.ls(remote_shards)]
    except FileNotFoundError:
        remote_names = []
    for name in remote_names:
        if name.endswith(".npz"):
            _copy_from_s3(f"{prefix}/shards/{name}", shard_dir / name)
    if remote_names:
        print(f"resuming: {len(remote_names)} shard(s) already in S3", flush=True)

    from experiments.post_training.loop_judge_sae.extract import (  # noqa: PLC0415  # heavy GPU deps
        extract_shards,
        merge_shards,
    )

    def upload_shard(shard_path: Path) -> None:
        _copy_to_s3(shard_path, f"{prefix}/shards/{shard_path.name}")

    hidden = extract_shards(
        traces_local,
        args.model,
        args.layers,
        shard_dir,
        args.max_window,
        args.stride,
        args.sample_every,
        args.batch_windows,
        on_shard=upload_shard,
        max_batch_tokens=args.max_batch_tokens,
        device_map="auto" if args.device_map else None,
    )
    merge_shards(
        shard_dir,
        local / "out",
        args.layers,
        args.model,
        traces_local,
        args.max_window,
        args.stride,
        args.sample_every,
        hidden,
    )
    for path in sorted((local / "out").iterdir()):
        _copy_to_s3(path, f"{prefix}/{path.name}")
    print("extraction job complete", flush=True)


if __name__ == "__main__":
    main()
