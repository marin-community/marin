# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-layer norms of every AttnRes pseudo-query in a run's checkpoints.

For each run root, reads the permanent checkpoints plus the newest complete temporary one and prints the L2
norm of each query (per layer for scanned leaves), and the logit spread it can produce: an RMS-normalized key
has norm sqrt(hidden_dim), so ``|q| * sqrt(d)`` bounds the logit range across sources.

    python -m experiments.grug.fast_track.attn_res_query_norms --run-root <s3 run root> --temp-root <s3 temp root>
"""

import argparse
import asyncio
import re

import fsspec
import numpy as np
from levanter.tensorstore_serialization import _list_ocdbt_keys

from experiments.grug.fast_track.attn_res_embed_probe import read_array

QUERY_PATTERN = re.compile(r"^params/.*attn_res_query")


def complete_steps(root: str) -> list[tuple[int, str]]:
    fs, path = fsspec.core.url_to_fs(root)
    if not fs.exists(path):
        return []
    steps = []
    for entry in fs.ls(path):
        match = re.search(r"step-(\d+)$", entry.rstrip("/"))
        if match and fs.exists(entry.rstrip("/") + "/metadata.json"):
            steps.append((int(match.group(1)), f"{root.split('://')[0]}://{entry.rstrip('/')}"))
    return sorted(steps)


def describe(checkpoint: str) -> None:
    keys = sorted(k for k in asyncio.run(_list_ocdbt_keys(checkpoint)) if QUERY_PATTERN.match(k))
    print(f"== {checkpoint}", flush=True)
    for key in keys:
        query = read_array(checkpoint, key).astype(np.float32)
        hidden = query.shape[-1]
        rows = query.reshape(-1, hidden)
        norms = np.linalg.norm(rows, axis=-1)
        spread = norms * np.sqrt(hidden)
        cells = " ".join(f"{n:.2f}" for n in norms)
        print(f"{key[len('params/'):]} shape {query.shape}: norms [{cells}] max logit spread {spread.max():.1f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, action="append")
    parser.add_argument("--temp-root", required=True, action="append")
    args = parser.parse_args()
    for run_root, temp_root in zip(args.run_root, args.temp_root, strict=True):
        permanent = complete_steps(run_root + "/checkpoints")
        temporary = complete_steps(temp_root + "/checkpoints")
        print(f"RUN {run_root}: permanent {[s for s, _ in permanent]} temp {[s for s, _ in temporary]}", flush=True)
        chosen = permanent + temporary[-1:]
        for _, checkpoint in chosen:
            describe(checkpoint)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
