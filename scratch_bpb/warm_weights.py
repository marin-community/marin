# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read every safetensors shard of an export once and report the read rate (scratch).

Diagnoses a slow vLLM weight load: run it in the region that will serve the export. A second pass over the same
objects shows whether the first one warmed the storage cache.

Usage: python -m scratch_bpb.warm_weights <s3 export dir> [--threads 64] [--passes 2]
"""

import argparse
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import fsspec

logger = logging.getLogger(__name__)

CHUNK_BYTES = 64 << 20


def read_object(fs: fsspec.AbstractFileSystem, path: str) -> int:
    total = 0
    with fs.open(path, "rb", block_size=CHUNK_BYTES, cache_type="none") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            total += len(chunk)
    return total


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("export")
    parser.add_argument("--threads", type=int, default=64)
    parser.add_argument("--passes", type=int, default=2)
    args = parser.parse_args()

    fs, root = fsspec.core.url_to_fs(args.export)
    shards = sorted(p for p in fs.ls(root, detail=False) if p.endswith(".safetensors"))
    logger.info("%d safetensors shards under %s", len(shards), args.export)
    for number in range(1, args.passes + 1):
        start, done = time.monotonic(), 0
        with ThreadPoolExecutor(args.threads) as pool:
            for i, size in enumerate(pool.map(lambda p: read_object(fs, p), shards), 1):
                done += size
                if i % 20 == 0 or i == len(shards):
                    elapsed = time.monotonic() - start
                    logger.info(
                        "pass %d: %d/%d shards, %.1f GiB, %.2f GiB/s",
                        number,
                        i,
                        len(shards),
                        done / 2**30,
                        done / 2**30 / elapsed,
                    )


if __name__ == "__main__":
    main()
