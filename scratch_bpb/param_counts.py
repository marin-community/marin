# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exact parameter counts of GrugMoE HF exports, read from their safetensors headers (scratch).

Total is every stored tensor element. Active parameters per token count ``num_experts_per_tok`` of each MoE
layer's ``num_experts`` routed experts and drop the input embedding table, of which a token reads one row.

Usage: python -m scratch_bpb.param_counts <name=export dir or HF repo id> [...] [--tensors]
"""

import argparse
import json
import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from huggingface_hub import HfFileSystem
from rigging.filesystem.buckets import filesystem_for


def export_filesystem(export: str):
    """``(fs, root)`` of an export given as an object-store URL or a Hugging Face model repo id."""
    if "://" in export:
        return filesystem_for(export)
    return HfFileSystem(), export


def tensors(export: str) -> dict[str, list[int]]:
    fs, root = export_filesystem(export)
    shapes = {}

    def header(shard: str) -> dict:
        (size,) = struct.unpack("<Q", fs.cat_file(shard, start=0, end=8))
        return json.loads(fs.cat_file(shard, start=8, end=8 + size))

    shards = sorted(p for p in fs.ls(root, detail=False) if p.endswith(".safetensors"))
    with ThreadPoolExecutor(16) as pool:
        for entries in pool.map(header, shards):
            shapes.update({k: v["shape"] for k, v in entries.items() if k != "__metadata__"})
    return shapes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("exports", nargs="+", help="name=export dir")
    parser.add_argument("--tensors", action="store_true", help="also print every tensor's shape")
    args = parser.parse_args()
    for spec in args.exports:
        name, export = spec.split("=", 1)
        fs, root = export_filesystem(export)
        config = json.loads(fs.cat_file(f"{root.rstrip('/')}/config.json"))
        experts, used = config["num_experts"], config["num_experts_per_tok"]
        total = active = embedding = routed = head = 0
        for key, shape in sorted(tensors(export).items()):
            count = int(np.prod(shape))
            total += count
            if args.tensors:
                print(f"  {key} {shape}")
            if key == "model.embed_tokens.weight":
                embedding += count
            elif ".mlp.experts." in key:
                routed += count
            else:
                active += count
            if key == "lm_head.weight":
                head += count
        active += routed * used // experts
        print(
            json.dumps(
                {
                    "model": name,
                    "total": total,
                    "input_embedding": embedding,
                    "routed_experts": routed,
                    "active_per_token": active,
                    "lm_head": head,
                    "non_embedding": total - embedding,
                    "active_per_token_without_lm_head": active - head,
                }
            )
        )


if __name__ == "__main__":
    main()
