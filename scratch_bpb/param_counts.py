# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exact parameter counts of GrugMoE HF exports, read from their safetensors headers (scratch).

Total is every stored tensor element. Active parameters per token count ``num_experts_per_tok`` of each MoE
layer's ``num_experts`` routed experts and drop the input embedding table, of which a token reads one row.

Usage: python -m scratch_bpb.param_counts <name=export dir> [...] [--tensors]
"""

import argparse
import json
import struct

import numpy as np
from rigging.filesystem.buckets import filesystem_for


def tensors(export: str) -> dict[str, list[int]]:
    fs, root = filesystem_for(export)
    shapes = {}
    for shard in sorted(p for p in fs.ls(root, detail=False) if p.endswith(".safetensors")):
        with fs.open(shard, "rb") as handle:
            (size,) = struct.unpack("<Q", handle.read(8))
            entries = json.loads(handle.read(size))
        shapes.update({k: v["shape"] for k, v in entries.items() if k != "__metadata__"})
    return shapes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("exports", nargs="+", help="name=export dir")
    parser.add_argument("--tensors", action="store_true", help="also print every tensor's shape")
    args = parser.parse_args()
    for spec in args.exports:
        name, export = spec.split("=", 1)
        fs, root = filesystem_for(export)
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
