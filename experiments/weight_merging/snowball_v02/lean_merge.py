# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure Lean lineage divergence and transfer the Arm 3 training delta."""

import argparse
import json
import logging
from dataclasses import asdict
from functools import partial

import torch
from marin.merging.arithmetic import MergeMethod
from marin.merging.checkpoint import CheckpointReader, CheckpointSource
from marin.merging.constrained import TensorSupport, changed_elements, export_constrained, finalize_constrained_export
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.weight_merging.snowball_v02.merge import (
    EDITABLE,
    EXPERTS,
    FROZEN_GATES,
    LAYERS,
    ROOT,
    V02,
    Recipe,
    checkpoint_headers,
    tensor_layout,
    transform,
    wait_for_artifact,
)
from experiments.weight_merging.supports import EXPERT_NAME, routed_support

START = CheckpointSource(f"{ROOT}/inputs/lean0921", "fe666478454e79fe6027a0bab0388d9abd68f51a")
FINISH = CheckpointSource(f"{ROOT}/inputs/lean785", "32372570d03acc131d9c38e90566f398844225c3")
DIVERGENCE = f"{ROOT}/provenance/lean-lineage.json"
RECIPES = {
    "lean-025": Recipe(MergeMethod.TASK_ARITHMETIC, ("undo",), 0.25),
    "lean-050": Recipe(MergeMethod.TASK_ARITHMETIC, ("undo",), 0.50),
    "lean-100": Recipe(MergeMethod.TASK_ARITHMETIC, ("undo",), 1.00),
    "lean-ties": Recipe(MergeMethod.DARE_TIES, ("undo",), 0.10, density=0.20, trim=0.20),
}
logger = logging.getLogger(__name__)


def load(source: CheckpointSource) -> CheckpointReader:
    wait_for_artifact(f"{source.path}/.cache_metadata.json")
    return CheckpointReader(source)


def matched_layout(anchor: dict, reader: CheckpointReader) -> dict:
    target = tensor_layout(checkpoint_headers(reader))
    if {name: spec[0] for name, spec in anchor.items()} != {name: spec[0] for name, spec in target.items()}:
        raise ValueError(f"Checkpoint names or shapes differ at {reader.source.path}")
    return target


def measure_divergence() -> None:
    base, start = load(V02), load(START)
    layout = tensor_layout(checkpoint_headers(base))
    start_layout = matched_layout(layout, start)
    compared = 0
    changed = 0
    dtype_differences = {}
    for name in sorted(layout, key=base.weight_map.__getitem__):
        value, reference = base.tensor(name), start.tensor(name)
        compared += value.numel()
        if value.dtype != reference.dtype:
            dtype_differences[name] = [layout[name][1], start_layout[name][1]]
            changed += torch.count_nonzero(value != reference).item()
        else:
            changed += changed_elements(value, reference)
    payload = {
        "anchor": asdict(V02),
        "lean_start": asdict(START),
        "lean_finish": asdict(FINISH),
        "common_ancestor": "unpublished Grug 67B-A2B pretraining step 157000",
        "compared_elements": compared,
        "changed_elements": changed,
        "changed_percent": 100 * changed / compared,
        "dtype_differences": dtype_differences,
        "comparison": "bitwise at equal dtype, numeric at differing dtype",
    }
    fs, path = filesystem_for(DIVERGENCE)
    fs.pipe_file(path, json.dumps(payload, indent=2).encode())
    logger.info(
        "Snowball v0.2 differs from the Lean starting checkpoint at %.6f%% of scalar positions",
        payload["changed_percent"],
    )


def run(variant: str) -> None:
    recipe = RECIPES[variant]
    wait_for_artifact(DIVERGENCE)
    base, finish, start = load(V02), load(FINISH), load(START)
    headers = checkpoint_headers(base)
    layout = tensor_layout(headers)
    finish_layout = matched_layout(layout, finish)
    start_layout = matched_layout(layout, start)
    experts = {name for name, (shape, _) in layout.items() if EXPERT_NAME.fullmatch(name) and shape[0] == EXPERTS}
    if len(experts) != 3 * LAYERS or sum(bool(FROZEN_GATES.fullmatch(name)) for name in layout) != 3 * LAYERS:
        raise ValueError("Unexpected routed expert or attention gate inventory")
    if recipe.method == MergeMethod.DARE_TIES:
        support = routed_support(headers, cap=0.25, seed=0)
        support_cap, change_cap = 0.25, 0.10
    else:
        support = tuple(
            TensorSupport(name, None) for name in sorted(layout) if name in experts or EDITABLE.fullmatch(name)
        )
        support_cap, change_cap = 1.0, 1.0
    for item in support:
        if any(source[item.name][1] != "BF16" for source in (layout, finish_layout, start_layout)):
            raise ValueError(f"Edited tensor {item.name} requires three BF16 weights")
    blocks = {}
    audit = export_constrained(
        base,
        f"{ROOT}/{variant}",
        support,
        support_cap,
        change_cap,
        partial(transform, finish, start, recipe, {}, blocks),
        resume_incomplete=True,
    )
    if sum(item["changed_scalars"] for item in blocks.values()) != audit["changed_elements"]:
        raise ValueError("Per-block change counts disagree with checkpoint readback")
    audit.update(variant=variant, recipe=asdict(recipe), lineage=DIVERGENCE, blocks=blocks)
    finalize_constrained_export(audit, f"{ROOT}/provenance/{variant}.json")
    logger.info("%s passed readback at %.6f%% changed", variant, audit["changed_percent"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("divergence", *RECIPES))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    configure_coreweave_s3()
    torch.set_num_threads(16)
    if args.variant == "divergence":
        measure_divergence()
    else:
        run(args.variant)


if __name__ == "__main__":
    main()
