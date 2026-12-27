# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the published adaptive-delta and serial ISO families on Snowball task vectors."""

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from marin.merging.checkpoint import CheckpointReader, checkpoint_headers
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import prefix_join

from experiments.weight_merging import constrained_merge, serial_iso
from experiments.weight_merging.snowball_v02.lean_merge import DIVERGENCE, FINISH, START, load, matched_layout
from experiments.weight_merging.snowball_v02.merge import (
    ARM_A,
    OCT05,
    ROOT,
    V02,
    tensor_layout,
    wait_for_artifact,
)
from experiments.weight_merging.supports import routed_support

ADAPTIVE_REPO = "open-athena/Grug-67B-A2B-Merge-Campaign4-Adaptive-Delta-08-2026.10.14"
ADAPTIVE_REVISION = "2fb31748eed37435c7472e80f81f34e306b2fa7a"
ADAPTIVE_PATH = "provenance/campaign4/adaptive-delta-08.json"
SERIAL_SUPPORT = 0.095
SERIAL_ISO_KEEP = 0.50
ADAPTIVE_SCALE = {"adaptive-100": 0.50, "adaptive-125": 0.625, "adaptive-08": 1.0}
FAMILIES = (*ADAPTIVE_SCALE, "serial-iso")
TRACKS = ("m1", "lean")


class RebasedDonor:
    """Expose the recipient-relative donor in the dtype required by the published recipe."""

    def __init__(self, base: CheckpointReader, finish: CheckpointReader, start: CheckpointReader, dtype: torch.dtype):
        self.base = base
        self.finish = finish
        self.start = start
        self.dtype = dtype
        self.last_name = ""
        self.last_tensor = torch.empty(0)

    def tensor(self, name: str) -> torch.Tensor:
        if name != self.last_name:
            delta = self.finish.tensor(name).float() - self.start.tensor(name).float()
            self.last_tensor = self.base.tensor(name).float().add_(delta).to(self.dtype)
            self.last_name = name
        return self.last_tensor


def adaptive_recipe(family: str) -> dict:
    path = hf_hub_download(ADAPTIVE_REPO, ADAPTIVE_PATH, revision=ADAPTIVE_REVISION)
    recipe = json.loads(Path(path).read_text())
    multiplier = ADAPTIVE_SCALE[family]
    if multiplier != 1:
        recipe["row_fractions"] = {
            name: {row: fraction * multiplier for row, fraction in fractions.items()}
            for name, fractions in recipe["row_fractions"].items()
        }
    recipe["template"] = {"repository": ADAPTIVE_REPO, "revision": ADAPTIVE_REVISION, "file": ADAPTIVE_PATH}
    recipe["coefficient_multiplier"] = multiplier
    return recipe


def serial_recipe(headers: dict, variant: str) -> dict:
    return {
        "threads": 16,
        "support": [asdict(support) for support in routed_support(headers, cap=SERIAL_SUPPORT, seed=0)],
        "support_cap": SERIAL_SUPPORT,
        "change_cap": SERIAL_SUPPORT,
        "parameters": {"method": "serial_iso", "keep": SERIAL_ISO_KEEP},
        "stages": [
            {
                "output": prefix_join(ROOT, f"intermediate/{variant}"),
                "audit": prefix_join(ROOT, f"provenance/{variant}-first.json"),
                "parameters": {
                    "method": "dare_ties",
                    "coefficients": [1.0],
                    "density": 0.20,
                    "ties_density": 0.20,
                    "scale": 0.25,
                    "seed": 0,
                },
            },
            {"parameters": {"method": "iso", "keep": SERIAL_ISO_KEEP}},
        ],
    }


def run(track: str, family: str) -> None:
    if track == "lean":
        wait_for_artifact(DIVERGENCE)
        finish_source, start_source = FINISH, START
    else:
        finish_source, start_source = OCT05, ARM_A
    base, finish, start = load(V02), load(finish_source), load(start_source)
    headers = checkpoint_headers(base)
    layout = tensor_layout(headers)
    finish_layout, start_layout = matched_layout(layout, finish), matched_layout(layout, start)
    variant = f"{track}-{family}"
    serial = family == "serial-iso"
    recipe = serial_recipe(headers, variant) if serial else adaptive_recipe(family)
    for item in recipe["support"]:
        name = item["name"]
        if any(source[name][1] != "BF16" for source in (layout, finish_layout, start_layout)):
            raise ValueError(f"Edited tensor {name} requires three BF16 parents")
    dtype = torch.bfloat16 if serial else torch.float32
    recipe.update(
        id=variant,
        base=asdict(V02),
        donors=[asdict(finish_source)],
        task_vector_start=asdict(start_source),
        rebased_donor_dtype=str(dtype),
        output=prefix_join(ROOT, variant),
        audit=prefix_join(ROOT, f"provenance/{variant}.json"),
    )
    donor = RebasedDonor(base, finish, start, dtype)
    if serial:
        recipe["stages"][-1].update(output=recipe["output"], audit=recipe["audit"])
        torch.set_num_threads(recipe["threads"])
        serial_iso.run(recipe, torch.device("cuda:0"), donor=donor)
    else:
        constrained_merge.run(recipe, donors=(donor,))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", choices=TRACKS)
    parser.add_argument("family", choices=FAMILIES)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    configure_coreweave_s3()
    run(args.track, args.family)


if __name__ == "__main__":
    main()
