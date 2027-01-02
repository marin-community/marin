# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Execute an immutable Snowball merge recipe on a CPU worker."""

import argparse
import json
import logging
from pathlib import Path

import torch
from marin.merging.arithmetic import MergeMethod, MergeParameters, RamParameters
from marin.merging.checkpoint import CheckpointReader, CheckpointSource, RowMerge, TensorReader, merge_checkpoint


class RebasedDonor:
    """Expose the recipient-relative donor in the dtype required by the recipe."""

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


def recipe_donors(base: CheckpointReader, recipe: dict) -> tuple[TensorReader, ...]:
    """Load direct donors or reconstruct a recorded recipient-relative task vector."""
    donors = tuple(CheckpointReader(CheckpointSource(**source)) for source in recipe["donors"])
    if "task_vector_start" not in recipe:
        return donors
    (finish,) = donors
    start = CheckpointReader(CheckpointSource(**recipe["task_vector_start"]))
    dtype = {"torch.bfloat16": torch.bfloat16, "torch.float32": torch.float32}[recipe["rebased_donor_dtype"]]
    return (RebasedDonor(base, finish, start, dtype),)


def merge_parameters(values: dict) -> MergeParameters:
    parameters = {
        **values,
        "method": MergeMethod(values["method"]),
        "coefficients": tuple(values["coefficients"]),
    }
    if parameters.get("ram") is not None:
        parameters["ram"] = RamParameters(**parameters["ram"])
    return MergeParameters(**parameters)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    recipe = json.loads(args.recipe.read_text())
    merge_checkpoint(
        CheckpointSource(**recipe["anchor"]),
        [CheckpointSource(**source) for source in recipe["donors"]],
        recipe["output"],
        merge_parameters(recipe["parameters"]),
        code_revision=args.code_revision,
        preserve_rows={name: tuple(rows) for name, rows in recipe["preserve_rows"].items()},
        tensor_coefficients={name: tuple(values) for name, values in recipe["tensor_coefficients"].items()},
        row_overrides={
            name: tuple(RowMerge(row=entry["row"], coefficients=tuple(entry["coefficients"])) for entry in entries)
            for name, entries in recipe.get("row_overrides", {}).items()
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
