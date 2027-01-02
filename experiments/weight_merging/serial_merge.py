# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Materialize both serial stages and audit each against the original recipient."""

import argparse
import json
import logging
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import torch
from marin.merging.checkpoint import INCOMPLETE_NAME, CheckpointReader, CheckpointSource
from marin.merging.constrained import (
    TensorSupport,
    export_constrained,
    finalize_constrained_export,
    validate_audit_location,
)
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import StoragePath, prefix_join


def blend_serial_row(previous, donor, selected, fraction, name, row, base):
    current = previous.tensor(name)[row]
    if row not in selected.get(name, set()):
        return current
    value = donor.tensor(name)[row]
    if fraction == 1:
        return value
    return (current.float() + fraction * (value.float() - current.float())).to(base.dtype)


def materialize_serial_stage(
    original: CheckpointReader,
    recipe: dict,
    stage: dict,
    stage_number: int,
    support: tuple[TensorSupport, ...],
    transform: Callable[[str, int | None, torch.Tensor], torch.Tensor],
    *,
    resume_incomplete: bool = False,
) -> dict:
    """Materialize and finalize one serial stage against the original Base."""
    output = stage["output"]
    audit_fs, audit_path = filesystem_for(stage["audit"])
    validate_audit_location(stage["audit"], output)
    if audit_fs.exists(audit_path):
        if not resume_incomplete:
            raise FileExistsError(stage["audit"])
        audit = json.loads(audit_fs.cat_file(audit_path))
        if (
            audit["output"] != output
            or audit["serial_stage"] != stage_number
            or audit["recipe"] != json.loads(json.dumps(recipe))
            or StoragePath(prefix_join(output, INCOMPLETE_NAME)).exists()
        ):
            raise ValueError(f"Existing serial audit is incompatible with this stage: {stage['audit']}")
        logging.info("Reusing completed audit for serial stage %d", stage_number)
        return audit
    start = time.monotonic()
    audit = export_constrained(
        original,
        output,
        support,
        recipe["support_cap"],
        recipe["change_cap"],
        transform,
        resume_incomplete=resume_incomplete,
    )
    audit.update(recipe=recipe, serial_stage=stage_number, elapsed_seconds=time.monotonic() - start)
    finalize_constrained_export(audit, stage["audit"])
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    recipe = json.loads(args.recipe.read_text())
    torch.set_num_threads(recipe["threads"])
    original = CheckpointReader(CheckpointSource(**recipe["base"]))
    donors = [CheckpointReader(CheckpointSource(**source)) for source in recipe["donors"]]
    stages = recipe["stages"]
    support = tuple(TensorSupport(item["name"], tuple(item["rows"])) for item in recipe["support"])
    previous = original
    for index, stage in enumerate(stages):
        selected = {item["name"]: set(item["rows"]) for item in stage["support"]}

        transform = partial(blend_serial_row, previous, donors[stage["donor"]], selected, stage["fraction"])
        output = stage["output"]
        materialize_serial_stage(original, recipe, stage, index + 1, support, transform)
        previous = CheckpointReader(CheckpointSource(output, f"{recipe['id']}:stage-{index+1}"))
    if stages[-1]["output"] != recipe["output"] or stages[-1]["audit"] != recipe["audit"]:
        raise ValueError("Serial final output does not match experiment recipe")


if __name__ == "__main__":
    main()
