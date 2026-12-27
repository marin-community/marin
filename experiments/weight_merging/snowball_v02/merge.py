# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build and audit one Snowball v0.2 knowledge-recovery checkpoint in regional S3."""

import argparse
import json
import logging
import re
import time
from dataclasses import dataclass
from functools import partial

import torch
from levanter.model_cache import DEFAULT_COMPLETE_MARKER
from marin.merging.arithmetic import MergeMethod, MergeParameters, task_vector_update
from marin.merging.checkpoint import CheckpointReader, CheckpointSource
from marin.merging.constrained import TensorSupport, changed_elements, export_constrained, finalize_constrained_export
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.weight_merging.supports import EXPERT_NAME, routed_support

ROOT = "s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226"
CLUSTER = "cw-rno2a"
V02 = CheckpointSource(prefix_join(ROOT, "inputs/v02"), "b6bec6aa5681a117ac511ed92538df652684c877")
OCT05 = CheckpointSource(prefix_join(ROOT, "inputs/1005"), "ac60d9401820953943f5a56e06f36e13c86b12d6")
ARM_A = CheckpointSource(
    prefix_join(ROOT, "inputs/arm-a"),
    "d8bb05e65575df3270af16e842b883a6ec445ed7",
)
ARM_A_ORIGINAL = "s3://marin-rno2a/marin/checkpoints/snowball/packed-longctx-swap-262k-16node/2026.12.19.1/hf/step-654"
EDITABLE = re.compile(r"model\.layers\.\d+\.(?:self_attn\.[qkvo]_proj|shared_expert\.(?:down|gate|up)_proj)\.weight")
FROZEN_GATES = re.compile(r"model\.layers\.\d+\.(?:attn_gated_norm\.(?:down|up)_proj|self_attn\.attn_gate)\.weight")
LAYERS = 26
EXPERTS = 256
ACTIVE_EXPERTS = 24
SALIENT_EXPERTS = 12
ROUTING = prefix_join(ROOT, "provenance/routing.json")
PROMPTS_PER_DOMAIN = 200
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Recipe:
    method: MergeMethod
    directions: tuple[str, ...]
    scale: float
    density: float = 1.0
    trim: float = 1.0
    salient: float = 1.0


TA = MergeMethod.TASK_ARITHMETIC
RECIPES = {
    "m1-a": Recipe(TA, ("rewind",), 0.15),
    "m1-b": Recipe(TA, ("rewind",), 0.30),
    "m1-c": Recipe(TA, ("undo",), 0.25),
    "m1-d": Recipe(TA, ("undo",), 0.50),
    "m1-e": Recipe(MergeMethod.DARE_LINEAR, ("undo",), 0.50, density=0.20),
    "m1-f": Recipe(TA, ("undo",), 1.0, salient=1.5),
    "m1-g": Recipe(TA, ("undo",), 1.5, salient=2.0),
    "m1-ties": Recipe(MergeMethod.DARE_TIES, ("undo", "rewind"), 0.10, density=0.20, trim=0.20),
}


def wait_for_artifact(url: str) -> None:
    artifact = StoragePath(url)
    logger.info("Waiting for %s", url)
    while not artifact.exists():
        time.sleep(30)


def checkpoint_headers(reader: CheckpointReader) -> dict:
    headers = {}
    indexed_names = set()
    for shard in sorted(set(reader.weight_map.values())):
        with reader.fs.open(prefix_join(reader.path, shard), "rb", block_size=256 * 1024) as stream:
            header_size = int.from_bytes(stream.read(8), "little")
            header = json.loads(stream.read(header_size))
        headers[shard] = header
        for name in header.keys() - {"__metadata__"}:
            if reader.weight_map.get(name) != shard or name in indexed_names:
                raise ValueError(f"Index mismatch in {reader.source.path}: {name}")
            indexed_names.add(name)
    if indexed_names != reader.weight_map.keys():
        raise ValueError(f"Missing indexed tensors: {reader.source.path}")
    return headers


def tensor_layout(headers: dict) -> dict:
    return {
        name: (tuple(spec["shape"]), spec["dtype"])
        for header in headers.values()
        for name, spec in header.items()
        if name != "__metadata__"
    }


def activation_support(layout: dict) -> tuple[tuple[TensorSupport, ...], dict[int, set[int]]]:
    """Return routed support and the subset of experts receiving the layer multiplier."""
    wait_for_artifact(ROUTING)
    routing = json.loads(StoragePath(ROUTING).read_text())
    expected_counts = dict.fromkeys(("genomeqa", "science"), PROMPTS_PER_DOMAIN)
    if routing["anchor_revision"] != V02.revision or routing["prompt_counts"] != expected_counts:
        raise ValueError("Calibration provenance does not match this run")
    rows = {}
    salient = {}
    for layer, (genome, science) in enumerate(
        zip(routing["counts"]["genomeqa"], routing["counts"]["science"], strict=True)
    ):
        if len(genome) != EXPERTS or len(science) != EXPERTS or min(sum(genome), sum(science)) <= 0:
            raise ValueError(f"Invalid loaded calibration counts for layer {layer}")
        genome_total = sum(genome)
        science_total = sum(science)
        order = sorted(range(EXPERTS), key=lambda i: (-(genome[i] * science_total + science[i] * genome_total), i))
        rows[layer] = tuple(order[:ACTIVE_EXPERTS])
        salient[layer] = set(order[:SALIENT_EXPERTS])
    if len(rows) != LAYERS:
        raise ValueError("Calibration must cover all router layers")
    support = tuple(
        TensorSupport(name, rows[int(match[1])]) for name in sorted(layout) if (match := EXPERT_NAME.fullmatch(name))
    )
    return support, salient


def merge_block(
    name: str,
    row: int | None,
    anchor: torch.Tensor,
    october: torch.Tensor,
    arm: torch.Tensor | None,
    recipe: Recipe,
    scale: float,
    audit: dict,
) -> torch.Tensor:
    base = anchor.float()
    old = october.float()
    deltas = []
    for direction in recipe.directions:
        if direction == "rewind":
            deltas.append(old - base)
        else:
            if arm is None:
                raise ValueError("Arm A is required for the inverse SFT delta")
            deltas.append(old - arm.float())
    block_name = name if row is None else f"{name}:{row}"
    parameters = MergeParameters(recipe.method, (1.0,) * len(deltas), recipe.density, 1.0, 0, ties_density=recipe.trim)
    update = task_vector_update(deltas, parameters, tensor_name=block_name)
    proposal = base.add(update, alpha=scale)
    reference = update.mul_(recipe.density)
    nominal_scale = scale / recipe.density
    stored = proposal.to(anchor.dtype)
    realized = stored.float() - base
    reference_energy = torch.dot(reference.flatten(), reference.flatten()).item()
    realized_energy = torch.dot(realized.flatten(), realized.flatten()).item()
    rounding_error = stored.float() - proposal
    audit[block_name] = {
        "scalars": anchor.numel(),
        "changed_scalars": changed_elements(anchor, stored),
        "nominal_scale_after_mask": nominal_scale,
        "realized_scale": (
            torch.dot(realized.flatten(), reference.flatten()).item() / reference_energy if reference_energy else None
        ),
        "reference_energy": reference_energy,
        "realized_energy": realized_energy,
        "rounding_error_energy": torch.dot(rounding_error.flatten(), rounding_error.flatten()).item(),
    }
    return stored


def transform(
    october: CheckpointReader,
    arm: CheckpointReader | None,
    recipe: Recipe,
    salient: dict[int, set[int]],
    audit: dict,
    name: str,
    row: int | None,
    anchor: torch.Tensor,
) -> torch.Tensor:
    old_tensor = october.tensor(name)
    arm_tensor = arm.tensor(name) if arm is not None else None
    routed = EXPERT_NAME.fullmatch(name)
    if row is None and routed:
        return torch.stack(
            [
                merge_block(
                    name,
                    i,
                    value,
                    old_tensor[i],
                    None if arm_tensor is None else arm_tensor[i],
                    recipe,
                    recipe.scale,
                    audit,
                )
                for i, value in enumerate(anchor)
            ]
        )
    if row is None:
        return merge_block(name, row, anchor, old_tensor, arm_tensor, recipe, recipe.scale, audit)
    assert routed is not None
    scale = recipe.scale * (recipe.salient if row in salient.get(int(routed[1]), ()) else 1.0)
    return merge_block(
        name, row, anchor, old_tensor[row], None if arm_tensor is None else arm_tensor[row], recipe, scale, audit
    )


def run(variant: str) -> None:
    recipe = RECIPES[variant]
    wait_for_artifact(prefix_join(V02.path, DEFAULT_COMPLETE_MARKER))
    wait_for_artifact(prefix_join(OCT05.path, DEFAULT_COMPLETE_MARKER))
    base = CheckpointReader(V02)
    october = CheckpointReader(OCT05)
    arm = None
    if "undo" in recipe.directions:
        wait_for_artifact(prefix_join(ARM_A.path, DEFAULT_COMPLETE_MARKER))
        arm = CheckpointReader(ARM_A)
    headers = checkpoint_headers(base)
    layout = tensor_layout(headers)
    donor_layouts = {}
    for reader in ((october, arm) if arm is not None else (october,)):
        target = tensor_layout(checkpoint_headers(reader))
        missing = sorted(layout.keys() - target.keys())
        extra = sorted(target.keys() - layout.keys())
        mismatched = sorted(name for name in layout.keys() & target.keys() if layout[name][0] != target[name][0])
        if missing or extra or mismatched:
            raise ValueError(f"Misaligned checkpoint {reader.source.path}: {missing=}, {extra=}, {mismatched=}")
        donor_layouts[reader.source.path] = target
    if sum(bool(FROZEN_GATES.fullmatch(name)) for name in layout) != 3 * LAYERS:
        raise ValueError("Unexpected inventory of attention GatedNorm and gate tensors")
    experts = {name: spec for name, spec in layout.items() if EXPERT_NAME.fullmatch(name)}
    if len(experts) != 3 * LAYERS or any(shape[0] != EXPERTS for shape, _ in experts.values()):
        raise ValueError("Unexpected routed expert layout")

    salient = {}
    if recipe.density < 1:
        support_cap, change_cap = 0.25, 0.05 if variant == "m1-e" else 0.10
        support = routed_support(headers, cap=support_cap, seed=0)
    elif recipe.salient > 1:
        support, salient = activation_support(layout)
        support_cap, change_cap = 0.10, 0.10
    else:
        support = tuple(
            TensorSupport(name, None) for name in sorted(layout) if name in experts or EDITABLE.fullmatch(name)
        )
        support_cap, change_cap = 1.0, 1.0
    if any(layout[item.name][1] != "BF16" or FROZEN_GATES.fullmatch(item.name) for item in support):
        raise ValueError("The eligible support must be BF16 and exclude all attention gates")
    support_names = {item.name for item in support}
    frozen_dtype_differences = {}
    for source, target in donor_layouts.items():
        different = {name: (layout[name][1], target[name][1]) for name in layout if layout[name][1] != target[name][1]}
        if editable_differences := sorted(different.keys() & support_names):
            raise ValueError(f"{source} stores edited tensors in a different dtype: {editable_differences}")
        frozen_dtype_differences[source] = different
        logger.info("Preserving %d frozen tensors with donor dtype differences at %s", len(different), source)
    logger.info("Verified parent checkpoint layouts, with %d supported tensors for %s", len(support), variant)

    blocks = {}
    output = prefix_join(ROOT, variant)
    audit = export_constrained(
        base,
        output,
        support,
        support_cap,
        change_cap,
        partial(transform, october, arm, recipe, salient, blocks),
        resume_incomplete=True,
    )
    if sum(item["changed_scalars"] for item in blocks.values()) != audit["changed_elements"]:
        raise ValueError("Per-block change counts disagree with independent checkpoint readback")
    components = {}
    for name, (shape, _) in layout.items():
        component = name.split(".")
        key = ".".join(component[3:-1]) if name.startswith("model.layers.") else ".".join(component[:-1])
        counts = components.setdefault(key, {"scalars": 0, "changed_scalars": 0})
        counts["scalars"] += torch.Size(shape).numel()
    for block, item in blocks.items():
        key = ".".join(block.split(":")[0].split(".")[3:-1])
        components[key]["changed_scalars"] += item["changed_scalars"]
    audit.update(
        variant=variant,
        blocks=blocks,
        components=components,
        donor_path=OCT05.path,
        donor_revision=OCT05.revision,
        arm_a=ARM_A.path if arm is not None else None,
        arm_a_original=ARM_A_ORIGINAL if arm is not None else None,
        arm_a_revision=ARM_A.revision if arm is not None else None,
        calibration=ROUTING if salient else None,
        frozen_dtype_differences=frozen_dtype_differences,
    )
    finalize_constrained_export(audit, prefix_join(ROOT, f"provenance/{variant}.json"))
    logger.info("%s passed readback: %.6f%% changed", variant, audit["changed_percent"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=tuple(RECIPES))
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    configure_coreweave_s3()
    torch.set_num_threads(args.threads)
    run(args.variant)


if __name__ == "__main__":
    main()
