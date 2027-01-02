# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Measure routed neurons in a matched pair of final Belay checkpoints."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import tensorstore as ts

CHECKPOINTS = json.loads(Path(__file__).with_name("checkpoints.json").read_text())["widths"]
BUDGETS = {int(width): (record["depth"], record["steps"]) for width, record in CHECKPOINTS.items()}
THRESHOLD = 0.01
NUM_EXPERTS = 384
EXPERTS_PER_READ = 12
PERCENTILES = (1, 10, 50, 90, 99)


class Measurements(NamedTuple):
    up: np.ndarray
    down: np.ndarray
    gains: np.ndarray


class Tables(NamedTuple):
    experts: list[dict]
    layers: list[dict]
    summary: dict


def layer_order(depth: int) -> list[str]:
    return ["MLA" if (i + 1) % 4 == 0 or i == depth - 1 else "KDA" for i in range(depth)]


def verify_checkpoint(base: dict, width: str, arm: str) -> None:
    """Reject a different endpoint even if its shapes and update count match."""
    expected = CHECKPOINTS[width][arm]["manifest_ocdbt_sha256"]
    manifest = ts.KvStore.open(base).result().read(b"manifest.ocdbt").result()
    if manifest.state != "value" or hashlib.sha256(manifest.value).hexdigest() != expected:
        raise ValueError(f"D{width} {arm} requires the original manifest.ocdbt with SHA-256 {expected}")


def read_norms(base: dict, width: int) -> Measurements:
    """Return incoming column norms, outgoing row norms and latent gains in model layer order."""

    def array(key: str) -> ts.TensorStore:
        store = {"driver": "ocdbt", "base": base, "path": key}
        return ts.open({"driver": "zarr3", "kvstore": store}, open=True, read=True, write=False).result()

    depth, steps = BUDGETS[width]
    if int(array("step").read().result()) != steps:
        raise ValueError(f"Expected the D{width} endpoint at {steps} updates")
    up = np.empty((depth, NUM_EXPERTS, 3 * width // 4), dtype=np.float64)
    down = np.empty_like(up)
    gains = np.empty((depth, width // 2), dtype=np.float64)
    for kind, stack in [("MLA", "stacked_blocks"), ("KDA", "kda_blocks")]:
        indices = [i for i, name in enumerate(layer_order(depth)) if name == kind]
        root = f"params/{stack}/stacked/mlp"
        weight = array(f"{root}/latent_norm/weight")
        if weight.shape != (len(indices), width // 2):
            raise ValueError(f"Unexpected gain shape {weight.shape}")
        gains[indices] = weight.read().result()
        for name, dest in [("w_up", up), ("w_down", down)]:
            tensor = array(f"{root}/expert_mlp/{name}")
            dims = (width // 2, 3 * width // 4)
            expected = (len(indices), NUM_EXPERTS, *(dims if name == "w_up" else dims[::-1]))
            if tensor.shape != expected:
                raise ValueError(f"{name}: expected {expected}, got {tensor.shape}")
            for j in range(0, NUM_EXPERTS, EXPERTS_PER_READ):
                block = tensor[:, j : j + EXPERTS_PER_READ].read().result()
                if name == "w_up":
                    block = block.swapaxes(-2, -1)
                dest[indices, j : j + EXPERTS_PER_READ] = np.sqrt(
                    np.einsum("...i,...i->...", block, block, dtype=np.float64)
                )
    return Measurements(up=up, down=down, gains=gains)


def statistics(up: np.ndarray, down: np.ndarray) -> dict:
    """Summarize corresponding incoming columns and outgoing rows."""
    small = down < THRESHOLD
    row = {
        "neurons": down.size,
        "near": int(small.sum()),
        "fraction": float(small.mean()),
        "up_near": int((up < THRESHOLD).sum()),
        "both": int(((up < THRESHOLD) & small).sum()),
    }
    for label, values in [("up", up), ("down", down)]:
        for q, v in zip(PERCENTILES, np.percentile(values, PERCENTILES), strict=True):
            row[f"{label}_p{q}"] = float(v)
    return row


def summarize(width: int, arm: str, measurements: Measurements) -> Tables:
    """Return per-expert, per-layer and pooled statistics without averaging percentages."""
    depth, steps = BUDGETS[width]
    up, down, gains = measurements
    if (
        up.shape != down.shape
        or down.shape != (depth, NUM_EXPERTS, 3 * width // 4)
        or gains.shape != (depth, width // 2)
    ):
        raise ValueError("Unexpected expert or gain dimensions")
    if not all(np.isfinite(x).all() for x in (up, down, gains)):
        raise ValueError("Nonfinite checkpoint measurements")
    rms = np.sqrt(np.mean(np.square(gains, dtype=np.float64), axis=1))
    if np.median(rms) == 0:
        raise ValueError("Zero median latent gain")
    relative = rms / np.median(rms)
    run = {"width": width, "arm": arm, "steps": steps}
    layers = []
    experts = []
    for i, kind in enumerate(layer_order(depth)):
        key = {**run, "layer": i, "stack": kind}
        fractions = (down[i] < THRESHOLD).mean(axis=1)
        layers.append(
            {
                **key,
                **statistics(up[i], down[i]),
                "gain_rms": rms[i],
                "gain_relative": relative[i],
                "affected_experts": int((fractions > 0).sum()),
                "expert_p50": np.median(fractions),
                "expert_p90": np.percentile(fractions, 90),
                "expert_max": fractions.max(),
            }
        )
        for j in range(NUM_EXPERTS):
            experts.append({**key, "expert": j, **statistics(up[i, j], down[i, j])})
    return Tables(
        experts=experts,
        layers=layers,
        summary={**run, **statistics(up, down), "first_gain_relative": relative[0], "min_gain_relative": relative.min()},
    )


def write_tables(output: Path, rows: list[Tables]) -> None:
    """Write one table for each aggregation level."""
    output.mkdir(parents=True, exist_ok=True)
    for name, table in [
        ("experts", [r for t in rows for r in t.experts]),
        ("layers", [r for t in rows for r in t.layers]),
        ("summary", [t.summary for t in rows]),
    ]:
        with (output / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON mapping widths to M and Pinned M TensorStore base specs")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for width, bases in json.loads(args.manifest.read_text()).items():
        for arm in ("M", "Pinned M"):
            verify_checkpoint(bases[arm], width, arm)
            rows.append(summarize(int(width), arm, read_norms(bases[arm], int(width))))
    write_tables(args.output, rows)


if __name__ == "__main__":
    main()
