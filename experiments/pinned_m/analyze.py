# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Measure routed neurons in a matched pair of final Belay checkpoints."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tensorstore as ts

# Physical layer order from the four model layouts. The last block is always MLA.
BUDGETS = {512: (6, 10767), 768: (8, 30389), 1024: (12, 39210), 1280: (16, 20023)}
THRESHOLD = 0.01


def layer_order(depth: int) -> list[str]:
    return ["MLA" if (i + 1) % 4 == 0 or i == depth - 1 else "KDA" for i in range(depth)]


def read_norms(base: dict, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a Zarr3/OCDBT checkpoint, reducing expert matrices in bounded slices."""

    def array(key: str) -> ts.TensorStore:
        store = {"driver": "ocdbt", "base": base, "path": key}
        return ts.open({"driver": "zarr3", "kvstore": store}, open=True, read=True, write=False).result()

    depth, steps = BUDGETS[width]
    if int(array("step").read().result()) != steps:
        raise ValueError(f"Expected the D{width} endpoint at {steps} updates")
    up = np.empty((depth, 384, 3 * width // 4), dtype=np.float64)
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
            expected = (len(indices), 384, *(dims if name == "w_up" else dims[::-1]))
            if tensor.shape != expected:
                raise ValueError(f"{name}: expected {expected}, got {tensor.shape}")
            for j in range(0, 384, 12):
                block = tensor[:, j : j + 12].read().result()
                if name == "w_up":
                    block = block.swapaxes(-2, -1)
                dest[indices, j : j + 12] = np.sqrt(np.einsum("...i,...i->...", block, block, dtype=np.float64))
    return up, down, gains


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
        for q, v in zip((1, 10, 50, 90, 99), np.percentile(values, [1, 10, 50, 90, 99]), strict=True):
            row[f"{label}_p{q}"] = float(v)
    return row


def summarize(width: int, arm: str, up: np.ndarray, down: np.ndarray, gains: np.ndarray) -> tuple[list, list, dict]:
    """Return per-expert, per-layer and pooled statistics without averaging percentages."""
    depth, steps = BUDGETS[width]
    if up.shape != down.shape or down.shape != (depth, 384, 3 * width // 4) or gains.shape != (depth, width // 2):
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
        for j in range(384):
            experts.append({**key, "expert": j, **statistics(up[i, j], down[i, j])})
    return (
        experts,
        layers,
        {**run, **statistics(up, down), "first_gain_relative": relative[0], "min_gain_relative": relative.min()},
    )


def write_tables(output: Path, rows: list[tuple[list, list, dict]]) -> None:
    """Write one table for each aggregation level."""
    output.mkdir(parents=True, exist_ok=True)
    for name, table in [
        ("experts", [r for e, _, _ in rows for r in e]),
        ("layers", [r for _, l, _ in rows for r in l]),
        ("summary", [s for _, _, s in rows]),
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
            rows.append(summarize(int(width), arm, *read_norms(bases[arm], int(width))))
    write_tables(args.output, rows)


if __name__ == "__main__":
    main()
