# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-neuron weight norms of a grug checkpoint's routed and shared experts, from the stored weights alone.

For every expert weight in the checkpoint (``.../mlp/expert_mlp/{w_gate,w_up,w_down}`` stacked ``[L, E, *, *]`` and
``.../shared/<i>/{w_up,w_down}`` stacked ``[L, *, *]``) it computes each hidden unit's norm: its input column for
``w_gate`` / ``w_up`` and its output row for ``w_down``. Per layer it prints the median, the smallest norm relative to
the median, and how many units fall below ``0.1x`` and ``0.01x`` of the median or are exactly zero. A unit whose
input or output norm is near zero reads or writes nothing.

    python -m experiments.grug.fast_track.neuron_norm_check --checkpoint <ckpt dir> [--checkpoint ...]
"""

import argparse
import asyncio

import numpy as np
import tensorstore as ts
from levanter.tensorstore_serialization import _create_ocdbt_spec, _list_ocdbt_keys

RELATIVE_THRESHOLDS = (0.1, 0.01)


def expert_keys(checkpoint: str) -> list[str]:
    keys = [k[: -len("/zarr.json")] for k in asyncio.run(_list_ocdbt_keys(checkpoint)) if k.endswith("/zarr.json")]
    return sorted(
        k
        for k in keys
        if k.startswith("params/")
        and (("/expert_mlp/" in k and k.rsplit("/", 1)[1] in ("w_gate", "w_up", "w_down")) or "/shared/" in k)
        and k.rsplit("/", 1)[1] in ("w_gate", "w_up", "w_down")
    )


def unit_norms(array: np.ndarray, name: str) -> np.ndarray:
    """One layer's per-unit norms: ``[E, R, I]`` / ``[D, J]`` inputs over their input axis, ``[E, I, D]`` / ``[J, D]``
    outputs over their output axis."""
    array = array.astype(np.float32)
    axis = array.ndim - 1 if name == "w_down" else array.ndim - 2
    return np.sqrt(np.sum(np.square(array), axis=axis))


def check(checkpoint: str) -> None:
    print(f"== {checkpoint}", flush=True)
    totals = {t: 0 for t in RELATIVE_THRESHOLDS}
    zeros = 0
    units = 0
    for key in expert_keys(checkpoint):
        name = key.rsplit("/", 1)[1]
        store = ts.open(_create_ocdbt_spec(checkpoint, key)).result()
        print(f"{key} {tuple(store.shape)}", flush=True)
        for layer in range(store.shape[0]):
            norms = unit_norms(store[layer].read().result(), name)
            med = float(np.median(norms))
            counts = {t: int((norms < t * med).sum()) for t in RELATIVE_THRESHOLDS}
            zero = int((norms == 0).sum())
            for t in RELATIVE_THRESHOLDS:
                totals[t] += counts[t]
            zeros += zero
            units += norms.size
            flag = "  <--" if counts[0.01] or zero else ""
            experts = ""
            if norms.ndim == 2:  # routed [E, I]: whole experts vs scattered units
                tiny_frac = np.mean(norms < 0.01 * med, axis=1)
                whole = tiny_frac > 0.9
                scattered = int((norms[~whole] < 0.01 * med).sum())
                experts = (
                    f" | experts >90% tiny {int(whole.sum())}, 10-90% {int(((tiny_frac > 0.1) & ~whole).sum())}; "
                    f"tiny units outside dead experts {scattered}"
                )
            print(
                f"  [{layer:2d}] median {med:.4g} min/median {norms.min() / med:.4f} "
                f"<0.1x {counts[0.1]} <0.01x {counts[0.01]} zero {zero} of {norms.size}{experts}{flag}",
                flush=True,
            )
    print(
        f"TOTAL {checkpoint}: {units} unit-weights, <0.1x median {totals[0.1]}, <0.01x {totals[0.01]}, zero {zeros}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", action="append", required=True)
    args = parser.parse_args()
    for checkpoint in args.checkpoint:
        check(checkpoint)


if __name__ == "__main__":
    main()
