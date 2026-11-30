# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Inspect saved learner batches on regional CPUs without materializing dense routes."""

import argparse
import gc
import hashlib
import io
import json
import os
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

ROOT = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/mochi-lr-steps"
CASES = {
    "l10r": ("lr-1e-4-ratio/2026.11.29.736", range(13, 18)),
    "l10": ("lr-1e-4/2026.11.29.733", (13, 28, 29, 30, 31, 32, 33)),
}
FIXTURE_LIMIT_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True)
class StressFixture:
    row_index: int
    routes: np.ndarray
    source_rows: int


class SavedBatch:
    """Retain the exact TensorBatch pickle state without importing the trainer."""

    def __setstate__(self, state):
        self.state = state


class SavedRoutes:
    """Read the three-field compact-route pickle without dataset package imports."""

    def __setstate__(self, state):
        self.rows = state["rows"]
        self.response_len = state["response_len"]
        self.num_experts = state["num_experts"]


class BatchReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("skyrl_train.training_batch", "TrainingInputBatch"):
            return SavedBatch
        if (module, name) == ("skyrl_train.dataset.routed_expert_batch", "RoutedExpertRows"):
            return SavedRoutes
        return super().find_class(module, name)


def tensor(state, name):
    return torch.load(io.BytesIO(state["batch_dict"][name]), map_location="cpu", weights_only=False)


def distribution(values):
    values = np.asarray(values, dtype=np.int64)
    return {
        "min": int(values.min()),
        "max": int(values.max()),
        "mean": float(values.mean()),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "sum": int(values.sum()),
    }


def route_loads(rows, experts):
    layers = rows[0].shape[1]
    counts = np.zeros((layers, experts), dtype=np.int64)
    micro_max = np.zeros(layers, dtype=np.int64)
    micro_max_row = np.zeros(layers, dtype=np.int64)
    micro_imbalance = np.zeros(layers, dtype=np.float64)
    for index, row in enumerate(rows):
        # Native replay requires every layer to have a non-all-zero top-k row.
        # Expert zero remains valid when selected alongside another expert.
        captured = (row != 0).any(axis=-1).all(axis=-1)
        for layer in range(layers):
            ids = row[captured, layer, :].reshape(-1).astype(np.int64)
            valid = ids[(ids >= 0) & (ids < experts)]
            load = np.bincount(valid, minlength=experts)
            counts[layer] += load
            if load.max() > micro_max[layer]:
                micro_max[layer], micro_max_row[layer] = load.max(), index
            if load.sum():
                micro_imbalance[layer] = max(micro_imbalance[layer], float(load.max() / load.mean()))
    return [
        {
            "layer": layer,
            "assignments": int(load.sum()),
            "max": int(load.max()),
            "mean": float(load.mean()),
            "max_over_mean": float(load.max() / load.mean()) if load.sum() else None,
            "max_microbatch_expert_tokens": int(micro_max[layer]),
            "max_microbatch_row": int(micro_max_row[layer]),
            "max_microbatch_max_over_mean": float(micro_imbalance[layer]),
            "counts": load.tolist(),
        }
        for layer, load in enumerate(counts)
    ]


def inspect(uri):
    started = time.monotonic()
    with StoragePath(uri).open("rb") as source:
        batch = BatchReader(source).load()
    state = batch.state
    print(json.dumps({"uri": uri, "tensor_keys": sorted(state["batch_dict"])}), flush=True)
    attention = tensor(state, "attention_mask")
    lengths = attention.sum(-1).numpy().astype(np.int64)
    response = tensor(state, "response_mask")
    response_lengths = response.sum(-1).numpy().astype(np.int64)
    aligned = ((lengths + 7) // 8) * 8  # TP1, CP4: native alignment TP*CP*2.
    routes = state["routed_expert_rows"]
    assert routes is not None, "Expected compact router replay rows in these runs"
    loads = route_loads(routes.rows, routes.num_experts)
    result = {
        "uri": uri,
        "batch_size": state["batch_size"],
        "tensor_keys": sorted(state["batch_dict"]),
        "attention_shape": list(attention.shape),
        "response_shape": list(response.shape),
        "sequence_lengths": distribution(lengths),
        "response_lengths": distribution(response_lengths),
        "dense_attention_padding_fraction": 1 - float(lengths.sum() / attention.numel()),
        "packed_per_sequence_lengths": distribution(aligned),
        "cp4_local_tokens": distribution(aligned // 4),
        "alignment_padding_tokens": int((aligned - lengths).sum()),
        "driver_pad_rows": int(state["metadata"].get("pad_size", 0)),
        "microbatch_rows": 1,
        "longest_row_index": int(lengths.argmax()),
        "route_rows": len(routes.rows),
        "route_layers": routes.rows[0].shape[1],
        "num_experts": routes.num_experts,
        "route_response_lengths": distribution([len(r) for r in routes.rows]),
        "route_nbytes": sum(row.nbytes for row in routes.rows),
        "captured_response_rows": sum(int((row != 0).any(axis=-1).all(axis=-1).sum()) for row in routes.rows),
        "replay_layer_loads": loads,
        "scope": "Complete response replay; all-K-zero excluded. Prompt/fallback routing and scratch unobserved.",
    }
    result["seconds"] = time.monotonic() - started
    worst_load = max(loads, key=lambda layer: layer["max_microbatch_expert_tokens"])
    indices = {int(lengths.argmax()), worst_load["max_microbatch_row"]}
    fixtures = []
    for index in sorted(indices):
        row = routes.rows[index]
        captured = (row != 0).any(axis=-1).all(axis=-1)
        complete = np.ascontiguousarray(row[captured])
        if not len(complete):
            raise ValueError(f"Stress fixture row {index} has no complete replay positions")
        fixtures.append(StressFixture(index, complete, len(row)))
    return result, fixtures


def self_test():
    rows = [np.array([[[0, 1]], [[0, 1]], [[0, 2]]]), np.array([[[2, 3]], [[2, 3]]]), np.array([[[0, 0]]])]
    result = route_loads(rows, 4)[0]
    assert result["counts"] == [3, 2, 3, 2]
    assert result["max_microbatch_expert_tokens"] == 3
    assert result["max_microbatch_max_over_mean"] == 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--fixture-prefix")
    args = parser.parse_args()
    torch.set_num_threads(8)
    configure_coreweave_s3()
    self_test()
    manifest = {
        "source": os.environ["GIT_COMMIT"],
        "cases": [],
        "fixtures": [],
        "microbatch_geometry": "TP1/CP4/PP16; one sequence per microbatch",
    }
    fixture_bytes = 0
    for label, (run, steps) in CASES.items():
        for step in steps:
            uri = f"{ROOT}/{run}/exports/dumped_data/global_step_{step}_training_input.pkl"
            summary, fixtures = inspect(uri)
            result = {"case": label, "step": step, **summary}
            destination = f"{args.out}/{label}-step-{step}.json"
            StoragePath(destination).write_text(json.dumps(result) + "\n")
            manifest["cases"].append({"case": label, "step": step, "uri": destination})
            if args.fixture_prefix and (label, step) in {("l10r", 17), ("l10", 33)}:
                for fixture in fixtures:
                    buffer = io.BytesIO()
                    np.savez_compressed(buffer, routes=fixture.routes)
                    payload = buffer.getvalue()
                    fixture_bytes += len(payload)
                    if fixture_bytes > FIXTURE_LIMIT_BYTES:
                        raise ValueError("Router-only fixtures exceed the approved 256 MiB total")
                    target = f"{args.fixture_prefix}/{label}-step-{step}-row-{fixture.row_index}.npz"
                    StoragePath(target).write_bytes(payload)
                    manifest["fixtures"].append(
                        {
                            "uri": target,
                            "sha256": hashlib.sha256(payload).hexdigest(),
                            "bytes": len(payload),
                            "case": label,
                            "step": step,
                            "row_index": fixture.row_index,
                            "shape": list(fixture.routes.shape),
                            "dtype": str(fixture.routes.dtype),
                            "num_experts": result["num_experts"],
                            "source_route_rows": fixture.source_rows,
                            "sentinel_rows_removed": fixture.source_rows - len(fixture.routes),
                            "source_batch_uri": uri,
                            "scope": "Router choices only; no prompts, token IDs, weights or checkpoints",
                        }
                    )
                manifest["fixture_bytes"] = fixture_bytes
            StoragePath(f"{args.out}/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            print(
                json.dumps(
                    {
                        "case": label,
                        "step": step,
                        "sequences": result["sequence_lengths"],
                        "responses": result["response_lengths"],
                        "seconds": result["seconds"],
                    }
                ),
                flush=True,
            )
            gc.collect()
    output = Path("/tmp/oom-shapes-manifest.json")
    output.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
