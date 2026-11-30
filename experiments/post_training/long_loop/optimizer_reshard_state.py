# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bounded comparisons for a native optimizer checkpoint round trip."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch

COMPARISON_ELEMENTS = 4 * 1024 * 1024


@dataclass(frozen=True)
class StateComparison:
    tensors: int = 0
    elements: int = 0


def tensor_chunks(value: torch.Tensor):
    """Yield bounded views, including noncontiguous parameter tensors."""
    if value.numel() <= COMPARISON_ELEMENTS:
        yield value
        return
    rows = max(1, COMPARISON_ELEMENTS // (value.numel() // value.shape[0]))
    for chunk in value.split(rows, dim=0):
        if chunk.numel() > COMPARISON_ELEMENTS:
            yield from tensor_chunks(chunk.squeeze(0))
        else:
            yield chunk


def compare_checkpoint_state(observed: object, expected: object, path: str = "state") -> StateComparison:
    """Require exact state equality; report the first changed field without tensor contents."""
    if isinstance(expected, torch.Tensor):
        if (
            not isinstance(observed, torch.Tensor)
            or observed.shape != expected.shape
            or observed.dtype != expected.dtype
        ):
            raise ValueError(f"Checkpoint tensor schema changed at {path}")
        for left, right in zip(tensor_chunks(observed), tensor_chunks(expected), strict=True):
            actual = left.detach().to(device="cpu")
            if not torch.equal(actual, right.detach().to(device="cpu")):
                difference = actual.double() - right.detach().to(device="cpu", dtype=torch.float64)
                raise ValueError(f"Checkpoint tensor changed at {path}; max_abs={difference.abs().max().item()}")
        return StateComparison(1, expected.numel())
    if isinstance(expected, np.ndarray):
        if not isinstance(observed, np.ndarray) or not np.array_equal(observed, expected):
            raise ValueError(f"Checkpoint RNG array changed at {path}")
        return StateComparison()
    if isinstance(expected, Mapping):
        if not isinstance(observed, Mapping) or observed.keys() != expected.keys():
            raise ValueError(f"Checkpoint mapping keys changed at {path}")
        pairs = [(observed[key], value, f"{path}.{key}") for key, value in expected.items()]
    elif isinstance(expected, Sequence) and not isinstance(expected, (str, bytes)):
        if type(observed) is not type(expected) or len(observed) != len(expected):
            raise ValueError(f"Checkpoint sequence changed at {path}")
        pairs = [
            (left, right, f"{path}[{index}]") for index, (left, right) in enumerate(zip(observed, expected, strict=True))
        ]
    else:
        if observed != expected:
            raise ValueError(f"Checkpoint scalar changed at {path}")
        return StateComparison()
    children = [compare_checkpoint_state(left, right, name) for left, right, name in pairs]
    return StateComparison(sum(child.tensors for child in children), sum(child.elements for child in children))
