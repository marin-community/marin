"""Warm-state trainer sizing that restores training state before admitting rollouts."""

import copy
import hashlib
import json
import random
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from io import BytesIO
from typing import Any, Protocol

import numpy as np
import torch
from torch.utils._pytree import tree_map
from skyrl_train.io import io

MAX_SIZING_REPLAY_BYTES = 256 * 1024 * 1024


class Stateful(Protocol):
    def state_dict(self) -> dict: ...

    def load_state_dict(self, state: dict) -> Any: ...


def load_sizing_replay_templates(manifest_uri: str, manifest_sha256: str) -> list[tuple[str, torch.Tensor]]:
    """Read the completed, hash-pinned router-only sizing fixtures."""
    with io.open_file(manifest_uri, "rb") as source:
        raw_manifest = source.read()
    if hashlib.sha256(raw_manifest).hexdigest() != manifest_sha256:
        raise ValueError("Trainer sizing replay-manifest SHA256 mismatch")
    manifest = json.loads(raw_manifest)
    if not manifest["verified_complete"] or not manifest["fixtures"]:
        raise ValueError("Trainer sizing requires a completed nonempty replay qualification manifest")
    templates = []
    total_bytes = 0
    for fixture in manifest["fixtures"]:
        with io.open_file(fixture["uri"], "rb") as source:
            raw_routes = source.read()
        total_bytes += len(raw_routes)
        if total_bytes > MAX_SIZING_REPLAY_BYTES:
            raise ValueError("Trainer sizing replay fixtures exceed 256 MiB")
        if hashlib.sha256(raw_routes).hexdigest() != fixture["sha256"]:
            raise ValueError("Trainer sizing replay-template SHA256 mismatch")
        with BytesIO(raw_routes) as payload:
            with np.load(payload, allow_pickle=False) as arrays:
                routes = torch.from_numpy(arrays["routes"].copy())
        templates.append((fixture["uri"], routes))
    return templates


def sizing_replay_routes(
    batch_size: int, response_tokens: int, layers: int, experts: int, topk: int
) -> torch.Tensor:
    """Build valid, balanced synthetic routes without sentinel or duplicate experts."""
    if topk > experts:
        raise ValueError("Synthetic replay topk exceeds the number of experts")
    token = torch.arange(response_tokens).view(1, -1, 1, 1)
    layer = torch.arange(layers).view(1, 1, -1, 1)
    choice = torch.arange(topk).view(1, 1, 1, -1)
    return ((token + layer + choice) % experts).expand(batch_size, -1, -1, -1).to(torch.int16).contiguous()


def sizing_captured_replay_routes(
    template: torch.Tensor, *, batch_size: int, response_tokens: int, layers: int, experts: int, topk: int
) -> torch.Tensor:
    """Extend a captured response's expert choices without balancing its load."""
    if template.ndim != 3 or tuple(template.shape[1:]) != (layers, topk) or not template.shape[0]:
        raise ValueError("Sizing replay template must contain nonempty [response, layers, topk] routes")
    if experts > 32768 or template.min().item() < 0 or template.max().item() >= experts:
        raise ValueError("Sizing replay template has invalid expert IDs")
    ordered = template.to(torch.int64).sort(dim=-1).values
    if (ordered[..., 1:] == ordered[..., :-1]).any():
        raise ValueError("Sizing replay template must contain complete distinct top-k choices, without sentinels")
    positions = torch.arange(response_tokens, device=template.device) % template.shape[0]
    return template[positions].unsqueeze(0).expand(batch_size, -1, -1, -1).to(torch.int16).contiguous()


def _cpu_snapshot(state: dict) -> dict:
    return tree_map(lambda value: value.detach().cpu().clone() if isinstance(value, torch.Tensor) else copy.deepcopy(value), state)


@contextmanager
def preserve_training_state(
    objects: Sequence[Stateful], *, optimizer_parameters: Sequence[torch.Tensor], cuda_devices: list[int]
) -> Iterator[None]:
    """Restore model/optimizer/scheduler and process RNG state after a sizing attempt.

    Snapshots live on the host so the memory check does not count another GPU copy of the model.
    Distributed RNG trackers must be preserved by the strategy alongside this process-local state.
    """
    states = [_cpu_snapshot(obj.state_dict()) for obj in objects]
    # DistributedOptimizer.state_dict() intentionally omits parameter-dependent state.
    # The caller supplies its underlying torch optimizers and their actual master shards.
    masters = [parameter.detach().cpu().clone() for parameter in optimizer_parameters]
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            try:
                yield
            finally:
                with torch.no_grad():
                    for parameter, original in zip(optimizer_parameters, masters, strict=True):
                        parameter.copy_(original)
                for obj, state in zip(objects, states, strict=True):
                    obj.load_state_dict(state)
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)


def warm_state_profile(
    valid_token_counts: Sequence[int],
    *,
    step: Callable[[int], None],
    measure: Callable[[int, Callable[[], None], bool], dict],
) -> list[dict]:
    """Initialize Adam once, then measure an optimizer-inclusive step for each token count."""
    if not valid_token_counts:
        raise ValueError("Trainer memory profile requires at least one token count")
    smallest = min(valid_token_counts)
    reports = [measure(smallest, lambda: step(smallest), False)]
    reports.extend(measure(tokens, lambda tokens=tokens: step(tokens), True) for tokens in valid_token_counts)
    return reports
