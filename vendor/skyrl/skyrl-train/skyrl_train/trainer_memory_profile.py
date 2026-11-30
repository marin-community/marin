"""Warm-state trainer sizing that restores training state before admitting rollouts."""

import hashlib
import json
import random
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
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
    template = template.to(torch.int64)
    if experts > 32768 or template.min().item() < 0 or template.max().item() >= experts:
        raise ValueError("Sizing replay template has invalid expert IDs")
    ordered = template.sort(dim=-1).values
    if (ordered[..., 1:] == ordered[..., :-1]).any():
        raise ValueError("Sizing replay template must contain complete distinct top-k choices, without sentinels")
    positions = torch.arange(response_tokens, device=template.device) % template.shape[0]
    return template[positions].unsqueeze(0).expand(batch_size, -1, -1, -1).to(torch.int16).contiguous()


@contextmanager
def preserve_training_state(
    objects: Sequence[Stateful], *, optimizer_parameters: Sequence[torch.Tensor], cuda_devices: list[int]
) -> Iterator[None]:
    """Restore model/optimizer/scheduler and process RNG state after a sizing attempt.

    Snapshots live on local disk; serialization stages one storage at a time and
    mmap restoration avoids holding another complete model/optimizer in RAM.
    Distributed RNG trackers must be preserved by the strategy alongside this process-local state.
    """
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    with tempfile.TemporaryDirectory(prefix="trainer-sizing-state-") as directory:
        paths = [Path(directory) / f"state-{index}.pt" for index in range(len(objects))]
        for obj, path in zip(objects, paths, strict=True):
            torch.save(obj.state_dict(), path)
        # DistributedOptimizer.state_dict() omits master parameters. Serialize the
        # supplied shards directly rather than retaining another CPU clone of each.
        master_path = Path(directory) / "masters.pt"
        torch.save([parameter.detach() for parameter in optimizer_parameters], master_path)
        try:
            with torch.random.fork_rng(devices=cuda_devices):
                try:
                    yield
                finally:
                    masters = torch.load(master_path, mmap=True, map_location="cpu", weights_only=False)
                    with torch.no_grad():
                        for parameter, original in zip(optimizer_parameters, masters, strict=True):
                            parameter.copy_(original)
                    del masters
                    for obj, path in zip(objects, paths, strict=True):
                        state = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
                        obj.load_state_dict(state)
                        del state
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
