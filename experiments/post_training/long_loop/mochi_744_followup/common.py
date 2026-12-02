"""Shared helpers for the mochi .744 shaped-arm follow-up Iris CPU jobs.

Nothing here implements a loop detector: all detection code is imported from the
frozen replay package staged under frozen_replay/ (byte-identical copies of
mochi-loop-detector-replay/replay/{extensions.py,final_tables.py,pkg/}, sha256 in
frozen_replay/SHA256SUMS).
"""

from __future__ import annotations

import io
import json
import logging
import math
import numbers
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import torch
from rigging.filesystem.buckets import filesystem_for as _rigging_filesystem_for
from rigging.secrets import require_secret

logger = logging.getLogger(__name__)


def per_row_values(value, n: int):
    """Broadcast scalar metadata to n rows, or return the per-row sequence.

    Some steps persist response_length etc. as scalars (uniform batch) and others as
    per-row arrays; shapes that cannot be interpreted raise with the offending type.
    """
    if value is None:
        return None
    if isinstance(value, dict):
        raise ValueError(f"per-row metadata value is a dict with keys {sorted(value)[:8]}; unsupported")
    if isinstance(value, (numbers.Number, np.bool_, str, bytes)):
        return [value] * n
    if hasattr(value, "__len__"):
        return value
    raise ValueError(f"per-row metadata value has unsupported type {type(value).__name__}")


FROZEN_DIR = Path(__file__).resolve().parent / "frozen_replay"


def setup_frozen_replay():
    """Make the frozen replay modules importable, verbatim."""
    for path in (FROZEN_DIR / "pkg", FROZEN_DIR):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def load_privacy_drops() -> tuple[set[str], dict]:
    """Withheld (private/vendor) source ids from the Atlas statuses snapshot."""
    path = Path(__file__).resolve().parent / "atlas_privacy_drops.json"
    payload = json.loads(path.read_text())
    drops = payload["drops"]
    ids = {normalize_source(entry["id"]) for entry in drops}
    return ids, payload


def normalize_source(source: str) -> str:
    """Atlas ids use 'org:name'; trace data_source uses 'org/name'."""
    return source.replace(":", "/").strip().lower()


def source_is_withheld(source: str | None, withheld: set[str]) -> bool:
    if not source:
        return False
    return normalize_source(source) in withheld


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Wilson 95% score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (p, max(0.0, center - half), min(1.0, center + half))


class TrainingInputBatchStub(dict):
    """Unpickle stand-in for skyrl_train.training_batch.TrainingInputBatch.

    The dumps use TensorBatch.__reduce_ex__: (cls, (), state) with state
    {'batch_dict': {key: torch.save buffer}, 'batch_size', 'device', 'metadata'}.
    Restores into a dict subclass; no skyrl_train import required.
    """

    def __setstate__(self, state):
        if "batch_dict" not in state:
            raise ValueError(f"unexpected TrainingInputBatch pickle state keys: {sorted(state)}")
        for key, value in state["batch_dict"].items():
            self[key] = torch.load(io.BytesIO(value), map_location="cpu", weights_only=False)
        self.batch_size = state.get("batch_size")
        self.device = state.get("device")
        self.metadata = state.get("metadata")


class _GenericStub:
    """Attribute-restoring stand-in for other vendored classes in the pickles."""


_STUB_MODULES = ("skyrl_train", "skyrl_gym", "marinskyrl", "rolloutengine")


class _StubUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith(_STUB_MODULES):
            return TrainingInputBatchStub if name.endswith("Batch") else _GenericStub
        return super().find_class(module, name)


def load_training_input_pickle(fileobj) -> TrainingInputBatchStub:
    return _StubUnpickler(fileobj).load()


def resolve_key(
    batch: TrainingInputBatchStub, *, must_contain: tuple[str, ...], exclude: tuple[str, ...] = ()
) -> str | None:
    """First tensor key whose name contains every fragment in must_contain."""
    matches = [
        key
        for key in batch
        if batch[key] is not None
        and all(fragment in key for fragment in must_contain)
        and not any(fragment in key for fragment in exclude)
    ]
    return sorted(matches)[0] if matches else None


def metadata_list(batch: TrainingInputBatchStub, name: str):
    metadata = batch.metadata or {}
    return metadata.get(name)


def filesystem_for(url: str):
    fs, path = _rigging_filesystem_for(url)
    return fs, path


def write_json_report(fs, url: str, payload: dict) -> None:
    """Small JSON report to object storage (metadata only, stays in-region)."""
    with fs.open(url, "wb") as handle:
        handle.write(json.dumps(payload, indent=1, sort_keys=True).encode())


def hf_token() -> str:
    """Job secrets deliver HF_TOKEN (file-first with env fallback)."""
    try:
        return require_secret("HF_TOKEN")
    except Exception:
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise
        return token


def parse_steps_cell(cell: str) -> list[int]:
    """Parse '6,7,8' style step lists (used by CLI overrides)."""
    return [int(item) for item in cell.split(",") if item]


STEP_FILE_RE = re.compile(r"global_step_(\d+)_training_input\.pkl$")
