# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Frozen inputs shared by the Mochi full-token control (#13252) and PPO runs (#13247)."""

import hashlib
import io
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from filelock import FileLock
from marin.datakit.low_value.model import read_pinned_bytes, read_pinned_json
from rigging.filesystem.storage_path import prefix_join

from experiments.grug.moe_hero_ep.model import GrugModelConfig
from experiments.post_training.mochi_levanter.replay import PackedBatch, ReplayRow, pack_replay

MANIFEST_SHA256 = "e125c2c966211399213d49614a0d88471a9fc354fc48027fd0138e981400bb7b"
CONTROL_STEPS = (2, 3)
_ROUTES = "runs/da7-mochi-01a269e2-r1"
_PPO = "runs/da7-mochi-01a269e2-r2"
_ROUTE_MANIFESTS = {
    1: "3e3b12d1c22f9c744d8aabbd2a11802d262f7cd1cd81d83707c4c318798a3e06",
    2: "e4081536ef5e44c113ef233597023b20decdba19b25cfff7bb27b1a84f4d6e35",
    3: "0d8b1ff40c9d1d43e33b3372f67237ea52204413baa81c679d9f3bfa3eb8c5d7",
    4: "8b833e8edf03da2b0cb33b257712d3487ff465c87669fb707d224a6ea3536c96",
}
_DRIVER_DIGESTS = {
    2: "36d0fb62f872c3d60a8b5320de89e8c57be731a9dac732f65f7e2538f31b3e63",
    3: "c9d827d49c232b4fdd75208be5c8ac02b6cd7928e91e61bf603afecd94556619",
}


class ScoreSource(StrEnum):
    LEARNER = "learner"
    MEGATRON_REFERENCE = "megatron_reference"


def _table(root: str, step: int) -> tuple[pa.Table, int]:
    folder = prefix_join(root, "frozen-v1")
    manifest = read_pinned_json(prefix_join(folder, "manifest.json"), MANIFEST_SHA256)
    if not 1 <= step <= len(manifest["bank"]):
        raise ValueError(f"No archived replay for step {step}")
    entry = manifest["bank"][step - 1]
    data = read_pinned_bytes(prefix_join(folder, entry["filename"]), entry["sha256"])
    table = pq.read_table(io.BytesIO(data), use_threads=False)
    prompt = pc.list_value_length(table["prompt_token_ids"]).to_numpy()
    response = pc.list_value_length(table["response_token_ids"]).to_numpy()
    groups = Counter(table["native_uid"].to_pylist())
    if (
        entry["step"] != step
        or len(table) != entry["rows"]
        or len(groups) != entry["groups"]
        or len(set(groups.values())) != 1
        or response.sum() != entry["loss"]
        or (prompt + response).sum() != entry["nonpadding"]
    ):
        raise ValueError(f"Replay step {step} disagrees with the frozen batch manifest")
    return table, entry["pad_id"]


def _tokens(table: pa.Table, index: int) -> np.ndarray:
    return np.concatenate(
        (
            table["prompt_token_ids"][index].values.to_numpy(),
            table["response_token_ids"][index].values.to_numpy(),
        )
    )


def load_control(
    step: int, *, model: GrugModelConfig, sequence_length: int, batch_multiple: int, root: str
) -> PackedBatch:
    """Load a measured control update, preserving the original rollout order and every within-document pair."""
    if step not in CONTROL_STEPS:
        raise ValueError(f"Measured full-token control steps are {CONTROL_STEPS}")
    table, pad_id = _table(root, step)
    rows = []
    for index in range(len(table)):
        tokens = _tokens(table, index)
        rows.append(ReplayRow(tokens, np.ones(len(tokens) - 1, dtype=np.float32)))
    return pack_replay(rows, sequence_length=sequence_length, batch_multiple=batch_multiple, model=model, pad_id=pad_id)


def _read_routes(root: str, step: int, table: pa.Table, model: GrugModelConfig, cache: Path) -> np.ndarray:
    """Verify the frozen reconstructed Megatron routes and share their memory map across local ranks."""
    source = prefix_join(root, _ROUTES)
    digest = _ROUTE_MANIFESTS[step]
    manifest = read_pinned_json(prefix_join(source, f"routes/s{step}.json"), digest)
    ids = hashlib.sha256("\n".join(table["rollout_id"].to_pylist()).encode()).hexdigest()
    responses = int(pc.list_value_length(table["response_token_ids"]).to_numpy().sum())
    shape = (responses, model.num_layers, model.num_experts_per_token)
    if (
        manifest["ids"] != ids
        or manifest["step"] != step
        or manifest["geometry"]["experts"] != model.num_experts
        or tuple(manifest["shape"]) != shape
    ):
        raise ValueError("Reconstructed route manifest does not match the ordered rollouts and model")

    cache.mkdir(exist_ok=True, parents=True)
    path = cache / f"{digest}.i16"
    parts = manifest["parts"]
    if sum(part["bytes"] for part in parts) != np.prod(shape) * np.dtype("<i2").itemsize:
        raise ValueError("Route parts do not cover the complete response token array")
    # Chunk boundaries may split one token. Reassemble bytes before interpreting any expert IDs.
    with FileLock(str(path) + ".lock"):
        if not path.exists():
            with TemporaryDirectory(dir=cache) as tmp:
                staged = Path(tmp) / path.name
                target = np.memmap(staged, mode="w+", dtype="<i2", shape=shape)
                view = memoryview(target).cast("B")
                offsets = np.cumsum([0, *(part["bytes"] for part in parts)])

                def read_part(index: int):
                    part = parts[index]
                    data = read_pinned_bytes(prefix_join(source, part["key"]), part["sha256"])
                    view[offsets[index] : offsets[index + 1]] = data

                with ThreadPoolExecutor(max_workers=4) as pool:
                    list(pool.map(read_part, range(len(parts))))
                target.flush()
                staged.replace(path)
        else:
            with path.open("rb") as stream:
                for part in parts:
                    if hashlib.sha256(stream.read(part["bytes"])).hexdigest() != part["sha256"]:
                        raise ValueError(f"Corrupted cached route partition {part['key']}")
    return np.memmap(path, mode="r", dtype="<i2", shape=shape)


def check_ppo_pins(steps: Sequence[int]) -> None:
    """Fail before allocating the learner if any requested replay lacks immutable driver or route pins."""
    missing = set(steps) - (_DRIVER_DIGESTS.keys() & _ROUTE_MANIFESTS.keys())
    if not steps or missing:
        raise ValueError(f"Missing frozen Mochi PPO replay pins for steps {sorted(missing)}")


def load_ppo(
    step: int,
    *,
    model: GrugModelConfig,
    sequence_length: int,
    batch_multiple: int,
    route_cache: Path,
    scores: ScoreSource = ScoreSource.LEARNER,
    root: str,
) -> PackedBatch:
    """Replay the PPO inputs with reconstructed routes and finalized SkyRL advantages.

    The single-pass learner recomputes its old scores and TIS weights. Use MEGATRON_REFERENCE
    for a frozen-objective comparison with the archived two-forward control.
    """
    check_ppo_pins((step,))
    table, pad_id = _table(root, step)
    driver = prefix_join(root, f"{_PPO}/evidence/base1/s{step}/driver.npz")
    with np.load(io.BytesIO(read_pinned_bytes(driver, _DRIVER_DIGESTS[step])), allow_pickle=False) as archive:
        advantages = archive["advantages"]
        old = corrections = None
        if ScoreSource(scores) is ScoreSource.MEGATRON_REFERENCE:
            old = archive["action_log_probs"]
            corrections = archive["correction_weights"]
    size = (int(pc.list_value_length(table["response_token_ids"]).to_numpy().sum()),)
    if any(channel is not None and channel.shape != size for channel in (advantages, old, corrections)):
        raise ValueError("Archived PPO driver channels must cover every response token in row order")
    routes = _read_routes(root, step, table, model, route_cache)
    rows = []
    start = 0
    for index in range(len(table)):
        n = len(table["response_token_ids"][index].values)
        span = slice(start, start + n)
        rows.append(
            ReplayRow(
                tokens=_tokens(table, index),
                loss_mask=np.ones(n, dtype=np.float32),
                advantages=advantages[span],
                old_logprobs=None if old is None else old[span],
                rollout_logprobs=table["logprobs"][index].values.to_numpy(),
                replay_experts=routes[span],
                correction_weights=None if corrections is None else corrections[span],
            )
        )
        start += n
    return pack_replay(rows, sequence_length=sequence_length, batch_multiple=batch_multiple, model=model, pad_id=pad_id)
