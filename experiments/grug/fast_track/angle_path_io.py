# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node htx: the angle-path history file (``angle_path.py``), JAX-free so an arm's parent process and the
CPU read can load it without touching an accelerator.

One .npz per run: ``angle`` / ``inner_angle`` / ``radial`` (num_steps x slices, float32), ``count`` (updates done),
``keys`` (each Muon leaf's key path), ``nslices`` (its slices), ``names`` (its readable name), ``mode``, ``nodir``,
``source`` (a replay's source URL)."""

from __future__ import annotations

import io

import numpy as np

PATH_MODES = ("log", "replay")
PATH_LABELS = ("muonh", "muonh_radial", "kda_beta", "kda_beta_radial")
FIELDS = ("angle", "inner_angle", "radial")


def _read_bytes(url: str) -> bytes:
    if "://" in url:
        from rigging.filesystem.storage_path import StoragePath

        return StoragePath(url).read_bytes()
    with open(url, "rb") as f:
        return f.read()


def _write_bytes(url: str, payload: bytes) -> None:
    if "://" in url:
        from rigging.filesystem.storage_path import StoragePath

        StoragePath(url).write_bytes(payload)
        return
    with open(url, "wb") as f:
        f.write(payload)


def write_npz(urls: list[str], arrays: dict) -> None:
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    payload = buf.getvalue()
    for url in urls:
        try:
            _write_bytes(url, payload)
        except Exception as exc:  # noqa: BLE001
            print(f"[angle_path] could not write {url}: {exc!r}", flush=True)


def read_npz(url: str) -> dict:
    with np.load(io.BytesIO(_read_bytes(url)), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def per_leaf(data: dict, field: str = "angle") -> dict[str, np.ndarray]:
    """key path -> (num_steps, slices) of ``field``."""
    out, start = {}, 0
    values = data[field]
    for key, n in zip(data["keys"].tolist(), data["nslices"].tolist(), strict=True):
        out[str(key)] = np.ascontiguousarray(values[:, start:start + int(n)], np.float32)
        start += int(n)
    if start != values.shape[1]:
        raise ValueError(f"angle path file: nslices sum {start} != {values.shape[1]} columns")
    return out


def read_source(url: str, num_steps: int) -> dict[str, np.ndarray]:
    """A finished ``log`` run's per-leaf angle table; raises when it is missing, a replay, or incomplete."""
    data = read_npz(url)
    if str(data["mode"]) != "log":
        raise ValueError(f"angle path source {url} is a {str(data['mode'])!r} history, not a log one")
    if int(data["count"]) < num_steps or data["angle"].shape[0] != num_steps:
        raise ValueError(f"angle path source {url}: {int(data['count'])} of {data['angle'].shape[0]} updates done; "
                         f"this run needs {num_steps}")  # fmt: skip
    return per_leaf(data, "angle")


__all__ = ["FIELDS", "PATH_LABELS", "PATH_MODES", "per_leaf", "read_npz", "read_source", "write_npz"]
