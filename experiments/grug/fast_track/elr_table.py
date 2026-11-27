# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node elt (ruling 2026-11-26, step (1) of the d512 ELR study): an arbitrary per-update angle sequence for
the Muon matrices (and optionally the head), read from a JSON table at start. numpy only, so the arm's parent process
can compute the same path for its metrics without touching JAX (the optimizer's ``table_schedule`` builds the float32
lookup from it)."""

import json
from pathlib import Path

import numpy as np

ELR_TABLE_RECIPE = "recipe"
ELR_TABLE_MAX = 4.0
"""The largest step a table may give, as a multiple of the peak. The 2026-11-26 ruling allows the model-derived early
overshoot above the peak (about 1.1-1.25x before u ~ 0.1) as part of the derived sequence; the cap only guards
against a malformed table. 2.0 at elt (aac97ba64); 4.0 since node sto, whose stability probe scans the early
first-bin factor up to 4x (its tables are elt_tables/sto_sequences.json)."""


def _resolve_table_path(path: str) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    root = Path(__file__).resolve().parents[3]  # experiments/grug/fast_track/elr_table.py -> repository root
    return root / p if (root / p).exists() else p


def table_fractions(entry: dict, key: str, steps: int, warmup_steps: int, file_n: int | None):
    """One group's per-update path of an ``elr_table`` entry, as fractions of the peak (float64, length ``steps``),
    or ``ELR_TABLE_RECIPE`` / None (absent: the group keeps its own schedule). Forms: ``key: "recipe"``;
    ``key: [per update]`` (length ``steps``); ``key + "_bins": [M]`` (node elm's piecewise-constant post-warmup bins:
    update t >= warmup takes bin ``min(floor((t - w) / (N - w) M), M - 1)``, elm.bins_to_path). Warmup updates are
    filled by the caller with the recipe's own values."""
    raw, bins = entry.get(key), entry.get(f"{key}_bins")
    if raw is not None and bins is not None:
        raise ValueError(f"elr_table entry gives both {key} and {key}_bins")
    if raw is None and bins is None:
        return None
    if isinstance(raw, str):
        if raw != ELR_TABLE_RECIPE:
            raise ValueError(f"elr_table {key} is a list or {ELR_TABLE_RECIPE!r}, got {raw!r}")
        return ELR_TABLE_RECIPE
    if raw is not None:
        out = np.asarray(raw, np.float64)
        if out.shape != (steps,) or (file_n is not None and file_n != steps):
            raise ValueError(f"elr_table {key}: a per-update list needs length {steps} (got {out.shape}, file N {file_n})")
    else:
        v = np.asarray(bins, np.float64)
        if v.ndim != 1 or not len(v):
            raise ValueError(f"elr_table {key}_bins must be a non-empty list")
        s = np.arange(steps, dtype=np.float64)
        idx = np.minimum(((s - warmup_steps) / (steps - warmup_steps) * len(v)).astype(int), len(v) - 1)
        out = np.where(s < warmup_steps, np.nan, v[np.clip(idx, 0, len(v) - 1)])
    post = out[warmup_steps:]
    if not np.all(np.isfinite(post)) or post.min() < 0.0 or post.max() > ELR_TABLE_MAX + 1e-12:
        raise ValueError(f"elr_table {key}: post-warmup fractions must lie in [0, {ELR_TABLE_MAX}] (of the peak)")
    return out


def load_elr_table(path: str, seq: str, steps: int, warmup_steps: int) -> dict:
    """Node elt: ``{"matrix": ..., "head": ...}`` for sequence ``seq`` of the JSON file at ``path`` (node elm's
    elm_sequences.json is read as is: ``{"N": .., "sequences": {name: {"matrix_bins": [...], "head_bins": [...]}}}``)."""
    data = json.loads(_resolve_table_path(path).read_text())
    seqs = data.get("sequences", {})
    if seq not in seqs:
        raise ValueError(f"elr_table {path}: no sequence {seq!r} (has {sorted(seqs)})")
    entry = seqs[seq]
    file_n = data.get("N")
    out = {k: table_fractions(entry, k, steps, warmup_steps, file_n) for k in ("matrix", "head")}
    if out["matrix"] is None:
        raise ValueError(f"elr_table {path}:{seq} gives no matrix path")
    out["recipe_last"] = recipe_last(entry)
    return out


def recipe_last(entry: dict) -> bool:
    """Node air: ``"recipe_last": true`` keeps the recipe's own (float32) value at the run's last update for the matrix
    path given as a list or bins, so a table whose terminal is the recipe's terminal matches it bitwise. Absent or false:
    the table's value (as before)."""
    raw = entry.get("recipe_last", False)
    if not isinstance(raw, bool):
        raise ValueError(f"elr_table recipe_last must be true or false, got {raw!r}")
    if raw and isinstance(entry.get("matrix"), str):
        raise ValueError("elr_table recipe_last needs a matrix list or bins (the recipe matrix is the recipe already)")
    return raw
