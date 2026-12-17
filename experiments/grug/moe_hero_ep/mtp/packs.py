# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Packed rows of tokenized documents with loss masks: the MTP trainer's data format.

A data directory holds

    tokens.npy          int32, every document's tokens back to back
    loss_mask.npy       uint8, 1 on the tokens in the loss (assistant tokens), aligned with tokens.npy
    seq_offsets.npy     int64, document d is tokens[offsets[d]:offsets[d + 1]]
    packs_train.json    {"pack_len": L, "packs": [[document ids of row 0], ...]}
    packs_val.json      the same for the held-out rows

A row is one pack of L positions. Each document of n tokens contributes its n - 1 inputs x[:-1] with labels x[1:],
so a pack budgets sum(n - 1) <= L. Each document keeps its own segment id; a row's label weight is its label's loss
mask. The tail after the last document has segment id -1 and weight 0.
"""

import bisect
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

SPLITS = ("train", "val")


class PackedRow(NamedTuple):
    tokens: np.ndarray
    labels: np.ndarray
    segment_ids: np.ndarray
    loss_weight: np.ndarray


class PackedRows:
    """One split of a packed data directory."""

    def __init__(self, path: str | Path, split: str):
        p = Path(path)
        meta = json.loads((p / f"packs_{split}.json").read_text())
        self.pack_len = int(meta["pack_len"])
        self.packs: list[list[int]] = meta["packs"]
        self.tokens = np.load(p / "tokens.npy", mmap_mode="r")
        self.mask = np.load(p / "loss_mask.npy", mmap_mode="r")
        self.offsets = np.load(p / "seq_offsets.npy")
        lengths = np.diff(self.offsets)
        self.num_tokens = np.array([int(sum(int(lengths[d]) - 1 for d in pack)) for pack in self.packs])

    def __len__(self) -> int:
        return len(self.packs)

    def row(self, i: int) -> PackedRow:
        L = self.pack_len
        tok = np.zeros(L, np.int32)
        lab = np.zeros(L, np.int32)
        seg = np.full(L, -1, np.int32)
        lw = np.zeros(L, np.float32)
        at = 0
        for d, doc in enumerate(self.packs[i]):
            lo, hi = int(self.offsets[doc]), int(self.offsets[doc + 1])
            n = hi - lo - 1
            if at + n > L:
                raise ValueError(f"pack {i} overflows its {L} positions")
            tok[at : at + n] = self.tokens[lo : hi - 1]
            lab[at : at + n] = self.tokens[lo + 1 : hi]
            seg[at : at + n] = d
            lw[at : at + n] = self.mask[lo + 1 : hi]
            at += n
        return PackedRow(tok, lab, seg, lw)


def pack_documents(lengths: list[int], pack_len: int) -> list[list[int]]:
    """Best-fit decreasing: document ids grouped into packs of sum(n - 1) <= pack_len positions."""
    order = sorted(range(len(lengths)), key=lambda d: -lengths[d])
    packs: list[list[int]] = []
    free: list[tuple[int, int]] = []  # (free positions, pack id), sorted
    for d in order:
        need = lengths[d] - 1
        if need > pack_len:
            raise ValueError(f"document {d} has {lengths[d]} tokens, more than a pack of {pack_len} positions holds")
        at = bisect.bisect_left(free, (need, -1))
        if at == len(free):
            packs.append([d])
            room, pack = pack_len - need, len(packs) - 1
        else:
            room, pack = free.pop(at)
            packs[pack].append(d)
            room -= need
        if room > 1:  # a document needs at least two tokens
            bisect.insort(free, (room, pack))
    return packs


def write_packed_rows(
    output: str | Path,
    documents: list[tuple[np.ndarray, np.ndarray]],
    *,
    pack_len: int,
    validation_documents: int,
    seed: int,
) -> dict[str, int]:
    """Write `documents` ((tokens, loss mask) pairs) as a packed data directory; returns the rows per split.

    The first `validation_documents` documents of a seeded shuffle form the validation split.
    """
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    tokens = np.concatenate([np.asarray(t, np.int32) for t, _ in documents])
    mask = np.concatenate([np.asarray(m, np.uint8) for _, m in documents])
    offsets = np.concatenate([[0], np.cumsum([len(t) for t, _ in documents])]).astype(np.int64)
    np.save(out / "tokens.npy", tokens)
    np.save(out / "loss_mask.npy", mask)
    np.save(out / "seq_offsets.npy", offsets)
    order = np.random.default_rng(seed).permutation(len(documents))
    ids = {"val": order[:validation_documents].tolist(), "train": order[validation_documents:].tolist()}
    rows = {}
    for split in SPLITS:
        lengths = [len(documents[d][0]) for d in ids[split]]
        packs = [[ids[split][i] for i in pack] for pack in pack_documents(lengths, pack_len)]
        (out / f"packs_{split}.json").write_text(json.dumps({"pack_len": pack_len, "packs": packs}))
        rows[split] = len(packs)
    return rows
