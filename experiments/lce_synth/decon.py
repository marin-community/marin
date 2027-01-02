# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Decontamination: frozen eval shingle manifests and the build-time check.

Two halves:

* ``build_manifest`` hashes the token-level 13-grams of an eval corpus once, keeps
  the grams whose hash passes a sampling modulus (1/``SAMPLE_MOD`` of them), and
  writes a sorted ``uint64`` array plus a metadata record. The generator never
  reads eval data; it reads this frozen manifest.
* ``DeconChecker`` hashes a sample's 13-grams the same way and intersects. A
  single surviving hit for a fully template-generated sample means a template
  leak or a vocabulary collision, and it fails the build.

Sampling is applied identically on both sides, so a 13-gram present in both sets
is present in both sampled sets or neither, and a real leak produces many hits
rather than one. Two honest limits: a gram the modulus discards is invisible, and
manifests larger than the size cap are subsampled once more by rank.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.lce_synth.text import HFTokenCounter

logger = logging.getLogger(__name__)

NGRAM_SIZE = 13
SHINGLES_FILE = "shingles.npy"
MANIFEST_META_FILE = "meta.json"
SAMPLE_MOD = 64
HASH_MULTIPLIER = np.uint64(1_000_003)
MAX_MANIFEST_GRAMS = 6_000_000
# Manifest entries are long; consuming them in batches keeps memory bounded.
ENCODE_BATCH = 8


class DeconIndex(Protocol):
    """The decontamination check a shard builder needs from a frozen manifest set."""

    @property
    def names(self) -> list[str]:
        """The eval names that were loaded."""

    def check_ids(self, token_ids: np.ndarray) -> dict[str, int]:
        """Hits per eval manifest for one sample's token ids."""


def hash_ngrams(token_ids: np.ndarray, *, n: int = NGRAM_SIZE, sample_mod: int = SAMPLE_MOD) -> np.ndarray:
    """Sampled, deduplicated 64-bit hashes of the token ``n``-grams of ``token_ids``."""
    ids = np.asarray(token_ids, dtype=np.uint64)
    if ids.size < n:
        return np.empty(0, dtype=np.uint64)
    windows = ids.size - n + 1
    hashes = np.zeros(windows, dtype=np.uint64)
    for offset in range(n):
        hashes *= HASH_MULTIPLIER
        hashes += ids[offset : offset + windows]
    if sample_mod > 1:
        hashes = hashes[hashes % np.uint64(sample_mod) == 0]
    return np.unique(hashes)


@dataclass(frozen=True)
class ManifestMeta:
    """The provenance stored beside a manifest array."""

    name: str
    revision: str
    documents: int
    tokens: int
    grams: int
    sample_mod: int
    ngram_size: int
    note: str = ""

    def to_json(self) -> str:
        return json.dumps(
            {
                "name": self.name,
                "revision": self.revision,
                "documents": self.documents,
                "tokens": self.tokens,
                "grams": self.grams,
                "sample_mod": self.sample_mod,
                "ngram_size": self.ngram_size,
                "note": self.note,
            },
            indent=2,
        )


def build_manifest(
    *,
    name: str,
    revision: str,
    texts: Iterable[str],
    output_prefix: str,
    counter: HFTokenCounter,
    note: str = "",
    sample_mod: int = SAMPLE_MOD,
) -> ManifestMeta:
    """Hash an eval corpus into a frozen manifest under ``output_prefix``."""
    collected: list[np.ndarray] = []
    documents = 0
    tokens = 0
    batch: list[str] = []

    def consume(documents_batch: list[str]) -> None:
        nonlocal documents, tokens, collected
        encoded = counter.encode_many([text for text in documents_batch if text])
        for ids in encoded:
            array = np.asarray(ids, dtype=np.int32)
            documents += 1
            tokens += int(array.size)
            collected.append(hash_ngrams(array, sample_mod=sample_mod))
        if documents % 200 < ENCODE_BATCH:
            logger.info("%s: %s documents, %s tokens", name, documents, tokens)
        if sum(part.size for part in collected) > 4 * MAX_MANIFEST_GRAMS:
            collected = [np.unique(np.concatenate(collected))]

    for text in texts:
        batch.append(text)
        if len(batch) >= ENCODE_BATCH:
            consume(batch)
            batch = []
    if batch:
        consume(batch)
    if collected:
        grams = np.unique(np.concatenate(collected))
    else:
        grams = np.empty(0, dtype=np.uint64)
    if grams.size > MAX_MANIFEST_GRAMS:
        step = int(np.ceil(grams.size / MAX_MANIFEST_GRAMS))
        grams = grams[::step]
    meta = ManifestMeta(
        name=name,
        revision=revision,
        documents=documents,
        tokens=tokens,
        grams=int(grams.size),
        sample_mod=sample_mod,
        ngram_size=NGRAM_SIZE,
        note=note,
    )
    directory = prefix_join(output_prefix, f"{name}@{revision}")
    StoragePath(prefix_join(directory, SHINGLES_FILE)).write_bytes(grams.tobytes())
    StoragePath(prefix_join(directory, MANIFEST_META_FILE)).write_text(meta.to_json())
    return meta


class DeconChecker:
    """Checks a sample's sampled 13-grams against frozen eval manifests.

    Each manifest keeps the modulus it was built with, so a tiny corpus (the
    RULER template literals) can be indexed exhaustively while a 555M-token
    corpus is sampled.
    """

    def __init__(self, manifests: dict[str, tuple[np.ndarray, int]]):
        self._manifests = {name: (np.sort(grams), mod) for name, (grams, mod) in manifests.items()}

    @classmethod
    def load(cls, manifests_prefix: str, names: Iterable[str]) -> DeconChecker:
        """Load every manifest named ``name@revision`` under the prefix.

        If an eval has more than one revision on disk, the last one in path order
        wins; the other revisions are not merged.
        """
        loaded: dict[str, tuple[np.ndarray, int]] = {}
        for name in names:
            for directory in sorted(
                str(path) for path in StoragePath(prefix_join(manifests_prefix, f"{name}@*")).glob()
            ):
                gram_path = prefix_join(directory, SHINGLES_FILE)
                meta_path = prefix_join(directory, MANIFEST_META_FILE)
                for required in (gram_path, meta_path):
                    if not StoragePath(required).exists():
                        raise ValueError(f"{name} manifest at {directory} is missing {required}")
                meta = json.loads(StoragePath(meta_path).read_text())
                for key in ("ngram_size", "sample_mod"):
                    if key not in meta:
                        raise ValueError(f"{name} manifest at {directory} has no {key}")
                if int(meta["ngram_size"]) != NGRAM_SIZE:
                    raise ValueError(
                        f"{name} manifest uses {meta['ngram_size']}-grams; this checker hashes {NGRAM_SIZE}"
                    )
                with StoragePath(gram_path).open("rb") as handle:
                    grams = np.frombuffer(handle.read(), dtype=np.uint64)
                loaded[name] = (grams, int(meta["sample_mod"]))
        return cls(loaded)

    @property
    def names(self) -> list[str]:
        return sorted(self._manifests)

    def check_ids(self, token_ids: np.ndarray) -> dict[str, int]:
        """Hits per eval manifest for one sample's token ids."""
        ids = np.asarray(token_ids, dtype=np.int32)
        cache: dict[int, np.ndarray] = {}
        hits: dict[str, int] = {}
        for name, (manifest, mod) in self._manifests.items():
            if mod not in cache:
                cache[mod] = hash_ngrams(ids, sample_mod=mod)
            grams = cache[mod]
            if grams.size == 0:
                hits[name] = 0
                continue
            positions = np.searchsorted(manifest, grams)
            in_range = positions < manifest.size
            matches = in_range & (manifest[np.minimum(positions, manifest.size - 1)] == grams)
            hits[name] = int(matches.sum())
        return hits
