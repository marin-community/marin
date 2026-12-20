# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic, eval-disjoint vocabularies for the LCE synthetic generators.

Every identifier is derived from a hash of ``(VOCAB_VERSION, namespace, split,
index)``, so a rerun reproduces the same names and a version bump rotates them.
Names are syllable assemblies with consonant clusters that english text rarely
produces, which keeps them clear of eval entity lists and ordinary prose.

Splits hash in a split salt, so the ``dev`` and ``train`` name spaces are
distinct and a template-memorized model is not scored by a leaked vocabulary.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass

VOCAB_VERSION = "2026.12.19.v1"

# Indices per split. The windows are wide enough that a shard never exhausts one.
SPLIT_INDEX_BASE = {"train": 0, "dev": 500_000, "internal_test": 900_000}
SPLIT_SALT = {"train": "t", "dev": "d", "internal_test": "i"}

ONSETS = (
    "b",
    "d",
    "f",
    "g",
    "k",
    "l",
    "m",
    "n",
    "p",
    "r",
    "s",
    "t",
    "v",
    "z",
    "br",
    "dr",
    "gl",
    "kr",
    "pl",
    "sk",
    "tr",
    "vl",
    "zh",
    "thr",
    "skr",
)
VOWELS = ("a", "e", "i", "o", "u", "ae", "ei", "ou", "ia")
CODAS = ("b", "d", "g", "k", "l", "m", "n", "r", "s", "t", "x", "sk", "rn", "lt")

SERVICE_NAMES = ("svc", "pipe", "cluster", "queue")

# A metric's unit is part of its identity; sampling them independently produced
# "p99_latency_ms: 988 events/min", which is not text a reader could trust.
METRIC_UNITS = {
    "p50_latency_ms": "ms",
    "p99_latency_ms": "ms",
    "error_rate_bps": "bps",
    "queue_depth": "rows",
    "replica_count": "replicas",
    "commit_lag_s": "s",
    "checkpoint_bytes": "MiB",
    "gc_pause_ms": "ms",
    "retry_budget": "retries",
    "ingest_rows": "rows",
}
METRIC_NAMES = tuple(METRIC_UNITS)
# Ticket indices stay inside a range that keeps six hex digits.
TICKET_INDEX_BOUND = 10_000_000
STATES = ("open", "mitigated", "closed", "superseded")
SEVERITIES = ("S1", "S2", "S3", "S4")
PARAM_NAMES = (
    "max_conn",
    "cache_ttl_s",
    "batch_rows",
    "lease_s",
    "shard_count",
    "flush_bytes",
)


def _digest(*parts: str) -> int:
    return int.from_bytes(hashlib.blake2s("|".join(parts).encode(), digest_size=8).digest(), "big")


def _syllable_word(digest: int, syllables: int) -> str:
    word = ""
    state = digest
    for _ in range(syllables):
        word += ONSETS[state % len(ONSETS)]
        state //= len(ONSETS)
        word += VOWELS[state % len(VOWELS)]
        state //= len(VOWELS)
        word += CODAS[state % len(CODAS)]
        state //= len(CODAS)
    return word


def _pick(options: Sequence[str], digest: int, offset: int) -> str:
    return options[(digest // (7**offset)) % len(options)]


def codename(namespace: str, index: int, *, syllables: int = 2) -> str:
    """A stable pseudo-word for ``(namespace, index)``, e.g. ``kvarn``."""
    return _syllable_word(_digest(VOCAB_VERSION, namespace, str(index)), syllables)


def subject_id(namespace: str, split: str, index: int) -> str:
    """A subject identifier in a split-private namespace, e.g. ``svc-kvarn``."""
    local = SPLIT_INDEX_BASE[split] + index
    body = codename(f"{namespace}:{SPLIT_SALT[split]}", local)
    return f"{namespace}-{body}"


def ticket_id(split: str, index: int) -> str:
    """A split-private ticket identifier, e.g. ``TKT-4F91C2``."""
    digest = _digest(VOCAB_VERSION, "ticket", SPLIT_SALT[split], str(index))
    return f"TKT-{digest % 0xFFFFFF:06X}"


def version_string(index: int) -> str:
    """A semver triple used as a confusability discriminator."""
    digest = _digest(VOCAB_VERSION, "version", str(index))
    return f"v{1 + digest % 4}.{(digest // 17) % 20}.{(digest // 331) % 20}"


def hash_prefix(split: str, index: int) -> str:
    """The anti-hallucination prefix (lowercase hex, 8 chars)."""
    digest = _digest(VOCAB_VERSION, "hash", SPLIT_SALT[split], str(index))
    return f"{digest:016x}"[:8]


def next_ticket_index(rng: random.Random) -> int:
    """A random ticket index; keeps every generator inside ``TICKET_INDEX_BOUND``."""
    return rng.randrange(TICKET_INDEX_BOUND)


def hash_for_seed(split: str, seed: int) -> str:
    """The prefix the shard builder assigns to a sample seed."""
    return hash_prefix(split, seed % 10**12)


def unit_for(metric: str) -> str:
    return METRIC_UNITS[metric]


def choose(options: Sequence[str], digest: int, offset: int = 0) -> str:
    """Pick from ``options`` deterministically for a caller-supplied digest."""
    return _pick(options, digest, offset)


def digest_of(*parts: object) -> int:
    """A stable integer digest over printable parts, for deterministic choices."""
    return _digest(VOCAB_VERSION, *(str(part) for part in parts))


def word_ngrams(text: str, n: int) -> frozenset[tuple[str, ...]]:
    """Word-level n-grams of ``text`` for the vocabulary disjointness check."""
    words = tuple(re.findall(r"[a-z0-9_]+", text.lower()))
    if len(words) < n:
        return frozenset()
    return frozenset(tuple(words[i : i + n]) for i in range(len(words) - n + 1))


@dataclass(frozen=True)
class EvalDenylist:
    """Forbidden vocabulary, as banned strings and word n-grams.

    Callers assemble it from a curated list of eval phrasings; the generators never
    read eval data. ``EMPTY_DENYLIST`` is what production builds use today, with
    the phrase gate in ``artifacts.eval_phrase_violations`` covering the wording.
    """

    version: str
    banned_strings: frozenset[str]
    banned_ngrams: frozenset[tuple[str, ...]]

    def admits(self, candidate: str, *, n: int = 4) -> bool:
        """True when ``candidate`` shares no banned 4-gram and is not banned verbatim."""
        if candidate.lower() in self.banned_strings:
            return False
        return not (word_ngrams(candidate, n) & self.banned_ngrams)


EMPTY_DENYLIST = EvalDenylist(version="empty", banned_strings=frozenset(), banned_ngrams=frozenset())


def build_subject_pool(namespace: str, split: str, count: int, denylist: EvalDenylist = EMPTY_DENYLIST) -> list[str]:
    """``count`` admitted subjects for ``(namespace, split)``, in stable order."""
    pool: list[str] = []
    index = 0
    while len(pool) < count:
        candidate = subject_id(namespace, split, index)
        if denylist.admits(candidate):
            pool.append(candidate)
        index += 1
        if index > count * 50 + 10_000:
            raise ValueError(f"denylist rejects too many {namespace} subjects for split {split}")
    return pool
