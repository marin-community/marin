# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Report eval Bloom hits over the exact documents in a prepared candidate cache."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from levanter.store.cache import TreeCache
from levanter.tokenizers import MarinTokenizer
from marin.datakit.decon import FEATURE_FILTER_VERSION, EvalBloomMatcher, NGramConfig
from pydantic import BaseModel, ConfigDict
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.data_belay.judge import EXCLUDED_TASKS
from experiments.datasets.eval_policy_answer_bpb import TASKS, TaskGroup
from experiments.datasets.paloma import _PALOMA_SUBSETS
from experiments.datasets.uncheatable import UNCHEATABLE_SUBSETS

MATCHING = NGramConfig(min_matched_features=2)
BATCH_ROWS = 32
VERDICT_EVALS = {
    "paloma": frozenset(_PALOMA_SUBSETS),
    "uncheatable": frozenset(UNCHEATABLE_SUBSETS),
    **{
        str(group): frozenset(task.name for task in TASKS if task.group is group and task.name not in EXCLUDED_TASKS)
        for group in TaskGroup
    },
}


class GroupBloom(BaseModel):
    """One group-specific Bloom and the exact verdict sets represented in it."""

    model_config = ConfigDict(extra="forbid")

    bloom_dir: str
    eval_sets: frozenset[str]


class ScanManifest(BaseModel):
    """Coverage and feature policy of the published group Blooms."""

    model_config = ConfigDict(extra="forbid")

    feature_filter_version: int
    groups: dict[str, GroupBloom]

    @classmethod
    def read(cls, path: str) -> "ScanManifest":
        """Read a manifest and check its feature version and asserted coverage."""
        manifest = cls.model_validate_json(StoragePath(path).read_text())
        manifest.check_coverage()
        return manifest

    def check_coverage(self) -> None:
        """Reject incompatible features and names outside the verdict."""
        if self.feature_filter_version != FEATURE_FILTER_VERSION:
            raise ValueError(f"Expected Bloom feature version {FEATURE_FILTER_VERSION}")
        for group, bloom in self.groups.items():
            if group not in VERDICT_EVALS:
                raise ValueError(f"Unknown verdict group {group!r}")
            if not bloom.bloom_dir or not bloom.eval_sets or not bloom.eval_sets <= VERDICT_EVALS[group]:
                raise ValueError(f"Invalid Bloom coverage for verdict group {group!r}")


@dataclass(frozen=True)
class GroupContamination:
    """Bloom hit count and reporting coverage for one verdict group."""

    group: str
    bloom_dir: str | None
    covered: tuple[str, ...]
    uncovered: tuple[str, ...]
    flagged_documents: int | None
    fraction_flagged: float | None


@dataclass(frozen=True)
class ContaminationReport:
    """Coverage and hit counts for the prepared candidate."""

    prepared_documents: int
    scanned_documents: int
    groups: tuple[GroupContamination, ...]


def scan_documents(texts: Iterable[str], prepared_documents: int, manifest: ScanManifest | None) -> ContaminationReport:
    """Count documents marked by each configured verdict group's Bloom."""
    blooms = manifest.groups if manifest is not None else {}
    if manifest is not None:
        manifest.check_coverage()
    matchers = {group: EvalBloomMatcher(pin.bloom_dir, MATCHING) for group, pin in blooms.items()}
    flagged = dict.fromkeys(matchers, 0)
    scanned = 0
    if matchers:
        for text in texts:
            scanned += 1
            for group, matcher in matchers.items():
                flagged[group] += matcher.matches(text)
        if scanned != prepared_documents:
            raise ValueError(f"Expected {prepared_documents} prepared documents, scanned {scanned}")

    outcomes = []
    for group, expected in VERDICT_EVALS.items():
        pin = blooms.get(group)
        covered = pin.eval_sets if pin is not None else frozenset()
        hits = flagged.get(group)
        outcomes.append(
            GroupContamination(
                group=group,
                bloom_dir=pin.bloom_dir if pin else None,
                covered=tuple(sorted(covered)),
                uncovered=tuple(sorted(expected - covered)),
                flagged_documents=hits,
                fraction_flagged=hits / scanned if hits is not None and scanned else None,
            )
        )
    return ContaminationReport(prepared_documents, scanned, tuple(outcomes))


def _cached_texts(cache_root: str, tokenizer: MarinTokenizer) -> Iterable[str]:
    cache = TreeCache.load(prefix_join(cache_root, "train"), {"input_ids": np.zeros((0,), dtype=np.int32)})
    for first in range(0, len(cache), BATCH_ROWS):
        batch = cache.get_batch_sync(slice(first, min(first + BATCH_ROWS, len(cache))))
        for record in batch:
            ids = record["input_ids"].tolist()
            if ids and ids[0] == tokenizer.bos_token_id:
                ids = ids[1:]
            if ids and ids[-1] == tokenizer.eos_token_id:
                ids = ids[:-1]
            yield tokenizer.decode(ids, skip_special_tokens=False)


def scan_prepared_cache(
    cache_root: str,
    tokenizer: MarinTokenizer,
    prepared_documents: int,
    manifest: ScanManifest | None,
) -> ContaminationReport:
    """Scan the tokenized train split that Data Belay will use."""
    return scan_documents(_cached_texts(cache_root, tokenizer), prepared_documents, manifest)
