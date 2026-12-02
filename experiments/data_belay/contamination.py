# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Report eval Bloom hits over the exact documents in a prepared candidate cache."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from levanter.store.cache import TreeCache
from levanter.tokenizers import MarinTokenizer
from marin.datakit.decon import EvalBloomMatcher, NGramConfig
from pydantic import BaseModel, ConfigDict
from rigging.filesystem.storage_path import StoragePath

from experiments.data_belay.judge import EXCLUDED_TASKS
from experiments.datasets.eval_policy_answer_bpb import TASKS, TaskGroup
from experiments.datasets.paloma import _PALOMA_SUBSETS
from experiments.datasets.uncheatable import UNCHEATABLE_SUBSETS

# Every group Bloom must have been built with this config, the README's policy.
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
    """The published group Blooms, their coverage, and the drop sets to apply.

    ``drop_set_dirs`` are the Datakit corpus-common ngram drop sets. Without them the counts are an upper bound on
    what Datakit decon with drop sets would mark.
    """

    model_config = ConfigDict(extra="forbid")

    groups: dict[str, GroupBloom]
    drop_set_dirs: tuple[str, ...] = ()

    @classmethod
    def read(cls, path: str) -> "ScanManifest":
        """Read a manifest and check its asserted coverage."""
        manifest = cls.model_validate_json(StoragePath(path).read_text())
        manifest.check_coverage()
        return manifest

    def check_coverage(self) -> None:
        """Reject a group without a Bloom or sets, and group or set names outside the verdict."""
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
    drop_set_dirs: tuple[str, ...]
    groups: tuple[GroupContamination, ...]


def scan_documents(texts: Iterable[str], prepared_documents: int, manifest: ScanManifest | None) -> ContaminationReport:
    """Count documents marked by each configured verdict group's Bloom."""
    blooms = manifest.groups if manifest is not None else {}
    if manifest is not None:
        manifest.check_coverage()
    drop_set_dirs = manifest.drop_set_dirs if manifest is not None else ()
    matchers = {group: EvalBloomMatcher(pin.bloom_dir, drop_set_dirs) for group, pin in blooms.items()}
    for group, matcher in matchers.items():
        if matcher.ngram != MATCHING:
            raise ValueError(f"Bloom for verdict group {group!r} was built with {matcher.ngram}, expected {MATCHING}")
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
    return ContaminationReport(prepared_documents, scanned, drop_set_dirs, tuple(outcomes))


def _cached_texts(train_cache: str, tokenizer: MarinTokenizer) -> Iterable[str]:
    cache = TreeCache.load(train_cache, {"input_ids": np.zeros((0,), dtype=np.int32)})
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
    train_cache: str,
    tokenizer: MarinTokenizer,
    prepared_documents: int,
    manifest: ScanManifest | None,
) -> ContaminationReport:
    """Scan the tokenized train split that Data Belay will use."""
    return scan_documents(_cached_texts(train_cache, tokenizer), prepared_documents, manifest)
