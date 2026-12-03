# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One required evaluation-corpus binding for Datakit PT and SFT preparation."""

from dataclasses import dataclass
from typing import TypedDict

from marin.datakit.decon import BestEffortEvalSuite, RequiredEvalManifest, RequiredEvalSuite
from rigging.filesystem.cluster_config import marin_prefix
from rigging.filesystem.storage_path import prefix_join

from experiments.datakit.decontam.pinned_references import (
    COVERAGE_MANIFEST,
    COVERAGE_RELATIVE,
    COVERAGE_VERSION,
    reference_catalog,
    reference_sources_sha256,
)
from experiments.datakit.decontam.prepare_eval_corpus import (
    AA_BENCHMARK_NAMES,
    AA_MANIFEST_RELATIVE,
    EVAL_CORPUS_VERSION,
    EVALS_RELATIVE,
    LMH_MANIFEST_RELATIVE,
    UNCHEATABLE_BENCHMARK_NAMES,
    UNCHEATABLE_MANIFEST_RELATIVE,
    required_lmh_tasks,
)


class BloomBindingOptions(TypedDict):
    required_eval_suites: tuple[RequiredEvalSuite, ...]
    required_eval_corpus_version: str
    best_effort_eval_suite: BestEffortEvalSuite
    additional_required_eval_manifests: tuple[RequiredEvalManifest, ...]
    estimated_doc_count: int
    false_positive_rate: float


# Bloom capacity -- unique ngram hashes the filter must hold: ~21.78M unique
# hashes across the AA + LMH corpus, with 2.3x headroom. At FPR=1e-9 this is a
# ~270 MB filter.
BLOOM_ESTIMATED_DOC_COUNT = 50_000_000
BLOOM_FALSE_POSITIVE_RATE = 1e-9


@dataclass(frozen=True)
class RequiredDatakitEvals:
    """One required-eval binding, named per family so callers need no positions."""

    root: str
    version: str
    aa: RequiredEvalSuite
    uncheatable: RequiredEvalSuite
    lmh: BestEffortEvalSuite
    atlas: RequiredEvalManifest

    def bloom_options(self) -> BloomBindingOptions:
        return {
            "required_eval_suites": (self.aa, self.uncheatable),
            "required_eval_corpus_version": self.version,
            "best_effort_eval_suite": self.lmh,
            "additional_required_eval_manifests": (self.atlas,),
            "estimated_doc_count": BLOOM_ESTIMATED_DOC_COUNT,
            "false_positive_rate": BLOOM_FALSE_POSITIVE_RATE,
        }


def eval_corpus_root() -> str:
    """Return the evaluation corpus path for the current storage prefix."""
    return prefix_join(marin_prefix(), EVALS_RELATIVE)


def required_eval_binding() -> RequiredDatakitEvals:
    root = eval_corpus_root()
    storage_prefix = marin_prefix()
    atlas_root = prefix_join("mirror://" if storage_prefix.startswith("gs://") else storage_prefix, COVERAGE_RELATIVE)
    catalog = reference_catalog()
    return RequiredDatakitEvals(
        root=root,
        version=EVAL_CORPUS_VERSION,
        aa=RequiredEvalSuite(prefix_join(root, AA_MANIFEST_RELATIVE), AA_BENCHMARK_NAMES),
        uncheatable=RequiredEvalSuite(prefix_join(root, UNCHEATABLE_MANIFEST_RELATIVE), UNCHEATABLE_BENCHMARK_NAMES),
        lmh=BestEffortEvalSuite(prefix_join(root, LMH_MANIFEST_RELATIVE), EVAL_CORPUS_VERSION, required_lmh_tasks()),
        atlas=RequiredEvalManifest(
            path=prefix_join(atlas_root, COVERAGE_MANIFEST),
            version=COVERAGE_VERSION,
            names=tuple(source.name for source in catalog),
            source_catalog_sha256=reference_sources_sha256(catalog),
        ),
    )
