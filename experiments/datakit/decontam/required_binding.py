# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One required evaluation-corpus binding for Datakit PT and SFT preparation."""

from dataclasses import dataclass

from marin.datakit.eval_manifests import BestEffortEvalSuite, CorpusGate, RequiredEvalManifest, RequiredEvalSuite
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


@dataclass(frozen=True)
class RequiredDatakitEvals:
    """One required-eval binding, named per family so callers need no positions."""

    root: str
    version: str
    aa: RequiredEvalSuite
    uncheatable: RequiredEvalSuite
    lmh: BestEffortEvalSuite
    atlas: RequiredEvalManifest

    def corpus_gate(self) -> CorpusGate:
        return CorpusGate(
            corpus_version=self.version,
            required_suites=(self.aa, self.uncheatable),
            required_manifests=(self.atlas,),
            best_effort_suite=self.lmh,
        )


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
