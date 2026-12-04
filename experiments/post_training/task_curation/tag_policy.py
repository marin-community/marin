# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Filter tags when constructing an Atlas source declaration.

The filter also applies when loading archived declarations. Registry records and
receipts retain their original bytes.
"""

from taskcompendium.derived_contract import SHAPE_TAGS

__all__ = [
    "DROPPED_GRADER_FACT_TAGS",
    "DROPPED_HISTORY_TAGS",
    "DROPPED_MARKER_TAGS",
    "DROPPED_TAG_PREFIXES",
    "retained_tags",
]

DROPPED_TAG_PREFIXES = (
    "license:",
    "corpus-license:",
    "gym/",
    "source:",
    "benchmark:",
    "task:",
    "family:",
    "language:",
)
"""Namespace prefixes whose tags restate typed identity, policy or derivable fields."""

DROPPED_HISTORY_TAGS = frozenset(
    {
        "converted",
        "campaign-release",
        "repair-release",
        "remediated",
        "patched",
        "qa-format-repair",
        "backfill-release",
        "repair-candidate",
        "prepared-images",
        "root-delivery",
        "multi-swe-delivery",
        "script-fallback",
        "trusted-test-paths",
        "legacy-subset",
        "verified",
        "synthetic",
        "cohort:original-pair",
        "assistant-prefill",
        "structural-closure",
        "environment:offline-bm25",
        "recursive-task-synthesis",
        "pristine-image",
        "pristine-sif",
        "grouped-public-inputs",
    }
)
"""Tags describing how a population was produced."""

DROPPED_GRADER_FACT_TAGS = frozenset(
    {
        "judge",
        "llm-judge",
        "rubric",
        "no-reference",
        "reference",
        "checklist",
        "freeform",
        "genrm-absolute",
        "prompt-only-judge",
        "kernel-replay",
        "compiler",
    }
)
"""Grader-fact tags the derived-contract census measures: type, rubric, reference profile."""

DROPPED_MARKER_TAGS = frozenset({"harbor", "nemotron"})
"""Runtime markers with a computed replacement, and the vendored-source label."""


def _tag_retained(tag: str) -> bool:
    # The binder drops stored shape tags and assigns measured ones when it rebuilds the declaration.
    if tag in SHAPE_TAGS:
        return True
    if tag.startswith(DROPPED_TAG_PREFIXES):
        return False
    return tag not in DROPPED_HISTORY_TAGS and tag not in DROPPED_MARKER_TAGS and tag not in DROPPED_GRADER_FACT_TAGS


def retained_tags(tags: tuple[str, ...]) -> tuple[str, ...]:
    """Drop enumerated tags and prefixes, exempting binder-owned shape tags."""
    return tuple(tag for tag in tags if _tag_retained(tag))
