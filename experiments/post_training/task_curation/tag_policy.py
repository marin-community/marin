# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Atlas declaration tag policy: what a declaration may still carry.

The Atlas derives what it can measure: shape tags come from the population's
derived-contract census and grader facts from the TaskSpec, license policy from
the mandatory :class:`LicenseReceipt`, lineage from the typed identity fields,
and the population's language from the converter that produced it. A free-form
declaration tag therefore carries only what the build cannot compute: the
population's intended use and source-specific search terms. Everything else —
provenance labels, license labels, language labels, pipeline history, and
runtime markers with computed replacements — is dropped, both from declarations
and from the tag universe converters write.

This module owns the declaration rule every tag consumer needs:
:func:`retained_tags` strips a declaration's tags down to the policy set, so
registry objects and archived receipts can keep carrying their historical tags
while the live declaration binds without them. The computed replacement for the
retired ``harbor`` task tag lives in
:func:`taskcompendium.harbor.native_package.is_native_harbor_task`: a native
Harbor package is a task whose grader delegates to the package's own verifier
and whose verifier resources keep the original Harbor task-directory layout.
"""

from taskcompendium.derived_contract import SHAPE_TAGS

__all__ = [
    "DROPPED_GRADER_FACT_TAGS",
    "DROPPED_HISTORY_TAGS",
    "DROPPED_MARKER_TAGS",
    "DROPPED_TAG_PREFIXES",
    "retained_tags",
]

_INTENDED_USE_TAGS = frozenset(
    {
        "eval",
        "train",
        "rl-training",
        "rlvr",
        "alignment",
        "excluded",
        "deprecated",
        "private",
        "benchmark",
        "generator",
    }
)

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
"""Pipeline-history tags: facts about how a population was produced, not what it is."""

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
    if tag in _INTENDED_USE_TAGS:
        return True
    # Shape tags are assigned by the derived-contract binder after construction,
    # not stripped here: the binder drops every stored copy itself.
    if tag in SHAPE_TAGS:
        return True
    # Everything in a dropped namespace restates a typed field (license, origin,
    # benchmark name, task format, family) or a build-derived value (the
    # converter writes ``language:*`` onto the tasks it produces).
    if tag.startswith(DROPPED_TAG_PREFIXES):
        return False
    return tag not in DROPPED_HISTORY_TAGS and tag not in DROPPED_MARKER_TAGS and tag not in DROPPED_GRADER_FACT_TAGS


def retained_tags(tags: tuple[str, ...]) -> tuple[str, ...]:
    """Strip a tag tuple down to the policy: intended use and search terms.

    Dropped classes: license labels (the ``LicenseReceipt`` owns policy), provenance
    namespaces that restate typed identity fields, ``language:*`` labels (the
    converter writes the language onto the tasks it produces), pipeline history,
    runtime markers with computed replacements, and grader-fact tags (the
    derived-contract census measures them from the final TaskSpecs). Domain
    search terms stay: they are the documented free-text purpose of
    declaration tags and duplicate nothing the build can derive.
    """
    return tuple(tag for tag in tags if _tag_retained(tag))
