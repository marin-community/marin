# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The pinned offline corpus the OpenResearcher actor image serves.

The image carries the frozen Lucene index, its tokenizer and the tool runtime. A task pins them
through ``openresearcher-bm25:v1``, so the same image and retrieval state serve every source that
searches this corpus. Its in-repo build recipe is ``runtime.py`` with ``RuntimeDockerfile`` for the
runtime base and ``image_context.py`` for the state and index layers.
"""

from taskcompendium.openresearcher import OpenResearcherState

ACTOR_IMAGE = (
    "ghcr.io/marin-community/rl-data-openresearcher"
    "@sha256:ff448d3a683247068454eaa67ee7e25e75b5357ee74e80696b5df18d15e016fa"
)
"""The published full-index retrieval image built by this directory's recipe."""

RETRIEVAL = OpenResearcherState(
    implementation_revision="036cceab31e06844720488fd29e504d479777f05",
    corpus_revision="8367703babe6e080899a48782f365c284c32b668",
    index_manifest_sha256="3203f0e6387c2e6a3e7509a5d4261cbce2c8e263abb0b72bf2eb580f1929f177",
    tokenizer_revision="c1899de289a04d12100db370d81485cdf75e47ca",
    top_k=5,
    snippet_max_tokens=512,
    include_get_document=True,
)
"""The corpus, index and snippet budget the actor image serves."""
