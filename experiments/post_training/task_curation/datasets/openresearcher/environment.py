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
    "cr.hf.co/open-athena/rl-data-openresearcher-websearch-mcqa"
    "@sha256:bb831465881deb10bd9433bc03bb95d43b4a640cb5499272e39ac6abf81bd2c6"
)
"""The published full-index retrieval image built by this directory's recipe."""

RETRIEVAL = OpenResearcherState(
    implementation_revision="036cceab31e06844720488fd29e504d479777f05",
    corpus_revision="0573db0c46e42f9272a3d0fd468003bd0292e785e1d00fe2036fa4a8d4649293",
    index_manifest_sha256="b6eef4def701e87450148991c37dc9c16bec8d2e455bbfc4bbf32746af1b9aa7",
    tokenizer_revision="c1899de289a04d12100db370d81485cdf75e47ca",
    top_k=5,
    snippet_max_tokens=512,
    include_get_document=True,
)
"""The corpus, index and snippet budget the actor image serves."""
