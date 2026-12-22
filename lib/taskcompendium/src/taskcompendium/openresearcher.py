# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The pinned offline BM25 retrieval state of the licensed OpenResearcher data.

A task declares ``openresearcher-bm25:v1`` and pins the implementation, corpus, tokenizer and index
manifest of the corpus its actor image serves. The image contains the frozen Lucene index and the
tool runtime; the requirement's initial state only names them, so every environment byte stays in
the pinned image and no retrieval request leaves the task machine.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from taskcompendium.models import FunctionDefinition, ProviderRequirement
from taskcompendium.offline_search import offline_search_tools

OPENRESEARCHER_ACTION_INTERFACE = "openresearcher-bm25:v1"
OPENRESEARCHER_MODULE = "openresearcher.tool"
"""The image-local module that answers one retrieval request on stdin with one observation on stdout."""


class OpenResearcherState(BaseModel):
    """Public retrieval settings; the declared actor image contains the frozen index."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    implementation_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    corpus_revision: Literal["8367703babe6e080899a48782f365c284c32b668"]
    index_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    tokenizer_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    top_k: Literal[5]
    snippet_max_tokens: Literal[512]
    include_get_document: Literal[True]


def openresearcher_state(requirement: ProviderRequirement) -> OpenResearcherState:
    if requirement.action_interface != OPENRESEARCHER_ACTION_INTERFACE:
        raise ValueError(f"Unsupported OpenResearcher interface: {requirement.action_interface}")
    return OpenResearcherState.model_validate(requirement.initial_state)


def openresearcher_tools(state: OpenResearcherState) -> tuple[FunctionDefinition, ...]:
    return offline_search_tools(state)
