# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The pinned retrieval contract of the licensed OpenResearcher data.

A retained research task declares ``machine-tool:v1`` and pins the implementation, corpus, tokenizer
and index manifest of the corpus its actor image serves. The image contains the frozen Lucene index and
the ``tool`` entry point, so every environment byte stays in the pinned image and no retrieval request
leaves the task machine.

``search`` returns ranked hits with a docid, a score and a snippet bounded by the state's snippet
budget; ``get_document`` returns one complete document by docid, and transfers as a file because a
document can exceed the machine's stdout capture limit.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from taskcompendium.machine_tools import machine_tool_requirement
from taskcompendium.models import FunctionDefinition, ProviderRequirement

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


OPENRESEARCHER_STATE = OpenResearcherState(
    implementation_revision="036cceab31e06844720488fd29e504d479777f05",
    corpus_revision="8367703babe6e080899a48782f365c284c32b668",
    index_manifest_sha256="3203f0e6387c2e6a3e7509a5d4261cbce2c8e263abb0b72bf2eb580f1929f177",
    tokenizer_revision="c1899de289a04d12100db370d81485cdf75e47ca",
    top_k=5,
    snippet_max_tokens=512,
    include_get_document=True,
)
"""The pin the served cohort declares and the actor image's ``state.json`` repeats."""


def openresearcher_tools(state: OpenResearcherState) -> tuple[FunctionDefinition, ...]:
    """The corpus's ``search`` tool, and ``get_document`` when the state advertises it."""
    search = FunctionDefinition(
        name="search",
        description=f"Perform a search on a knowledge source. Returns top-{state.top_k} hits with docid, score, "
        "and snippet. The snippet contains the document's contents (may be truncated based on token limits).",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    )
    if not state.include_get_document:
        return (search,)
    return (
        search,
        FunctionDefinition(
            name="get_document",
            description="Retrieve a full document by its docid.",
            parameters={
                "type": "object",
                "properties": {"docid": {"type": "string"}},
                "required": ["docid"],
                "additionalProperties": False,
            },
        ),
    )


def openresearcher_requirement(state: OpenResearcherState) -> ProviderRequirement:
    """The ``machine-tool:v1`` requirement that serves one pinned corpus from its actor image."""
    return machine_tool_requirement(
        argv=("python3", "-m", OPENRESEARCHER_MODULE),
        tools=openresearcher_tools(state),
        file_output_tools=("get_document",),
        state=state.model_dump(mode="json"),
    )
