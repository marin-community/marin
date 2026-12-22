# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The ``search`` and ``get_document`` tools every offline BM25 corpus serves.

A retrieval corpus advertises the same two functions whatever documents it indexes: ``search`` returns
ranked hits with a docid, a score and a snippet bounded by the state's snippet budget, and
``get_document`` returns one complete document by docid. A corpus's state decides whether the second is
advertised and how wide the first searches.
"""

from typing import Protocol

from taskcompendium.models import FunctionDefinition


class OfflineSearchSettings(Protocol):
    """The retrieval settings an offline corpus's state must expose."""

    @property
    def top_k(self) -> int: ...

    @property
    def snippet_max_tokens(self) -> int: ...

    @property
    def include_get_document(self) -> bool: ...


def offline_search_tools(state: OfflineSearchSettings) -> tuple[FunctionDefinition, ...]:
    """The ``search`` tool, and ``get_document`` when the state advertises it."""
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
