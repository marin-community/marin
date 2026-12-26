# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read the pinned BM25 index and answer one retrieval request.

The index, the tokenizer and these modules travel in the actor image; nothing here reaches a network.
``pyserini`` and ``transformers`` are image-only dependencies, imported inside the two openers so the
request protocol, the argument contract and the snippet procedure stay importable and testable
without a JVM.
"""

import json
from pathlib import Path
from typing import Any, Protocol

STATE_NAME = "state.json"
"""The immutable retrieval state the image writes and every request must repeat."""
INDEX_SUBDIRECTORY = "bm25"
"""The index's directory inside a published artifact root."""
INDEX_DIRECTORY = f"index/{INDEX_SUBDIRECTORY}"
"""The index's directory inside the actor image, which mounts the artifact under ``index/``."""
TOKENIZER_DIRECTORY = "tokenizer"


class Searcher(Protocol):
    @property
    def num_docs(self) -> int: ...

    def search(self, query: str, k: int) -> list[Any]: ...

    def doc(self, docid: str) -> Any: ...

    def close(self) -> None: ...


class Tokenizer(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...

    def decode(self, tokens: list[int], skip_special_tokens: bool = False) -> str: ...


def open_index(root: Path) -> Searcher:
    from pyserini.search.lucene import LuceneSearcher  # noqa: PLC0415 - image-only dependency

    return LuceneSearcher(str(root / INDEX_DIRECTORY))


def open_tokenizer(root: Path) -> Tokenizer:
    from transformers import AutoTokenizer  # noqa: PLC0415 - image-only dependency

    return AutoTokenizer.from_pretrained(root / TOKENIZER_DIRECTORY, local_files_only=True)


def hit_contents(hit: Any) -> str:
    """The stored corpus body of one search hit, which carries its stored fields as a Java document."""
    return json.loads(hit.lucene_document.get("raw"))["contents"]


def document_contents(document: Any) -> str:
    """The stored corpus body of one document fetched by docid."""
    return json.loads(document.raw())["contents"]


def snippet(text: str, tokenizer: Tokenizer, max_tokens: int) -> str:
    """The document body truncated to the state's snippet budget, and unchanged when it fits."""
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) <= max_tokens:
        return text
    return tokenizer.decode(tokens[:max_tokens], skip_special_tokens=True)


def search(
    index: Searcher, tokenizer: Tokenizer, query: str, top_k: int, snippet_max_tokens: int
) -> list[dict[str, Any]]:
    return [
        {
            "docid": hit.docid,
            "score": hit.score,
            "snippet": snippet(hit_contents(hit), tokenizer, snippet_max_tokens),
        }
        for hit in index.search(query, top_k)
    ]


def document(index: Searcher, docid: str) -> dict[str, Any] | None:
    stored = index.doc(docid)
    if stored is None:
        return None
    return {"docid": docid, "text": document_contents(stored)}


def retrieve(request: dict[str, Any], state: dict[str, Any], root: Path) -> list[dict[str, Any]] | dict[str, Any] | None:
    """Answer one ``{"name", "arguments", "state"}`` request with this corpus's observation."""
    name, arguments = request["name"], request["arguments"]
    index = open_index(root)
    try:
        if name == "get_document" and state["include_get_document"]:
            return document(index, arguments["docid"])
        if name != "search":
            raise ValueError("Tool is not enabled by the pinned OpenResearcher contract")
        return search(index, open_tokenizer(root), arguments["query"], state["top_k"], state["snippet_max_tokens"])
    finally:
        index.close()
