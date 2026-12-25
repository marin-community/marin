# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The retained research cohort and the image-local retrieval runtime agree on one contract."""

import hashlib
import json
import tarfile
from pathlib import Path

import pytest
from shellbox.machine import CommandSemantics
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    FileReward,
    GraderMachine,
    PlainText,
    ProviderRequirement,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.openresearcher import (
    OPENRESEARCHER_ACTION_INTERFACE,
    OpenResearcherState,
    openresearcher_tools,
)

from experiments.post_training.task_curation.datasets import openresearcher_retained
from experiments.post_training.task_curation.datasets.openresearcher import image_context, retrieval

ACTOR_IMAGE = "ghcr.io/marin-community/rl-data-openresearcher@sha256:" + "f" * 64
"""The published full-index actor, as a retained row names it."""

PUBLISHED_STATE = {
    "implementation_revision": "036cceab31e06844720488fd29e504d479777f05",
    "corpus_revision": "8367703babe6e080899a48782f365c284c32b668",
    "index_manifest_sha256": "3203f0e6387c2e6a3e7509a5d4261cbce2c8e263abb0b72bf2eb580f1929f177",
    "tokenizer_revision": "c1899de289a04d12100db370d81485cdf75e47ca",
    "top_k": 5,
    "snippet_max_tokens": 512,
    "include_get_document": True,
}
"""The retrieval state a published row of the retained cohort carries."""

PUBLISHED_TOOLS = [
    {
        "name": "search",
        "description": (
            "Perform a search on a knowledge source. Returns top-5 hits with docid, score, and "
            "snippet. The snippet contains the document's contents (may be truncated based on token limits)."
        ),
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_document",
        "description": "Retrieve a full document by its docid.",
        "parameters": {
            "type": "object",
            "properties": {"docid": {"type": "string"}},
            "required": ["docid"],
            "additionalProperties": False,
        },
    },
]
"""The tools the same published row advertises."""

STATE = OpenResearcherState.model_validate(PUBLISHED_STATE)
ROOT = Path("/opt/openresearcher")
"""The image root the runtime reads; every retrieval test injects a fake index instead."""


def requirement(state: dict = PUBLISHED_STATE | {"index_manifest_sha256": "a" * 64}) -> ProviderRequirement:
    return ProviderRequirement(action_interface=OPENRESEARCHER_ACTION_INTERFACE, initial_state=state)


def research_task(*, tools=None, providers: dict | None = None) -> TaskSpec:
    grader = ScriptGrader(
        argv=("true",),
        placement=GraderMachine(
            environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS, docker_image=ACTOR_IMAGE
            )
        ),
        reward=FileReward(files=(RewardFile(path="/logs/verifier/reward.txt", format=RewardFileFormat.NUMBER),)),
    )
    return TaskSpec(
        id="openresearcher-fixture",
        context=ConversationInput(events=(TextMessage(role="user", content="Answer the question."),)),
        environment_requirements=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_image=ACTOR_IMAGE,
            working_directory="/app",
            tool_providers={"retrieval": requirement()} if providers is None else providers,
        ),
        interaction_tools=openresearcher_tools(STATE) if tools is None else tools,
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=grader,
        source=Source(dataset="d", revision="r", row="mcqa_search.jsonl:0", importer_revision="1"),
    )


def test_the_ported_contract_reproduces_the_published_tools():
    tools = openresearcher_tools(STATE)
    assert [tool.model_dump(exclude_none=True) for tool in tools] == PUBLISHED_TOOLS


def test_a_published_row_whose_tools_match_its_state_is_admitted():
    task = research_task()
    assert openresearcher_retained.retrieval_task(task.model_dump_json()) == task


def test_a_row_without_a_retrieval_provider_is_rejected():
    task = research_task(providers={})
    with pytest.raises(ValueError, match="declares no retrieval provider"):
        openresearcher_retained.retrieval_task(task.model_dump_json())


@pytest.mark.parametrize("drift", ["snippet", "budget"])
def test_a_row_whose_state_or_tools_drifted_from_the_contract_is_rejected(drift):
    if drift == "budget":
        # A corpus pinned at a different search width cannot advertise this row's tools.
        task = research_task()
        drifted = task.model_copy(
            update={
                "environment_requirements": task.environment_requirements.model_copy(
                    update={"tool_providers": {"retrieval": requirement(PUBLISHED_STATE | {"top_k": 3})}}
                )
            }
        )
    else:
        drifted = research_task(tools=openresearcher_tools(STATE)[:1])
    with pytest.raises((ValueError, TypeError)):
        openresearcher_retained.retrieval_task(drifted.model_dump_json())


class FakeJavaDocument:
    """A hit's stored fields, which the JVM exposes through ``get`` rather than ``raw``."""

    def __init__(self, contents: str):
        self.contents = contents

    def get(self, _field: str) -> str:
        return json.dumps({"contents": self.contents})


class FakeStoredDocument:
    """A document fetched by docid, which Pyserini wraps with ``raw``."""

    def __init__(self, contents: str):
        self.contents = contents

    def raw(self) -> str:
        return json.dumps({"contents": self.contents})


class FakeHit:
    def __init__(self, docid: str, score: float, contents: str):
        self.docid, self.score, self.lucene_document = docid, score, FakeJavaDocument(contents)


class FakeIndex:
    """A searcher over fixed documents that records whether the retrieval closed it."""

    def __init__(self, documents: dict[str, str]):
        self.documents, self.closed, self.queries = documents, False, []

    def search(self, query: str, k: int) -> list[FakeHit]:
        self.queries.append(query)
        return [FakeHit(docid, 1.0 - index / 10, text) for index, (docid, text) in enumerate(self.documents.items())][:k]

    def doc(self, docid: str) -> FakeStoredDocument | None:
        return None if (text := self.documents.get(docid)) is None else FakeStoredDocument(text)

    def close(self) -> None:
        self.closed = True


class WordTokenizer:
    """A tokenizer whose tokens are whitespace-separated words."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(len(text.split())))

    def decode(self, tokens: list[int], skip_special_tokens: bool = False) -> str:
        return " ".join(f"w{token}" for token in tokens)


class SplittingTokenizer:
    """A tokenizer whose tokens are the words themselves, so a snippet round-trips its text."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str], skip_special_tokens: bool = False) -> str:
        return " ".join(tokens)


@pytest.fixture
def index(monkeypatch):
    searcher = FakeIndex({"first": "one two three four five", "second": "short"})
    monkeypatch.setattr(retrieval, "open_index", lambda _root: searcher)
    monkeypatch.setattr(retrieval, "open_tokenizer", lambda _root: WordTokenizer())
    return searcher


def test_a_snippet_follows_the_query_to_the_passage_that_names_it() -> None:
    """A long document's opening paragraph is its subject; the answer sits in the paragraph the query names."""
    text = (
        "Cardiac allograft vasculopathy is a subject heading.\n\n"
        "The introduction lists epidemiology and unrelated history.\n\n"
        "Serial intravascular ultrasound shows accelerated intimal thickening."
    )
    assert retrieval.snippet(text, SplittingTokenizer(), 8, "accelerated intimal thickening") == (
        "Serial intravascular ultrasound shows accelerated intimal thickening."
    )


def test_a_snippet_without_a_query_word_in_the_document_opens_the_document() -> None:
    text = "First paragraph of two.\n\nSecond paragraph of two."
    assert retrieval.snippet(text, SplittingTokenizer(), 4, "absent vocabulary") == "First paragraph of two."


def test_a_passage_that_exceeds_the_budget_is_truncated_to_it() -> None:
    text = "Lead.\n\n" + " ".join(f"word{position}" for position in range(40))
    assert retrieval.snippet(text, SplittingTokenizer(), 6, "word3").split() == [
        "word0",
        "word1",
        "word2",
        "word3",
        "word4",
        "word5",
    ]


def test_search_truncates_each_snippet_to_the_states_budget_and_closes_the_index(index):
    state = PUBLISHED_STATE | {"snippet_max_tokens": 3}
    hits = retrieval.retrieve({"name": "search", "arguments": {"query": "anything"}, "state": state}, state, ROOT)
    assert [hit["docid"] for hit in hits] == ["first", "second"]
    assert hits[0]["snippet"] == "w0 w1 w2"
    assert hits[1]["snippet"] == "short"
    assert index.queries == ["anything"] and index.closed


def test_a_snippet_within_budget_is_the_document_body_unchanged():
    text = "one two"
    assert retrieval.snippet(text, WordTokenizer(), 2) == text


def test_get_document_returns_the_complete_body_and_closes_the_index(index):
    state = PUBLISHED_STATE
    assert retrieval.retrieve(
        {"name": "get_document", "arguments": {"docid": "first"}, "state": state}, state, ROOT
    ) == {"docid": "first", "text": "one two three four five"}
    assert index.closed


def test_an_unknown_docid_is_absent_rather_than_empty(index):
    state = PUBLISHED_STATE
    assert (
        retrieval.retrieve({"name": "get_document", "arguments": {"docid": "missing"}, "state": state}, state, ROOT)
        is None
    )


def test_a_tool_outside_the_pinned_contract_never_reaches_the_index(index):
    state = PUBLISHED_STATE
    with pytest.raises(ValueError, match="not enabled"):
        retrieval.retrieve({"name": "browse", "arguments": {"url": "https://example.com"}, "state": state}, state, ROOT)
    assert index.queries == [] and index.closed


def test_actor_image_context_layers_the_verified_index_and_pins_the_state(tmp_path):
    index = tmp_path / "index"
    (index / "segments_1").parent.mkdir(parents=True)
    (index / "segments_1").write_bytes(b"aaaa")
    (index / "nested").mkdir()
    (index / "nested" / "postings").write_bytes(b"bbbbbb")
    entries = [
        {"path": "segments_1", "sha256": hashlib.sha256(b"aaaa").hexdigest(), "bytes": 4},
        {"path": "nested/postings", "sha256": hashlib.sha256(b"bbbbbb").hexdigest(), "bytes": 6},
    ]
    manifest_bytes = (json.dumps(entries, indent=2) + "\n").encode()
    manifest = tmp_path / "index-manifest.json"
    manifest.write_bytes(manifest_bytes)
    state = STATE.model_copy(update={"index_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest()})
    result = image_context.prepare_context(
        tmp_path / "work", index, manifest, base_image=ACTOR_IMAGE, state=state, max_layer_bytes=6
    )
    assert result.layer_bytes == (6, 4)
    assert not any(path.is_file() for path in index.rglob("*"))
    assert (result.directory / "Dockerfile").read_text().splitlines() == [
        f"FROM {ACTOR_IMAGE}",
        "COPY state.json /opt/openresearcher/state.json",
        "COPY index-0000/ /opt/openresearcher/index/bm25/",
        "COPY index-0001/ /opt/openresearcher/index/bm25/",
    ]
    assert json.loads((result.directory / "state.json").read_text()) == state.model_dump(mode="json")
    assert (result.directory / "index-0000" / "nested" / "postings").read_bytes() == b"bbbbbb"
    with tarfile.open(result.archive) as archive:
        names = {name.removeprefix("./") for name in archive.getnames()}
    assert {"Dockerfile", "state.json", "index-0000/nested/postings"} <= names
