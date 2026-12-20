# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import math
import random
from collections import Counter

import numpy as np
import pytest
from marin.datakit.trace import (
    CorpusDocument,
    Occurrence,
    Response,
    Span,
    TraceConfig,
    TracedResponse,
    build_response_index,
    occurrence_priority,
    scan_documents,
    trace_corpus,
    traced_responses,
)
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset

# Tokens of the hand-written cases. As in byte-level BPE vocabularies, a token with a leading space starts a word.
WORDS = [
    *(" the", " big", " dog", "s", " sat", ".", " on", " mat"),
    *(" we", " saw", " red", " fox", " jumps", " high", " again", " zebra"),
]


def _ids(text: str) -> np.ndarray:
    return np.array([WORDS.index(token) for token in text.split("|")])


def _trace(documents: list[CorpusDocument], responses: list[Response], config: TraceConfig) -> list[TracedResponse]:
    index = build_response_index(responses, config)
    return traced_responses(scan_documents(documents, index), index)


def _common_prefix_length(left: list[int], right: list[int]) -> int:
    length = 0
    while length < min(len(left), len(right)) and left[length] == right[length]:
        length += 1
    return length


def _reference_spans(response: Response, documents: list[CorpusDocument], config: TraceConfig) -> list[Span]:
    """Spans by exhaustive search, applying infini-gram's rules one word start at a time (cpp_engine.h:1316-1404)."""
    corpus = [(document, document.token_ids.tolist()) for document in documents]
    token_counts = Counter(token for _, tokens in corpus for token in tokens)
    corpus_size = sum(token_counts.values()) + len(corpus)
    tokens = response.token_ids.tolist()
    spans, last_end = [], 0
    for start in range(len(tokens)):
        if tokens[start] not in config.word_start_ids:
            continue
        suffix = tokens[start:]
        length = max(
            (
                _common_prefix_length(suffix, document_tokens[offset:])
                for _, document_tokens in corpus
                for offset in range(len(document_tokens))
            ),
            default=0,
        )
        for position in range(length - 1):
            if suffix[position] in config.delimiter_ids:
                length = position + 1
                break
        while 0 < length < len(suffix) and suffix[length] not in config.word_start_ids:
            length -= 1
        if length < config.min_span_length:
            continue
        occurrences = [
            Occurrence(document.store, document.row, offset)
            for document, document_tokens in corpus
            for offset in range(len(document_tokens))
            if document_tokens[offset : offset + length] == suffix[:length]
        ]
        if len(occurrences) > config.max_count or start + length <= last_end:
            continue
        last_end = start + length
        documents_by_store = Counter(store for store, _ in {(o.store, o.row) for o in occurrences})
        draws = sorted((occurrence_priority(*occurrence), occurrence) for occurrence in occurrences)
        spans.append(
            Span(
                start=start,
                end=start + length,
                count=len(occurrences),
                unigram_logprob_sum=sum(
                    math.log(token_counts[token]) - math.log(corpus_size) for token in suffix[:length]
                ),
                documents_by_store=dict(sorted(documents_by_store.items())),
                sample=tuple(occurrence for _, occurrence in draws[: config.sample_size]),
            )
        )
    return spans


def _random_corpus(seed: int, longest_piece: int) -> tuple[list[CorpusDocument], list[Response]]:
    """Documents in three stores over a skewed 12-token vocabulary, and responses that copy pieces of them."""
    rng = random.Random(seed)
    weights = [8, 6, 5, 4, 3, 2, 2, 1, 1, 2, 0.3, 0.3]

    def tokens(count: int) -> list[int]:
        return rng.choices(range(12), weights, k=count)

    documents = [
        CorpusDocument(store=rng.choice("abc"), row=row, token_ids=np.array(tokens(rng.randint(0, 40))))
        for row in range(40)
    ]
    responses = []
    for number in range(12):
        pieces: list[int] = []
        while len(pieces) < 30:
            source = rng.choice(documents).token_ids.tolist()
            start = rng.randint(0, len(source))
            pieces += source[start : start + rng.randint(2, longest_piece)] + tokens(rng.randint(0, 4))
        responses.append(Response(id=str(number), token_ids=np.array(pieces)))
    return documents, responses


def _random_config(min_span_length: int) -> TraceConfig:
    # Ids 0-5 and the rare 10 and 11 start words, 6-8 continue them, 9 is a delimiter.
    return TraceConfig(
        min_span_length=min_span_length,
        delimiter_ids=frozenset({9}),
        word_start_ids=frozenset({0, 1, 2, 3, 4, 5, 10, 11}),
        max_count=6,
        sample_size=3,
    )


def test_traced_responses_delimiter_split_word_and_document_end_bound_spans():
    documents = [
        CorpusDocument("a", 0, _ids(" the| big| dog| sat|.| on| the| mat")),
        CorpusDocument("a", 1, _ids(" on| the| mat| we| saw| on| the| mat")),
        CorpusDocument("a", 2, _ids(" the| big| dog| again")),
        CorpusDocument("b", 0, _ids(" we| saw| red| fox")),
        CorpusDocument("b", 1, _ids(" jumps| high| on| the| mat")),
        CorpusDocument("b", 2, _ids(" on| the| mat")),
    ]
    responses = [
        # The 8-token match is cut after the delimiter, and the spans at " big", " dog" and " sat" lie inside the
        # first span. " on the mat" occurs 5 times in 4 documents of both stores, more often than the sample holds.
        Response("delimiter", _ids(" the| big| dog| sat|.| on| the| mat")),
        # The match " the big dog" ends inside the word " dog|s", so the span backs off to " the big".
        Response("back-off", _ids(" the| big| dog|s| sat")),
        # " red fox" ends one document and " jumps high" starts the next, so no span covers all four words.
        Response("document boundary", _ids(" red| fox| jumps| high")),
        Response("no match", _ids(" zebra| zebra")),
    ]
    config = TraceConfig(
        min_span_length=2,
        delimiter_ids=frozenset({WORDS.index(".")}),
        word_start_ids=frozenset(i for i, word in enumerate(WORDS) if word.startswith(" ")),
        max_count=100,
        sample_size=2,
    )

    traced = _trace(documents, responses, config)

    found = {t.response_id: [(s.start, s.end, s.count, s.documents_by_store) for s in t.spans] for t in traced}
    assert found == {
        "delimiter": [(0, 5, 1, {"a": 1}), (5, 8, 5, {"a": 2, "b": 2})],
        "back-off": [(0, 2, 2, {"a": 2})],
        "document boundary": [(0, 2, 1, {"b": 1}), (2, 4, 1, {"b": 1})],
        "no match": [],
    }
    # One span per 20 response tokens is selected: of the two, " the big dog sat." holds the rarer tokens.
    assert [(s.start, s.end) for s in traced[0].selected] == [(0, 5)]
    text_of = {(d.store, d.row): d.token_ids.tolist() for d in documents}
    for response, t in zip(responses, traced, strict=True):
        for span in t.spans:
            assert len(span.sample) == min(span.count, config.sample_size)
            copied = response.token_ids[span.start : span.end].tolist()
            for store, row, offset in span.sample:
                assert text_of[store, row][offset : offset + len(copied)] == copied


@pytest.mark.parametrize("min_span_length", [1, 2, 4])
def test_traced_responses_random_corpus_match_exhaustive_search(min_span_length: int):
    documents, responses = _random_corpus(seed=min_span_length, longest_piece=14)
    config = _random_config(min_span_length)

    traced = _trace(documents, responses, config)

    for response, t in zip(responses, traced, strict=True):
        expected = _reference_spans(response, documents, config)
        assert [dataclasses.replace(s, unigram_logprob_sum=0.0) for s in t.spans] == [
            dataclasses.replace(s, unigram_logprob_sum=0.0) for s in expected
        ]
        assert [s.unigram_logprob_sum for s in t.spans] == pytest.approx([s.unigram_logprob_sum for s in expected])


@pytest.mark.parametrize("shard_count", [1, 3])
def test_trace_corpus_sharded_in_any_order_matches_single_scan(shard_count: int):
    documents, responses = _random_corpus(seed=7, longest_piece=14)
    config = _random_config(min_span_length=2)
    shards = [documents[i::shard_count] for i in reversed(range(shard_count))]

    with ZephyrContext(name="trace-test") as ctx:
        traced = trace_corpus(Dataset.from_list(shards).flat_map(lambda shard: shard), responses, config, ctx)

    assert traced == _trace(documents, responses, config)


def test_count_only_trace_finds_the_same_spans_without_samples():
    documents, responses = _random_corpus(seed=7, longest_piece=14)
    config = _random_config(min_span_length=2)

    sampled = _trace(documents, responses, config)
    counted = _trace(documents, responses, dataclasses.replace(config, sample_size=0))

    assert counted == [
        dataclasses.replace(
            t,
            spans=[dataclasses.replace(s, sample=()) for s in t.spans],
            selected=[dataclasses.replace(s, sample=()) for s in t.selected],
        )
        for t in sampled
    ]


def test_trace_of_no_responses_is_empty():
    documents, _ = _random_corpus(seed=7, longest_piece=14)
    config = _random_config(min_span_length=2)

    assert _trace(documents, [], config) == []
    with ZephyrContext(name="trace-test") as ctx:
        assert trace_corpus(Dataset.from_list(documents), [], config, ctx) == []
