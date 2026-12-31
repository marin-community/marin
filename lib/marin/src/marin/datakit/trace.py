# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Find spans of model responses that occur verbatim in tokenized training data, by scanning the data.

This is the matching core of an OLMoTrace-style tracer (https://arxiv.org/abs/2504.07096) without a suffix-array
index. Spans, occurrence counts and unigram log-probability sums follow infini-gram's ``attribute`` with ``min_len``
set to ``TraceConfig.min_span_length`` (liujch1998/infini-gram at 65c214a789, ``pkg/infini_gram/cpp_engine.h``).

The scan indexes the hashes of the response k-grams that start at a word, with k = ``min_span_length``, streams the
corpus documents, and extends every verified hit to its longest match. Scan states merge across corpus shards in any
order, so :func:`trace_corpus` scans shards in parallel and merges their states by response.
"""

import bisect
import hashlib
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset, ShardInfo

# OLMoTrace shows the ceil(0.05 * L) spans of an L-token response with the lowest unigram log-probability sum:
# maximum_span_density in allenai/olmo-api apps/api/src/api/attribution/attribution_service.py (5c8cc1497d), applied
# in allenai/infinigram-api attribution_worker/attribution_handler.py and get_documents.py (4774a766b8).
OLMOTRACE_SPAN_DENSITY = 0.05

# A bitmap over the top bits of the k-gram hashes lets most corpus positions skip the binary search over the response
# keys. The k-grams of 1,000 responses of 500 tokens set about 2% of its 2**24 bits.
_PREFILTER_BITS = 24
# Multiplier of the polynomial k-gram hash: the 64-bit golden ratio of Fibonacci hashing, whose products spread every
# token id into the top bits that the prefilter reads. Hits are checked token by token, so a hash collision costs time
# only.
_HASH_MULTIPLIER = np.uint64(0x9E3779B97F4A7C15)
# Separates the documents of a block. It is not a token id, so no match runs across a document boundary.
_SEPARATOR = np.uint64(2**64 - 1)
# Corpus tokens hashed per block: enough to amortize the cost of each numpy call, while the block's hashes take 8 MB.
_BLOCK_TOKENS = 1 << 20
# Group-by key of the shard part that carries the token and document counts; response parts use response numbers.
_CORPUS_COUNTS_KEY = -1


@dataclass(frozen=True)
class TraceConfig:
    """Matching rules. OLMoTrace's production values are in olmo-api's attribution_service.py.

    Attributes:
        min_span_length: Shortest span kept, and the length of the hashed response k-grams. OLMoTrace uses 1, which
            would make most corpus tokens hits. Spans of this length or longer are the same as with 1; with 1, the
            selection can also take shorter spans.
        delimiter_ids: A span may hold a delimiter only as its last token. OLMoTrace uses the ids of "\\n" and ".".
        word_start_ids: Tokens that start a word (infini-gram's "bow" ids). Spans start at a word start and end
            before one or at the end of the response.
        max_count: Spans with more occurrences are dropped. OLMoTrace uses 1,000,000.
        sample_size: Occurrences sampled per span. OLMoTrace uses 10.
    """

    min_span_length: int
    delimiter_ids: frozenset[int]
    word_start_ids: frozenset[int]
    max_count: int
    sample_size: int


@dataclass(frozen=True)
class Response:
    id: str
    token_ids: np.ndarray


@dataclass(frozen=True)
class CorpusDocument:
    """A tokenized training document, identified by its row in a store."""

    store: str
    row: int
    token_ids: np.ndarray


class Occurrence(NamedTuple):
    """A document, by store and row, and the token offset of a span in it."""

    store: str
    row: int
    offset: int


@dataclass(frozen=True)
class Span:
    """Response tokens ``[start, end)``, which occur in the corpus and are not contained in an earlier span.

    Attributes:
        count: Occurrences in the corpus.
        unigram_logprob_sum: Sum of ln(count / corpus size) over the span's tokens. The corpus size counts one
            separator per document, as infini-gram does.
        documents_by_store: Distinct documents that contain the span, per store.
        sample: The ``sample_size`` occurrences with the lowest :func:`occurrence_priority`, or all of them.
    """

    start: int
    end: int
    count: int
    unigram_logprob_sum: float
    documents_by_store: dict[str, int]
    sample: tuple[Occurrence, ...]


@dataclass(frozen=True)
class TracedResponse:
    """The spans of one response.

    Attributes:
        spans: Every span, by start.
        selected: The ceil(0.05 * L) spans with the lowest unigram log-probability sum, by start, as OLMoTrace shows.
    """

    response_id: str
    spans: list[Span]
    selected: list[Span]


@dataclass(frozen=True)
class IndexedResponse:
    """A response with the positions that infini-gram's span rules read.

    Attributes:
        word_starts: Positions whose token starts a word.
        next_delimiter: Per position, the first position at or after it that holds a delimiter, or the length.
        word_boundary: Per position up to the length, the last position at or before it that starts a word or is
            the length.
    """

    id: str
    token_ids: np.ndarray
    word_starts: list[int]
    next_delimiter: list[int]
    word_boundary: list[int]

    def span_length(self, start: int, match_length: int) -> int:
        """Length of the span that a match of ``match_length`` tokens at word start ``start`` gives."""
        # cpp_engine.h:1316-1335: cut the match after its first delimiter, then back off until the next token starts
        # a word or the response ends.
        cut = min(match_length, self.next_delimiter[start] - start + 1)
        return self.word_boundary[start + cut] - start


@dataclass(frozen=True)
class ResponseIndex:
    """The hashed response k-grams that start at a word, sorted, with their (response number, start) owners."""

    config: TraceConfig
    responses: list[IndexedResponse]
    keys: np.ndarray
    owners: list[tuple[int, int]]
    prefilter: np.ndarray


@dataclass
class PositionMatches:
    """Matches at one word start of one response, binned by the span length each match gives there.

    Attributes:
        longest: Longest match.
        occurrences: Span length -> matches.
        documents: (span length, store) -> documents whose longest span length here is that length.
        samples: Span length -> up to ``sample_size`` (priority, occurrence) pairs, lowest priority first.
    """

    longest: int = 0
    occurrences: Counter[int] = field(default_factory=Counter)
    documents: Counter[tuple[int, str]] = field(default_factory=Counter)
    samples: dict[int, list[tuple[int, Occurrence]]] = field(default_factory=dict)


@dataclass
class TraceState:
    """What a scan of part of a corpus found; :func:`merge_states` combines the states of disjoint parts.

    Attributes:
        positions: (response number, word start) -> matches there.
        token_counts: Corpus count of each token id.
        documents_by_store: Documents scanned, per store.
    """

    positions: defaultdict[tuple[int, int], PositionMatches] = field(
        default_factory=lambda: defaultdict(PositionMatches)
    )
    token_counts: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    documents_by_store: Counter[str] = field(default_factory=Counter)


def occurrence_priority(store: str, row: int, offset: int) -> int:
    """Fixed pseudo-random 64-bit priority of an occurrence.

    A span samples its occurrences with the lowest priorities: a uniform sample without replacement that does not
    depend on how the corpus is sharded or ordered.
    """
    digest = hashlib.blake2b(f"{store}\n{row}\n{offset}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def _kgram_hashes(tokens: np.ndarray, k: int) -> np.ndarray:
    """Hashes of the k-grams of a uint64 token array, one per start position."""
    count = max(len(tokens) - k + 1, 0)
    hashes = np.zeros(count, dtype=np.uint64)
    for j in range(k):
        hashes += tokens[j : j + count]
        hashes *= _HASH_MULTIPLIER
    return hashes


def build_response_index(responses: Sequence[Response], config: TraceConfig) -> ResponseIndex:
    """Hash the response k-grams that start at a word, with k = ``config.min_span_length``."""
    k = config.min_span_length
    word_start_ids = np.array(sorted(config.word_start_ids), dtype=np.uint64)
    delimiter_ids = np.array(sorted(config.delimiter_ids), dtype=np.uint64)
    indexed: list[IndexedResponse] = []
    keys: list[np.ndarray] = []
    owners: list[tuple[int, int]] = []
    for number, response in enumerate(responses):
        tokens = np.asarray(response.token_ids, dtype=np.uint64)
        positions = np.arange(len(tokens) + 1)
        is_word_start = np.isin(tokens, word_start_ids)
        next_delimiter = np.where(np.isin(tokens, delimiter_ids), positions[:-1], len(tokens))
        word_boundary = np.where(np.append(is_word_start, True), positions, 0)
        word_starts = np.flatnonzero(is_word_start)
        indexed.append(
            IndexedResponse(
                id=response.id,
                token_ids=tokens,
                word_starts=word_starts.tolist(),
                next_delimiter=np.minimum.accumulate(next_delimiter[::-1])[::-1].tolist(),
                word_boundary=np.maximum.accumulate(word_boundary).tolist(),
            )
        )
        hashed_starts = word_starts[word_starts <= len(tokens) - k]
        keys.append(_kgram_hashes(tokens, k)[hashed_starts])
        owners.extend((number, start) for start in hashed_starts.tolist())
    all_keys = np.concatenate(keys) if keys else np.zeros(0, dtype=np.uint64)
    order = np.argsort(all_keys, kind="stable")
    prefilter = np.zeros(1 << _PREFILTER_BITS, dtype=bool)
    prefilter[all_keys >> np.uint64(64 - _PREFILTER_BITS)] = True
    return ResponseIndex(config, indexed, all_keys[order], [owners[i] for i in order.tolist()], prefilter)


def scan_documents(documents: Iterable[CorpusDocument], index: ResponseIndex) -> TraceState:
    """Match documents, any part of the corpus, against the indexed responses."""
    state = TraceState()
    block: list[CorpusDocument] = []
    block_tokens = 0
    for document in documents:
        block.append(document)
        block_tokens += len(document.token_ids)
        if block_tokens >= _BLOCK_TOKENS:
            _scan_block(block, index, state)
            block, block_tokens = [], 0
    if block:
        _scan_block(block, index, state)
    return state


def _common_prefix_length(left: np.ndarray, right: np.ndarray) -> int:
    length = min(len(left), len(right))
    mismatches = np.flatnonzero(left[:length] != right[:length])
    return int(mismatches[0]) if mismatches.size else length


def _scan_block(documents: list[CorpusDocument], index: ResponseIndex, state: TraceState) -> None:
    config = index.config
    k = config.min_span_length
    separator = np.array([_SEPARATOR], dtype=np.uint64)
    pieces = [separator]
    for document in documents:
        pieces += [np.asarray(document.token_ids, dtype=np.uint64), separator]
    block = np.concatenate(pieces)
    lengths = np.array([len(document.token_ids) for document in documents])
    starts = (np.cumsum(lengths + 1) - lengths).tolist()
    state.token_counts = _add_counts(state.token_counts, np.bincount(block[block != _SEPARATOR].astype(np.int64)))
    state.documents_by_store.update(document.store for document in documents)

    hashes = _kgram_hashes(block, k)
    candidates = np.flatnonzero(index.prefilter[hashes >> np.uint64(64 - _PREFILTER_BITS)])
    first = np.searchsorted(index.keys, hashes[candidates], side="left")
    last = np.searchsorted(index.keys, hashes[candidates], side="right")
    found = first < last
    candidates, first, last = candidates[found], first[found], last[found]
    document_numbers = np.searchsorted(starts, candidates, side="right") - 1

    match_ends: dict[tuple[int, int], int] = {}
    document_best: dict[tuple[int, int, int], int] = {}
    for position, key_first, key_last, document_number in zip(
        candidates.tolist(), first.tolist(), last.tolist(), document_numbers.tolist(), strict=True
    ):
        document = documents[document_number]
        offset = position - starts[document_number]
        for response_number, start in index.owners[key_first:key_last]:
            response = index.responses[response_number]
            diagonal = (response_number, start - position)
            known_end = match_ends.get(diagonal, 0)
            if position < known_end:
                # A hit inside a longest match found earlier on the same alignment ends where that match ends.
                match_length = known_end - position
            else:
                match_length = _common_prefix_length(response.token_ids[start:], block[position:])
                match_ends[diagonal] = position + match_length
            if match_length < k:
                continue  # hash collision
            span_length = response.span_length(start, match_length)
            matches = state.positions[(response_number, start)]
            matches.longest = max(matches.longest, match_length)
            matches.occurrences[span_length] += 1
            if config.sample_size > 0:
                sample = matches.samples.setdefault(span_length, [])
                occurrence = Occurrence(document.store, document.row, offset)
                draw = (occurrence_priority(*occurrence), occurrence)
                if len(sample) < config.sample_size or draw < sample[-1]:
                    bisect.insort(sample, draw)
                    del sample[config.sample_size :]
            best_key = (response_number, start, document_number)
            document_best[best_key] = max(document_best.get(best_key, 0), span_length)
    for (response_number, start, document_number), span_length in document_best.items():
        state.positions[(response_number, start)].documents[(span_length, documents[document_number].store)] += 1


def _add_counts(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    total = np.zeros(max(len(left), len(right)), dtype=np.int64)
    total[: len(left)] += left
    total[: len(right)] += right
    return total


def merge_states(states: Iterable[TraceState], sample_size: int) -> TraceState:
    """Combine the states of disjoint parts of a corpus, given in any order."""
    merged = TraceState()
    for state in states:
        merged.token_counts = _add_counts(merged.token_counts, state.token_counts)
        merged.documents_by_store.update(state.documents_by_store)
        for key, matches in state.positions.items():
            target = merged.positions[key]
            target.longest = max(target.longest, matches.longest)
            target.occurrences.update(matches.occurrences)
            target.documents.update(matches.documents)
            for span_length, sample in matches.samples.items():
                target.samples[span_length] = sorted(target.samples.get(span_length, []) + sample)[:sample_size]
    return merged


def _sum_in_order(values: Iterable[float]) -> float:
    # infini-gram adds the log-probabilities one by one; sum() of floats compensates rounding since Python 3.12.
    total = 0.0
    for value in values:
        total += value
    return total


def _traced_response(number: int, state: TraceState, index: ResponseIndex, corpus_size: int) -> TracedResponse:
    config = index.config
    response = index.responses[number]
    tokens = response.token_ids.tolist()
    counts = state.token_counts
    log_probability = {
        token: math.log(counts[token]) - math.log(corpus_size)
        for token in set(tokens)
        if token < len(counts) and counts[token]
    }
    spans: list[Span] = []
    last_end = 0
    for start in response.word_starts:
        matches = state.positions.get((number, start))
        if matches is None:
            continue
        length = response.span_length(start, matches.longest)
        if length < config.min_span_length:
            continue
        # infini-gram counts the span with a second search (cpp_engine.h:1368). Here, span_length is non-decreasing in
        # the match length and maps `length` to itself, so a match covers the span exactly when its span length is at
        # least `length`; every occurrence is a hit, as the span has at least k tokens. So sum those bins.
        count = sum(occurrences for span_length, occurrences in matches.occurrences.items() if span_length >= length)
        if count > config.max_count or start + length <= last_end:
            continue
        last_end = start + length
        documents_by_store: Counter[str] = Counter()
        for (span_length, store), documents in matches.documents.items():
            if span_length >= length:
                documents_by_store[store] += documents
        draws = sorted(
            draw for span_length, sample in matches.samples.items() if span_length >= length for draw in sample
        )
        spans.append(
            Span(
                start=start,
                end=start + length,
                count=count,
                unigram_logprob_sum=_sum_in_order(log_probability[token] for token in tokens[start : start + length]),
                documents_by_store=dict(sorted(documents_by_store.items())),
                sample=tuple(occurrence for _, occurrence in draws[: config.sample_size]),
            )
        )

    selection_size = math.ceil(len(tokens) * OLMOTRACE_SPAN_DENSITY)
    selected = sorted(spans, key=lambda span: span.unigram_logprob_sum)[:selection_size]
    return TracedResponse(response.id, spans, sorted(selected, key=lambda span: span.start))


def traced_responses(state: TraceState, index: ResponseIndex) -> list[TracedResponse]:
    """The spans of every response, from the state of a scan of the whole corpus."""
    corpus_size = int(state.token_counts.sum()) + state.documents_by_store.total()
    return [_traced_response(number, state, index, corpus_size) for number in range(len(index.responses))]


def _split_by_response(state: TraceState) -> Iterator[tuple[int, TraceState]]:
    parts: defaultdict[int, TraceState] = defaultdict(TraceState)
    for key, matches in state.positions.items():
        parts[key[0]].positions[key] = matches
    yield from parts.items()
    yield _CORPUS_COUNTS_KEY, TraceState(token_counts=state.token_counts, documents_by_store=state.documents_by_store)


def trace_corpus(
    documents: Dataset[CorpusDocument], responses: Sequence[Response], config: TraceConfig, ctx: ZephyrContext
) -> list[TracedResponse]:
    """Trace responses against a corpus: scan its shards in parallel, then merge their states by response."""

    def scan_shard(shard: Iterator[CorpusDocument], _: ShardInfo) -> Iterator[tuple[int, TraceState]]:
        yield from _split_by_response(scan_documents(shard, build_response_index(responses, config)))

    pipeline = documents.map_shard(scan_shard).group_by(
        key=lambda part: part[0],
        reducer=lambda _, parts: merge_states((state for _, state in parts), config.sample_size),
    )
    state = merge_states(ctx.execute(pipeline).results, config.sample_size)
    return traced_responses(state, build_response_index(responses, config))
