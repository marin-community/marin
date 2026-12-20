# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build-time verifiers. Every check is a hard failure, not a warning.

The rules are the ones in the design note: the answer must be recomputable from
the spec, it must lie inside generator-authored text (a needle span), the
anti-hallucination hash must not already be in the haystack (the question itself
carries it by design), the question must not leak a position, and answers must
stay short.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from experiments.lce_synth import artifacts
from experiments.lce_synth.families import derive_answer
from experiments.lce_synth.plan import AnswerKind, SamplePlan
from experiments.lce_synth.text import TURN_SEPARATOR, TokenCounter, flatten_turns

MAX_ANSWER_TOKENS = 512
MAX_REFERENCE_ANSWER_TOKENS = 96
SPAN_ANSWER_KINDS = frozenset({AnswerKind.SPAN, AnswerKind.RECORD_REF, AnswerKind.SHORT_SPAN})
POSITION_LEAK_PATTERN = re.compile(r"\b(turn|message|index|offset)\s+\d+", re.IGNORECASE)
IDENTIFIER_BREAK_PATTERN = re.compile(r"[:([\s]")


@dataclass(frozen=True)
class Verification:
    """What the verifier measured, for the per-sample manifest."""

    answer_tokens: int
    flattened_tokens: int
    span_hits: int


def verify_sample(plan: SamplePlan, counter: TokenCounter, *, token_ids: Sequence[int] | None = None) -> Verification:
    """Assert every invariant of one sample and return its measurements."""
    text = flatten_turns(plan.turns)
    recomputed = derive_answer(plan.family, plan.derivation)
    if recomputed != plan.answer:
        raise AssertionError(f"{plan.family}: answer is not derivable from the spec")

    answer_tokens = counter.count(plan.answer)
    limit = MAX_ANSWER_TOKENS if plan.answer_kind in SPAN_ANSWER_KINDS else MAX_REFERENCE_ANSWER_TOKENS
    if answer_tokens > limit:
        raise AssertionError(f"{plan.family}: answer is {answer_tokens} tokens, over the {limit}-token cap")

    haystack_text = TURN_SEPARATOR.join(turn.text for turn in plan.turns if turn.tag != "question")
    if plan.hash_prefix:
        if plan.hash_prefix in haystack_text:
            raise AssertionError(f"{plan.family}: hash prefix already appears in the haystack")
        if not plan.answer.startswith(plan.hash_prefix):
            raise AssertionError(f"{plan.family}: hash-prefixed family without the prefix in the answer")

    if POSITION_LEAK_PATTERN.search(plan.question):
        raise AssertionError(f"{plan.family}: question leaks a position: {plan.question!r}")

    spans = [needle.span for needle in plan.needles]
    if not spans:
        raise AssertionError(f"{plan.family}: sample has no needles")
    answer_body = plan.answer.removeprefix(f"{plan.hash_prefix}\n") if plan.hash_prefix else plan.answer
    _assert_answer_lives_in_needle_text(plan, answer_body, spans)

    for needle in plan.needles:
        if text.count(needle.span) != 1:
            raise AssertionError(f"{plan.family}: needle span for {needle.ticket} is not unique in the conversation")
        turn = plan.turns[needle.turn_index]
        if needle.span not in turn.text:
            raise AssertionError(f"{plan.family}: needle {needle.ticket} points at a turn that does not carry it")

    violations = artifacts.style_gate_violations([plan.question, plan.answer, *spans])
    if violations:
        raise AssertionError(f"{plan.family}: banned register in generator text: {violations}")

    eval_phrases = artifacts.eval_phrase_violations([plan.question, plan.answer])
    if eval_phrases:
        raise AssertionError(f"{plan.family}: question wording collides with an eval: {eval_phrases}")

    span_hits = text.count(answer_body) if plan.answer_kind in SPAN_ANSWER_KINDS else 0
    if plan.answer_kind is AnswerKind.SPAN and span_hits != 1:
        raise AssertionError(f"{plan.family}: quoted answer appears {span_hits} times, expected once")
    if plan.answer_kind is AnswerKind.RECORD_REF:
        identifier = _answer_identifier(answer_body)
        if identifier not in text:
            raise AssertionError(f"{plan.family}: answer identifier {identifier!r} does not appear in the conversation")

    return Verification(
        answer_tokens=answer_tokens,
        flattened_tokens=counter.count(text) if token_ids is None else len(token_ids),
        span_hits=span_hits,
    )


def _assert_answer_lives_in_needle_text(plan: SamplePlan, answer_body: str, spans: list[str]) -> None:
    """A quoted answer is a needle span; a reference names a record inside one.

    Numeric and boolean answers are checked by recomputation alone: the facts they
    aggregate are in the needles, but the rendered answer need not contain them.
    """
    kind = plan.answer_kind
    if kind is AnswerKind.SPAN:
        if not any(answer_body in span for span in spans):
            raise AssertionError(f"{plan.family}: quoted answer is not a generator-authored needle span")
    elif kind in (AnswerKind.RECORD_REF, AnswerKind.SHORT_SPAN):
        identifier = _answer_identifier(answer_body)
        if not any(identifier in span for span in spans):
            raise AssertionError(f"{plan.family}: answer identifier {identifier!r} is not in any needle span")
    elif kind is AnswerKind.ID_LIST:
        ids = [] if answer_body.strip() == "none" else [part.strip() for part in answer_body.split(",")]
        for identifier in ids:
            if not any(identifier in span for span in spans):
                raise AssertionError(f"{plan.family}: answer id {identifier!r} is not in any needle span")


def _answer_identifier(answer_body: str) -> str:
    """The leading identifier of an answer's first line, e.g. ``TKT-4F91C2``."""
    first_line = answer_body.split("\n")[0]
    return IDENTIFIER_BREAK_PATTERN.split(first_line, maxsplit=1)[0]


def rank_correlation(left_values: list[float], right_values: list[float]) -> float:
    """Rank correlation of two equal-length samples; ties break by sort order.

    It returns 0 for samples shorter than three, so the shard audit treats a shard
    with fewer needles as inconclusive rather than as evidence of independence.
    """
    if len(left_values) < 3:
        return 0.0

    def _ranks(items: list[float]) -> list[float]:
        order = sorted(range(len(items)), key=lambda index: items[index])
        positions = [0.0] * len(items)
        for position, index in enumerate(order):
            positions[index] = float(position)
        return positions

    left, right = _ranks(left_values), _ranks(right_values)
    mean_left = sum(left) / len(left)
    mean_right = sum(right) / len(right)
    numerator = sum((a - mean_left) * (b - mean_right) for a, b in zip(left, right, strict=True))
    denominator = sum((a - mean_left) ** 2 for a in left) ** 0.5 * sum((b - mean_right) ** 2 for b in right) ** 0.5
    return 0.0 if denominator == 0 else numerator / denominator
