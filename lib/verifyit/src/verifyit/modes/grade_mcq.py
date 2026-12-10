# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade a standalone option letter or the last ``Answer: X`` in the output.

Answer lines may wrap the letter in boxes, markdown or brackets. A bare letter must
occupy the entire stripped output; prose ending in a letter is not an answer.
"""

import math
import re
import string
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from verifyit.adapters.completion import final_text
from verifyit.compat import StrEnum
from verifyit.grade import (
    InvalidTask,
    Reward,
    empty_output_policy,
    read_output,
    scored,
    validate_positive_weight,
)
from verifyit.spec import McqExtraction, McqSpec
from verifyit.supergpqa_extraction import SUPERGPQA_LETTERS, supergpqa_reference_answer

ANSWER = re.compile(r"Answer\s*:\s*(?!Answer)\s*([A-Za-z0-9])(?![A-Za-z0-9])\s*")
BOXED_LETTER = re.compile(r"\\boxed\{\s*([A-Za-z0-9])\s*\}")
WRAPPERS = re.compile(r"[*`_()\[\]]")
# lm-eval-harness `medmcqa_cot` (MIT, d6de81643928d653435c431bae19945d41d32520): the first match is the answer.
# The trailing boundary is Marin's: lm-eval reads `Final Answer: Bone marrow` as B.
MEDMCQA_FINAL_ANSWER = re.compile(r"Final Answer:\s*(?:\*\*)?\s*([A-D])(?![A-Za-z0-9])")
GPQA_LETTER = re.compile(r"\b(A|B|C|D)\b")
LONGBENCH_V2_PARENTHESIZED = re.compile(r"The correct answer is \(([A-D])\)")
LONGBENCH_V2_BARE = re.compile(r"The correct answer is ([A-D])")
LONGBENCH_V2_REASONING_END = "</think>"
MAX_OPTIONS = len(string.ascii_uppercase)


class LikelihoodScoring(StrEnum):
    MOST_LIKELY = "most_likely"
    PROBABILITY_MASS = "probability_mass"


@dataclass(frozen=True)
class LikelihoodStatistics:
    """Corpus diagnostics, not a bounded candidate Reward."""

    mean_log_likelihood: float
    perplexity: float
    bits_per_unit: float


def _normalization_size(lengths: Sequence[int]) -> int:
    if (
        not isinstance(lengths, Sequence)
        or not lengths
        or any(type(length) is not int or length <= 0 for length in lengths)
    ):
        raise InvalidTask("likelihood normalization requires positive integer lengths")
    return len(lengths)


def _validate_likelihoods(likelihoods: Sequence[float], expected: int) -> None:
    if not isinstance(likelihoods, Sequence) or len(likelihoods) != expected:
        raise InvalidTask("likelihood count must match normalization lengths")
    try:
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            for value in likelihoods
        ):
            raise InvalidTask("model likelihoods must be finite numbers")
    except OverflowError as error:
        raise InvalidTask("model likelihoods must be finite numbers") from error


def summarize_log_likelihoods(
    likelihoods: Sequence[float], *, normalization_lengths: Sequence[int]
) -> LikelihoodStatistics:
    """Compute weighted corpus diagnostics under the supplied word/byte/token counts.

    Trusted lengths are validated before model observations. Log probabilities
    must be finite and nonpositive; source-order summation preserves corpus
    weighting. Invalid or unrepresentable statistics raise InvalidTask rather
    than returning a favorable zero. No result is converted into a Reward.
    """
    size = _normalization_size(normalization_lengths)
    _validate_likelihoods(likelihoods, size)
    if any(value > 0 for value in likelihoods):
        raise InvalidTask("model log-likelihoods must be nonpositive")
    try:
        total = sum(likelihoods)
        if not math.isfinite(total):
            raise InvalidTask("corpus log-likelihood sum must be finite")
        mean = total / sum(normalization_lengths)
        perplexity = math.exp(-mean)
        bits = -mean / math.log(2)
        if not all(math.isfinite(value) for value in (mean, perplexity, bits)):
            raise InvalidTask("corpus likelihood statistics must be finite")
    except OverflowError as error:
        raise InvalidTask("corpus likelihood statistics must be finite") from error
    return LikelihoodStatistics(mean, perplexity, bits)


def grade_mcq_likelihoods(
    likelihoods: Sequence[float],
    correct_indices: Sequence[int],
    *,
    normalization_lengths: Sequence[int],
    policy: LikelihoodScoring,
) -> Reward:
    """Grade choice likelihoods by first argmax or stable correct-answer mass.

    Normalization lengths encode the task's raw, character, byte, or token policy.
    Raw likelihoods use all ones. Correct indices may name several alternatives;
    repeated indices never increase probability mass. Malformed vectors raise
    InvalidTask, so the dispatch boundary emits zero without a reward file.
    """
    if not isinstance(policy, LikelihoodScoring):
        raise InvalidTask("unknown MCQ likelihood scoring policy")
    options = _normalization_size(normalization_lengths)
    if (
        not isinstance(correct_indices, Sequence)
        or not correct_indices
        or any(type(index) is not int or not 0 <= index < options for index in correct_indices)
    ):
        raise InvalidTask("MCQ requires correct indices within the declared choices")
    _validate_likelihoods(likelihoods, options)
    try:
        scores = [value / length for value, length in zip(likelihoods, normalization_lengths, strict=True)]
    except OverflowError as error:
        raise InvalidTask("MCQ likelihoods must be finite numbers") from error
    selected = max(range(options), key=scores.__getitem__)
    correct = sorted(set(correct_indices))
    if policy is LikelihoodScoring.MOST_LIKELY:
        return scored(float(selected in correct), selected_index=selected, correct_indices=correct)
    maximum = scores[selected]
    weights = [math.exp(value - maximum) for value in scores]
    denominator = math.fsum(weights)
    return scored(
        math.fsum(weights[index] for index in correct) / denominator,
        selected_index=selected,
        correct_indices=correct,
        probabilities=[weight / denominator for weight in weights],
    )


def answer_letters(text: str) -> list[str]:
    """Every letter stated on an ``Answer:`` line, wrappers around the letter removed."""
    return ANSWER.findall(WRAPPERS.sub("", BOXED_LETTER.sub(r"\1", text)))


def validate_mcq(spec: McqSpec) -> None:
    empty_output_policy(spec)
    if type(spec.options) is not int or not 1 <= spec.options <= MAX_OPTIONS:
        raise InvalidTask(f"mcq options must be 1..{MAX_OPTIONS}, got {spec.options}")
    letters = tuple(string.ascii_uppercase[: spec.options])
    if not isinstance(spec.expected, str):
        raise InvalidTask("mcq expected must be a string")
    expected = spec.expected.strip().upper()
    if expected not in letters:
        raise InvalidTask(f"mcq expected {spec.expected!r} is not one of {letters!r}")
    if spec.extraction is McqExtraction.SUPERGPQA_REFERENCE:
        if spec.options > len(SUPERGPQA_LETTERS):
            raise InvalidTask(f"SuperGPQA reference extraction supports at most {len(SUPERGPQA_LETTERS)} options")
        if len(spec.option_texts) != spec.options or not all(isinstance(text, str) for text in spec.option_texts):
            raise InvalidTask("SuperGPQA reference extraction requires one option text per option")
    if (
        spec.extraction
        in (
            McqExtraction.MEDMCQA_COT_REFERENCE,
            McqExtraction.GPQA_EVALCHEMY,
            McqExtraction.LONGBENCH_V2,
        )
        and spec.options != 4
    ):
        raise InvalidTask(f"{spec.extraction} extraction requires 4 options, got {spec.options}")
    if (spec.weighted_metric is None) != (spec.weight is None):
        raise InvalidTask("mcq weighted_metric and weight must be set together")
    if spec.weighted_metric is not None:
        if not isinstance(spec.weighted_metric, str) or not spec.weighted_metric.strip():
            raise InvalidTask("mcq weighted_metric must be a non-empty string")
        validate_positive_weight(spec.weight, "mcq weight")


def _grade_supergpqa(spec: McqSpec, candidate: str, expected: str, _letters: tuple[str, ...]) -> Reward:
    answer = supergpqa_reference_answer(final_text(candidate), spec.option_texts)
    return scored(float(answer == expected), extracted=answer, expected=expected)


def _grade_medmcqa(_spec: McqSpec, candidate: str, expected: str, _letters: tuple[str, ...]) -> Reward:
    match = MEDMCQA_FINAL_ANSWER.search(final_text(candidate))
    answer = match.group(1) if match else None
    return scored(float(answer == expected), extracted=answer, expected=expected)


def _grade_gpqa(_spec: McqSpec, candidate: str, expected: str, _letters: tuple[str, ...]) -> Reward:
    matches = GPQA_LETTER.findall(candidate.upper())
    answer = (matches[-1] if matches else candidate.strip().strip(".")).rstrip(".").rstrip("/")
    return scored(float(answer == expected), extracted=answer, expected=expected)


def _grade_longbench_v2(_spec: McqSpec, candidate: str, expected: str, _letters: tuple[str, ...]) -> Reward:
    text = candidate.rsplit(LONGBENCH_V2_REASONING_END, 1)[-1].replace("*", "")
    match = LONGBENCH_V2_PARENTHESIZED.search(text) or LONGBENCH_V2_BARE.search(text)
    answer = match.group(1) if match else None
    score = float(answer == expected)
    return scored(
        score,
        metrics={"accuracy": score},
        model_answer=answer,
        answer_extraction_errors=[] if answer is not None else ["failed_to_parse"],
    )


def _grade_genomeqa(_spec: McqSpec, candidate: str, expected: str, letters: tuple[str, ...]) -> Reward:
    selected = candidate.rsplit("### Answer", 1)[-1].strip()
    declarations = answer_letters(selected)
    chosen = (declarations[-1] if declarations else selected).upper()
    answer = chosen if chosen in letters else ""
    correct = float(answer == expected)
    return scored(
        correct,
        metrics={"accuracy": correct, "unanswered": float(not answer)},
        genomeqa_parsing={"answer": answer},
    )


def _grade_answer_line(_spec: McqSpec, candidate: str, expected: str, letters: tuple[str, ...]) -> Reward:
    extracted = candidate.strip().upper()
    if not extracted:
        return scored(0.0, reason="no_answer_line", expected=expected)
    if extracted not in letters:
        return scored(0.0, reason="out_of_range", extracted=extracted, expected=expected)
    return scored(float(extracted == expected), extracted=extracted, expected=expected)


_ExtractionGrader = Callable[[McqSpec, str, str, tuple[str, ...]], Reward]


@dataclass(frozen=True)
class _ExtractionProtocol:
    grader: _ExtractionGrader
    probe: Callable[[str], str]


_EXTRACTION_PROTOCOLS: dict[McqExtraction, _ExtractionProtocol] = {
    McqExtraction.ANSWER_LINE: _ExtractionProtocol(_grade_answer_line, lambda letter: letter),
    McqExtraction.SUPERGPQA_REFERENCE: _ExtractionProtocol(_grade_supergpqa, lambda letter: f"Answer: {letter}"),
    McqExtraction.MEDMCQA_COT_REFERENCE: _ExtractionProtocol(_grade_medmcqa, lambda letter: f"Final Answer: {letter}"),
    McqExtraction.GPQA_EVALCHEMY: _ExtractionProtocol(_grade_gpqa, lambda letter: letter),
    McqExtraction.LONGBENCH_V2: _ExtractionProtocol(
        _grade_longbench_v2, lambda letter: f"The correct answer is ({letter})"
    ),
    McqExtraction.GENOMEQA: _ExtractionProtocol(_grade_genomeqa, lambda letter: letter),
}


def mcq_probe(spec: McqSpec, letter: str) -> str:
    """Format ``letter`` in the answer syntax required by ``spec.extraction``."""
    return _EXTRACTION_PROTOCOLS[spec.extraction].probe(letter)


def grade_mcq_candidate(spec: McqSpec, candidate: str) -> Reward:
    """Score an extracted MCQ option letter, or the full response under a reference extraction."""
    validate_mcq(spec)
    letters = tuple(string.ascii_uppercase[: spec.options])
    expected = spec.expected.strip().upper()
    reward = _EXTRACTION_PROTOCOLS[spec.extraction].grader(spec, candidate, expected, letters)
    if spec.weighted_metric is not None and spec.weight is not None:
        detail = dict(reward.detail)
        detail["metrics"] = {**detail.get("metrics", {}), spec.weighted_metric: reward.reward}
        detail["metric_weights"] = {**detail.get("metric_weights", {}), spec.weighted_metric: spec.weight}
        return replace(reward, detail=detail)
    return reward


def grade(spec: McqSpec, tests_dir: Path, workspace: Path) -> Reward:
    no_answer_line = grade_mcq_candidate(spec, "")
    text = read_output(spec, workspace)
    if text is None:
        return scored(0.0, reason="no_output")
    if spec.extraction is not McqExtraction.ANSWER_LINE:
        return grade_mcq_candidate(spec, text)
    matches = answer_letters(text)
    if matches:
        return grade_mcq_candidate(spec, matches[-1])
    candidate = text.strip()
    if len(candidate) == 1 and candidate in string.ascii_letters:
        return grade_mcq_candidate(spec, candidate)
    return no_answer_line
