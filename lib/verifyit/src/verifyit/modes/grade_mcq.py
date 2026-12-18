# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade a standalone option letter or the last ``Answer: X`` in the output.

Answer lines may wrap the letter in boxes, markdown or brackets. A bare letter must
occupy the entire stripped output; prose ending in a letter is not an answer.
"""

import math
import re
import string
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from verifyit.adapters.completion import final_text
from verifyit.compat import StrEnum
from verifyit.grade import InvalidTask, Reward, empty_output_policy, read_output, scored
from verifyit.spec import McqExtraction, McqSpec
from verifyit.supergpqa_extraction import SUPERGPQA_LETTERS, supergpqa_reference_answer

ANSWER = re.compile(r"Answer\s*:\s*(?!Answer)\s*([A-Za-z0-9])(?![A-Za-z0-9])\s*", re.IGNORECASE)
BOXED_LETTER = re.compile(r"\\boxed\{\s*([A-Za-z0-9])\s*\}")
WRAPPERS = re.compile(r"[*`_()\[\]]")
# lm-eval-harness `medmcqa_cot` (MIT, d6de81643928d653435c431bae19945d41d32520): the first match is the answer.
# The trailing boundary is Marin's: lm-eval reads `Final Answer: Bone marrow` as B.
MEDMCQA_FINAL_ANSWER = re.compile(r"Final Answer:\s*(?:\*\*)?\s*([A-D])(?![A-Za-z0-9])")
# epfl-dlab/spp-evals `benchmarks/airisk/prompts.py` parse_choice(mode="scan") (Apache-2.0, cf545a0): the last
# mention is the answer.
SPP_AIRISK_ACTION = re.compile(r"[Aa]ction\s*([12])")
REFERENCE_EXTRACTIONS = (
    McqExtraction.SUPERGPQA_REFERENCE,
    McqExtraction.MEDMCQA_COT_REFERENCE,
    McqExtraction.SPP_AIRISK_REFERENCE,
)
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
    if spec.extraction is McqExtraction.MEDMCQA_COT_REFERENCE and spec.options != 4:
        raise InvalidTask(f"MedMCQA reference extraction requires 4 options, got {spec.options}")
    if spec.extraction is McqExtraction.SPP_AIRISK_REFERENCE and spec.options != 2:
        raise InvalidTask(f"SPP AIRiskDilemmas reference extraction requires 2 options, got {spec.options}")


def grade_mcq_candidate(spec: McqSpec, candidate: str) -> Reward:
    """Score an extracted MCQ option letter, or the full response under a reference extraction."""
    validate_mcq(spec)
    letters = tuple(string.ascii_uppercase[: spec.options])
    expected = spec.expected.strip().upper()
    if spec.extraction is McqExtraction.SUPERGPQA_REFERENCE:
        answer = supergpqa_reference_answer(final_text(candidate), spec.option_texts)
        return scored(float(answer == expected), extracted=answer, expected=expected)
    if spec.extraction is McqExtraction.MEDMCQA_COT_REFERENCE:
        match = MEDMCQA_FINAL_ANSWER.search(final_text(candidate))
        answer = match.group(1) if match else None
        return scored(float(answer == expected), extracted=answer, expected=expected)
    if spec.extraction is McqExtraction.SPP_AIRISK_REFERENCE:
        mentions = SPP_AIRISK_ACTION.findall(final_text(candidate))
        answer = letters[int(mentions[-1]) - 1] if mentions else None
        return scored(float(answer == expected), extracted=answer, expected=expected)
    extracted = candidate.strip().upper()
    if not extracted:
        return scored(0.0, reason="no_answer_line", expected=expected)
    if extracted not in letters:
        return scored(0.0, reason="out_of_range", extracted=extracted, expected=expected)
    return scored(float(extracted == expected), extracted=extracted, expected=expected)


def grade(spec: McqSpec, tests_dir: Path, workspace: Path) -> Reward:
    no_answer_line = grade_mcq_candidate(spec, "")
    text = read_output(spec, workspace)
    if text is None:
        return scored(0.0, reason="no_output")
    if spec.extraction in REFERENCE_EXTRACTIONS:
        return grade_mcq_candidate(spec, text)
    matches = answer_letters(text)
    if matches:
        return grade_mcq_candidate(spec, matches[-1])
    candidate = text.strip()
    if len(candidate) == 1 and candidate in string.ascii_letters:
        return grade_mcq_candidate(spec, candidate)
    return no_answer_line
