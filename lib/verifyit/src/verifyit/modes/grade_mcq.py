# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade a multiple-choice answer according to its ``McqExtraction`` mode.

``FINAL_CHOICE``, the default, extracts one boxed, labeled, or bare option letter (or matching
option text) from the final answer and fails closed on ambiguity. ``SUPERGPQA_BENCHMARK`` and
``MEDMCQA_BENCHMARK`` are opt-in reproductions of their published benchmark runners.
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
from verifyit.modes.extract import (
    BOLD_MARKERS,
    BOXED,
    EMPHASIS,
    brace_end,
    collapse_whitespace,
    last_line,
    strip_math_delimiters,
    unwrap_bold_answer,
)
from verifyit.spec import McqExtraction, McqSpec
from verifyit.supergpqa_extraction import SUPERGPQA_LETTERS, supergpqa_reference_answer

# lm-eval-harness `medmcqa_cot` (MIT, d6de81643928d653435c431bae19945d41d32520): the first match is the answer.
# The trailing boundary is Marin's: lm-eval reads `Final Answer: Bone marrow` as B.
MEDMCQA_FINAL_ANSWER = re.compile(r"Final Answer:\s*(?:\*\*)?\s*([A-D])(?![A-Za-z0-9])")
MAX_OPTIONS = len(string.ascii_uppercase)

_LATEX_TEXT_WRAPPERS = (r"\textbf", r"\text", r"\mathbf", r"\mathrm", r"\mathit", r"\mbox")
_ENCLOSING_COMMANDS = (*_LATEX_TEXT_WRAPPERS, r"\boxed")
_CLAIM_BODY = r"(?:the\s+)?(?:final\s+)?(?:correct\s+)?(?:answer|option|choice)(?:\s+is\s*:?|\s*:)"
_CHOICE_CLAIM = re.compile(
    rf"(?:^|[.?!,;]\s+)(?:(?:so|therefore|thus|hence|actually)\b[,\s]+)?{_CLAIM_BODY}\s*(?P<answer>.+)$",
    re.IGNORECASE,
)
_ENCLOSED_LETTER = re.compile(r"^(?:\(\s*([A-Za-z])\s*\)|\[\s*([A-Za-z])\s*\]|([A-Za-z]))[.)]?$")
_CONJUNCTIONS = r"(?i:or|and|but|instead|rather)"
_CONJUNCTED_LETTER = re.compile(rf"\b{_CONJUNCTIONS}\b(?:\s+(?:option|choice|answer)\b)?[^\w]*([A-Z])(?![A-Za-z0-9])")
"""A letter joined to a preceding conjunction, as in `\\boxed{D} or B`: a second stated answer."""
_LEADING_CONJUNCTED_LETTER = re.compile(rf"(?<![A-Za-z0-9])([A-Za-z])(?![A-Za-z0-9])[^\w]*{_CONJUNCTIONS}\b")
"""A letter joined to a following conjunction, as in `B or \\boxed{D}`."""
_TRAILING_LETTER = re.compile(r"(?<![A-Za-z0-9])([A-Za-z])[)\]}*_$.,;:!\s]*$")
"""A lone letter that ends the line, as in `\\boxed{D}, B` or `\\boxed{D} or b`."""
_NOT_BEFORE = re.compile(r"(?i)\bnot$")
"""A letter `not` excludes states no answer, so `\\boxed{D}, not B` reads as D alone."""
_LABELED_CHOICE_PREFIX = re.compile(
    r"^(?:\(\s*([A-Za-z])\s*\)|\[\s*([A-Za-z])\s*\]|([A-Za-z])[.)])\s*(?:[~:]|\\[\s,;:]|\s)*(.+)$",
    re.DOTALL,
)
_CLAIM_LEADING_LETTER = re.compile(r"[\s(\[{*_$\\]*([A-Za-z])(?![A-Za-z0-9])")
"""The letter an answer claim opens with; lowercase is a choice only after a claim."""
_CLAIM_RATIONALE = re.compile(r"(?i)^\s*(?:[,;:.!?)\]}]+|(?:because|since|as|due|for|given)\b)")
"""What may follow a claimed letter: punctuation or the word that introduces its rationale."""
_LATEX_SPACES = re.compile(r"(?:\\(?:quad|qquad|,|;|:|\s)|~)+")
_EMPHASIS_MARKS = re.compile("|".join(BOLD_MARKERS))


def _boxed_spans(text: str) -> list[tuple[int, int]]:
    """Start and end index of each outermost brace-balanced ``\\boxed{...}`` in ``text``, in order."""
    spans: list[tuple[int, int]] = []
    pos = 0
    while (start := text.find(BOXED, pos)) >= 0:
        end = brace_end(text, start + len(BOXED))
        if end < 0:
            break
        spans.append((start, end + 1))
        pos = end + 1
    return spans


def _all_boxed(text: str) -> list[str]:
    """Brace-balanced contents of each outermost ``\\boxed{...}`` in ``text``, in order."""
    return [text[start + len(BOXED) : end - 1].strip() for start, end in _boxed_spans(text)]


def _strip_boxed(text: str) -> str:
    """``text`` with every ``\\boxed{...}`` removed."""
    pieces: list[str] = []
    pos = 0
    for start, end in _boxed_spans(text):
        pieces.append(text[pos:start])
        pos = end
    pieces.append(text[pos:])
    return "".join(pieces)


def _leading_letter(text: str) -> str | None:
    """The uppercase option letter ``text`` opens with after its wrappers; lowercase is prose."""
    match = re.match(r"[\s(\[{*_$\\]*([A-Z])(?![A-Za-z0-9])", _strip_choice_wrappers(text))
    return match.group(1) if match else None


def _unwrap_latex_group(text: str, prefix: str) -> tuple[str, str] | None:
    """If ``text`` starts with ``prefix{...}``, return ``(inner, rest)`` using balanced braces."""
    if not text.startswith(prefix + "{"):
        return None
    body = len(prefix) + 1
    end = brace_end(text, body)
    if end < 0:
        return None
    return text[body:end].strip(), text[end + 1 :].strip()


def _choice_prose(text: str) -> str:
    """``text`` with math spans and LaTeX or Markdown decoration removed."""
    value = re.sub(r"\$[^$]*\$", " ", text)
    value = re.sub(r"\\[A-Za-z]+", " ", value)
    return re.sub(r"[{}$*_]", " ", value)


def _unboxed_choices(text: str) -> set[str]:
    """Option letters ``text`` states outside a box.

    A letter states a choice when an answer claim introduces it, when a conjunction joins
    it, or when it ends the line. An article, an acronym, or a math variable does not.
    """
    cleaned = _choice_prose(text)
    letters: set[str] = set()
    if claim := _CHOICE_CLAIM.search(cleaned):
        if (claimed := _leading_letter(claim.group("answer"))) is not None:
            letters.add(claimed)
    for match in _CONJUNCTED_LETTER.finditer(cleaned):
        letters.add(match.group(1).upper())
    for match in _LEADING_CONJUNCTED_LETTER.finditer(cleaned):
        letters.add(match.group(1).upper())
    for match in _TRAILING_LETTER.finditer(cleaned):
        if _NOT_BEFORE.search(cleaned[: match.start()].rstrip(" ([")):
            continue
        letters.add(match.group(1).upper())
    return letters


def _strip_choice_wrappers(text: str) -> str:
    """Strip enclosing math delimiters, Markdown emphasis, LaTeX text commands, and boxes."""
    value = text.strip()
    changed = True
    while changed:
        # A sentence-ending mark sits outside the wrapper, so it would hide the wrapper
        # from the checks below: `The answer is $D$.` and `\textbf{(D)}.` are answers.
        value = value.rstrip(".,;:").strip()
        changed = False
        unwrapped = unwrap_bold_answer(strip_math_delimiters(value))
        for marker in EMPHASIS:
            if unwrapped.startswith(marker) and unwrapped.endswith(marker) and len(unwrapped) > 2 * len(marker):
                unwrapped = unwrapped[len(marker) : -len(marker)].strip()
        if unwrapped != value:
            value = unwrapped
            changed = True
            continue
        for command in _ENCLOSING_COMMANDS:
            group = _unwrap_latex_group(value, command)
            if group is not None and not group[1]:
                value = group[0]
                changed = True
                break
    return value


def _normalize_option_text(text: str) -> str:
    """Normalize an option value for exact comparison after stripping LaTeX spacing/wrappers."""
    value = _LATEX_SPACES.sub(" ", text)
    value = _strip_choice_wrappers(value)
    return collapse_whitespace(value).rstrip(".").strip()


def _parse_choice_expression(expr: str, letters: tuple[str, ...], option_texts: tuple[str, ...]) -> str | None:
    """Parse one candidate expression into a single option letter in ``letters``, or ``None``."""
    cleaned = _strip_choice_wrappers(expr)
    if not cleaned:
        return None
    # Standalone letter (with optional parentheses/brackets/period).
    if match := _ENCLOSED_LETTER.fullmatch(cleaned):
        letter = (match.group(1) or match.group(2) or match.group(3)).upper()
        return letter if letter in letters else None
    # Leading LaTeX-wrapped label followed by option text, e.g. `\textbf{(D)}~182`.
    label_prefix: str | None = None
    remainder = ""
    for command in _LATEX_TEXT_WRAPPERS:
        group = _unwrap_latex_group(cleaned, command)
        if group is not None and group[1]:
            inner_match = _ENCLOSED_LETTER.fullmatch(_strip_choice_wrappers(group[0]))
            if inner_match is not None:
                label_prefix = (inner_match.group(1) or inner_match.group(2) or inner_match.group(3)).upper()
                remainder = _LATEX_SPACES.sub(" ", group[1]).lstrip(" :~").strip()
                break
    if label_prefix is None:
        if prefix_match := _LABELED_CHOICE_PREFIX.fullmatch(cleaned):
            label_prefix = (prefix_match.group(1) or prefix_match.group(2) or prefix_match.group(3)).upper()
            remainder = prefix_match.group(4).strip()
    if label_prefix is not None:
        if label_prefix not in letters or not option_texts:
            return None
        expected_text = _normalize_option_text(option_texts[letters.index(label_prefix)])
        if expected_text and _normalize_option_text(remainder) == expected_text:
            return label_prefix
        return None
    # Option-text-only answer, e.g. `182` or `\boxed{182}`.
    if option_texts:
        normalized_expr = _normalize_option_text(cleaned)
        matches = [
            letters[idx] for idx, option in enumerate(option_texts) if _normalize_option_text(option) == normalized_expr
        ]
        if len(matches) == 1:
            return matches[0]
    return None


def _claimed_choice(expr: str, letters: tuple[str, ...], option_texts: tuple[str, ...]) -> str | None:
    """The letter a claim states before its rationale, as in `Answer: B because ...`.

    A claim is the only place where prose may follow the letter: a bare final line or a boxed
    expression keeps the strict rules above. Prose that reads as an article (`Answer: A proton ...`)
    or that names any other letter, including one this task does not offer, states no single choice.
    """
    cleaned = _strip_choice_wrappers(expr)
    match = _CLAIM_LEADING_LETTER.match(cleaned)
    if match is None:
        return None
    letter = match.group(1).upper()
    if letter not in letters:
        return None
    remainder = cleaned[match.end() :]
    if not _CLAIM_RATIONALE.match(remainder) or _unboxed_choices(remainder):
        return None
    return letter


def _last_claimed_choice(text: str, letters: tuple[str, ...], option_texts: tuple[str, ...]) -> str | None:
    """The choice the last explicit answer claim in ``text`` states, when it states one.

    The last claim is the reply's answer: an unreadable one fails closed instead of falling back to
    an earlier statement the reply may have revised.
    """
    for line in reversed(text.splitlines()):
        claim = _CHOICE_CLAIM.search(_EMPHASIS_MARKS.sub("", line))
        if claim is None:
            continue
        answer = claim.group("answer")
        return _parse_choice_expression(answer, letters, option_texts) or _claimed_choice(answer, letters, option_texts)
    return None


def extract_final_choice(text: str, letters: tuple[str, ...], option_texts: tuple[str, ...]) -> str | None:
    """Extract one option letter from the final answer of ``text``, failing closed on ambiguity.

    Checks boxed expression(s) on the final line (requiring agreement when multiple boxes appear),
    then an explicit answer/option claim on the final line, then the last explicit claim earlier in
    the response, and finally a bare choice or exact option text on the final line. A box the reply
    does not state again is not a final choice: a reply that ends without one scores nothing.
    """
    stripped = text.strip()
    if not stripped:
        return None
    line = last_line(stripped)
    assert line is not None
    # 1. Boxed expression(s) on the final line: all must parse and agree.
    line_boxes = _all_boxed(line)
    if line_boxes:
        parsed = [_parse_choice_expression(box, letters, option_texts) for box in line_boxes]
        if any(choice is None for choice in parsed):
            return None
        unique = set(parsed)
        if len(unique) != 1:
            return None
        # A different option letter stated outside the boxes contradicts the boxed answer
        # (`\boxed{D} or B`, `Answer: B, not \boxed{D}.`), so the line is ambiguous.
        stated = _unboxed_choices(_strip_boxed(line)) & set(letters)
        return parsed[0] if stated <= {parsed[0]} else None
    # 2. Explicit answer/option claim on the final line (e.g. `The answer is (D).`, `Answer: **D**`).
    #    Markdown emphasis can wrap the whole claim (`**The answer is D.**`), so it is removed first.
    if claim := _CHOICE_CLAIM.search(_EMPHASIS_MARKS.sub("", line)):
        return _parse_choice_expression(claim.group("answer"), letters, option_texts) or _claimed_choice(
            claim.group("answer"), letters, option_texts
        )
    # 3. The last explicit answer claim earlier in the response, so an answer-first reply whose
    #    remaining prose merely explains it keeps its choice. A later revision is a later claim.
    if choice := _last_claimed_choice(stripped, letters, option_texts):
        return choice
    # 4. Bare final line (standalone letter, labeled option text, or exact option text).
    return _parse_choice_expression(line, letters, option_texts)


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


def option_letters(spec: McqSpec) -> tuple[str, ...]:
    """The declared option letters in order, defaulting to ``A`` onward for ``spec.options`` options."""
    if spec.letters is not None:
        return spec.letters
    return tuple(string.ascii_uppercase[: spec.options])


def validate_mcq(spec: McqSpec) -> None:
    empty_output_policy(spec)
    if type(spec.options) is not int or not 1 <= spec.options <= MAX_OPTIONS:
        raise InvalidTask(f"mcq options must be 1..{MAX_OPTIONS}, got {spec.options}")
    letters = option_letters(spec)
    if (
        len(letters) != spec.options
        or len(set(letters)) != len(letters)
        or not all(isinstance(letter, str) and len(letter) == 1 and letter.isalpha() for letter in letters)
    ):
        raise InvalidTask("mcq option letters must name each option once, in order")
    if not isinstance(spec.expected, str):
        raise InvalidTask("mcq expected must be a string")
    expected = spec.expected.strip().upper()
    if expected not in letters:
        raise InvalidTask(f"mcq expected {spec.expected!r} is not one of {letters!r}")
    if spec.abstention is None:
        if isinstance(spec.abstention_reward, bool) or spec.abstention_reward != 0.0:
            raise InvalidTask("mcq abstention reward requires an abstention option")
    else:
        if not isinstance(spec.abstention, str) or spec.abstention.strip().upper() not in letters:
            raise InvalidTask(f"mcq abstention {spec.abstention!r} is not one of {letters!r}")
        if spec.abstention.strip().upper() == expected:
            raise InvalidTask("mcq abstention must be another option than the expected answer")
        if isinstance(spec.abstention_reward, bool) or not 0.0 <= spec.abstention_reward < 1.0:
            raise InvalidTask(f"mcq abstention reward must be in [0, 1), got {spec.abstention_reward!r}")
    if spec.extraction is McqExtraction.SUPERGPQA_BENCHMARK:
        if spec.options > len(SUPERGPQA_LETTERS):
            raise InvalidTask(f"SuperGPQA reference extraction supports at most {len(SUPERGPQA_LETTERS)} options")
        if len(spec.option_texts) != spec.options or not all(isinstance(text, str) for text in spec.option_texts):
            raise InvalidTask("SuperGPQA reference extraction requires one option text per option")
    if spec.extraction is McqExtraction.MEDMCQA_BENCHMARK and spec.options != 4:
        raise InvalidTask(f"MedMCQA reference extraction requires 4 options, got {spec.options}")
    if spec.extraction is McqExtraction.FINAL_CHOICE and spec.option_texts:
        if len(spec.option_texts) != spec.options or not all(isinstance(text, str) for text in spec.option_texts):
            raise InvalidTask("final_choice extraction requires one option text per option when option_texts is set")


def mcq_reward(spec: McqSpec, answer: str | None) -> float:
    """The credit an extracted letter earns: full for the key, the declared share for abstention.

    The abstention option is compared without regard to case; the key's comparison keeps the exact
    answer the extraction produced, as the reference modes require.
    """
    if answer is None:
        return 0.0
    if spec.abstention is not None and answer.strip().upper() == spec.abstention.strip().upper():
        return spec.abstention_reward
    return float(answer == spec.expected.strip().upper())


def grade_mcq_choice(spec: McqSpec, choice: str) -> Reward:
    """Score one already-extracted option letter; an empty choice and other text score zero.

    Adapters that apply their source's own extractor use this; a reply that still holds prose,
    labels or reasoning goes through :func:`grade_mcq_candidate`.
    """
    validate_mcq(spec)
    letters = option_letters(spec)
    expected = spec.expected.strip().upper()
    extracted = choice.strip()
    if not extracted:
        return scored(0.0, reason="no_choice", expected=expected)
    if extracted.upper() not in letters:
        return scored(0.0, reason="out_of_range", extracted=extracted, expected=expected)
    return scored(mcq_reward(spec, extracted.upper()), extracted=extracted.upper(), expected=expected)


def grade_mcq_candidate(spec: McqSpec, candidate: str) -> Reward:
    """Score a reply, or text a caller already extracted from it, under the spec's extraction."""
    validate_mcq(spec)
    letters = option_letters(spec)
    expected = spec.expected.strip().upper()
    if spec.extraction is McqExtraction.SUPERGPQA_BENCHMARK:
        answer = supergpqa_reference_answer(final_text(candidate), spec.option_texts)
        return scored(mcq_reward(spec, answer), extracted=answer, expected=expected)
    if spec.extraction is McqExtraction.MEDMCQA_BENCHMARK:
        match = MEDMCQA_FINAL_ANSWER.search(final_text(candidate))
        answer = match.group(1) if match else None
        return scored(mcq_reward(spec, answer), extracted=answer, expected=expected)
    answer = extract_final_choice(final_text(candidate), letters, spec.option_texts)
    return scored(mcq_reward(spec, answer), extracted=answer, expected=expected)


def grade(spec: McqSpec, tests_dir: Path, workspace: Path) -> Reward:
    # A malformed reference is a task defect even when the answer file is absent.
    validate_mcq(spec)
    text = read_output(spec, workspace)
    if text is None:
        return scored(0.0, reason="no_output")
    return grade_mcq_candidate(spec, text)
