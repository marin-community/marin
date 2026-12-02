# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Native short-answer protocols from Marin's Evalchemy overrides and lm-eval v0.4.12 (MIT)."""

import re
import string
from collections.abc import Mapping
from typing import Any
from urllib.parse import unquote

from verifyit.adapters.completion import END_OF_TURN, final_text
from verifyit.grade import InvalidTask, Reward, scored
from verifyit.modes.grade_exact import grade_collection_f1, grade_normalized_aliases

from .amc import last_boxed_answer

INVALID_ANSWER = "[invalid]"
GSM8K_STOPS = tuple("Question:" if stop == "\nQuestion:" else stop for stop in END_OF_TURN)
COMPLETION_REQUEST_STOPS = ("\nYou are an AI assistant", "\nQuestion:", "\nQ:", "\n[Question]")
GSM8K_REQUEST_STOPS = ("\nYou are an AI assistant", "Question:", "\nQ:", "\n[Question]")
_NUMBER = r"-?\$?\d[\d,]*(?:\.\d+)?"
_BARE_NUMBER = r"-?\d[\d,]*(?:\.\d+)?"
_GSM_FINAL_ANSWER = re.compile(rf"(?i)\b(?:final\s+answer|answer)\s*(?:is|:|=)?\s*({_NUMBER})")
_GSM_NUMERIC_CANDIDATE = re.compile(_NUMBER)
_ANNOTATED_SCALAR = re.compile(
    rf"^\s*(?:\\?\$|€|£)?\s*(?P<number>{_BARE_NUMBER})"
    r"(?P<unit>\s+[A-Za-z]+(?:\s+[A-Za-z]+)*|\s*%|/(?:day|week|month|year|hour|minute|second)s?)?"
    r"(?:\s*\(\s*=\s*(?:\d+(?:\.\d+)?\s+[A-Za-z]+\s*)+\))?\s*\.?\s*$"
)
_PROSE_SCALAR = re.compile(rf"^[A-Za-z][A-Za-z\s]*\s+(?P<number>{_BARE_NUMBER})\s+[A-Za-z][A-Za-z\s]*\.?$")
_CLOCK_ANSWER = re.compile(
    r"^\s*(?P<hour>\d{1,2}):(?P<minute>\d{2})(?:\s*(?:a\.?m\.?|p\.?m\.?))?\s*$",
    re.IGNORECASE,
)
_TEXT_ANNOTATION = re.compile(r"\\(?:text|textbf|mathrm|operatorname)\s*\{([^{}]*)\}")
_TEXT_BLOCK = re.compile(r"\\(?:text|textbf|mathrm|operatorname)\s*\{[^{}]*\}")
_ANSWER_MARKER = re.compile(r"(?im)^[ \t]*(?:(?:final)[ \t]+)?(?:answer|a)[ \t]*:[ \t]*(?P<answer>\S[^\r\n]*)")
_EXPLICIT_ANSWER = re.compile(r"(?im)\b(?:the[ \t]+)?(?:final[ \t]+)?answer[ \t]+is[ \t]+(?P<answer>\S[^\r\n]*)")
_LEADING_ANSWER_MARKER = re.compile(r"(?i)^(?:(?:final)[ \t]+)?(?:answer|a)[ \t]*:[ \t]*")
_GSM_CHECK_LABEL = r"(?:sanity check|double-check|check|verification|confidence)\s*\*{0,2}:"
_GSM_CHECK = re.compile(rf"(?im)^\s*\*{{0,2}}{_GSM_CHECK_LABEL}")
_GSM_TRAILING_CHECK = re.compile(rf"(?i)\(\s*{_GSM_CHECK_LABEL}[^()]*\)\W*$")
_GSM_CONCLUSION = re.compile(r"(?im)^\s*(?:(?:final|correct|corrected)\s+)?answer\s*:\s*(?P<answer>\S[^\r\n]*)")
_GSM_RESULT = re.compile(rf"(?m)^####[ \t]+({_NUMBER})")
_GSM_BOLD = re.compile(r"\*\*([^*\r\n]+)\*\*")
_GSM_PRICE = re.compile(r"(?im)^\s*(?:original price|total cost)\s*:[ \t]*")
_GSM_ASKED_RATE = re.compile(r"(?i)\bhow much\b[^?]*\b(?:each|per)\s+(day|week|month|year|hour)\b")
_GSM_DURATION = re.compile(r"(\d+)\s+hours?\s+and\s+(\d+)\s+minutes?\.?", re.IGNORECASE)
_TRIVIA_REPEAT = re.compile(r"""(?i)["'“”][ \t]*(?:final[ \t]+)?answer[ \t]*:[ \t]*""")
_DROP_NUMBER = re.compile(r"[-+]?\$?\d[\d,]*(?:\.\d+)?%?")
_MONTHS = (
    "january|february|march|april|may|june|july|august|september|october|november|december"
    "|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec"
)
_DROP_DATE = re.compile(rf"\b(?:(\d{{1,2}})\s+)?({_MONTHS})\.?(?:\s+(\d{{3,4}}))?\b", re.IGNORECASE)
_DROP_MARKER = re.compile(r"(?i)(?:final\s+answer|answer)\s*(?:is|:|=|-|—)?\s*")
_DROP_ENTITY = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b")
_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def truncate_response(response: str, stops: tuple[str, ...] = END_OF_TURN) -> str:
    indices = [index for stop in stops if (index := response.find(stop)) >= 0]
    return response[: min(indices)] if indices else response


def _clean_short_answer(answer: str) -> str:
    answer = answer.strip().rstrip(".").strip()
    while marker := _LEADING_ANSWER_MARKER.match(answer):
        answer = answer[marker.end() :].strip()
    if len(answer) >= 2 and (answer[0], answer[-1]) in {("(", ")"), ("[", "]")}:
        answer = answer[1:-1].strip()
    return answer.rstrip(".").strip()


def extract_short_answer(response: str, *, marked: bool) -> str:
    response = truncate_response(response)
    signals = [(match.start(), match["answer"]) for match in _ANSWER_MARKER.finditer(response)]
    if not marked:
        signals.extend((match.start(), match["answer"]) for match in _EXPLICIT_ANSWER.finditer(response))
    if signals:
        answer = _clean_short_answer(max(signals, key=lambda signal: signal[0])[1])
        # The strict source filter preserves an explicitly marked empty extraction.
        return answer if marked else answer or INVALID_ANSWER
    if marked:
        return INVALID_ANSWER
    lines = [line.strip() for line in response.splitlines() if line.strip()]
    answer = lines[-1] if lines else ""
    if len(answer) > 256 or answer.startswith("<") or _LEADING_ANSWER_MARKER.fullmatch(answer):
        return INVALID_ANSWER
    return _clean_short_answer(answer) or INVALID_ANSWER


def extract_drop_answer(response: str) -> str:
    response = response.strip()
    if not response:
        return ""
    markers = list(_DROP_MARKER.finditer(response))
    if markers:
        tail = response[markers[-1].end() :]
        line = tail.splitlines()[0].strip() if tail.strip() else ""
        if line:
            date = _DROP_DATE.search(line)
            numbers = _DROP_NUMBER.findall(line)
            if date:
                candidate = " ".join(part for part in date.groups() if part)
            elif numbers:
                candidate = numbers[-1].replace("$", "").replace(",", "").rstrip("%").strip()
            else:
                candidate = line
            return candidate.rstrip(".").strip() or candidate
    entities = _DROP_ENTITY.findall(response)
    return entities[-1] if entities else response


def drop_references(doc: Mapping[str, Any]) -> tuple[tuple[str, ...], ...]:
    """Preserve source answer priority, validated aliases, span grouping, and deduplication."""
    validated = doc["validated_answers"]
    alternatives = [
        doc["answer"],
        *(
            {key: validated[key][index] for key in ("number", "date", "spans")}
            for index in range(len(validated["number"]))
        ),
    ]
    references = []
    for answer in alternatives:
        spans = (
            (str(answer["number"]),)
            if answer["number"] != ""
            else (
                tuple(answer["spans"])
                if answer["spans"]
                else (" ".join(answer["date"][key] for key in ("day", "month", "year")).strip(),)
            )
        )
        if spans not in references:
            references.append(spans)
    return tuple(references)


def _is_number(value: str) -> bool:
    try:
        float(value)
        return True
    except ValueError:
        return False


def _normalize_drop(answer: str) -> str:
    tokens = []
    for value in re.split(" |-", answer):
        value = value.lower()
        value = (
            value
            if _is_number(value)
            else "".join(character for character in value if character not in string.punctuation)
        )
        value = str(float(value)) if _is_number(value) else value
        value = " ".join(_ARTICLES.sub(" ", value).split())
        if value.strip():
            tokens.append(value)
    return " ".join(tokens).strip()


def _drop_metrics(candidate: str, references: tuple[tuple[str, ...], ...]) -> dict[str, float]:
    normalized = _normalize_drop(candidate)
    predicted = set(normalized.split())
    predicted_numbers = {token for token in predicted if _is_number(token)}
    best_em = best_f1 = 0.0
    for reference in references:
        if not reference[0].strip():
            continue
        normalized_spans = [_normalize_drop(span) for span in reference]
        best_em = max(best_em, float(set(normalized_spans) == {normalized} and len(normalized_spans) == 1))
        scores = []
        for span in normalized_spans:
            gold = set(span.split())
            gold_numbers = {token for token in gold if _is_number(token)}
            f1 = (
                1.0
                if not predicted and not gold
                else grade_collection_f1(
                    gold, predicted, multiplicity="set", empty_reference="zero", round_digits=None
                ).reward
            )
            scores.append(f1 if not gold_numbers or gold_numbers & predicted_numbers else 0.0)
        # The source predicts one span: optimal one-to-one alignment leaves the
        # other gold spans unmatched, and rounds their mean to two decimal places.
        best_f1 = max(best_f1, round(max(scores) / len(reference) * 100) / 100)
    return {"em,extract_answer": best_em, "f1,extract_answer": best_f1}


def validate_harness_generation(profile: str, references: tuple[tuple[str, ...], ...]) -> None:
    if (
        profile not in {"gsm8k", "triviaqa", "nq_open", "drop"}
        or not references
        or any(not spans or any(not isinstance(span, str) for span in spans) for spans in references)
    ):
        raise InvalidTask("Harness generation requires a known profile and answer alternatives")
    if profile != "drop" and any(len(spans) != 1 for spans in references):
        raise InvalidTask("Only DROP accepts multi-span references")


def _gsm8k_flexible_answer(response: str, question: str) -> str:
    response = final_text(truncate_response(response, GSM8K_STOPS))
    boxed = last_boxed_answer(response.replace(r"\fbox", r"\boxed"))
    if boxed:
        return boxed.strip()
    if results := _GSM_RESULT.findall(response):
        return results[-1]
    # A verification block can contain arbitrary operands. Keep a later explicit answer.
    if trailing := _GSM_TRAILING_CHECK.search(response):
        response = response[: trailing.start()]
    checks = list(_GSM_CHECK.finditer(response))
    if checks:
        tail = response[checks[-1].end() :].replace("**", "")
        if not (_GSM_CONCLUSION.search(tail) or _GSM_FINAL_ANSWER.search(tail)):
            response = response[: checks[-1].start()]
    paragraphs = re.split(r"\n\s*\n", response.strip())
    if len(paragraphs) > 1 and paragraphs[-1].startswith("(") and paragraphs[-1].endswith(")"):
        paragraphs.pop()
    last_paragraph = paragraphs[-1]
    conclusion = _GSM_CONCLUSION.search(last_paragraph.replace("**", ""))
    if conclusion:
        phrase = conclusion["answer"].strip()
        if _GSM_DURATION.fullmatch(phrase):
            return phrase
    # Prefer an emphasized result within the final answer before reading numbers from its prose.
    for bold in reversed(_GSM_BOLD.findall(last_paragraph)):
        phrase = _GSM_PRICE.sub("", bold).strip()
        if _ANNOTATED_SCALAR.fullmatch(phrase) or _GSM_DURATION.fullmatch(phrase):
            return phrase
    # A total can follow the requested rate as a separate cross-check.
    if len(paragraphs) > 1 and re.search(r"\btotal\b", last_paragraph, re.IGNORECASE):
        if rate := _GSM_ASKED_RATE.search(question):
            for bold in reversed(_GSM_BOLD.findall(paragraphs[-2])):
                scalar = _ANNOTATED_SCALAR.fullmatch(bold)
                if scalar and (scalar["unit"] or "").strip().lower() == f"per {rate[1].lower()}":
                    return bold
    if conclusion and (number := _GSM_NUMERIC_CANDIDATE.search(conclusion["answer"])):
        return number.group()
    if matches := _GSM_FINAL_ANSWER.findall(response.replace("**", "")):
        return matches[-1]
    if price := _GSM_PRICE.search(last_paragraph):
        if number := _GSM_NUMERIC_CANDIDATE.match(last_paragraph, price.end()):
            return number.group()
    if matches := _GSM_NUMERIC_CANDIDATE.findall(response):
        return matches[-1]
    return INVALID_ANSWER


def _triviaqa_candidate(candidate: str) -> str:
    parts = _TRIVIA_REPEAT.split(candidate)
    if len(parts) > 1:
        copies = [" ".join(part.strip().strip("\"'“”").split()) for part in parts]
        if all(copy.casefold() == copies[0].casefold() for copy in copies):
            return copies[0]
    return " ".join(candidate.split())


def _gsm8k_equivalence_candidates(prediction: str, question: str) -> list[str]:
    """Retain complete final expressions while accepting the source's annotated scalars."""
    candidates = [prediction]
    scalar_text = prediction.replace("{,}", ",").replace(",\\!", ",").replace("\\,", "")
    scalar_text = _TEXT_ANNOTATION.sub(r" \1 ", scalar_text)
    scalar_text = scalar_text.replace(r"^\circ", " degrees ").replace(r"\%", "%")
    scalar_text = re.sub(r"\\[ ,;!]", " ", scalar_text).strip()
    scalar = _ANNOTATED_SCALAR.fullmatch(scalar_text)
    if scalar is not None:
        candidates.append(scalar.group("number"))
    prose = _PROSE_SCALAR.fullmatch(scalar_text)
    if prose is not None:
        candidates.append(prose.group("number"))
    if "=" in scalar_text:
        right_hand = _ANNOTATED_SCALAR.fullmatch(scalar_text.rsplit("=", 1)[-1].strip())
        if right_hand is not None:
            candidates.append(right_hand.group("number"))
    arithmetic = _TEXT_BLOCK.sub("", prediction).replace(r"\over", "/")
    if not re.search(r"[A-Za-z]", arithmetic) and re.search(r"[+*/]", arithmetic):
        candidates.append(arithmetic)
    if duration := _GSM_DURATION.fullmatch(scalar_text):
        hours, minutes = map(int, duration.groups())
        explicit_minutes = re.search(r"\b(?:how many|number of) minutes\b", question, re.IGNORECASE)
        uses_minutes = re.search(r"\bminutes?\b", question, re.IGNORECASE)
        uses_hours = re.search(r"\bhours?\b", question, re.IGNORECASE)
        if explicit_minutes or (uses_minutes and not uses_hours):
            candidates.append(str(60 * hours + minutes))
    if "time" in question.lower():
        clock_text = _TEXT_ANNOTATION.sub(r"\1", prediction).replace("\\,", " ").replace("\\ ", " ")
        clock = _CLOCK_ANSWER.fullmatch(clock_text)
        if clock is not None and clock.group("minute") == "00":
            candidates.append(str(int(clock.group("hour"))))
    return list(dict.fromkeys(candidates))


def grade_harness_generation_candidate(
    profile: str, references: tuple[tuple[str, ...], ...], response: str, question: str
) -> Reward:
    """Grade all source extraction variants and retain each named metric and extracted answer."""
    validate_harness_generation(profile, references)
    if profile == "drop":
        extracted = {"extract_answer": extract_drop_answer(response)}
        metrics = _drop_metrics(extracted["extract_answer"], references)
        primary = "f1,extract_answer"
    elif profile == "gsm8k":
        from .minerva import is_equiv, normalize_final_answer  # noqa: PLC0415

        strict = re.findall(r"#### (\-?[0-9\.\,]+)", response)
        answer = _gsm8k_flexible_answer(response, question)
        extracted = {"strict-match": strict[0] if strict else INVALID_ANSWER, "flexible-extract": answer}
        reference = normalize_final_answer(references[0][0])
        metrics = {}
        for name, candidate in extracted.items():
            if candidate == INVALID_ANSWER:
                metrics[f"exact_match,{name}"] = 0.0
                continue
            # As in the source task, where both filters pass through process_results.
            candidates = _gsm8k_equivalence_candidates(candidate, question)
            equivalent = any(is_equiv(normalize_final_answer(value), reference) for value in candidates)
            if not equivalent and ("percent" in question.lower() or "pass rate" in question.lower()):
                percent_reference = rf"\frac{{{reference}}}{{100}}"
                equivalent = any(is_equiv(normalize_final_answer(value), percent_reference) for value in candidates)
            metrics[f"exact_match,{name}"] = float(equivalent)
        primary = "exact_match,flexible-extract"
    else:
        extracted = {
            "strict_answer": extract_short_answer(response, marked=True),
            "extract_answer": extract_short_answer(response, marked=False),
        }
        answers = [spans[0] for spans in references]
        if profile == "triviaqa":
            answers = [" ".join(unquote(answer).split()) for answer in answers]
            extracted = {name: _triviaqa_candidate(candidate) for name, candidate in extracted.items()}
        regexes = (r"\b(?:The |the |An |A |The |a |an )",) if profile == "nq_open" else ()
        metrics = {
            f"exact_match,{name}": (
                grade_normalized_aliases(
                    candidate, answers, ignore_case=True, ignore_punctuation=True, regexes_to_ignore=regexes
                ).reward
            )
            for name, candidate in extracted.items()
        }
        primary = "exact_match,strict_answer"
    return scored(metrics[primary], metrics=metrics, extracted=extracted)
