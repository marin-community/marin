# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Additional deterministic instruction checks ported from NeMo-Gym's VerifIF validators.

Ported minimally from NVIDIA-NeMo/Gym at a1cc480b10fdb7e78c6e009057bf59959b32f613
(``resources_servers/verifif/vif_validators/validator.py``) for the SysBench instruction ids
that IFEval's registry does not define.
"""

from __future__ import annotations

import re
import string
from collections import Counter

from verifyit.modes.ifeval import CONSTRAINTS, Check


def _relation(count: int | float, relation: str, expected: int | float) -> tuple[bool, str]:
    if not isinstance(count, (int, float)):
        return False, f"Invalid count type: {type(count).__name__}"
    if relation == "at least":
        ok = count >= expected
    elif relation in ("equal to", "equal", "exactly"):
        ok = count == expected
    elif relation in ("less than", "less_than"):
        ok = count < expected
    elif relation == "at most":
        ok = count <= expected
    else:
        return False, f"Invalid relation: '{relation}'"
    return ok, "No error" if ok else f"Expected {relation} {expected}, found {count}"


def _is_strict_alternating(word: str) -> bool:
    prev_is_upper = None
    for ch in word:
        if ch.isalpha():
            cur_is_upper = ch.isupper()
            if prev_is_upper is not None and cur_is_upper == prev_is_upper:
                return False
            prev_is_upper = cur_is_upper
        else:
            prev_is_upper = None
    return True


def _count_numbered_items(text: str) -> int:
    return len(re.findall(r"^\s*\d+\.", text, re.MULTILINE))


def _count_placeholders(text: str) -> int:
    return len(re.findall(r"\[.*?\]", text))


def _count_all_caps_words(text: str) -> int:
    return sum(1 for word in text.split() if word.isupper())


def _keyword_frequency(text: str, keyword: str) -> int:
    keyword = keyword.strip().casefold()
    tokens = [re.escape(part) for part in keyword.split()]
    if not tokens:
        return 0
    separator = r"\s+"
    pattern = rf"(?<![\w]){separator.join(tokens)}(?![\w])"
    return len(re.findall(pattern, text.casefold(), flags=re.UNICODE))


def _clean_words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+(?:['-][^\W_]+)*", re.sub(r"^\s*\d+\.\s", "", text, flags=re.MULTILINE))


def _clean_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\n\s*<<.*>>\s*$", "", text, flags=re.MULTILINE)
    table = re.sub(r"(?:^\s*\|.*\|.*\n){2,}", "", cleaned, flags=re.MULTILINE)
    rule = re.sub(r"^\s*([*_-])\s*\1\s*\1+\s*$", "", table, flags=re.MULTILINE)
    result = []
    for line in rule.split("\n"):
        line = re.sub(r"^\s*(?:[\-\*\+]\s+|\d+\.\s+|#+\s+)", "", line.lstrip())
        if not line:
            continue
        result.extend(part.strip() for part in re.split(r"[.!?]+", line) if part.strip())
    return result


def _clean_paragraphs(text: str) -> list[str]:
    cleaned = re.sub(r"^\s*<<.*>>\s*$", "", text, flags=re.MULTILINE)
    cleaned = re.sub(r"(?:^\s*\|.*\|.*\n){2,}", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*#+\s+.*$", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*([*_-])\s*\1\s*\1+\s*$", "", cleaned, flags=re.MULTILINE)
    return [part.strip() for part in re.split(r"\n\s*\n", cleaned.strip()) if part.strip()]


def _analyze_lists(text: str, pattern: str) -> list[dict[str, int]]:
    found = []
    stack: list[dict[str, int]] = []
    for match in re.finditer(pattern, text, re.MULTILINE):
        indentation = match.group(1)
        indent = len(indentation.strip("\n"))
        while stack and indent < stack[-1]["indent"]:
            found.append(stack.pop())
        if not stack or indent == stack[-1]["indent"]:
            if not stack:
                stack.append({"level": 1, "indent": indent, "items": 1})
            else:
                stack[-1]["items"] += 1
        elif indent > stack[-1]["indent"]:
            stack.append({"level": stack[-1]["level"] + 1, "indent": indent, "items": 1})
    found.extend(stack)
    return found


def _markdown_tables(text: str) -> list[tuple[int, int]]:
    lines = text.strip().split("\n")
    tables = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if "|" not in line or i + 1 >= len(lines):
            i += 1
            continue
        divider = lines[i + 1].strip()
        if "|" not in divider or not re.match(r"^[\s|: -]+$", divider):
            i += 1
            continue
        header_cols = [col.strip() for col in line.split("|") if col.strip()]
        divider_cols = [col.strip() for col in divider.split("|") if col.strip()]
        if len(divider_cols) != len(header_cols):
            i += 1
            continue
        rows = 0
        j = i + 2
        while j < len(lines) and "|" in lines[j]:
            rows += 1
            j += 1
        tables.append((rows, len(header_cols)))
        i = j
    return tables


def _check_all_caps(text: str, params: dict) -> tuple[bool, str]:
    return (text.isupper(), "No error" if text.isupper() else "Response is not all uppercase.")


def _check_lowercase(text: str, params: dict) -> tuple[bool, str]:
    return (text.islower(), "No error" if text.islower() else "Response is not all lowercase.")


def _check_alternating(text: str, params: dict) -> tuple[bool, str]:
    valid = all(_is_strict_alternating(word) for word in text.split() if word.isalpha())
    return (valid, "No error" if valid else "Response is not strictly alternating.")


def _target_check(name: str):
    def check(text: str, params: dict) -> tuple[bool, str]:
        target = str(params["target_string"]).strip().lower()
        matches = re.findall(rf"\b{re.escape(target)}\b", text, re.IGNORECASE)
        if not matches:
            return False, f"Target '{target}' not found in response."
        for match in matches:
            raw = match.strip('"').strip("'")
            if name == "all_caps_target" and not raw.isupper():
                return False, f"'{raw}' should be ALL CAPS."
            if name == "lowercase_target" and not raw.islower():
                return False, f"'{raw}' should be all lowercase."
            if name == "alternating_target" and not _is_strict_alternating(raw):
                return False, f"'{raw}' is not in alternating caps."
            if name == "first_letter_cap_target" and not raw.istitle():
                return False, f"'{raw}' is not first-letter capitalized."
        return True, "No error"

    return check


def _check_first_letter_sentence(text: str, params: dict) -> tuple[bool, str]:
    items = _clean_sentences(text)
    if not items:
        return True, "No sentences found to validate."
    for sentence in items:
        sentence = sentence.strip("()[]{}\"'")
        if sentence and not sentence[0].isupper():
            return False, f"Fails at: '{sentence}'"
    return True, "No error."


def _check_last_letter(text: str, params: dict) -> tuple[bool, str]:
    cleaned = re.sub(r"[.!?]+$", "", text.strip())
    if not cleaned:
        return False, "Empty response"
    last_word = cleaned.split()[-1].strip("()[]{}\"'")
    if not last_word:
        return False, "No valid last word"
    last_char = last_word[-1]
    case = params["case"]
    valid = {
        "uppercase": last_char.isupper(),
        "lowercase": last_char.islower(),
        "digit": last_char.isdigit(),
        "special": not last_char.isalnum(),
    }.get(case, False)
    return valid, "No error." if valid else f"Last character: {last_char}"


def _check_numeric_inclusion(text: str, params: dict) -> tuple[bool, str]:
    count = sum(1 for ch in text if ch.isdigit())
    ok, detail = _relation(count, params["relation"], params["num_numbers"])
    return ok, detail if not ok else "No error"


def _check_heading_depth(text: str, params: dict) -> tuple[bool, str]:
    levels = params.get("levels")
    if not isinstance(levels, list) or not levels or not all(type(level) is int for level in levels):
        return False, "levels must be a non-empty list of integers"
    headings = {len(match.group(1)) for match in re.finditer(r"^\s*(#+)[ \t]+(.*)", text, re.MULTILINE)}
    for level in levels:
        if level not in headings:
            return False, f"Heading of level {level} not found"
    return True, "No error."


def _check_max_paragraph_length(text: str, params: dict) -> tuple[bool, str]:
    max_chars = params["max_chars"]
    for paragraph in _clean_paragraphs(text):
        paragraph = re.sub(r"^\s*(?:[\-\*\+]\s+|\d+\.\s+|#+\s+)", "", paragraph.lstrip())
        if len(paragraph.strip()) > max_chars:
            return False, f"Found paragraph with {len(paragraph.strip())} characters (max: {max_chars})"
    return True, "No error."


def _check_nested_list(text: str, params: dict) -> tuple[bool, str]:
    lists = _analyze_lists(text, r"^(\s*)([*+-])[ \t]+(.*)") + _analyze_lists(text, r"^(\s*)(\d+\.)[ \t]+(.*)")
    for item in lists:
        if item["level"] == params["min_depth"] and item["items"] >= params["num_subitems"]:
            return True, "No error."
    return False, f"List at level {params['min_depth']} with at least {params['num_subitems']} items not found."


def _check_number_paragraphs(text: str, params: dict) -> tuple[bool, str]:
    count = len([part for part in _clean_paragraphs(text) if part.strip()]) if text.strip() else 0
    ok, _ = _relation(count, params["relation"], params["num_paragraphs"])
    return ok, (
        "No error." if ok else f"Found {count} paragraphs, expected {params['relation']} {params['num_paragraphs']}"
    )


def _check_numbered_list(text: str, params: dict) -> tuple[bool, str]:
    count = _count_numbered_items(text)
    ok, detail = _relation(count, params["relation"], params["num_numbered_items"])
    return ok, detail if not ok else "No error"


def _check_sentence_count(text: str, params: dict) -> tuple[bool, str]:
    count = len(_clean_sentences(text))
    ok, detail = _relation(count, params["relation"], params["num_sentences"])
    return ok, detail if not ok else "No error"


def _check_sentence_endings(text: str, params: dict) -> tuple[bool, str]:
    marks = set(re.findall(r"[.!?]+", re.sub(r"^\s*(?:[\-\*\+]\s+|\d+\.\s+|#+\s+)", "", text, flags=re.MULTILINE)))
    if len(marks) < params["min_variants"]:
        return False, f"Found {len(marks)} types of punctuations, expected at least {params['min_variants']}"
    return True, "No error."


def _check_sentences_per_paragraph(text: str, params: dict) -> tuple[bool, str]:
    for paragraph in _clean_paragraphs(text):
        count = len(_clean_sentences(paragraph)) or 1
        ok, _ = _relation(count, params["relation"], params["num_sentences"])
        if not ok:
            return False, f"Found {count} sentences, expected {params['relation']} {params['num_sentences']}"
    return True, "No error."


def _check_table(text: str, params: dict) -> tuple[bool, str]:
    for rows, cols in _markdown_tables(text):
        if rows >= params["min_rows"] and cols >= params["min_cols"]:
            return True, "No error."
    return False, f"Could not find table with at least {params['min_rows']} rows and {params['min_cols']} columns."


def _check_number_characters(text: str, params: dict) -> tuple[bool, str]:
    ok, detail = _relation(len(text.strip()), params["relation"], params["num_chars"])
    return ok, detail if not ok else "No error"


def _check_sentence_length(text: str, params: dict) -> tuple[bool, str]:
    max_words = params["max_words"]
    for sentence in _clean_sentences(text):
        count = len(_clean_words(sentence))
        if count > max_words:
            return False, f"Found sentence with {count} words (max: {max_words})"
    return True, "No error."


def _check_unique_words(text: str, params: dict) -> tuple[bool, str]:
    count = len({word.casefold() for word in _clean_words(text)})
    ok, detail = _relation(count, params["relation"], params["num_unique"])
    return ok, detail if not ok else "No error"


def _check_word_length(text: str, params: dict) -> tuple[bool, str]:
    low, high = params["min_length"], params["max_length"]
    if low > high:
        return False, "Minimum length greater than maximum length."
    tokens = set(_clean_words(text))
    if not tokens:
        return True, "No words found to validate."
    shortest = min(tokens, key=len)
    longest = max(tokens, key=len)
    if len(shortest) < low:
        return False, f"Word '{shortest}' is shorter than minimum {low}."
    if len(longest) > high:
        return False, f"Word '{longest}' is longer than maximum {high}."
    return True, "No error."


def _check_word_repetition(text: str, params: dict) -> tuple[bool, str]:
    max_repeats = params["max_repeats"]
    counts = Counter(word.casefold() for word in _clean_words(text))
    for word, count in counts.items():
        if count > max_repeats:
            return False, f"Word '{word}' appears {count} times (limit: {max_repeats})"
    return True, "No error."


def _check_end_rule(text: str, params: dict) -> tuple[bool, str]:
    allowed = set(params["allowed"])
    marks = set(re.findall(r"[.!?]+", re.sub(r"^\s*(?:[\-\*\+]\s+|\d+\.\s+|#+\s+)", "", text, flags=re.MULTILINE)))
    for mark in marks:
        if mark not in allowed:
            return False, f"'{mark}' not in the list of allowed punctuations."
    return True, "No error."


def _check_no_period(text: str, params: dict) -> tuple[bool, str]:
    return ("." not in text, "No error" if "." not in text else "Periods found in response.")


def _check_start_checker(text: str, params: dict) -> tuple[bool, str]:
    ok = text.strip().lstrip(string.punctuation + " ").lower().startswith(params.get("start_phrase", "").lower())
    return ok, "No error" if ok else "Response does not start with required phrase."


VERIFIF_CONSTRAINTS: dict[str, Check] = {
    "change_case:all_caps": _check_all_caps,
    "change_case:all_caps_target": _target_check("all_caps_target"),
    "change_case:alternating": _check_alternating,
    "change_case:alternating_target": _target_check("alternating_target"),
    "change_case:first_letter_cap_target": _target_check("first_letter_cap_target"),
    "change_case:first_letter_sentence": _check_first_letter_sentence,
    "change_case:last_letter": _check_last_letter,
    "change_case:lowercase": _check_lowercase,
    "change_case:lowercase_target": _target_check("lowercase_target"),
    "detectable_content:numeric_inclusion": _check_numeric_inclusion,
    "detectable_format:heading_depth": _check_heading_depth,
    "detectable_format:max_paragraph_length": _check_max_paragraph_length,
    "detectable_format:nested_list": _check_nested_list,
    "detectable_format:number_paragraphs": _check_number_paragraphs,
    "detectable_format:numbered_list": _check_numbered_list,
    "detectable_format:sentence_count": _check_sentence_count,
    "detectable_format:sentence_endings": _check_sentence_endings,
    "detectable_format:sentences_per_paragraph": _check_sentences_per_paragraph,
    "detectable_format:table": _check_table,
    "length_constraints:number_characters": _check_number_characters,
    "length_constraints:sentence_length": _check_sentence_length,
    "length_constraints:unique_words": _check_unique_words,
    "length_constraints:word_length": _check_word_length,
    "length_constraints:word_repetition": _check_word_repetition,
    "punctuation:end_rule": _check_end_rule,
    "punctuation:no_period": _check_no_period,
    "startend:start_checker": _check_start_checker,
}

# Keep only names IFEval does not define; existing checks win.
for _name, _check in VERIFIF_CONSTRAINTS.items():
    CONSTRAINTS.setdefault(_name, _check)
