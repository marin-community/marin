# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Programmatically verifiable output constraints for instruction-following SFT synthesis.

Each family samples its own arguments, words its instruction in one of several phrasings, and checks a
final answer. Checkers see only the visible answer, never the reasoning. Instruction wording is our own;
the families avoid the 58 IFBench test instruction types so IFBench stays a held-out measurement.
"""

import json
import random
import re
import string
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import yaml

from experiments.post_training.if_synthesis.text import (
    BULLET_LINE,
    HEADING_LINE,
    NUMBERED_LINE,
    PARAGRAPH_DEF,
    SENTENCE_DEF,
    TOP_BULLET_LINE,
    WORD_DEF,
    nonempty_lines,
    paragraphs,
    sentences,
    strip_code,
    words,
)

KEYWORD_POOL = (
    "anchor",
    "balance",
    "bridge",
    "candle",
    "compass",
    "harbor",
    "lantern",
    "meadow",
    "orbit",
    "pattern",
    "ribbon",
    "signal",
    "summit",
    "thread",
    "timber",
    "velvet",
    "window",
    "canvas",
    "circuit",
    "garden",
    "horizon",
    "journey",
    "ledger",
    "marble",
    "network",
    "pebble",
    "quartz",
    "river",
    "shadow",
    "tunnel",
)
FORBIDDEN_POOL = (
    "very",
    "really",
    "just",
    "basically",
    "actually",
    "important",
    "simply",
    "however",
    "also",
    "things",
    "great",
    "good",
    "many",
    "often",
    "always",
    "the",
    "and",
    "is",
    "it",
    "that",
)
END_PHRASES = (
    "Hope this helps.",
    "That is the whole picture.",
    "Let me know what you decide.",
    "End of answer.",
    "Thanks for reading.",
    "Over to you.",
    "Any other questions?",
    "That covers it.",
)
START_WORDS = ("Certainly", "Briefly", "Overall", "Yes", "Here", "First", "Interestingly", "Today")
LIPOGRAM_LETTERS = ("z", "q", "j", "x", "k", "v")
SCRIPTS = {
    "Russian": ("Cyrillic", re.compile(r"[Ѐ-ӿ]")),
    "Greek": ("Greek", re.compile(r"[Ͱ-Ͽἀ-῿]")),
    "Japanese": ("Japanese", re.compile(r"[぀-ヿ一-鿿]")),
    "Korean": ("Hangul", re.compile(r"[가-힯ᄀ-ᇿ]")),
    "Hindi": ("Devanagari", re.compile(r"[ऀ-ॿ]")),
    "Arabic": ("Arabic", re.compile(r"[؀-ۿ]")),
}
SEPARATOR = "* * *"
LETTER = re.compile(r"[^\W\d_]", re.UNICODE)

# Exclusive tags: a prompt holds at most one constraint per tag.
WHOLE = "whole"  # the answer's entire shape (JSON, YAML, quoted, table only)
CASE = "case"
START = "start"
END = "end"
LANGUAGE = "language"
LIST = "list"  # the main list style
BLOCKS = "blocks"  # paragraph/section/part counting
LENGTH = "length"
EXCLUSIVE_TAGS = frozenset({WHOLE, CASE, START, END, LANGUAGE, LIST, BLOCKS, LENGTH})


@dataclass(frozen=True)
class Family:
    """One constraint family.

    ``sample`` draws arguments, ``phrasings`` are ``str.format`` templates over those arguments, and
    ``check(answer, **kwargs)`` decides the final answer. ``tags`` gate composition: two families that
    share an exclusive tag, or where one lists a tag of the other in ``excludes``, never co-occur.
    """

    name: str
    sample: Callable[[random.Random], dict[str, Any]]
    phrasings: tuple[str, ...]
    check: Callable[..., bool]
    tags: frozenset[str] = frozenset()
    excludes: frozenset[str] = frozenset()
    min_answer_words: int = 0  # the base task must leave room for at least this many words

    def instruction(self, kwargs: dict[str, Any], rng: random.Random) -> str:
        text = rng.choice(self.phrasings).format(**_display(kwargs))
        return re.sub(r'([.!?])"([.:])', r'\1"', text)  # 'phrase: "Over to you."' not '"Over to you.".'


def _display(kwargs: dict[str, Any]) -> dict[str, Any]:
    out = dict(kwargs)
    for key, value in kwargs.items():
        if isinstance(value, list | tuple):
            out[key + "_list"] = ", ".join(f'"{v}"' for v in value)
    return out


def _count_word(text: str, word: str) -> int:
    return sum(1 for w in words(text) if w.lower() == word.lower())


# ----------------------------------------------------------------------------- length and counts


def _words_range(rng):
    lo = rng.choice((40, 60, 80, 100, 120, 150, 200, 250, 300))
    return {"lo": lo, "hi": lo + rng.choice((10, 20, 30, 50))}


def _check_words_range(a, lo, hi):
    return lo <= len(words(a)) <= hi


def _words_max(rng):
    return {"n": rng.choice((30, 50, 75, 100, 150))}


def _words_min(rng):
    return {"n": rng.choice((200, 300, 400, 500))}


def _sentences_exact(rng):
    return {"n": rng.randint(2, 9)}


def _paragraphs_exact(rng):
    return {"n": rng.randint(2, 6)}


def _bullets_exact(rng):
    return {"n": rng.randint(3, 9)}


def _numbered_exact(rng):
    return {"n": rng.randint(3, 10)}


def _check_bullets_exact(a, n):
    return len(BULLET_LINE.findall(a)) == n and not NUMBERED_LINE.search(a)


def _check_numbered_exact(a, n):
    nums = [int(m) for m in NUMBERED_LINE.findall(a)]
    return nums == list(range(1, n + 1)) and not BULLET_LINE.search(a)


def _sections(rng):
    return {"n": rng.randint(2, 5), "label": rng.choice(("Part", "Section", "Step", "Chapter"))}


def _check_sections(a, n, label):
    heads = re.findall(rf"^{label} (\d+):", a, re.MULTILINE)
    return [int(h) for h in heads] == list(range(1, n + 1)) and a.lstrip().startswith(f"{label} 1:")


def _headings(rng):
    return {"n": rng.randint(2, 6)}


def _check_headings(a, n):
    found = HEADING_LINE.findall(a)
    return len(found) == n and all(h == "##" for h in found)


def _questions_exact(rng):
    return {"n": rng.randint(1, 4)}


def _check_questions_exact(a, n):
    return sum(1 for s in sentences(a) if s.rstrip("\"'\u201d\u2019)]").endswith("?")) == n


def _sentence_max_words(rng):
    return {"n": rng.choice((12, 15, 18, 20, 25))}


def _check_sentence_max_words(a, n):
    ss = sentences(a)
    return bool(ss) and all(len(words(s)) <= n for s in ss)


def _chars_max(rng):
    return {"n": rng.choice((280, 400, 600, 800, 1000))}


# ----------------------------------------------------------------------------- lexical


def _include_keywords(rng):
    return {"kw": rng.sample(KEYWORD_POOL, rng.randint(1, 3))}


def _check_include_keywords(a, kw):
    return all(_count_word(a, k) >= 1 for k in kw)


def _keyword_freq(rng):
    return {"word": rng.choice(KEYWORD_POOL), "n": rng.randint(2, 5)}


def _check_keyword_freq(a, word, n):
    return _count_word(a, word) == n


def _forbidden(rng):
    return {"bad": rng.sample(FORBIDDEN_POOL, rng.randint(1, 3))}


def _check_forbidden(a, bad):
    return all(_count_word(a, b) == 0 for b in bad)


def _lipogram(rng):
    return {"letter": rng.choice(LIPOGRAM_LETTERS)}


def _check_lipogram(a, letter):
    return letter not in a.lower()


def _word_len_max(rng):
    return {"n": rng.choice((7, 8, 9, 10))}


def _check_word_len_max(a, n):
    ws = words(strip_code(a))
    return bool(ws) and all(len(w) <= n for w in ws)


def _no_commas(_rng):
    return {}


def _check_no_commas(a):
    return "," not in a and "\uff0c" not in a


def _no_digits(_rng):
    return {}


def _check_no_digits(a):
    return not re.search(r"\d", a)


def _no_exclaim(_rng):
    return {}


def _check_no_exclaim(a):
    return "!" not in a


def _lowercase(_rng):
    return {}


def _check_lowercase(a):
    return a == a.lower() and bool(LETTER.search(a))


def _uppercase(_rng):
    return {}


def _check_uppercase(a):
    return a == a.upper() and bool(LETTER.search(a))


def _caps_words_max(rng):
    return {"n": rng.randint(0, 3)}


def _check_caps_words_max(a, n):
    return sum(1 for w in words(a) if len(w) >= 2 and w.isupper() and w.isalpha()) <= n


def _start_word(rng):
    return {"w": rng.choice(START_WORDS)}


def _check_start_word(a, w):
    ws = words(a)
    return bool(ws) and ws[0] == w


def _end_phrase(rng):
    return {"phrase": rng.choice(END_PHRASES)}


def _check_end_phrase(a, phrase):
    return a.rstrip().endswith(phrase)


def _keyword_in_sentence(rng):
    return {"word": rng.choice(KEYWORD_POOL), "k": rng.randint(1, 4)}


def _check_keyword_in_sentence(a, word, k):
    ss = sentences(a)
    return len(ss) >= k and _count_word(ss[k - 1], word) >= 1


def _last_word(rng):
    return {"word": rng.choice(KEYWORD_POOL)}


def _check_last_word(a, word):
    ws = words(a)
    return bool(ws) and ws[-1].lower() == word


def _acrostic(rng):
    word = rng.choice(("PLAN", "MAPS", "NOTE", "IDEA", "STEP", "CODE", "DATA", "HOPE", "LIGHT"))
    return {"word": word, "word_len": len(word)}


def _check_acrostic(a, word, word_len):
    lines = nonempty_lines(a)
    return (
        len(lines) == len(word)
        and all(line.lstrip()[:1].upper() == ch for line, ch in zip(lines, word, strict=True))
        and len(word) == word_len
    )


def _para_first_word(rng):
    n = rng.randint(2, 4)
    return {"n": n, "k": rng.randint(2, n), "word": rng.choice(("Next", "Then", "Meanwhile", "Finally", "Still"))}


def _check_para_first_word(a, n, k, word):
    ps = paragraphs(a)
    return len(ps) == n and bool(words(ps[k - 1])) and words(ps[k - 1])[0] == word


# ----------------------------------------------------------------------------- structure


def _json_keys(rng):
    pool = ("summary", "answer", "reasons", "steps", "risks", "verdict", "examples", "notes", "confidence", "title")
    return {"keys": rng.sample(pool, rng.randint(2, 4))}


def _check_json_keys(a, keys):
    text = a.strip()
    m = re.fullmatch(r"```(?:json)?\s*\n(.*)\n```", text, re.DOTALL)
    text = m.group(1) if m else text
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return False
    return isinstance(obj, dict) and sorted(obj) == sorted(keys)


def _yaml_keys(rng):
    return _json_keys(rng)


def _check_yaml_keys(a, keys):
    text = a.strip()
    m = re.fullmatch(r"```(?:yaml|yml)?\s*\n(.*)\n```", text, re.DOTALL)
    text = m.group(1) if m else text
    if text.lstrip().startswith("{"):
        return False  # JSON flow mapping is valid YAML, but the instruction asks for block YAML
    try:
        obj = yaml.safe_load(text)
    except yaml.YAMLError:
        return False
    return isinstance(obj, dict) and sorted(map(str, obj)) == sorted(keys)


def _table(rng):
    return {"rows": rng.randint(2, 6), "cols": rng.randint(2, 4)}


def _table_rows(a):
    return [line.strip() for line in a.splitlines() if line.strip().startswith("|") and line.strip().endswith("|")]


def _check_table(a, rows, cols):
    lines = _table_rows(a)
    if len(lines) != rows + 2 or not re.fullmatch(r"\|(\s*:?-{3,}:?\s*\|)+", lines[1].replace(" ", "")):
        return False
    return all(line.count("|") - 1 == cols for line in lines)


def _title(rng):
    return {}


def _check_title(a):
    first = nonempty_lines(a)[:1]
    return bool(first) and re.fullmatch(r"<<[^<>\n]{2,80}>>", first[0].strip()) is not None


def _bold_min(rng):
    return {"n": rng.randint(2, 5)}


def _check_bold_min(a, n):
    return len(re.findall(r"\*\*[^*\n]+\*\*", a)) >= n


def _quoted(_rng):
    return {}


def _check_quoted(a):
    t = a.strip()
    return len(t) > 2 and t[0] == '"' and t[-1] == '"' and '"' not in t[1:-1]


def _wrap_tag(rng):
    return {"tag": rng.choice(("answer", "response", "result", "final"))}


def _check_wrap_tag(a, tag):
    return re.fullmatch(rf"<{tag}>\s*\S.*?\s*</{tag}>", a.strip(), re.DOTALL) is not None and a.count(f"<{tag}>") == 1


def _one_code_block(rng):
    return {"lang": rng.choice(("python", "bash", "sql", "javascript", "text"))}


def _check_one_code_block(a, lang):
    return (
        len(re.findall(r"^```", a, re.MULTILINE)) == 2 and re.search(rf"^```{lang}[ \t]*$", a, re.MULTILINE) is not None
    )


def _postscript(rng):
    return {"marker": rng.choice(("P.S.", "P.P.S.", "Note:"))}


def _check_postscript(a, marker):
    last = paragraphs(a)[-1:] or [""]
    return last[0].startswith(marker) and a.count(marker) == 1


def _placeholders(rng):
    return {"n": rng.randint(1, 4)}


def _check_placeholders(a, n):
    return len(re.findall(r"\[[A-Z][A-Z _]{1,30}\]", a)) >= n


def _separator_parts(rng):
    return {"n": rng.randint(2, 4)}


def _check_separator_parts(a, n):
    parts = [p.strip() for p in a.split(SEPARATOR)]
    return a.count(SEPARATOR) == n - 1 and len(parts) == n and all(parts)


def _nested_bullets(rng):
    return {"n": rng.randint(2, 5)}


def _check_nested_bullets(a, n):
    top = TOP_BULLET_LINE.findall(a)
    if len(top) != n:
        return False
    blocks = re.split(r"^[-*•][ \t]+", a, flags=re.MULTILINE)[1:]
    return all(re.search(r"^[ \t]{2,}[-*•][ \t]+\S", b, re.MULTILINE) for b in blocks)


def _numbered_then_summary(rng):
    return {"n": rng.randint(3, 6), "label": rng.choice(("Summary:", "In short:", "Bottom line:"))}


def _check_numbered_then_summary(a, n, label):
    last = nonempty_lines(a)[-1:] or [""]
    return _check_numbered_exact(a.rsplit(label, 1)[0], n) and last[0].startswith(label) and a.count(label) == 1


# ----------------------------------------------------------------------------- language


def _language(rng):
    return {"lang": rng.choice(sorted(SCRIPTS))}


def _check_language(a, lang):
    _, pat = SCRIPTS[lang]
    letters = LETTER.findall(strip_code(a))
    return len(letters) >= 20 and sum(1 for c in letters if pat.match(c)) / len(letters) >= 0.9


def _bilingual(rng):
    return {"lang": rng.choice(sorted(SCRIPTS))}


def _check_bilingual(a, lang):
    ps = paragraphs(a)
    if len(ps) != 2:
        return False
    _, pat = SCRIPTS[lang]
    first, second = LETTER.findall(ps[0]), LETTER.findall(ps[1])
    if len(first) < 20 or len(second) < 20:
        return False
    eng = sum(1 for c in first if c in string.ascii_letters) / len(first)
    other = sum(1 for c in second if pat.match(c)) / len(second)
    return eng >= 0.95 and other >= 0.9


# ----------------------------------------------------------------------------- registry

_LENGTH_DEF = f" ({WORD_DEF})"

FAMILIES: dict[str, Family] = {
    f.name: f
    for f in (
        Family(
            "words_range",
            _words_range,
            (
                "Your answer must be between {lo} and {hi} words long" + _LENGTH_DEF + ".",
                "Keep the response to at least {lo} and at most {hi} words" + _LENGTH_DEF + ".",
                "Write no fewer than {lo} words and no more than {hi}" + _LENGTH_DEF + ".",
            ),
            _check_words_range,
            frozenset({LENGTH}),
            min_answer_words=40,
        ),
        Family(
            "words_max",
            _words_max,
            (
                "Use at most {n} words" + _LENGTH_DEF + ".",
                "Stay under {n} words in total, counting every word" + _LENGTH_DEF + ".",
            ),
            lambda a, n: 0 < len(words(a)) <= n,
            frozenset({LENGTH}),
        ),
        Family(
            "words_min",
            _words_min,
            (
                "The answer must contain at least {n} words" + _LENGTH_DEF + ".",
                "Write a thorough answer of {n} words or more" + _LENGTH_DEF + ".",
            ),
            lambda a, n: len(words(a)) >= n,
            frozenset({LENGTH}),
            min_answer_words=200,
        ),
        Family(
            "chars_max",
            _chars_max,
            (
                "The whole answer must fit in {n} characters, spaces included.",
                "Limit your reply to {n} characters or fewer, counting spaces and punctuation.",
            ),
            lambda a, n: 0 < len(a.strip()) <= n,
            frozenset({LENGTH}),
        ),
        Family(
            "sentences_exact",
            _sentences_exact,
            (
                "Answer in exactly {n} sentences (" + SENTENCE_DEF + "; do not use lists or headings).",
                "Write precisely {n} sentences, no more and no fewer (" + SENTENCE_DEF + "; no lists or headings).",
            ),
            lambda a, n: len(sentences(a)) == n and not BULLET_LINE.search(a) and not HEADING_LINE.search(a),
            frozenset({BLOCKS}),
            frozenset({LIST, WHOLE}),
        ),
        Family(
            "paragraphs_exact",
            _paragraphs_exact,
            (
                "Organize the answer into exactly {n} paragraphs (" + PARAGRAPH_DEF + ").",
                "Use {n} paragraphs, separated by one blank line each.",
            ),
            lambda a, n: len(paragraphs(a)) == n,
            frozenset({BLOCKS}),
            frozenset({WHOLE, LIST}),
        ),
        Family(
            "sections",
            _sections,
            (
                "Split the answer into {n} sections. Start each one on its own line with '{label} X:' where X is 1, "
                "2, 3 and so on, and put nothing before '{label} 1:'.",
                "Structure the reply as {n} numbered sections, each opening with a line that begins '{label} 1:', "
                "'{label} 2:' and so on; begin the reply with '{label} 1:'.",
            ),
            _check_sections,
            frozenset({BLOCKS, START, "needs_caps", "needs_lower"}),
            frozenset({WHOLE}),
        ),
        Family(
            "headings",
            _headings,
            (
                "Use exactly {n} Markdown headings, all at level two (lines starting with '## '), and no other "
                "headings.",
                "Include {n} section headings written as '## Heading' lines; use no other heading levels.",
            ),
            _check_headings,
            frozenset(),
            frozenset({WHOLE}),
        ),
        Family(
            "bullets_exact",
            _bullets_exact,
            (
                "Include exactly {n} bullet points, each on its own line starting with '- '. Do not use numbered lists.",
                "Present the key points as a list of exactly {n} bullets ('- ' at the start of the line), with no "
                "numbered items.",
            ),
            _check_bullets_exact,
            frozenset({LIST}),
            frozenset({WHOLE}),
        ),
        Family(
            "numbered_exact",
            _numbered_exact,
            (
                "Give exactly {n} numbered items, written '1.', '2.' and so on at the start of each line. Do not use "
                "bullet points.",
                "Answer with a numbered list of {n} items (1. to {n}.), and no bulleted lines.",
            ),
            _check_numbered_exact,
            frozenset({LIST}),
            frozenset({WHOLE}),
        ),
        Family(
            "nested_bullets",
            _nested_bullets,
            (
                "Use exactly {n} top-level bullets starting with '- ' at the beginning of the line, and under each "
                "one at least one indented sub-bullet (two or more spaces, then '- ').",
            ),
            _check_nested_bullets,
            frozenset({LIST}),
            frozenset({WHOLE}),
        ),
        Family(
            "numbered_then_summary",
            _numbered_then_summary,
            ("Give a numbered list of exactly {n} items, then end with a final line that starts with '{label}'.",),
            _check_numbered_then_summary,
            frozenset({LIST, END, "needs_caps", "needs_lower"}),
            frozenset({WHOLE}),
        ),
        Family(
            "questions_exact",
            _questions_exact,
            (
                "Include exactly {n} question(s) in your reply, i.e. sentences ending with a question mark.",
                "Ask the reader exactly {n} question(s) somewhere in the answer; no other sentence may end in '?'.",
            ),
            _check_questions_exact,
        ),
        Family(
            "sentence_max_words",
            _sentence_max_words,
            (
                "Keep every sentence to {n} words or fewer (" + SENTENCE_DEF + "; a line break also ends one).",
                "No sentence may be longer than {n} words (" + SENTENCE_DEF + "; a line break also ends one).",
            ),
            _check_sentence_max_words,
            frozenset(),
            frozenset({WHOLE}),
        ),
        Family(
            "include_keywords",
            _include_keywords,
            (
                "Work the following word(s) into the answer: {kw_list}.",
                "The answer must use each of these words at least once: {kw_list}.",
            ),
            _check_include_keywords,
        ),
        Family(
            "keyword_freq",
            _keyword_freq,
            (
                'Use the word "{word}" exactly {n} times (as a standalone word, any case).',
                'The word "{word}" must appear exactly {n} times in the reply, no more and no fewer.',
            ),
            _check_keyword_freq,
        ),
        Family(
            "forbidden_words",
            _forbidden,
            (
                "Do not use the following word(s) anywhere, in any case: {bad_list}.",
                "Avoid these word(s) completely: {bad_list}.",
            ),
            _check_forbidden,
        ),
        Family(
            "lipogram",
            _lipogram,
            (
                "Do not use the letter '{letter}' anywhere in the answer, in either case.",
                "Write the reply without a single '{letter}' (upper or lower case).",
            ),
            _check_lipogram,
        ),
        Family(
            "word_len_max",
            _word_len_max,
            (
                "Use only words of {n} letters or fewer (" + WORD_DEF + ").",
                "Every word must be at most {n} characters long (" + WORD_DEF + ").",
            ),
            _check_word_len_max,
        ),
        Family(
            "no_commas",
            _no_commas,
            (
                "Do not use any commas.",
                "Write the answer without a single comma.",
            ),
            _check_no_commas,
            frozenset(),
            frozenset({"json"}),
        ),
        Family(
            "no_digits",
            _no_digits,
            (
                "Do not use any digits; spell out every number in words.",
                "Write all numbers as words: the answer must contain no numerals 0-9.",
            ),
            _check_no_digits,
            frozenset({"nodigit"}),
            frozenset({"digits"}),
        ),
        Family("no_exclaim", _no_exclaim, ("Do not use exclamation marks.",), _check_no_exclaim),
        Family(
            "lowercase",
            _lowercase,
            (
                "Write the entire answer in lowercase letters; no capital letters at all.",
                "Use only lowercase letters throughout the reply.",
            ),
            _check_lowercase,
            frozenset({CASE}),
            frozenset({"needs_caps", LANGUAGE}),
        ),
        Family(
            "uppercase",
            _uppercase,
            (
                "Write the entire answer in capital letters.",
                "Your whole reply must be in uppercase.",
            ),
            _check_uppercase,
            frozenset({CASE}),
            frozenset({"needs_lower", LANGUAGE}),
        ),
        Family(
            "caps_words_max",
            _caps_words_max,
            ("Use at most {n} fully capitalized words (words of two or more letters written in all caps).",),
            _check_caps_words_max,
            frozenset({CASE}),
            frozenset({LANGUAGE}),
        ),
        Family(
            "start_word",
            _start_word,
            (
                'Begin your reply with the word "{w}".',
                'The very first word of the answer must be "{w}".',
            ),
            _check_start_word,
            frozenset({START, "needs_caps", "needs_lower"}),
            frozenset({WHOLE, LANGUAGE}),
        ),
        Family(
            "end_phrase",
            _end_phrase,
            (
                'Finish the answer with the exact phrase "{phrase}" and write nothing after it.',
                'End with these exact words: "{phrase}".',
            ),
            _check_end_phrase,
            frozenset({END, "needs_caps", "needs_lower"}),
            frozenset({WHOLE, LANGUAGE}),
        ),
        Family(
            "last_word",
            _last_word,
            ('The last word of the answer must be "{word}".',),
            _check_last_word,
            frozenset({END}),
            frozenset({WHOLE, LANGUAGE}),
        ),
        Family(
            "keyword_in_sentence",
            _keyword_in_sentence,
            (
                'Sentence number {k} of the answer must contain the word "{word}" ('
                + SENTENCE_DEF
                + "; a line break also ends one).",
            ),
            _check_keyword_in_sentence,
            frozenset(),
            frozenset({WHOLE}),
        ),
        Family(
            "acrostic",
            _acrostic,
            ('Write exactly {word_len} non-empty lines whose first letters spell "{word}" from top to bottom.',),
            _check_acrostic,
            frozenset({LIST, BLOCKS, START}),
            frozenset({WHOLE, LANGUAGE, LENGTH}),
        ),
        Family(
            "para_first_word",
            _para_first_word,
            ("Write exactly {n} paragraphs (" + PARAGRAPH_DEF + '), and start paragraph {k} with the word "{word}".',),
            _check_para_first_word,
            frozenset({BLOCKS, "needs_caps", "needs_lower"}),
            frozenset({WHOLE, LIST, LANGUAGE}),
        ),
        Family(
            "json_keys",
            _json_keys,
            (
                "Reply with a single JSON object and nothing else. It must have exactly these keys: {keys_list}.",
                "Output only valid JSON: one object whose keys are exactly {keys_list}.",
            ),
            _check_json_keys,
            frozenset({WHOLE, "json", "needs_lower"}),
        ),
        Family(
            "yaml_keys",
            _yaml_keys,
            ("Reply only with a YAML mapping (block style, not JSON) whose top-level keys are exactly {keys_list}.",),
            _check_yaml_keys,
            frozenset({WHOLE, "needs_lower"}),
        ),
        Family(
            "table",
            _table,
            (
                "Include one Markdown table with a header row, {rows} data rows and {cols} columns.",
                "Put the core information in a single Markdown table of {cols} columns: a header row, the separator "
                "line, and {rows} data rows.",
            ),
            _check_table,
            frozenset({LIST}),
            frozenset({WHOLE}),
        ),
        Family(
            "title",
            _title,
            (
                "Start with a title on its own line, wrapped in double angle brackets, like <<My Title>>.",
                "Give the answer a title on the first line in the form <<title>>.",
            ),
            _check_title,
            frozenset({START}),
            frozenset({WHOLE}),
        ),
        Family(
            "bold_min",
            _bold_min,
            ("Bold at least {n} key phrases using **double asterisks**.",),
            _check_bold_min,
            frozenset(),
            frozenset({WHOLE}),
        ),
        Family(
            "quoted",
            _quoted,
            ("Wrap your entire answer in one pair of double quotation marks, and use no other double quotes inside.",),
            _check_quoted,
            frozenset({WHOLE}),
        ),
        Family(
            "wrap_tag",
            _wrap_tag,
            ("Put the whole answer inside a single <{tag}>...</{tag}> pair, with nothing outside it.",),
            _check_wrap_tag,
            frozenset({WHOLE, "needs_lower"}),
        ),
        Family(
            "one_code_block",
            _one_code_block,
            ("Include exactly one fenced code block, opened with ```{lang} and closed with ```.",),
            _check_one_code_block,
            frozenset({"digits", "needs_lower"}),
        ),
        Family(
            "postscript",
            _postscript,
            (
                'End with a separate final paragraph that starts with "{marker}".',
                'Add a closing paragraph beginning with "{marker}" at the very end.',
            ),
            _check_postscript,
            frozenset({END, "needs_caps", "needs_lower"}),
            frozenset({WHOLE}),
        ),
        Family(
            "placeholders",
            _placeholders,
            ("Include at least {n} placeholder(s) in square brackets with capital letters, such as [NAME] or [DATE].",),
            _check_placeholders,
            frozenset({"needs_caps"}),
            frozenset({CASE, LANGUAGE}),
        ),
        Family(
            "separator_parts",
            _separator_parts,
            ('Give {n} alternative versions, separated from each other by a line containing only "' + SEPARATOR + '".',),
            _check_separator_parts,
            frozenset({BLOCKS}),
            frozenset({WHOLE, LIST}),
        ),
        Family(
            "language",
            _language,
            (
                "Respond only in {lang}; do not use English or any other language.",
                "Your whole reply must be written in {lang}.",
            ),
            _check_language,
            frozenset({LANGUAGE}),
        ),
        Family(
            "bilingual",
            _bilingual,
            (
                "Write exactly two paragraphs ("
                + PARAGRAPH_DEF
                + "): the first in English, the second the same content in {lang}.",
            ),
            _check_bilingual,
            frozenset({LANGUAGE, BLOCKS}),
            frozenset({WHOLE, LIST}),
        ),
    )
}


@dataclass
class Constraint:
    """A sampled constraint: family name, arguments and the instruction text shown to the model."""

    family: str
    kwargs: dict[str, Any]
    text: str = field(default="")

    def check(self, answer: str) -> bool:
        return FAMILIES[self.family].check(answer, **self.kwargs)

    def to_json(self) -> dict[str, Any]:
        return {"family": self.family, "kwargs": self.kwargs, "text": self.text}


def compatible(a: Family, b: Family) -> bool:
    if a.name == b.name:
        return False
    if (a.tags & b.tags) & EXCLUSIVE_TAGS:
        return False
    return not (a.excludes & b.tags) and not (b.excludes & a.tags)


def pair_feasible(a: Constraint, b: Constraint) -> bool:
    """Argument-level conflicts that tags cannot see."""
    pair = {a.family: a.kwargs, b.family: b.kwargs}
    if "lipogram" in pair:
        letter = pair["lipogram"]["letter"]
        for other in pair.values():
            for value in other.values():
                for text in value if isinstance(value, list | tuple) else [value]:
                    if isinstance(text, str) and letter in text.lower():
                        return False
    if "forbidden_words" in pair:
        bad = {w.lower() for w in pair["forbidden_words"]["bad"]}
        for other in pair.values():
            for value in other.values():
                for text in value if isinstance(value, list | tuple) else [value]:
                    if (
                        isinstance(text, str)
                        and bad & {w.lower() for w in words(text)}
                        and other is not pair["forbidden_words"]
                    ):
                        return False
    if "word_len_max" in pair:
        n = pair["word_len_max"]["n"]
        for other in pair.values():
            for value in other.values():
                for text in value if isinstance(value, list | tuple) else [value]:
                    if isinstance(text, str) and any(len(w) > n for w in words(text)):
                        return False
    if "words_max" in pair or "chars_max" in pair:
        tight = pair.get("words_max", {}).get("n", 10**6)
        tight = min(tight, pair.get("chars_max", {}).get("n", 10**6) // 6)
        need = max((FAMILIES[f].min_answer_words for f in pair), default=0)
        for f, kw in pair.items():
            if f in ("bullets_exact", "numbered_exact", "numbered_then_summary", "sentences_exact"):
                need = max(need, 6 * kw["n"])
            if f in ("paragraphs_exact", "sections", "headings", "separator_parts", "nested_bullets"):
                need = max(need, 15 * kw["n"])
            if f == "keyword_freq":
                need = max(need, 8 * kw["n"])
        if need > tight:
            return False
    if "sentences_exact" in pair or "sentence_max_words" in pair:
        per_sentence = pair.get("sentence_max_words", {}).get("n", 30)
        most = pair["sentences_exact"]["n"] * per_sentence if "sentences_exact" in pair else 10**6
        least = pair.get("words_min", {}).get("n") or pair.get("words_range", {}).get("lo") or 0
        if least > most:
            return False
    if "sentences_exact" in pair and "questions_exact" in pair:
        if pair["questions_exact"]["n"] > pair["sentences_exact"]["n"]:
            return False
    if "sentences_exact" in pair and "keyword_in_sentence" in pair:
        if pair["keyword_in_sentence"]["k"] > pair["sentences_exact"]["n"]:
            return False
    return True


def sample_constraint(name: str, rng: random.Random) -> Constraint:
    family = FAMILIES[name]
    kwargs = family.sample(rng)
    return Constraint(name, kwargs, family.instruction(kwargs, rng))


def sample_constraints(
    rng: random.Random, n: int, *, allowed: tuple[str, ...] | None = None, tries: int = 200
) -> list[Constraint]:
    """Draw ``n`` mutually compatible constraints from distinct families."""
    names = sorted(allowed or FAMILIES)
    for _ in range(tries):
        chosen: list[Constraint] = []
        for name in rng.sample(names, len(names)):
            if len(chosen) == n:
                break
            if not all(compatible(FAMILIES[name], FAMILIES[c.family]) for c in chosen):
                continue
            cand = sample_constraint(name, rng)
            if all(pair_feasible(cand, c) for c in chosen):
                chosen.append(cand)
        if len(chosen) == n:
            return chosen
    raise ValueError(f"could not draw {n} compatible constraints")


def check_all(answer: str, constraints: list[Constraint]) -> list[bool]:
    return [c.check(answer) for c in constraints]
