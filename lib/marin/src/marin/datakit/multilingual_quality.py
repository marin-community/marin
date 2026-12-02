# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: RUF001  # Match literal punctuation from translated text.
"""Deterministic indicators of translation damage in Nemotron SFT conversations."""

import re
from collections import Counter, deque
from enum import StrEnum
from typing import NamedTuple

import regex


class Flag(StrEnum):
    TRANSLATOR_USER = "translator_user"
    TRANSLATOR_ASSISTANT = "translator_assistant"
    BOX_MISSING = "box_missing"
    BOX_MISSING_UNSPECIFIED = "box_missing_unspecified"
    BOX_EMPTY = "box_empty"
    BOX_UNBALANCED = "box_unbalanced"
    BOX_COMMENTARY = "box_commentary"
    HAN_LEAK = "han_leak"
    MCQ_PREFIX_MISSING = "mcq_prefix_missing"
    MCQ_LABEL_GAP = "mcq_label_gap"
    MCQ_PROMPT_ANSWER = "mcq_prompt_answer"
    SAMPLE_LITERAL_MISMATCH = "sample_literal_mismatch"
    REPETITION = "repetition"
    THINK_BOUNDARY = "think_boundary"
    ENGLISH_THINK_NO_TARGET = "english_think_no_target"


# Protocol instructions and ambiguous STEM option formats need review before filtering.
REVIEW_ONLY = frozenset({Flag.ENGLISH_THINK_NO_TARGET, Flag.MCQ_PREFIX_MISSING, Flag.BOX_MISSING_UNSPECIFIED})

TURN = re.compile(r"<\|start_header_id\|>(\w+)<\|end_header_id\|>\s*")
END = re.compile(r"<\|eot_id\|>(?:\s*<\|end_of_text\|>)?\s*\Z")
THINK = re.compile(r"<\|start_think\|>|<\|end_think\|>|</?think>")
OPEN_THINK = frozenset({"<|start_think|>", "<think>"})
TRANSLATOR = re.compile(
    r"\b(?:"
    r"(?:it (?:seems|looks|appears) like|i understand (?:that )?)\s+(?:you (?:want|would like|are asking) me to|"
    r"the (?:user|request) (?:wants|is asking).*?to)\s+translat\w*"
    r"|(?:you (?:have not|haven['’]t|did not|didn['’]t) provided|please (?:provide|paste|send))"
    r".{0,70}(?:text|content|passage|sentence|material).{0,60}"
    r"(?:to (?:be translated|translate)|would like translated|want translated|for translation)"
    r"|(?:i (?:cannot|can['’]t|am unable to)|unable to|sorry[, ]+but i (?:cannot|can['’]t))"
    r".{0,25}translat\w*.{0,100}(?:provided|missing|original|source|no text|because)"
    r"|(?:no (?:[a-z]+ )?(?:source )?(?:text|content) to translat\w*|nothing to translate)"
    r"|(?:no translation to provide|not (?:a complete )?sentence.{0,80}(?:translat|LaTeX))"
    r"|(?:math (?:formula|tag)|LaTeX).{0,80}(?:kept as.is|copied as.is|require translation)"
    r"|(?:el texto original parece incompleto|la phrase source est incomplète)"
    r"|(?:here (?:is|are)|below is) (?:the|my|an?) (?:\w+ ){0,3}translation (?:of|into|from)\b"
    r"|(?:translation note|translator['’]s note|note du traducteur|nota (?:del traductor|do tradutor)|"
    r"anmerkung des übersetzers|nota del traduttore)\s*[:：]"
    r"|(?:no puedo traducir|je ne peux pas traduire|ich kann.{0,50}nicht übersetzen|"
    r"non posso tradurre|não posso traduzir).{0,100}(?:texto|texte|text|原文)"
    r")|(?:翻訳する(?:文章|テキスト).{0,30}(?:ください|ありません)|请提供.{0,15}(?:翻译|原文))",
    re.IGNORECASE,
)
TEST_GREETING = re.compile(r"(?im)^\s*(?:¡Hola, mundo!|Hello, world!)\s*$")
BOX = re.compile(r"(?<!\\)\\boxed\b\s*")
GROUP = re.compile(r"\\.|[{}]")
BOX_EMPTY_CONTENTS = re.compile(r"(?:\s|[{}]|\\[,;!: ]|\\(?:displaystyle|textstyle|scriptstyle|text)(?![A-Za-z]))*")
BOX_PROSE = re.compile(
    r"\b(?:this is a test|test sentence|no (?:final )?answer|(?:i|we) (?:can['’]t|cannot) (?:solve|answer)|"
    r"(?:es una|una frase de) prueba|oración de prueba|phrase (?:de test|d['’]essai)|test(?:satz|nachricht)|"
    r"frase di prova|frase de teste|テスト(?:文|文章)|测试(?:句子|文本))\b",
    re.IGNORECASE,
)
BOX_WORDS = regex.compile(r"\p{L}{2,}")
FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
HAN = regex.compile(r"\p{Script=Han}")
HAN_RUN = regex.compile(r"\p{Script=Han}{4}")
KANA = regex.compile(r"[\p{Script=Hiragana}\p{Script=Katakana}]")
CHINESE_WORDS = re.compile(
    r"因为|因為|所以|如果|然后|然後|这个|這個|可以|我们|我們|他们|他們|对于|對於|"
    r"平分线|平分線|那么|那麼|这里|這裡|应该|應該|没有|沒有|因此|也就是|答案是|题目|題目|所有解都是|的階|的阶|能被|表示一个方框"
)
MCQ_OPTION = re.compile(r"(?m)^\s*(?:[（(]([A-JＡ-Ｊ])[）)]|([A-JＡ-Ｊ])[.)）．、:：])\s*", re.MULTILINE)
PROMPT_ANSWER = re.compile(r"(?im)^\s*(?:\*\*)?Answer\s*[:：]\s*(?:\*\*)?\s*[A-J][.。]?\s*\Z")
CHOICE_FINAL = re.compile(
    r"(?im)(?:^\s*|(?:答案|解答|正解|答え|Answer|Antwort|Respuesta|Réponse|Risposta|Resposta|"
    r"정답|उत्तर|Die endgültige Antwort ist)\s*[:：]?\s*)"
    r"(?:[*_$]|\\boxed\{)*\s*[（(]?[A-JＡ-Ｊ][）).。}\s*_$]*\Z"
)
CHOICE_CUE = re.compile(
    r"\b(?:multiple.choice|choose (?:the|one)|opciones|opções|choix|auswahl|alternativ[ae])\b|"
    r"選択肢|选项|選項|선택지",
    re.IGNORECASE,
)
OUTPUT_HEADER = re.compile(
    r"(?im)^[ \t]*[#*–-]{0,8}[ \t]*(?:(?:(?:sample|example|beispiel(?:s)?|ejemplo|exemple|esempio|exemplo)\s*"
    r"(?:\d+)?\s*[:–-]?\s*)?(?:output|ausgabe|salida|sortie|uscita|saída)|"
    r"(?:出力例|サンプル出力|示例输出|樣例輸出|예제 출력))"
    r"(?:\s+(?:beispiel|de ejemplo|d['’]exemple|di esempio|de exemplo))?\s*(?:\d+)?\s*[*#]*\s*[:：]?\s*$"
)
LITERALS = re.compile(r"""(['"])([^'"\n]{1,24})\1""")
LITERAL_GROUPS = (
    frozenset("yes ja sí si oui sì sim はい 是 예".split()),
    frozenset("no nein non não いいえ 否 아니요".split()),
    frozenset("possible möglich posible possibile possível 可能".split()),
    frozenset("impossible unmöglich imposible impossibile impossível 不可能".split()),
)
LITERAL_GROUPS += (frozenset({"no", "kein", "keine", "keinen", "nein"}),)
TARGET_LANGUAGE = re.compile(
    r"(?:\b(?:answer|respond|reply|write|responde|responda|répondez|antworten|rispondi)\b.{0,45}"
    r"\b(?:german|spanish|french|italian|japanese|chinese|portuguese|korean|hindi|"
    r"deutsch|español|français|italiano|português|alemán|japonés|anglais|english)\b"
    r"|(?:日本語|中国語|中文|한국어|हिंदी).{0,16}(?:答|回答|작성|में))",
    re.IGNORECASE,
)
ENGLISH_WORD = re.compile(
    r"\b(?:the|and|that|with|this|from|then|have|since|which|there|would|need|because|should|can|let|we)\b",
    re.IGNORECASE,
)
ASCII_WORD = re.compile(r"[A-Za-z]+")
REPEAT = re.compile(r"(\S{1,32}?)(?:\1){23,}|(\S+(?:[ \t]+\S+){0,3})(?:\s+\2){19,}")
LINE_REPEAT_MIN = 16


def chat_turns(text: str) -> list[tuple[str, str]]:
    """Read role turns in rendered caches while preserving malformed think spans."""
    headers = list(TURN.finditer(text))
    if not headers:
        raise ValueError("No chat headers in rendered row")
    boundaries = [header.start() for header in headers[1:]] + [len(text)]
    return [
        (header[1], END.sub("", text[header.end() : end]).strip())
        for header, end in zip(headers, boundaries, strict=True)
    ]


class ThinkParts(NamedTuple):
    reasoning: str
    answer: str
    malformed: bool


def split_think(text: str) -> ThinkParts:
    """Return reasoning, visible answer and a malformed-boundary indicator."""
    first = THINK.search(text)
    if first is None:
        return ThinkParts("", text, False)
    matches = list(THINK.finditer(text))
    if first[0] not in OPEN_THINK:
        return ThinkParts("", text, True)
    if len(matches) == 1 or matches[1][0] in OPEN_THINK:
        return ThinkParts(text[first.end() :], text[: first.start()].strip(), True)
    close = matches[1]
    expected = "</think>" if first[0] == "<think>" else "<|end_think|>"
    bad = len(matches) != 2 or bool(text[: first.start()].strip()) or close[0] != expected
    return ThinkParts(text[first.end() : close.start()], (text[: first.start()] + text[close.end() :]).strip(), bad)


def boxed_answer_flag(answer: str) -> Flag | None:
    """Classify the last box and handle nested and escaped braces."""
    matches = deque(BOX.finditer(answer), maxlen=1)
    if not matches:
        return Flag.BOX_MISSING
    start = matches[0].end()
    if start == len(answer) or answer[start] != "{":
        return Flag.BOX_UNBALANCED
    depth = 1
    for match in GROUP.finditer(answer, start + 1):
        depth += (match[0] == "{") - (match[0] == "}")
        if depth == 0:
            contents = answer[start + 1 : match.start()].strip()
            if BOX_EMPTY_CONTENTS.fullmatch(contents):
                return Flag.BOX_EMPTY
            if BOX_PROSE.search(contents) or (
                len(BOX_WORDS.findall(contents)) >= 10 and contents.endswith((".", "。")) and "\\" not in contents
            ):
                return Flag.BOX_COMMENTARY
            return None
    return Flag.BOX_UNBALANCED


def han_leak(answer: str, language: str) -> bool:
    if language not in {"ja", "de", "es", "fr", "it", "pt", "ko", "hi"}:
        return False
    answer = FENCE.sub("", answer)
    for sentence in re.split(r"[\n。！？!?]", answer):
        if language != "ja":
            if HAN_RUN.search(sentence):
                return True
        elif len(HAN.findall(sentence)) >= 8 and not KANA.search(sentence) and len(CHINESE_WORDS.findall(sentence)) >= 2:
            return True
    return False


def sample_literal_mismatch(prompt: str, answer: str) -> bool:
    if not (headers := list(OUTPUT_HEADER.finditer(prompt))):
        return False
    code = "\n".join(FENCE.findall(answer))
    literals = {m[2].strip().casefold() for m in LITERALS.finditer(code)}
    for header in headers:
        lines = prompt[header.end() :].lstrip().splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        for line in lines[:8]:
            literal = line.strip("`* \t").casefold()
            if not literal:
                break
            if literal not in literals and any(literal in group and group & literals for group in LITERAL_GROUPS):
                return True
    return False


def runaway_repetition(text: str) -> bool:
    if len(text) < 60:
        return False
    lines = Counter(line.strip() for line in text.splitlines() if len(line.strip()) >= 8)
    if lines:
        _, count = lines.most_common(1)[0]
        if count >= LINE_REPEAT_MIN and count >= 0.5 * lines.total():
            return True
    # Bound pattern matching on long turns by sampling the start, midpoint and tail.
    middle = len(text) // 2
    return any(
        any(char.isalnum() for char in match[1] or match[2])
        for part in (text[:512], text[middle : middle + 512], text[-2048:])
        for match in REPEAT.finditer(part)
    )


def english_reasoning(text: str) -> bool:
    if len(text) < 100:
        return False
    middle = len(text) // 2
    sample = text[:800] + " " + text[middle : middle + 800] + " " + text[-800:]
    count = len(ASCII_WORD.findall(sample))
    return count >= 25 and len(ENGLISH_WORD.findall(sample)) >= 0.12 * count


def _option_label_flag(prompt: str, answer: str) -> Flag | None:
    fullwidth = str.maketrans("ＡＢＣＤＥＦＧＨＩＪ", "ABCDEFGHIJ")
    options = {(m[1] or m[2]).translate(fullwidth) for m in MCQ_OPTION.finditer(prompt)}
    if {"B", "C"} <= options and "A" not in options:
        return Flag.MCQ_LABEL_GAP
    if CHOICE_FINAL.search(answer) and "A" not in options and (options or CHOICE_CUE.search(prompt)):
        return Flag.MCQ_PREFIX_MISSING
    return None


def inspect_turns(turns: list[tuple[str, str]], subset: str) -> frozenset[Flag]:
    """Return row-level indicators for a domain_language dataset subset."""
    domain, language = subset.split("_", 1)
    flags = set()
    instructions = "\n".join(text for role, text in turns if role in {"system", "user"})
    prompt = ""
    for role, text in turns:
        if role == "user":
            prompt = text
            if TRANSLATOR.search(prompt):
                flags.add(Flag.TRANSLATOR_USER)
            if domain == "stem" and PROMPT_ANSWER.search(prompt):
                flags.add(Flag.MCQ_PROMPT_ANSWER)
        elif role == "assistant":
            parts = split_think(text)
            answer = parts.answer
            if parts.malformed:
                flags.add(Flag.THINK_BOUNDARY)
            if TRANSLATOR.search(answer) or (domain == "math" and TEST_GREETING.search(answer)):
                flags.add(Flag.TRANSLATOR_ASSISTANT)
            if domain == "math" and (box := boxed_answer_flag(answer)) is not None:
                flags.add(Flag.BOX_MISSING_UNSPECIFIED if box == Flag.BOX_MISSING and not BOX.search(prompt) else box)
            if han_leak(answer, language):
                flags.add(Flag.HAN_LEAK)
            if domain == "stem":
                if option_flag := _option_label_flag(prompt, answer):
                    flags.add(option_flag)
            if domain == "code" and sample_literal_mismatch(prompt, answer):
                flags.add(Flag.SAMPLE_LITERAL_MISMATCH)
            if runaway_repetition(parts.reasoning) or runaway_repetition(answer):
                flags.add(Flag.REPETITION)
            if english_reasoning(parts.reasoning) and not TARGET_LANGUAGE.search(instructions):
                flags.add(Flag.ENGLISH_THINK_NO_TARGET)
    return frozenset(flags)


def filter_flags(turns: list[tuple[str, str]], subset: str) -> frozenset[Flag]:
    """Return the indicators that drive the candidate row-removal rule."""
    return inspect_turns(turns, subset) - REVIEW_ONLY
