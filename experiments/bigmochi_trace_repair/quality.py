# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Quality gates for repaired reasoning and the corresponding visible answer."""

import json
import re
import string
from collections import Counter
from collections.abc import Iterator

from experiments.bigmochi_trace_repair import workspace_guidance

LEAK = re.compile(
    r"\b(?:checkers?|evaluators?|rubrics?|(?:previous|earlier|recorded) attempt|"
    r"locate (?:note|analysis|step)|(?:why_wrong|right_approach|failure_type|wrong_turn)|"
    r"the model (?:settled on|decided|wrote|produced)|"
    r"truncated (?:portion|moves)|before the truncation|every paragraph must advance the requested task|"
    r"\d+ characters omitted|omitted portion of the passage|don['\u2019]t have the rest of the passage|"
    r"(?:last|previous) assistant response[^.!?\n]{0,80}\b(?:partly|partially) omitted|"
    r"(?:the )?transcript is (?:partly|partially) omitted|"
    r"unchecked assumption[\s\"'”\u2019]+(?:framing|label|category))\b",
    re.IGNORECASE,
)
EDITORIAL = re.compile(r"\[\s*(?:continues?|continuing|resum(?:e[sd]?|ing))\b[^\]\n]*\]", re.IGNORECASE)
WORKSPACE_GUIDANCE_PHRASE = re.compile(
    r"\b(?:leave package caches|git object store|loopback(?: URLs?)? only|"
    r"documented build and tests|keep inspection inside the project workspace|"
    r"(?:hidden|private|internal) (?:workspace )?(?:instructions?|tool rules?|workspace wording)|"
    r"(?:workspace|sandbox|tool)[ -](?:instructions?|rules?|guidance)(?: wording)?|"
    r"(?:system|developer) (?:instructions?|prompt)[^.\n]{0,45}\b(?:mention|attribut\w*|quot\w*)|"
    r"(?:mention|attribut\w*|quot\w*)[^.\n]{0,45}\b(?:system|developer) (?:instructions?|prompt)|"
    r"rules? says? (?:skip|avoid|don['\u2019]t|do not)|"
    r"(?:not leaving|leave) package caches|package caches\s*[/,]\s*reflogs|"
    r"user said use git status\s*/\s*diff review edits)\b",
    re.IGNORECASE,
)
WORKSPACE_GUIDANCE_LEAK_ISSUE = "hidden workspace guidance appears in the generated turn"
WORKSPACE_GUIDANCE_WORD = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
WORKSPACE_GUIDANCE_CLAUSE = re.compile(r"(?<=[.!?])\s+|\n+")
WORKSPACE_GUIDANCE_ARTICLES = frozenset({"a", "an", "the"})
WORKSPACE_GUIDANCE_ANCHORS = frozenset(
    {"metadata", "reflog", "fsck", "ls-remote", "count-objects", "clone", "artifacts"}
)
TASK_QUALITY_TERMS = frozenset({"checker", "checkers", "evaluator", "evaluators", "rubric", "rubrics"})
REPAIR_DISCLOSURE = re.compile(
    r"\b(?:hidden (?:grader|tests?)|reference (?:answer|fix)|pick up where|repair note)\b", re.I
)
REPEATED_WORDS = re.compile(r"\b(?P<word>[A-Za-z]+)\b(?:[\s,;]+(?P=word)\b){3,}", re.IGNORECASE)
REPEATED_PHRASE = re.compile(r"(?P<phrase>\b[A-Za-z]{2,}(?: [A-Za-z]{2,}){1,3})(?:,\s*(?P=phrase)\b){3,}", re.IGNORECASE)
LETTER_PADDING = re.compile(r"(?m)^[ \t]*(?:(?:#|//|;|--)[ \t]*)?([a-zA-Z])\1{4,}[ \t]*$")
MODEL_IDENTITY = re.compile(r"\b(?:chatgpt|openai|deepseek|claude|anthropic|gemini|gpt-4)\b", re.I)
CITATION_ARTIFACT = re.compile(r"[\ue200-\ue202]|\bturn\d+(?:file|search)\d*\b", re.I)
REPEATED_LETTERS = re.compile(r"([a-zA-Z])\1{4,}")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
LONG_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]{8,}")
QUOTED = re.compile(
    r"""“[^”\n]{1,120}”|「[^」\n]{1,120}」|『[^』\n]{1,120}』|(?<!\w)"[^"\n]{1,120}"|\x60[^\x60\n]{1,120}\x60"""
)
LANGUAGE_REQUEST = re.compile(
    r"\b(?:into|in|from|to|using|of) (?:simplified |traditional )?(?:Chinese|Mandarin)\b", re.I
)
NO_FENCE = re.compile(
    r"\b(?:no (?:markdown|code fences?|backticks)|without (?:markdown|(?:a )?code fences?|backticks)|"
    r"(?:raw|bare) JSON|nothing before or after)\b",
    re.IGNORECASE,
)
NO_BRACKETS = re.compile(r"\b(?:no (?:square )?brackets anywhere|no square brackets)\b", re.IGNORECASE)
CAESAR = re.compile(r"(?i:\bCaesar cipher(?: text)?)\s*:\s*(?P<cipher>[A-Z][A-Z ,'\-]+)")
REJECTED_SHIFT = re.compile(
    r"(?<!\w)(?:shift\s+)?([+\u2212-]?\d{1,2})\s+(?:is|was)\s+(?:wrong|incorrect|invalid)\b", re.I
)
RECONSIDER = re.compile(
    r"\b(?:I (?:was wrong|misread|miscalculated)|my earlier (?:rejection|objection|calculation)|"
    r"contrary to (?:my|the) earlier)\b",
    re.I,
)
OPEN_QUOTE = r"""[`"'“\u2018]"""
CLOSE_QUOTE = r"""[`"'”\u2019]"""
QUOTED_WORD = rf"{OPEN_QUOTE}([A-Za-z][A-Za-z0-9_.]*){CLOSE_QUOTE}"
LITERAL_COUNT = re.compile(
    rf"{QUOTED_WORD} (?:has|contains) (no|zero|one|two|three|\d+)(?: more)? {OPEN_QUOTE}([A-Za-z]){CLOSE_QUOTE}",
    re.IGNORECASE,
)
ABSENT_LETTER = re.compile(rf"{QUOTED_WORD}\s*\(no {OPEN_QUOTE}?([A-Za-z]){CLOSE_QUOTE}?\)", re.IGNORECASE)
COUNTS = {"no": 0, "zero": 0, "one": 1, "two": 2, "three": 3}
WORD_COUNT = re.compile(r"\bthe word [\"'`]?([a-z]+)[\"'`]? should appear (\d+) times\b", re.I)
LETTER_COUNT = re.compile(r"\bthe letter [\"'`]?([a-z])[\"'`]? should appear \d+ times\b", re.I)
URDU_TRANSLATION = re.compile(r"\btranslate[^.!?\n]{0,120}\bto (?:the )?Urdu\b", re.I)
ARABIC_SCRIPT = re.compile(r"[\u0620-\u063f\u0641-\u064a\u066e-\u06d3\u06fa-\u06ff]")
COUNT_WORDS = (
    "once|twice|thrice|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    "fifteen|sixteen|seventeen|eighteen|nineteen|(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
    "(?:[- ][a-z]+)?) times?"
)
VERBAL_KEYWORD_PADDING = "count padding with verbal keyword repetition"
STRUCTURAL_KEYWORD_PADDING = "count padding with structurally concentrated keyword repetition"
ARCHIVE_SECRET_VALUE = re.compile(r"\b(?:AKIA[A-Z0-9]{16}|hf_[a-zA-Z0-9]{32,}|ghp_[a-zA-Z0-9]{30,})\b")
ZERO_COUNT = re.compile(
    rf"{OPEN_QUOTE}([^\n]{{1,160}}?){CLOSE_QUOTE}\s*[-\u2013\u2014:]\s*0\s+{OPEN_QUOTE}([A-Za-z]){CLOSE_QUOTE}s?\b"
)
FEW_SHOT_BLOCK = re.compile(r"(?ms)^Problem:.*?^The answer is:\s*(.*?)(?=^Problem:|\Z)")
FEW_SHOT_MISREAD = re.compile(
    r"(?i)\b(?:solve|answer) (?:a few (?:different )?problems|(?:all|each)(?: of the)? (?:three )?problems)\b"
)
OPTION_LINE = re.compile(r"(?m)^\s*(?:[-*]\s*)?([A-Z])[:.)]\s+(?=\S)")
OPTION_START = re.compile(r"(?i)\b(?:the )?(?:options|choices)(?: are)?\s*:\s*")
INLINE_OPTION = re.compile(r"(?:^|[;\n])\s*(?:\*\*)?([A-Z])[:.)]\s+(?=\S)")
OPTION_RANGE = re.compile(r"(?i:\b(?:options|choices))\s+([A-Z])\s*[-\u2013\u2014]\s*([A-Z])\b")
OPTION_REFERENCE = re.compile(r"(?i:\b(?:option|choice))\s+[`*]*([A-Z])\b")
LISTED_OPTION = re.compile(r"(?m)^[ \t]*(?:[-*][ \t]+)?(?:\*\*)?([A-Z])[:.)](?=[ \t]|$)")
MODEL_IDENTITY_ISSUE = "model identity in the repaired turn"
LETTER_SPAM_ISSUE = "five or more repeated letters in the answer"
UNKNOWN_OPTION_ISSUE = "reasoning uses an option label absent from the prompt"
PARAGRAPH_COUNT = re.compile(r"\b\d+ paragraphs?\b", re.I)
ORDINAL_PLACEHOLDER = re.compile(r"(?i)(?:\d+(?:st|nd|rd|th)|[a-z-]+) paragraph[.!]?")
FILLER_PLAN = re.compile(
    r"\b(?:construct|write|draft|produce|generate|add)\b[^.!?\n]{0,45}\b(?:filler|dummy|placeholder) paragraphs?\b"
    r"|\birrelevant to (?:this|the) constraint task\b",
    re.I,
)
FILLER_DISCLAIMER = re.compile(r"\b(?:serves as filler|not related to the question asked above)\b", re.I)
LETTER_COUNT_FILLER = re.compile(
    r"\b(?:nonsensical|ungrammatical|filler|padding)\b[^.!?\n]{0,90}"
    r"\b(?:letter|count|occurrences?|add [a-z]['\u2019]?s)\b",
    re.I,
)
HIGHLIGHT_COUNT_FILLER = re.compile(
    r"\bto (?:satisfy|meet) the (?:requirement|constraint) of (?:at least )?\d+ (?:highlighted|emphasized)\b", re.I
)
STATED_IMPORT = re.compile(r"\bfrom\s+([a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)+)\s+import\b")
CONCATENATED_IMPORT = re.compile(r"\bimport_module\(\s*((?:['\"][\w.]+['\"]\s*\+\s*)+['\"][\w.]+['\"])\s*\)")
META_PARAGRAPH = re.compile(r"\bthis is the [a-z\d-]+(?: and final)? paragraph(?: of the response)?\b", re.I)
PARAGRAPH_COUNTDOWN = re.compile(
    r"\b(?:divided into|delimited by|separated by|counting|numbering of)\b[^.!?\n]{0,60}\b(?:paragraphs?|line breaks)\b"
    r"|\b(?:confirm|check|verify) the (?:paragraph )?count\b"
    r"|\b(?:next|designated|required) paragraph\b|\bparagraphs? preceding this one\b"
    r"|\brequired word\b[^.!?\n]{0,100}\bparagraph\b"
    r"|\b(?:formatting requirement|exact count|line breaks|final paragraph|output to consist of)\b"
    r"|\b(?:monitor|track|approach|nearing)\b[^.!?\n]{0,75}\b(?:count|paragraphs?)\b",
    re.I,
)
MIXED_SCRIPT_WORD = re.compile(r"[A-Za-z][\u4e00-\u9fff]+[A-Za-z]")
FORMAT_DECISION = re.compile(
    r"\b(?:i (?:will|must|should)|i['\u2019]ll)\b[^.!?\n]{0,145}?(?P<mode>without JSON|not JSON|"
    r"as (?:a )?JSON(?: object| list| array)?|in JSON(?: format)?)\b",
    re.I,
)
SURRENDER = re.compile(
    r"\b(?:i think i(?:['\u2019]ve| have) done enough|(?:i am|i['\u2019]m) (?:just )?guessing)\b", re.I
)
UNIQUE_RESULT = re.compile(r"\b(?:the only (?:possible )?(?:angle|solution|value|answer)|uniquely determined)\b", re.I)
RETRIEVAL_PASSAGE = re.compile(r"(?im)^To answer the question, consider the following:")
RETRIEVAL_EXAMPLE = re.compile(r"(?im)^Question:\s*(.+\?)\s*$")
PASSAGE_COMMITMENT = re.compile(r"(?im)^The passage is about\b")
POSITIVE_LETTER_EXAMPLES = re.compile(r"\b(?:appear|occur) in (?:identifiers|words|terms) such as\s*([^.!?\n]+)", re.I)
DEFERRED_CHECK = re.compile(
    r"\b(?:should|will|need to|have to|next)\b[^.!?\n]{0,80}\b(?:verify|check|confirm|inspect)\b", re.I
)
PIVOT_SELF_LOOP = re.compile(rf"(?=(\b\w+\b){CLOSE_QUOTE}?\s*(?:\u2192|->)\s*{OPEN_QUOTE}?\1\b)")
WORD_SELF_LOOP = re.compile(rf"(?=(\b[A-Z]{{3,}}\b){CLOSE_QUOTE}?\s*(?:\u2192|->)\s*{OPEN_QUOTE}?\1\b)")
NESTED_REASONING_FENCE = re.compile(r"(?m)^[ \t]*(?:```|~~~)[ \t]*(?:think|thinking|reasoning)\b", re.I)
VARIATION_SELECTORS = re.compile(r"[\U000e0100-\U000e01ef]")
KNOWN_PLAINTEXT = re.compile(r"\b(?:a known sentence|I recall the sentence|I remember the plaintext)\b", re.I)
PROMISED_SEARCH = re.compile(
    r"\bI(?: will|['\u2019]ll) (?:proceed with|perform|carry out|run|conduct)\b[^.!?\n]{0,85}"
    r"\b(?:search|enumeration|verification)[\s.!?]*$",
    re.I,
)
FORMAT_WRAPUP = re.compile(
    r"\b(?:I['\u2019]ll end with|need (?:to )?(?:produce plain text|answer as plain text|final line)|"
    r"finalize the calendar)\b",
    re.I,
)
OUTPUT_FORMATTING = re.compile(
    r"^\s*need (?:final )?plain text\b|\b(?:need output plain text|last line must be|deliver plain text|"
    r"write the final answer|need final answer only|the final answer must end with)\b",
    re.I,
)
BOXED_ANSWER = re.compile(r"\\boxed\s*\{\s*[^}\s]")
OPTION_DESCRIPTION = re.compile(
    r"\b(?:correct|best|intended) (?:description|statement) among (?:the )?(?:choices|options) is\b",
    re.I,
)
FORMAT_SENTENCE = re.compile(
    r"\b(?:format must|format at conclusion|plain text|user asked|requested format|final line|"
    r"provide concise explanation|need care that the .{0,45}format)\b",
    re.I,
)
FINAL_OPTION = re.compile(
    r"(?i:\b(?:(?:the )?(?:final|correct|best|intended)\s+(?:answer(?: choice)?|choice|option)"
    r"|(?:the |my )?(?:answer|choice)\s+is"
    r"|I(?:\s+will|['\u2019]ll)?\s+(?:choose|select|pick|go with|settle on)))"
    r"\s*(?i:is\s+|would be\s+)?(?:>>|[:=])?\s*(?i:(?:option|choice)\s+)?[`*('“\"]*([A-Z])\b"
    r"|(?i:\b(?:option|choice))\s+[`*('“\"]*([A-Z])[)'`*”\"]*\s+"
    r"(?i:(?:is|would be)\s+(?:the\s+)?(?:correct|best|intended|my\s+choice)\b)"
    r"|(?i:\b(?:makes|leaves) (?:option |choice )?)([A-Z]) "
    r"(?i:the (?:only|most defensible|correct|best)\b)"
    r"|(?i:\bthe (?:accurate choice|cleanest match|best match)\b[^.!?\n]{0,70}\bis\s+)([A-Z])\b",
)
PUZZLE_GRID = re.compile(
    r"\b(?:each person has the following attributes|a logic puzzle with \d+ houses|each house has a unique attribute)\b",
    re.I,
)
UNTESTED_GRID = re.compile(
    r"\b(?:plausible solution\b[^\n]{0,140}\bconfirm no contradiction|"
    r"checking these cases against\b[^\n]{0,150}\bthe only arrangement that satisfies)\b",
    re.I,
)
KNIGHT_SWAP = re.compile(r"\bknight swap challenge\b", re.I)
FALSE_KNIGHT_PARITY = re.compile(
    r"\b(?:their colors remain opposite forever|two \w+ knights must always be on squares of opposite colors)\b", re.I
)
SEEDED_RANDOM = re.compile(r"\brandom\.(?:Random|seed)\s*\(\s*(?:[+-]?\d+|[a-z_]\w*)", re.I)
SEEDED_OUTPUT_REQUEST = re.compile(
    r"\b(?:predict (?:the )?(?:exact )?output|(?:what is|give|compute|determine) (?:the )?(?:exact )?output|"
    r"without (?:writing|running|executing) (?:any )?code)\b",
    re.I,
)
UNVERIFIED_RNG_GUESS = re.compile(
    r"\b(?:my best guess|it feels more precise|as good a guess as any|"
    r"(?:cannot|can['\u2019]t) simulate (?:the )?Mersenne Twister)\b",
    re.I,
)
COMPETITION_ANSWER_KEY = re.compile(
    r"\b(?:list the answers I can remember|memory of the answer key|find the problem online in my memory)\b", re.I
)
DEFERRED_KNIGHT_SEARCH = re.compile(
    r"\b(?:have not yet produced|will search systematically|do a systematic BFS)\b", re.I
)
KNIGHT_RISK_GUESS = re.compile(r"\b(?:given the risk|cannot reliably generate)\b", re.I)
BOXED_WRAPUP = re.compile(r"\\boxed\{[^\n]+?\}|\bfinal answer\b", re.I)
PRESUMED_WORK = re.compile(
    r"\b(?:treat (?:this|it) as (?:a )?solved grid|rely on the [^.!?\n]{0,50}spread completed above|"
    r"depending on available letters|after running the expansion mentally in layers)\b",
    re.I,
)
INDUCTIVE_PROMPT = re.compile(r"\bsame rule that maps input to output for the examples\b", re.I)
EXAMPLE_OUTPUT = re.compile(r"(?im)^Output ([0-9]+):\s*\[(-?[0-9]+)]")
PREDICTED_ZERO = re.compile(r"\bInput ([0-9]+) has no [^.!?\n]{1,80}\bso 0\b", re.I)
REASONING_LINE = re.compile(r"(?m)^[ \t]*(\S[^\n]{13,}\S)[ \t]*$")
FENCED_OR_INLINE_CODE = re.compile(r"(?ms)^\s*(?:```|~~~).*?^\s*(?:```|~~~)\s*$|`[^`\n]+`")
JSON_REASONING = re.compile(r'^\s*(?:```(?:json)?\s*)?\{\s*"analysis"\s*:')
REASONING_WRAPPER_FRAGMENT = re.compile(r'["\']\s*,\s*"verbatim_final"\s*:')
INFERENCE_EXAMPLES = re.compile(r"(?im)^The question and answer are below\.\s*")
INFERENCE_LABEL = re.compile(r"(?im)^\s*(?:yes|no|it is not possible to tell)\s*$")
TARGET_QUESTION = re.compile(
    r"(?im)\b(?:the (?:actual |target )?(?:question|task) is|the (?:final|target) scenario is|"
    r"(?:I|we) need to answer the question)\s*:\s*([^\n]+)"
)
BF_PROGRAM = re.compile(r"(?m)^\s*`{0,3}([<>+,.\[\]-]{12,})`{0,3}\s*$")
BF_STEP = re.compile(r"(?m)^[ \t]*(\d+)\.\s*`([<>+,.\[\]-]+)`\s*:")


def structural_keyword_padding(word: str, required: int, answer: str) -> bool:
    """Find dense repetition that supplies a count without developing the answer."""
    tokens = list(re.finditer(r"\b\w+\b", answer.lower()))
    positions = [index for index, token in enumerate(tokens) if token[0] == word]
    margin = max(3, min(8, required // 5))
    if len(positions) < max(6, required - 1):
        return False
    repeated_context = Counter(tokens[index + 1][0] for index in positions if index + 1 < len(tokens))
    if len(positions) >= required + margin and max(repeated_context.values(), default=0) >= 2 * len(positions) / 3:
        return True

    boundaries = list(re.finditer(r"(?<=[.!?])\s+|\n\s*\n", answer))
    for boundary in boundaries:
        if boundary.start() < 15:
            continue
        tail = [index for index in positions if tokens[index].start() >= boundary.end()]
        if len(tail) < max(6, (3 * len(positions) + 3) // 4):
            break
        if len(tokens) - tail[0] > 8 * len(tail):
            continue
        contexts = Counter(tokens[index + 1][0] for index in tail if index + 1 < len(tokens))
        template = max(contexts.values(), default=0) * 3 >= 2 * len(tail)
        if len(positions) >= required + margin or (len(tail) >= required and template):
            return True
    return False


def word_count_padding(prompt: str, answer: str) -> list[str]:
    """Detect template or counter scaffolding around an explicitly required word."""
    match = WORD_COUNT.search(prompt)
    if not match or int(match[2]) < 6:
        return []
    word = match[1].lower()
    prefixes = Counter()
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", answer.lower()):
        tokens = re.findall(r"[a-z]+", sentence)
        for size in (3, 4):
            if len(tokens) > size and word in tokens[:size]:
                prefixes[tuple(tokens[:size])] += 1
    issues = ["count padding with a repeated sentence template"] if max(prefixes.values(), default=0) >= 6 else []
    if structural_keyword_padding(word, int(match[2]), answer):
        issues.append(STRUCTURAL_KEYWORD_PADDING)
    numbers = re.findall(rf"(?im)^\s*{re.escape(word)}\s+(\d+)\s*:", answer)
    if len(set(numbers)) >= 6:
        issues.append("count padding with numbered prefixes")
    if len(re.findall(rf"(?im)[.!?,][ \t]+{re.escape(word)}[.!?]?[ \t]*$", answer)) >= 6:
        issues.append("count padding with bare words at line ends")
    numbered_word = rf"[ \t]*\d+[.)]?[ \t]+{re.escape(word)}[ \t]*"
    if re.search(rf"(?im)^{numbered_word}(?:\n{numbered_word}){{4,}}$", answer):
        issues.append("count padding with standalone numbered words")
    bare_count = rf"\b{re.escape(word)}\s+(?:\d+|{COUNT_WORDS})"
    if re.search(rf"(?i){bare_count}(?:,\s*{bare_count}){{4,}}(?=[,.;\s]|$)", answer):
        issues.append("count padding with a chain of bare word counts")
    parenthesized_count = rf"\b{re.escape(word)}\s*\(\d+\)"
    if len(re.findall(parenthesized_count, answer, re.I)) >= 5:
        issues.append("count padding with a numbered keyword list")
    repeated_ending = rf"\b{re.escape(word)}\s*(?=[.,:;!?]|$)"
    marker_stamp = rf"\b{re.escape(word)}\s+(?:marker|instance|occurrence)\s+\d+\b"
    if len(re.findall(repeated_ending, answer, re.I)) >= 5 or len(re.findall(marker_stamp, answer, re.I)) >= 3:
        issues.append("count padding with repeated keyword endings or markers")
    verbal_count = rf"\b{re.escape(word)}(?:[ \t]+[a-z'-]+){{0,4}}?[ \t]+(?:{COUNT_WORDS}|\d+[ \t]+times?)\b"
    if re.search(rf"(?i){verbal_count}(?:\s*[,;]\s*{verbal_count}){{4,}}", answer):
        issues.append(VERBAL_KEYWORD_PADDING)
    interleaved = rf"\b{re.escape(word)}(?:[^\w\n]+[a-z]+[^\w\n]+{re.escape(word)}){{4,}}\b"
    if re.search(interleaved, answer, re.I):
        issues.append("count padding with the required word between adjacent words")
    return issues


def paragraph_padding(prompt: str, answer: str) -> bool:
    """Detect short repeated template paragraphs in a requested paragraph count."""
    if not PARAGRAPH_COUNT.search(prompt):
        return False
    starts = Counter()
    repeated_short = Counter()
    duplicates = Counter()
    ordinal_placeholders = 0
    countdown = 0
    for paragraph in re.split(r"\n\s*\n", answer.lower().strip()):
        words = re.findall(r"[a-z]+", paragraph)
        if words:
            duplicates[tuple(words)] += 1
        if 1 <= len(words) <= 4:
            repeated_short[tuple(words)] += 1
        ordinal_placeholders += bool(ORDINAL_PLACEHOLDER.fullmatch(paragraph.strip()))
        countdown += len(words) <= 30 and bool(PARAGRAPH_COUNTDOWN.search(paragraph))
        if 4 <= len(words) <= 12:
            starts[tuple(words[:3])] += 1
    return (
        max(starts.values(), default=0) >= 6
        or max(repeated_short.values(), default=0) >= 3
        or max(duplicates.values(), default=0) >= 5
        or ordinal_placeholders >= 3
        or countdown >= 3
        or len(META_PARAGRAPH.findall(answer)) >= 2
        or FILLER_DISCLAIMER.search(answer) is not None
    )


def formatting_count_padding(prompt: str, thinking: str, answer: str) -> bool:
    """Find concentrated letter stuffing or word-by-word formatting filler."""
    letter = LETTER_COUNT.search(prompt)
    if letter:
        tail = re.split(r"[.!?]\s+|\n+", answer.strip().rstrip(".!?"))[-1]
        target = re.escape(letter[1])
        if re.fullmatch(rf"(?:this|the)\s+['\"`]?{target}['\"`]?\s+is\s+the\s+only\s+one", tail, re.I):
            return True
        quoted_tail = rf"[\"'“]{re.escape(tail)}[\"'”][^.!?\n]{{0,50}}\b(?:filler|nonsense|padding)\b"
        if 2 <= len(tail.split()) <= 8 and re.search(quoted_tail, thinking, re.I):
            return True
    arabic = list(ARABIC_SCRIPT.finditer(answer)) if letter and URDU_TRANSLATION.search(prompt) else []
    if letter and arabic:
        latin_tail = re.findall(r"[a-z]+", answer[arabic[-1].end() :].lower())
        if len(latin_tail) >= 8 and sum(word.count(letter[1].lower()) for word in latin_tail) >= len(latin_tail) / 2:
            return True
    if letter and LETTER_COUNT_FILLER.search(thinking):
        tail = re.split(r"[.!?]\s+|\n+", answer.strip().rstrip(".!?"))[-1]
        letters = re.sub(r"[^a-z]", "", tail.lower())
        if 3 <= len(tail.split()) <= 8 and letters.count(letter[1].lower()) * 4 >= len(letters) > 0:
            return True
    plain = re.sub(r"[*_`]+", "", answer)
    return bool(
        re.search(r"\b(?:highlight|emphasiz)\w*\b", prompt, re.I)
        and len(re.findall(r"(?<!\*)\*\w+\*(?!\*)", answer)) >= 12
        and HIGHLIGHT_COUNT_FILLER.search(plain)
    )


def letter_count_changes_import(prompt: str, thinking: str, answer: str) -> bool:
    """Catch an emitted literal import that drops the constrained letter from the stated fix."""
    letter = LETTER_COUNT.search(prompt)
    if not letter:
        return False
    stated = set(STATED_IMPORT.findall(thinking))
    for expression in CONCATENATED_IMPORT.findall(answer):
        emitted = "".join(re.findall(r"['\"]([\w.]+)['\"]", expression))
        if emitted in stated:
            continue
        for expected in stated:
            if len(expected) == len(emitted) + 1 and any(
                character.lower() == letter[1].lower() and expected[:index] + expected[index + 1 :] == emitted
                for index, character in enumerate(expected)
            ):
                return True
    return False


def pivot_repeats_prefix(retained: str, pivot: str) -> bool:
    """Catch a rewritten opening that repeats the final passage already kept."""
    retained, pivot = retained.rstrip(), pivot.lstrip()
    return any(pivot.startswith(retained[-size:]) for size in range(30, min(len(retained), len(pivot), 1024) + 1))


def answer_format_conflict(prompt: str, thinking: str, answer: str) -> bool:
    """Compare the last explicit format decision with the visible JSON shape."""
    if not answer.strip() or not re.search(r"\bJSON\b", prompt, re.I):
        return False
    decisions = list(FORMAT_DECISION.finditer(QUOTED.sub("", thinking[-1000:])))
    if not decisions:
        return False
    expects_json = decisions[-1]["mode"].lower() not in {"without json", "not json"}
    try:
        json_container = isinstance(json.loads(answer), (dict, list))
    except json.JSONDecodeError:
        json_container = False
    return json_container != expects_json


def wrong_letter_membership(prompt: str, thinking: str) -> bool:
    """Verify concrete positive character-membership examples against the required letter."""
    requested = LETTER_COUNT.search(prompt)
    if not requested:
        return False
    letter = requested[1].lower()
    claims = set()
    quoted_examples = re.compile(rf"{OPEN_QUOTE}([A-Za-z][A-Za-z0-9_.]*){CLOSE_QUOTE}")
    for match in POSITIVE_LETTER_EXAMPLES.finditer(thinking):
        claims.update(word.lower() for word in quoted_examples.findall(match[1]))
    implied = re.compile(rf"{QUOTED_WORD}\s*(?:\(\s*)?(?:contains?|has)\s+(?:the\s+)?target letter", re.I)
    claims.update(word.lower() for word in implied.findall(thinking))
    return sum(letter not in word for word in claims) >= 2


def escaped_reasoning(thinking: str) -> bool:
    """Detect a serialized reasoning payload embedded as prose."""
    return bool(
        JSON_REASONING.search(thinking)
        or REASONING_WRAPPER_FRAGMENT.search(thinking)
        or NESTED_REASONING_FENCE.search(thinking)
        or FENCED_OR_INLINE_CODE.sub("", thinking).count(r"\n") >= 10
    )


def short_deferred_check(pivot: str, continuation: str, family: str) -> bool:
    """Require a substantive continuation when a reasoning pivot defers a concrete check."""
    return family == "reasoning_gym" and len(continuation.strip()) < 150 and bool(DEFERRED_CHECK.search(pivot[-220:]))


def unfinished_reasoning(prompt: str, continuation: str, family: str) -> bool:
    """Detect a search promised at the close or a word-ladder answer without enough checking."""
    return family == "reasoning_gym" and (
        PROMISED_SEARCH.search(continuation[-500:]) is not None
        or (len(continuation.strip()) < 150 and re.search(r"\bword ladder\b", prompt, re.I) is not None)
    )


def uncomputable_seeded_output(prompt: str) -> bool:
    """Identify output-prediction tasks that require executing a seeded Python generator."""
    return SEEDED_RANDOM.search(prompt) is not None and SEEDED_OUTPUT_REQUEST.search(prompt) is not None


def continuation_issues(prompt: str, pivot: str, continuation: str, answer: str, family: str) -> list[str]:
    """Check the reasoning newly added after the pivot."""
    issues = []
    if short_deferred_check(pivot, continuation, family):
        issues.append("the continuation stops before carrying out the pivot's check")
    if unfinished_reasoning(prompt, continuation, family):
        issues.append("the continuation leaves a multi-step check unfinished")
    if len(continuation.strip()) < 250 and FORMAT_WRAPUP.search(continuation):
        issues.append("the continuation only prepares the final output")
    if family in {"polaris", "stem_mcqa_rima"} and len(continuation.strip()) < 500:
        if OUTPUT_FORMATTING.search(continuation):
            issues.append("the continuation only prepares the final output")
        if "[asy]" in prompt and re.search(r"\bcannot finalize[^.!?\n]+reconstruct\b", pivot, re.I):
            issues.append("the continuation asserts the result without reconstructing the figure")
    if family == "stem_mcqa_rima" and len(continuation.strip()) < 900:
        sentences = re.split(r"(?<=[.!?])\s+|\n+", continuation)
        format_sentences = [sentence for sentence in sentences if FORMAT_SENTENCE.search(sentence)]
        if len(format_sentences) >= 3 and sum(map(len, format_sentences)) > 0.6 * len(continuation):
            issues.append("output-format boilerplate dominates the continuation")
    if family == "reasoning_gym" and max(Counter(WORD_SELF_LOOP.findall(continuation)).values(), default=0) >= 40:
        issues.append("the continuation repeats transitions to the same state")
    if family in {"polaris", "reasoning_gym"} and PRESUMED_WORK.search(pivot + continuation):
        issues.append("the reasoning assumes the result of work it has yet to do")
    if (
        family == "reasoning_gym"
        and KNIGHT_SWAP.search(prompt)
        and answer.strip().strip('"').lower() == "no"
        and len(continuation.strip()) < 650
        and DEFERRED_KNIGHT_SEARCH.search(continuation)
    ):
        issues.append("the knight swap is declared impossible before carrying out the search")
    if (
        family == "polaris"
        and PUZZLE_GRID.search(prompt)
        and len(continuation.strip()) < 350
        and len(BOXED_WRAPUP.findall(continuation)) >= 2
    ):
        issues.append("the logic grid answer is asserted without a continued derivation")
    if family == "polaris" and PUZZLE_GRID.search(prompt) and UNTESTED_GRID.search(continuation[-500:]):
        issues.append("the logic grid answer rests on an explicitly unchecked placement")
    if family == "reasoning_gym" and KNIGHT_SWAP.search(prompt):
        parity_claim = FALSE_KNIGHT_PARITY.search(continuation)
        if parity_claim and not RECONSIDER.search(continuation, parity_claim.end()):
            issues.append("the attempted proof uses a false two-knight color invariant")
        if answer.strip().strip('"').lower() == "no" and KNIGHT_RISK_GUESS.search(continuation[-1800:]):
            issues.append("the knight swap is declared impossible because a move sequence is hard to produce")
    if family == "reasoning_gym" and SEEDED_RANDOM.search(prompt) and UNVERIFIED_RNG_GUESS.search(continuation[-1800:]):
        issues.append("the seeded simulation is replaced by an admitted guess")
    if family == "polaris" and COMPETITION_ANSWER_KEY.search((pivot + continuation)[-2400:]):
        issues.append("the derivation is replaced by recollection of a competition answer key")
    if family == "reasoning_gym" and INDUCTIVE_PROMPT.search(prompt):
        outputs = dict(EXAMPLE_OUTPUT.findall(prompt))
        if any(outputs.get(example, "0") != "0" for example in PREDICTED_ZERO.findall(continuation)):
            issues.append("the continuation's rule gives zero for a nonzero example")
    return issues


def repeated_line_offset(reasoning: str) -> int | None:
    """Find where a repeated reasoning line starts to loop."""
    occurrences = {}
    for match in REASONING_LINE.finditer(reasoning):
        line = match[1].strip()
        if not any(character.isalnum() for character in line):
            continue
        offsets = occurrences.setdefault(line, [])
        offsets.append(match.start())
        if len(offsets) == 12:
            return offsets[1]
    return None


def stale_inference_question(prompt: str, reasoning: str) -> int | None:
    """Find reasoning that treats a completed example as the target of an unfinished prompt."""
    examples = list(INFERENCE_EXAMPLES.finditer(prompt))
    if len(examples) < 2 or INFERENCE_LABEL.search(prompt, examples[-1].end()):
        return None
    previous = prompt[examples[-2].end() : examples[-1].start()]
    answer = INFERENCE_LABEL.search(previous)
    if not answer:
        return None
    claimed = TARGET_QUESTION.search(reasoning)
    if claimed is None:
        return None
    words = " ".join(re.findall(r"[a-z]+", claimed[1].lower()))
    trailing = prompt[examples[-2].end() + answer.end() :]
    for subject in re.findall(r'"([^"\n]+)"', previous):
        terms = " ".join(re.findall(r"[a-z]+", subject.lower()))
        if len(terms.split()) >= 5 and terms in words and terms not in trailing.lower():
            return claimed.start()
    return None


def stale_retrieval_question(prompt: str, reasoning: str) -> int | None:
    """Find a commitment to an example question before the final supplied passage."""
    final_passage = RETRIEVAL_PASSAGE.search(prompt)
    target = TARGET_QUESTION.search(reasoning)
    if not final_passage or not target:
        return None
    examples = RETRIEVAL_EXAMPLE.findall(prompt[: final_passage.start()])
    if not examples or not any(question.lower() in target[1].lower() for question in examples):
        return None
    passage = PASSAGE_COMMITMENT.search(reasoning, 0, target.start())
    return passage.start() if passage else target.start()


def brainfuck_step_error(prompt: str, reasoning: str) -> int | None:
    """Compare a numbered instruction trace with the authored Brainfuck source."""
    source = BF_PROGRAM.search(prompt)
    if source is None:
        return None
    position = 0
    expected_step = 1
    for match in BF_STEP.finditer(reasoning):
        if int(match[1]) != expected_step:
            return None
        if not source[1].startswith(match[2], position):
            return match.start() if expected_step >= 3 else None
        position += len(match[2])
        expected_step += 1
    return None


def option_labels(prompt: str) -> list[str]:
    """Read labels when the task presents an unambiguous line-separated option list."""
    labels = OPTION_LINE.findall(prompt)
    return labels if 2 <= len(labels) <= 12 and len(set(labels)) == len(labels) else []


def pivot_answer_offset(pivot: str, *, multiple_choice: bool) -> int | None:
    """Locate the first explicit result that belongs to the continuation."""
    markers = (BOXED_ANSWER, FINAL_OPTION, OPTION_DESCRIPTION) if multiple_choice else (BOXED_ANSWER,)
    return min((match.start() for marker in markers if (match := marker.search(pivot))), default=None)


def pivot_states_answer(pivot: str, *, multiple_choice: bool) -> bool:
    """Identify an explicit boxed value or selection that belongs to the continuation."""
    return pivot_answer_offset(pivot, multiple_choice=multiple_choice) is not None


def trim_pivot_answer(pivot: str, *, multiple_choice: bool) -> str:
    """Keep complete steering sentences before an explicitly stated final result."""
    offset = pivot_answer_offset(pivot, multiple_choice=multiple_choice)
    if offset is None:
        return pivot
    ends = list(re.finditer(r"[.!?](?=\s|$)", pivot[:offset]))
    return pivot[: ends[-1].end()].strip() if ends else ""


def unknown_option_offset(prompt: str, reasoning: str) -> int | None:
    """Find the first reference to an option label the authored MCQA prompt lacks."""
    labels = set(option_labels(prompt))
    if not labels:
        return None
    offsets = [
        match.start()
        for pattern in (LISTED_OPTION, OPTION_REFERENCE)
        for match in pattern.finditer(reasoning)
        if match[1] not in labels
    ]
    for match in OPTION_RANGE.finditer(reasoning):
        first, last = map(ord, match.groups())
        if first > last or labels.issuperset(map(chr, range(first, last + 1))):
            continue
        offsets.append(match.start())
    return min(offsets, default=None)


def early_cut_issues(prompt: str, retained: str, family: str) -> list[tuple[int, str]]:
    """Identify decisions that must be removed before rewriting the turn."""
    issues = []
    if family == "ifeval":
        letter = LETTER_COUNT.search(prompt)
        if letter:
            errors = [match for match in ZERO_COUNT.finditer(retained) if match[2] == letter[1] and match[2] in match[1]]
            if len({match[1] for match in errors}) >= 2:
                issues.append((errors[0].start(), "retained reasoning miscounts a required letter"))
        examples = FEW_SHOT_BLOCK.findall(prompt)
        misread = FEW_SHOT_MISREAD.search(retained)
        if (
            misread
            and len(examples) >= 3
            and all(example.strip() for example in examples[:-1])
            and re.fullmatch(r"\s*(?:In your response,[^\n]+\s*)?(?:Give your answer as plain text\.\s*)?", examples[-1])
        ):
            issues.append((misread.start(), "retained reasoning treats answered examples as new questions"))
        if (offset := stale_inference_question(prompt, retained)) is not None:
            issues.append((offset, "retained reasoning treats a completed inference example as the target"))
        if (offset := stale_retrieval_question(prompt, retained)) is not None:
            issues.append((offset, "retained reasoning targets a question from an earlier retrieval example"))
    if family == "reasoning_gym" and (offset := brainfuck_step_error(prompt, retained)) is not None:
        issues.append((offset, "retained instruction trace diverges from the authored program"))
    if family == "reasoning_gym" and (offset := repeated_line_offset(retained)) is not None:
        issues.append((offset, "the original reasoning repeats a complete line without progress"))
    if family == "if_calendar" and JSON_REASONING.search(retained):
        issues.append((0, "the original reasoning opens with a serialized analysis object"))
    if family == "stem_mcqa_rima":
        labels = option_labels(prompt)
        start = OPTION_START.search(retained)
        if len(labels) >= 3 and start:
            listing = retained[start.end() :].split("\n\n", 1)[0]
            reported = INLINE_OPTION.findall(listing)[: len(labels)]
            if len(reported) == len(labels) and set(reported) != set(labels):
                issues.append((start.start(), "retained reasoning relabels the task's options"))
    if (offset := unknown_option_offset(prompt, retained)) is not None:
        issues.append((offset, UNKNOWN_OPTION_ISSUE))
    return issues


def complete_sentence(pivot: str) -> bool:
    """Check the pivot's terminal punctuation, including a closing quote or parenthesis."""
    end = pivot.rstrip().rstrip("\"'”\u2019)]}").rstrip()
    return end.endswith((".", "!", "?")) and not end.endswith("...")


def literal_count_error(thinking: str) -> bool:
    """Find repeated count errors about a letter in explicitly quoted words."""
    failures: dict[str, set[str]] = {}
    for match in LITERAL_COUNT.finditer(thinking):
        word, count, letter = match.groups()
        expected = COUNTS[count.lower()] if not count.isdecimal() else int(count)
        literal = {word.count(letter), word.lower().count(letter.lower())}
        following = thinking[match.end() :].lstrip("s ")
        if expected not in literal and not following.startswith("?"):
            failures.setdefault(letter.lower(), set()).add(word.lower())
    for word, letter in ABSENT_LETTER.findall(thinking):
        if letter in word:
            failures.setdefault(letter.lower(), set()).add(word.lower())
    return any(len(words) >= 2 for words in failures.values())


def caesar_conflict(prompt: str, thinking: str, answer: str) -> bool:
    """Detect use of a Caesar shift explicitly rejected without an acknowledged correction."""
    match = CAESAR.search(prompt)
    if not match:
        return False
    cipher = re.sub(r"[^a-z]", "", match["cipher"].lower())
    plain = re.sub(r"[^a-z]", "", answer.lower())
    if len(cipher) != len(plain) or len(cipher) < 12:
        return False
    shift = (ord(plain[0]) - ord(cipher[0])) % 26
    alphabet = string.ascii_lowercase
    if cipher.translate(str.maketrans(alphabet, alphabet[shift:] + alphabet[:shift])) != plain:
        return False
    rejected = [m for m in REJECTED_SHIFT.finditer(thinking) if int(m[1].replace("\u2212", "-")) % 26 == shift]
    return bool(rejected and not RECONSIDER.search(thinking, rejected[-1].end()))


def workspace_ngrams(text: str) -> Iterator[tuple[str, ...]]:
    """Extract instruction spans across punctuation and optional articles."""
    for clause in WORKSPACE_GUIDANCE_CLAUSE.split(text.lower().replace("\u2019", "'")):
        words = [word for word in WORKSPACE_GUIDANCE_WORD.findall(clause) if word not in WORKSPACE_GUIDANCE_ARTICLES]
        for index in range(len(words) - 2):
            short = tuple(words[index : index + 3])
            if any(word in WORKSPACE_GUIDANCE_ANCHORS for word in short):
                yield short
            if index + 5 <= len(words):
                yield tuple(words[index : index + 5])


SCREENED_WORKSPACE_NGRAMS = frozenset(
    ngram for instruction in workspace_guidance.SCREENED_INSTRUCTIONS for ngram in workspace_ngrams(instruction)
)


def workspace_guidance_leak(prompt: str, output: str) -> bool:
    """Flag wording drawn from repair instructions absent from the visible prompt."""
    visible = {match[0].lower() for match in WORKSPACE_GUIDANCE_PHRASE.finditer(prompt)}
    if any(match[0].lower() not in visible for match in WORKSPACE_GUIDANCE_PHRASE.finditer(output)):
        return True
    visible_ngrams = set(workspace_ngrams(prompt))
    return any(ngram in SCREENED_WORKSPACE_NGRAMS and ngram not in visible_ngrams for ngram in workspace_ngrams(output))


def editorial_leak(prompt: str, output: str, family: str) -> bool:
    """Permit TaskForge's authored validation vocabulary while preserving repair disclosure checks."""
    if EDITORIAL.search(output):
        return True
    for match in LEAK.finditer(output):
        term = match[0].lower()
        if (
            family != "taskforge"
            or term not in TASK_QUALITY_TERMS
            or term not in TASK_QUALITY_TERMS.intersection(re.findall(r"\b[a-z]+\b", prompt.lower()))
        ):
            return True
        sentence_start = max(output.rfind(".", 0, match.start()), output.rfind("\n", 0, match.start())) + 1
        if REPAIR_DISCLOSURE.search(output[sentence_start : match.end() + 120]):
            return True
    return False


def flags(prompt: str, thinking: str, answer: str, family: str, *, pivot_end: str | None = None) -> list[str]:
    """Return quality violations in generated spans, optionally checking the recorded pivot boundary."""
    output = thinking + "\n" + answer
    issues = []
    if editorial_leak(prompt, output, family):
        issues.append("checker or editorial leak")
    if family in {"swe_rebench", "taskforge", "calibforge"} and workspace_guidance_leak(prompt, output):
        issues.append(WORKSPACE_GUIDANCE_LEAK_ISSUE)
    if MODEL_IDENTITY.search(output):
        issues.append(MODEL_IDENTITY_ISSUE)
    if CITATION_ARTIFACT.search(output):
        issues.append("serialized citation in the repaired turn")
    if family == "ifeval" and (
        REPEATED_WORDS.search(answer) or REPEATED_PHRASE.search(answer) or LETTER_PADDING.search(answer)
    ):
        issues.append("count padding")
    if family == "ifeval":
        issues.extend(word_count_padding(prompt, answer))
        if paragraph_padding(prompt, answer):
            issues.append("count padding with repeated template paragraphs")
        if formatting_count_padding(prompt, thinking, answer):
            issues.append("count padding with letter or formatting filler")
        if letter_count_changes_import(prompt, thinking, answer):
            issues.append("letter-count workaround changes the stated module name")
        if PARAGRAPH_COUNT.search(prompt) and FILLER_PLAN.search(thinking):
            issues.append("reasoning plans filler paragraphs")
        if answer_format_conflict(prompt, thinking, answer):
            issues.append("the answer format conflicts with the last reasoning decision")
        if wrong_letter_membership(prompt, thinking):
            issues.append("incorrect examples of identifiers containing the requested letter")
        if REPEATED_LETTERS.search(answer):
            issues.append(LETTER_SPAM_ISSUE)
        if answer.strip() and URDU_TRANSLATION.search(prompt) and not ARABIC_SCRIPT.search(answer):
            issues.append("the requested Urdu translation is written entirely outside its script")
    if unknown_option_offset(prompt, thinking) is not None:
        issues.append(UNKNOWN_OPTION_ISSUE)
    if (
        (answer.lstrip().startswith(("```", "~~~")) and NO_FENCE.search(thinking))
        or (re.search(r"\[[^\]\n]+\]", answer) and NO_BRACKETS.search(thinking))
        or (family == "reasoning_gym" and caesar_conflict(prompt, thinking, answer))
    ):
        issues.append("answer contradicts a reasoning decision")
    if pivot_end is not None and not complete_sentence(pivot_end):
        issues.append("incomplete pivot sentence")
    if pivot_end is not None and max(Counter(PIVOT_SELF_LOOP.findall(pivot_end)).values(), default=0) >= 3:
        issues.append("the pivot repeats transitions to the same state")
    if (
        family == "reasoning_gym"
        and pivot_end is not None
        and VARIATION_SELECTORS.search(prompt)
        and KNOWN_PLAINTEXT.search(pivot_end)
    ):
        issues.append("the pivot guesses encoded text without decoding the symbols")
    if not HAN.search(prompt) and not LANGUAGE_REQUEST.search(prompt) and LONG_HAN.search(QUOTED.sub("", output)):
        issues.append("abrupt language switch")
    if not HAN.search(prompt) and MIXED_SCRIPT_WORD.search(QUOTED.sub("", output)):
        issues.append("an English word contains stray characters from another script")
    if family == "polaris" and SURRENDER.search(thinking[-2000:]) and UNIQUE_RESULT.search(answer):
        issues.append("the answer claims uniqueness after the reasoning gives up")
    if family == "ifeval" and literal_count_error(thinking):
        issues.append("incorrect literal count in reasoning")
    if escaped_reasoning(thinking):
        issues.append("serialized reasoning in prose")
    return issues
