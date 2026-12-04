# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Drop rules for generated instruction-following turns, applied before constraint verification.

Each rule returns a reason string or ``None``. The rules target defects seen in Marin evals and audits:
planning text and drafts in the visible answer (Mochi IFBench), leaked template tokens and loops
(Snowball c150 IFBench), leaked reference answers (#650), phantom system prompts (#684) and
answers that talk about the constraints instead of following them.
"""

import re

from experiments.post_training.if_synthesis.text import words

TEMPLATE_TOKEN = re.compile(
    r"<\|[a-z_]+\|>|</?think>|</?tool_call>|\[/?INST\]|<start_of_turn>|<end_of_turn>|<\|im_(?:start|end)\|>",
    re.I,
)
PLANNING_OPENING = re.compile(
    r"^\s*(?:okay|ok|alright|hmm|so,|we need|we are asked|the user|first,? i|let me|let's|i need|i will|i'll"
    r"|\d\.\s+\*\*analy[sz]e|\**analy[sz]e the|\**constraints?\**:|\**draft)",
    re.I,
)
PLANNING_ANYWHERE = re.compile(
    r"\b(?:the user (?:wants|asks|asked|is asking|requested)|draft \d|let me (?:count|check|verify|recount)"
    r"|self-correction|final check|constraint check|checking (?:the )?constraints|word count:\s*\d"
    r"|(?:this|my) (?:response|answer|reply) (?:has|contains|uses) (?:exactly )?\d+ (?:words|sentences|paragraphs)"
    r"|as (?:you )?(?:requested|instructed), (?:i|this|the response)"
    r"|(?:meets|satisfies|follows) (?:all )?(?:the |your )?(?:constraints|requirements|instructions))",
    re.I,
)
LEAKED_REFERENCE = re.compile(
    r"\b(?:the |this |actual )*provided (?:good |ideal |gold |reference |example |sample |model )?"
    r"(?:response|answer|reply|output|solution)\b"
    r"|\b(?:final|good) (?:response|answer|output) provided\b"
    r"|\b(?:reference|gold|expected|ground[- ]truth) (?:answer|response|solution)\b"
    r"|提供的(?:优秀|良好|好的|参考)?(?:回答|回复|答案)",
    re.I,
)
PHANTOM_SYSTEM = re.compile(
    r"\bsystem (?:prompt|message|instruction|note)s?\b"
    r"|\b(?:the )?system (?:says|said|asks|asked|wants|requires|required|instructs|instructed"
    r"|tells|told|states|stated|mentions)\b"
    r"|\bdeveloper (?:message|instruction|prompt)s?\b",
    re.I,
)
# Relay-side hidden settings that some open-weight serving stacks put in a system prompt (#694 review: DeepSeek
# reasoning cited "oververbosity" in 25% of kept turns). The conversation never contains them, so citing them is a
# phantom instruction even when the model does not say "system".
HIDDEN_SETTING = re.compile(r"\bover-?verbos\w*|\bjuice\b|\breasoning effort\b|\bvalid channels\b", re.I)
# Reasoning that asserts or reasons from a current date the conversation never gives (#694 r2 G30: a relay-side
# date steered "the most recent election"). Prompts that need today's date are filtered out upstream.
ASSUMED_DATE = re.compile(
    r"\b(?:current date|today's date|the date is|date today|as of (?:now|today|current|right now)|current year is"
    r"|knowledge cut-?off)\b",
    re.I,
)
IDENTITY = re.compile(
    r"\b(?:i am|i'm|as) (?:an? )?(?:chatgpt|gpt-\d|claude|deepseek|glm|chatglm|qwen|llama|gemini|kimi)\b"
    r"|\b(?:created|developed|trained|made) by (?:openai|anthropic|deepseek|zhipu|z\.ai|alibaba|google|meta|moonshot)\b",
    re.I,
)
MAX_REASONING_CHARS = 40_000
MAX_ANSWER_CHARS = 20_000


def repeated_chunks(text: str, width: int = 60) -> bool:
    """True when the text repeats itself: many identical fixed-width chunks or one long line many times."""
    chunks = [text[i : i + width] for i in range(0, len(text) - width, width)]
    if len(chunks) >= 20 and len(set(chunks)) / len(chunks) < 0.7:
        return True
    lines = [line.strip() for line in text.splitlines() if len(line.strip()) >= 30]
    return any(lines.count(line) >= 4 for line in set(lines))


def answer_problems(answer: str, *, language_constrained: bool) -> list[str]:
    out = []
    if not answer.strip():
        return ["empty_answer"]
    if len(answer) > MAX_ANSWER_CHARS:
        out.append("answer_too_long")
    if TEMPLATE_TOKEN.search(answer):
        out.append("template_token_in_answer")
    if PLANNING_OPENING.search(answer):
        out.append("planning_opening")
    if PLANNING_ANYWHERE.search(answer):
        out.append("planning_or_meta_in_answer")
    if repeated_chunks(answer):
        out.append("answer_loop")
    if IDENTITY.search(answer):
        out.append("identity_claim")
    if not language_constrained:
        letters = [c for c in answer if c.isalpha()]
        if letters and sum(c.isascii() for c in letters) / len(letters) < 0.9:
            out.append("unexpected_language")
    return out


def reasoning_problems(reasoning: str, *, has_system_message: bool) -> list[str]:
    out = []
    if not reasoning.strip():
        return ["empty_reasoning"]
    if len(reasoning) > MAX_REASONING_CHARS:
        out.append("reasoning_too_long")
    if TEMPLATE_TOKEN.search(reasoning):
        out.append("template_token_in_reasoning")
    if LEAKED_REFERENCE.search(reasoning):
        out.append("leaked_reference")
    if not has_system_message and PHANTOM_SYSTEM.search(reasoning):
        out.append("phantom_system_prompt")
    if HIDDEN_SETTING.search(reasoning):
        out.append("phantom_hidden_setting")
    if ASSUMED_DATE.search(reasoning):
        out.append("assumed_date")
    if repeated_chunks(reasoning):
        out.append("reasoning_loop")
    if IDENTITY.search(reasoning):
        out.append("identity_claim")
    if len(words(reasoning)) < 5:
        out.append("trivial_reasoning")
    return out
