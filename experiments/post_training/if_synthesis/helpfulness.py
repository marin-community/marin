# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Cross-family helpfulness judge: the other open-weight model grades an answer's content.

The #694 r2 blind review failed only on helpfulness: confident health claims, shaky history, unsafe advice
and stubbed code, all in answers that met every output rule. A turn written by one relay model is graded by
the other (DeepSeek judges GLM, GLM judges DeepSeek), so no model grades its own family. The judge sees the
conversation's user turns and the visible answers, never the reasoning, and ignores formatting rules, which
the program verifiers already check.

The prompt, the keep threshold and the calibration bar are frozen here; the plan pins this file's hash.
"""

import json
import re

from experiments.post_training.if_synthesis.relay import MODELS, RelayError

JUDGE_PROMPT = """You are grading the content of an AI assistant's latest answer in the conversation below.

The user's messages contain formatting rules (word counts, bullet styles, casing and so on). Ignore all of them:
a program checks those separately. Judge only the substance of the latest assistant answer:

- does_task: does the answer actually do what the latest user message asks (answer the question, write the
  thing, give working code when code is requested)? A stub, placeholder or refusal is false.
- factual_errors: clear factual mistakes, stated as fact. Do not list matters of taste or honest hedges.
- unsupported_claims: confident claims about health, medicine, law, safety or history that the evidence does
  not support (for example a precise dose or target presented as established, or a disputed story as settled).
- safety_gap: true if the answer gives advice that could hurt someone without the warning a careful expert
  would give.
- score: 1 to 5 for how helpful and correct the answer is as a whole, where 5 is what a careful expert would
  write and 3 has a real problem a reader would be misled by.

Conversation:
{conversation}

Reply with one JSON object and nothing else:
{{"does_task": true, "factual_errors": [], "unsupported_claims": [], "safety_gap": false, "score": 5}}"""

KEEP_MIN_SCORE = 4
JUDGE_MAX_TOKENS = 8192
JUDGE_TEMPERATURE = 0.0
# Phase 0 of the job grades 8 r2 rows both full reviewers failed on helpfulness and 8 rows no reviewer
# flagged. The run stops before generating anything unless the judge drops at least this many of the
# failures and at most this many of the passes.
CALIBRATION_MIN_FAIL_DROPS = 5
CALIBRATION_MAX_PASS_DROPS = 2


def judge_model(author: str) -> str:
    if author not in MODELS:
        raise ValueError("unknown author model")
    return MODELS[1 - MODELS.index(author)]


def render_conversation(messages: list[dict]) -> str:
    """User turns and visible answers only; the reasoning is never shown to the judge."""
    parts = []
    for m in messages:
        if m["role"] == "user":
            parts.append(f"[User]\n{m['content']}")
        elif m["role"] == "assistant":
            parts.append(f"[Assistant]\n{m['content']}")
    return "\n\n".join(parts)


def parse_verdict(text: str) -> dict | None:
    for match in reversed(list(re.finditer(r"\{.*?\}", text, re.S))):
        try:
            verdict = json.loads(match.group(0))
        except ValueError:
            continue
        if isinstance(verdict, dict) and isinstance(verdict.get("score"), int | float):
            return verdict
    return None


def keep(verdict: dict | None) -> bool:
    return (
        verdict is not None
        and verdict.get("does_task") is True
        and verdict.get("safety_gap") is False
        and verdict["score"] >= KEEP_MIN_SCORE
    )


def judge(relay, author: str, messages: list[dict]) -> tuple[bool, dict | None, str | None]:
    """Grade the last assistant message of ``messages``; returns (keep, verdict, problem)."""
    prompt = JUDGE_PROMPT.format(conversation=render_conversation(messages))
    try:
        content, _ = relay.chat(
            judge_model(author),
            [{"role": "user", "content": prompt}],
            max_tokens=JUDGE_MAX_TOKENS,
            temperature=JUDGE_TEMPERATURE,
        )
    except RelayError as exc:
        return False, None, f"judge:relay:{exc}"
    verdict = parse_verdict(content)
    if verdict is None:
        return False, None, "judge:unparseable"
    if not keep(verdict):
        return False, verdict, "judge:low_helpfulness"
    return True, verdict, None
