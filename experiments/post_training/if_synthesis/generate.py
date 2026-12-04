# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Answer constrained tasks with open-weight relays and keep only verified, clean turns.

Only ``deepseek-v4.1-flash`` and ``glm-5.3`` may write training text. Each assistant turn is sampled up
to ``k`` times; the first sample whose answer passes hygiene, every active constraint and the cross-family
helpfulness judge (``helpfulness.py``) is kept, and the next user turn is asked with that reply in the
history. A task whose turn finds no passing sample is dropped with the reasons of every attempt.

Rows use the MRCR SFT row schema: ``messages`` with the model's native reasoning in
``reasoning_content`` (no think tags in text). Marin's chat template renders it as
``<|start_think|>...<|end_think|>``.
"""

import random
from collections import Counter
from dataclasses import dataclass, field

from experiments.post_training.if_synthesis.compose import Task
from experiments.post_training.if_synthesis.constraints import Constraint, check_all
from experiments.post_training.if_synthesis.helpfulness import judge
from experiments.post_training.if_synthesis.hygiene import answer_problems, reasoning_problems
from experiments.post_training.if_synthesis.relay import MODELS, RelayError

LANGUAGE_FAMILIES = frozenset({"language", "bilingual"})


@dataclass
class Attempt:
    turn: int
    model: str
    reasons: list[str] = field(default_factory=list)
    failed_constraints: list[str] = field(default_factory=list)
    judge: dict | None = None


def judge_turn(answer: str, reasoning: str, constraints: list[Constraint]) -> tuple[list[str], list[str]]:
    """Hygiene reasons and failed constraint families for one assistant turn; both empty means keep."""
    language = any(c.family in LANGUAGE_FAMILIES for c in constraints)
    reasons = answer_problems(answer, language_constrained=language) + reasoning_problems(
        reasoning, has_system_message=False
    )
    failed = [c.family for c, ok in zip(constraints, check_all(answer, constraints), strict=True) if not ok]
    return reasons, failed


def generate(task: Task, relay, *, k: int = 4, seed: str = "if694") -> dict:
    """Return a kept row (``messages`` plus metadata) or a drop record with every attempt's reasons."""
    rng = random.Random(f"{seed}/{task.id}")
    first_model = rng.choice(MODELS)
    messages: list[dict] = []
    attempts: list[Attempt] = []
    for t, turn in enumerate(task.turns):
        messages.append({"role": "user", "content": turn.text})
        kept = None
        for j in range(k):
            model = MODELS[(MODELS.index(first_model) + j) % 2]  # alternate models across retries
            attempt = Attempt(t, model)
            attempts.append(attempt)
            try:
                answer, reasoning = relay.chat(model, messages)
            except RelayError as exc:
                attempt.reasons.append(f"relay:{exc}")
                continue
            answer, reasoning = answer.strip(), reasoning.strip()
            attempt.reasons, attempt.failed_constraints = judge_turn(answer, reasoning, turn.constraints)
            if attempt.reasons or attempt.failed_constraints:
                continue
            candidate = {"role": "assistant", "content": answer, "reasoning_content": reasoning, "model": model}
            ok, attempt.judge, problem = judge(relay, model, [*messages, candidate])
            if ok:
                kept = candidate
                break
            attempt.reasons.append(problem)
        if kept is None:
            return {
                "id": task.id,
                "drop": "no_passing_sample",
                "turn": t,
                "task": task.to_json(),
                "attempts": [a.__dict__ for a in attempts],
            }
        messages.append(kept)
    models = [m.pop("model") for m in messages if m["role"] == "assistant"]
    return {
        "id": task.id,
        "messages": messages,
        "models": models,
        "task": task.to_json(),
        "attempts": [a.__dict__ for a in attempts],
    }


def summarize(records: list[dict]) -> dict:
    kept = [r for r in records if "drop" not in r]
    reasons, failed = Counter(), Counter()
    for r in records:
        for a in r["attempts"]:
            reasons.update(a["reasons"])
            failed.update(a["failed_constraints"])
    return {
        "tasks": len(records),
        "kept": len(kept),
        "attempts": sum(len(r["attempts"]) for r in records),
        "judged": sum(
            a["judge"] is not None or any(x.startswith("judge:") for x in a["reasons"])
            for r in records
            for a in r["attempts"]
        ),
        "attempt_reasons": dict(reasons.most_common()),
        "attempt_failed_constraints": dict(failed.most_common()),
    }
