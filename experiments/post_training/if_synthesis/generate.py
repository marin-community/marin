# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Answer constrained tasks with open-weight relays and keep only verified, clean turns.

Only ``deepseek-v4.1-flash`` and ``glm-5.3`` may write training text. Each assistant turn is sampled up
to ``k`` times; the first sample whose answer passes hygiene and every active constraint is kept, and
the next user turn is asked with that reply in the history. A task whose turn finds no passing sample
is dropped with the reasons of every attempt.

Rows use the MRCR SFT row schema: ``messages`` with the model's native reasoning in
``reasoning_content`` (no think tags in text). Marin's chat template renders it as
``<|start_think|>...<|end_think|>``.
"""

import json
import random
import threading
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field

from experiments.post_training.if_synthesis.compose import Task
from experiments.post_training.if_synthesis.constraints import Constraint, check_all
from experiments.post_training.if_synthesis.hygiene import answer_problems, reasoning_problems

MODELS = ("deepseek-v4.1-flash", "glm-5.3")
LANGUAGE_FAMILIES = frozenset({"language", "bilingual"})


class RelayError(RuntimeError):
    pass


class Relay:
    """OpenAI-compatible chat client over the pinned relay endpoints, with per-endpoint slots."""

    def __init__(self, urls: list[str], token: str, slots_per_endpoint: int = 2, call_cap: int | None = None) -> None:
        if not urls or not token:
            raise RuntimeError("relay endpoints and token are required")
        self.urls, self.token = list(urls), token
        self.calls, self.lock, self.call_cap = 0, threading.Lock(), call_cap
        self.slots = [threading.BoundedSemaphore(slots_per_endpoint) for _ in self.urls]

    def chat(
        self, model: str, messages: list[dict], *, max_tokens: int = 16384, temperature: float = 0.7
    ) -> tuple[str, str]:
        if model not in MODELS:
            raise ValueError("disallowed model")
        body = {"model": model, "temperature": temperature, "max_tokens": max_tokens, "messages": messages}
        for _ in range(4):
            with self.lock:
                if self.call_cap is not None and self.calls >= self.call_cap:
                    raise RelayError("call cap")  # every HTTP request, retries included, counts against the cap
                i = self.calls % len(self.urls)
                self.calls += 1
            try:
                req = urllib.request.Request(
                    self.urls[i] + "/chat/completions",
                    data=json.dumps(body).encode(),
                    headers={"Authorization": "Bearer " + self.token, "Content-Type": "application/json"},
                )
                with self.slots[i], urllib.request.urlopen(req, timeout=900) as r:
                    choice = json.load(r)["choices"][0]
                if choice.get("finish_reason") != "stop":
                    raise RelayError("truncated")  # a cut-off answer is never usable; do not retry the same budget
                m = choice["message"]
                return m.get("content") or "", m.get("reasoning") or m.get("reasoning_content") or ""
            except urllib.error.HTTPError as exc:
                if exc.code == 400:
                    raise RelayError("http 400") from None
            except (OSError, ValueError, KeyError, IndexError):
                pass
        raise RelayError("relay incomplete")


@dataclass
class Attempt:
    turn: int
    model: str
    reasons: list[str] = field(default_factory=list)
    failed_constraints: list[str] = field(default_factory=list)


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
            if not attempt.reasons and not attempt.failed_constraints:
                kept = {"role": "assistant", "content": answer, "reasoning_content": reasoning, "model": model}
                break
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
        "calls": sum(len(r["attempts"]) for r in records),
        "attempt_reasons": dict(reasons.most_common()),
        "attempt_failed_constraints": dict(failed.most_common()),
    }
