# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Base prompts and constrained tasks: single-turn rows and multi-turn rows whose constraints change.

A task is a list of user turns. Each user turn carries the set of constraints active for the reply to
that turn; the generator verifies every assistant reply against its own active set.

Multi-turn updates:
  add       keep the earlier constraints and add new ones for a revised answer
  override  replace one constraint with a different setting of the same family
  drop      lift one constraint and add another
  new_task  keep every constraint for a new question
"""

import gzip
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from experiments.post_training.if_synthesis.constraints import (
    FAMILIES,
    Constraint,
    compatible,
    pair_feasible,
    sample_constraint,
    sample_constraints,
)
from experiments.post_training.if_synthesis.decon import NgramIndex

# Base prompts that already impose output rules would clash with ours.
EXISTING_RULES = re.compile(
    r"\b(?:\d+|one|two|three|four|five|ten|hundred) (?:words?|sentences?|paragraphs?|bullet|lines?|characters?)\b"
    r"|\b(?:bullet points?|json|yaml|markdown|table|in (?:all )?(?:caps|lowercase|uppercase)|format(?:ted)? as|word "
    r"count"
    r"|limerick|haiku|sonnet|acrostic|translate|in "
    r"(?:spanish|french|german|russian|japanese|chinese|korean|arabic|hindi|greek))\b",
    re.I,
)
TIME_SENSITIVE = re.compile(r"\b(?:today|latest|current(?:ly)?|this year|right now|news|stock price|weather)\b", re.I)
META_RULES = re.compile(
    r"\b(?:from now on|until i (?:tell|say)|only (?:reply|respond|answer|say|use)|reply with|respond with|answer with"
    r"|act as|acting as|pretend|role-?play|you are (?:a|an|now)|let's play|game|in character|rules?:)\b",
    re.I,
)
SELF_REFERENCE = re.compile(
    r"\b(?:who are you|your name|are you (?:an? )?(?:ai|bot|sentient|conscious)|open ?assistant|chatgpt)\b", re.I
)

UPDATE_KINDS = ("add", "override", "drop", "new_task")
JOINERS = (
    "\n\n{rules}",
    "\n\nRequirements:\n{bullets}",
    "\n\nPlease follow these rules: {rules}",
    "{rules}\n\n",  # rules first
)


@dataclass
class UserTurn:
    text: str
    constraints: list[Constraint]
    update: str | None = None


@dataclass
class Task:
    id: str
    base_prompts: list[str]
    turns: list[UserTurn] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "id": self.id,
            "base_prompts": self.base_prompts,
            "turns": [
                {"text": t.text, "update": t.update, "constraints": [c.to_json() for c in t.constraints]}
                for t in self.turns
            ],
        }


def load_oasst_prompts(path: Path, *, eval_index: NgramIndex | None = None) -> list[str]:
    """English first-turn OASST2 prompts that are reviewed, not deleted, and carry no output rules of their own."""
    out, seen = [], set()
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            if (
                r["lang"] != "en"
                or r["deleted"]
                or not r["review_result"]
                or r["parent_id"] is not None
                or r["synthetic"]
            ):
                continue
            labels = r.get("labels") or {}
            if any(
                (labels.get(k) or {}).get("value", 0) > 0.2
                for k in ("spam", "pii", "not_appropriate", "hate_speech", "sexual_content", "lang_mismatch")
            ):
                continue
            text = r["text"].strip()
            if (
                not 30 <= len(text) <= 1500
                or EXISTING_RULES.search(text)
                or META_RULES.search(text)
                or TIME_SENSITIVE.search(text)
                or SELF_REFERENCE.search(text)
            ):
                continue
            key = " ".join(text.lower().split())[:200]
            if key in seen or (eval_index is not None and eval_index.hits(text)):
                continue
            seen.add(key)
            out.append(text)
    return out


def attach(prompt: str, constraints: list[Constraint], rng: random.Random) -> str:
    texts = [c.text for c in constraints]
    joiner = rng.choice(JOINERS)
    rules = " ".join(texts)
    bullets = "\n".join(f"- {t}" for t in texts)
    block = joiner.format(rules=rules, bullets=bullets)
    return block + prompt if joiner.endswith("\n\n") else prompt + block


def _extend(rng: random.Random, active: list[Constraint], k: int) -> list[Constraint]:
    """Add ``k`` constraints compatible with ``active``."""
    out = list(active)
    for name in rng.sample(sorted(FAMILIES), len(FAMILIES)):
        if len(out) == len(active) + k:
            break
        if not all(compatible(FAMILIES[name], FAMILIES[c.family]) for c in out):
            continue
        cand = sample_constraint(name, rng)
        if all(pair_feasible(cand, c) for c in out):
            out.append(cand)
    if len(out) != len(active) + k:
        raise ValueError("no compatible extension")
    return out


def _override(rng: random.Random, active: list[Constraint]) -> tuple[list[Constraint], Constraint, Constraint]:
    for idx in rng.sample(range(len(active)), len(active)):
        old = active[idx]
        if not FAMILIES[old.family].sample(random.Random(0)):
            continue  # a family without arguments has nothing to change
        for _ in range(20):
            new = sample_constraint(old.family, rng)
            rest = active[:idx] + active[idx + 1 :]
            if new.kwargs != old.kwargs and all(pair_feasible(new, c) for c in rest):
                return [*rest[:idx], new, *rest[idx:]], old, new
    raise ValueError("nothing to override")


def follow_up(rng: random.Random, kind: str, active: list[Constraint], new_prompt: str) -> UserTurn:
    if kind == "add":
        nxt = _extend(rng, active, rng.randint(1, 2))
        added = " ".join(c.text for c in nxt[len(active) :])
        text = rng.choice(
            (
                "Please revise your answer. Keep following all the earlier rules, and also: {added}",
                "Good. Now rewrite it so it still meets every earlier requirement, plus this one: {added}",
            )
        ).format(added=added)
        return UserTurn(text, nxt, kind)
    if kind == "override":
        nxt, old, new = _override(rng, active)
        text = rng.choice(
            (
                "Change of plan. This earlier rule no longer applies: {old}\nUse this one instead: {new}\nKeep every "
                "other rule and rewrite the answer.",
                "Please redo it with one change. Replace this requirement: {old}\nWith this one: {new}\nAll the "
                "other requirements still apply.",
            )
        ).format(old=old.text, new=new.text)
        return UserTurn(text, nxt, kind)
    if kind == "drop":
        idx = rng.randrange(len(active))
        lifted, rest = active[idx], active[:idx] + active[idx + 1 :]
        nxt = _extend(rng, rest, 1)
        text = rng.choice(
            (
                "You no longer need to follow this rule: {old}\nBut add this one: {new}\nKeep the rest and rewrite "
                "the answer.",
                "Drop this requirement: {old}\nAdd this one instead: {new}\nEverything else stays the same; please "
                "rewrite.",
            )
        ).format(old=lifted.text, new=nxt[-1].text)
        return UserTurn(text, nxt, kind)
    if kind == "new_task":
        text = rng.choice(
            (
                "Thanks. Keeping exactly the same rules as before, answer this next: {p}",
                "Same formatting rules as your last answer, new question: {p}",
            )
        ).format(p=new_prompt)
        return UserTurn(text, list(active), kind)
    raise ValueError(kind)


def make_task(task_id: str, prompts: list[str], rng: random.Random, *, multi_turn: bool) -> Task:
    """One task: 2-6 constraints single-turn, or 1-3 then an update for multi-turn rows."""
    first = prompts[0]
    if not multi_turn:
        cs = sample_constraints(rng, rng.choice((2, 2, 3, 3, 3, 4, 4, 5, 6)))
        return Task(task_id, [first], [UserTurn(attach(first, cs, rng), cs)])
    cs = sample_constraints(rng, rng.choice((1, 2, 2, 3)))
    kind = rng.choice(UPDATE_KINDS)
    for _ in range(10):
        try:
            turn = follow_up(rng, kind, cs, prompts[1])
            break
        except ValueError:
            kind = rng.choice(("add", "new_task"))
    else:
        raise ValueError("could not build a follow-up")
    base = [first, prompts[1]] if kind == "new_task" else [first]
    return Task(task_id, base, [UserTurn(attach(first, cs, rng), cs), turn])
