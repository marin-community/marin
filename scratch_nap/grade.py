"""Grade a predicted bash command against the recorded one (scratch, next-action probe).

``exact``: the two commands are equal after normalization — shell tokens via shlex when both parse (so quoting style
and whitespace don't matter), else whitespace-collapsed text. ``f1``: token F1 over the same tokens.
"""

import re
import shlex
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Score:
    exact: bool
    f1: float


def tokens(command: str) -> list[str]:
    command = command.strip()
    try:
        return shlex.split(command, comments=False, posix=True)
    except ValueError:
        return re.split(r"\s+", command) if command else []


def normalized(command: str) -> tuple[str, ...]:
    return tuple(tokens(command))


def score(gold: str, predicted: str | None) -> Score:
    if predicted is None:
        return Score(False, 0.0)
    g, p = tokens(gold), tokens(predicted)
    if not g or not p:
        return Score(False, 0.0)
    exact = g == p
    common = sum((Counter(g) & Counter(p)).values())
    if common == 0:
        return Score(exact, 0.0)
    precision, recall = common / len(p), common / len(g)
    return Score(exact, 2 * precision * recall / (precision + recall))
