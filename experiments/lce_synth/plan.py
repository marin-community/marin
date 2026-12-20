# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The sample plan: everything a rendered sample is built from and checked against.

A plan carries the rendered conversation, the answer, and a *derivation* record --
the spec-level facts (ordinals, ledger entries, planted rows, graph edges) that
the answer is recomputed from. Verification recomputes the answer from the
derivation and compares, so a rendering bug cannot quietly become a label bug.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from experiments.lce_synth.text import Turn


@dataclass(frozen=True)
class Needle:
    """One payload instance the questions can address, with its rendered span."""

    ordinal: int
    kind: str
    subject: str
    ticket: str
    version: str
    span: str
    turn_index: int


@dataclass
class SamplePlan:
    """One generated sample, before verification and manifest assembly."""

    family: str
    subfamily: str
    split: str
    seed: int
    target_tokens: int
    question: str
    turns: tuple[Turn, ...]
    answer: str
    answer_kind: str
    needles: tuple[Needle, ...]
    derivation: dict[str, Any]
    knobs: dict[str, Any]
    haystack: dict[str, Any] = field(default_factory=dict)
    hash_prefix: str | None = None

    def manifest(self) -> dict[str, Any]:
        """The JSON-serializable record of how the sample was built, minus the messages."""
        return {
            "family": self.family,
            "subfamily": self.subfamily,
            "split": self.split,
            "seed": self.seed,
            "target_tokens": self.target_tokens,
            "answer_kind": self.answer_kind,
            "hash_prefix": self.hash_prefix,
            "knobs": self.knobs,
            "haystack": self.haystack,
            "needles": [asdict(needle) for needle in self.needles],
            "derivation": self.derivation,
        }


def messages_from(turns: tuple[Turn, ...]) -> list[dict[str, str]]:
    """Chat-format messages; the final user question is the last message."""
    return [{"role": turn.role, "content": turn.text} for turn in turns]
