# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Family registry: the only place that knows every generator family exists.

This is also the single place that validates a sub-family name and derives the
anti-hallucination hash prefix, so a caller supplies a seed and nothing else.
"""

from __future__ import annotations

import random
from typing import Any

from experiments.lce_synth import vocab
from experiments.lce_synth.families import aggregation, doc_qa, instance_recall, state_tracking, structure_queries
from experiments.lce_synth.families.base import FamilyContext
from experiments.lce_synth.plan import SamplePlan

FAMILIES = {
    "instance_recall": instance_recall,
    "state_tracking": state_tracking,
    "aggregation": aggregation,
    "doc_qa": doc_qa,
    "structure_queries": structure_queries,
}

# Token weights for the eventual mix. Instance recall carries most of the mass
# because it is the MRCR-shaped skill; the others keep the relation, not the
# template, and stop the model from passing on one question grammar.
FAMILY_WEIGHTS = {
    "instance_recall": 0.40,
    "state_tracking": 0.20,
    "aggregation": 0.15,
    "doc_qa": 0.10,
    "structure_queries": 0.15,
}


def sample_subfamily(family: str, rng: random.Random) -> str:
    """Draw a sub-family by its declared weights."""
    module = FAMILIES[family]
    names = list(module.SUBFAMILY_WEIGHTS)
    weights = [module.SUBFAMILY_WEIGHTS[name] for name in names]
    return rng.choices(names, weights=weights, k=1)[0]


def derive_answer(family: str, derivation: dict[str, Any]) -> str:
    """Recompute an answer from a plan's derivation record."""
    return FAMILIES[family].derive(derivation)


def build_sample(
    *,
    family: str,
    ctx: FamilyContext,
    rng: random.Random,
    target_tokens: int,
    seed: int,
    subfamily: str | None = None,
    knobs: dict[str, Any] | None = None,
) -> SamplePlan:
    """Build one sample in ``family``, drawing a sub-family unless one is pinned."""
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family}; expected one of {sorted(FAMILIES)}")
    module = FAMILIES[family]
    chosen = subfamily or sample_subfamily(family, rng)
    if chosen not in module.SUBFAMILY_WEIGHTS:
        raise ValueError(f"unknown {family} subfamily {chosen}; expected one of {sorted(module.SUBFAMILY_WEIGHTS)}")
    return module.build(
        ctx,
        rng,
        target_tokens=target_tokens,
        knobs=knobs or {},
        subfamily=chosen,
        seed=seed,
        hash_value=vocab.hash_for_seed(ctx.split, seed),
    )
