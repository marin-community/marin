# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Generator family registry and sub-family sampling.

`build_sample` resolves the family module, draws or checks the sub-family name and
calls the family's `build`.
"""

from __future__ import annotations

import random
from typing import Any

from experiments.lce_synth import artifacts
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
) -> SamplePlan:
    """Build one sample in ``family``, drawing a sub-family unless one is pinned."""
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family}; expected one of {sorted(FAMILIES)}")
    module = FAMILIES[family]
    chosen = subfamily or sample_subfamily(family, rng)
    if chosen not in module.SUBFAMILY_WEIGHTS:
        raise ValueError(f"unknown {family} subfamily {chosen}; expected one of {sorted(module.SUBFAMILY_WEIGHTS)}")
    plan = module.build(ctx, rng, target_tokens=target_tokens, subfamily=chosen, seed=seed)
    plan.template = artifacts.template_id(ctx.split, f"{family}.{chosen}")
    return plan
