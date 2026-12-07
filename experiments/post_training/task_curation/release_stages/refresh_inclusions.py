# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Explicit next-refresh obligations, independent of projection waiver expiry."""

from collections.abc import Iterable
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict


class InclusionObligation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["next-strict-refresh"] = "next-strict-refresh"
    ruling: str


class SourceRefreshRule(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    inclusion_obligation: InclusionObligation | None = None
    waiver_expiry: Literal["preview_refresh_strict_audit_passes"] | None = None


class InclusionState(StrEnum):
    INCLUDED = "included-in-candidate"
    FULFILLED = "fulfilled-by-published-cut"


class InclusionCheck(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    obligation: InclusionObligation
    state: InclusionState


# These sources carry an explicit inclusion ruling. Expiry of any other source's
# projection waiver never adds an inclusion obligation.
_NEXT_REFRESH_SOURCE_IDS = (
    "Anthropic:hh_rlhf/harmless-base",
    "Anthropic:hh_rlhf/helpful-base",
    "Anthropic:hh_rlhf/helpful-online",
    "Anthropic:hh_rlhf/helpful-rejection-sampled",
    "Nemotron:nemotron_ultra_mopd/hs3_en",
    "Nemotron:nemotron_ultra_mopd/hs3_multi",
    "Nemotron:nemotron_ultra_mopd/hs3_multiturn",
    "Nemotron:nemotron_ultra_mopd/makeshn_ultra_v3_ipi_train",
    "Nemotron:nemotron_ultra_mopd/safety_en",
    "Nemotron:nemotron_ultra_mopd/swe_pivot_len40k/SWE-Gym/SWE-Gym",
    "Nemotron:nemotron_ultra_mopd/swe_pivot_len40k/nebius/SWE-rebench-V2",
    "Nemotron:nemotron_ultra_mopd/ultra_v3_agentic_rl_step73_swe_pivot_v1_len40k/SWE-Gym/SWE-Gym",
    "Nemotron:nemotron_ultra_mopd/ultra_v3_agentic_rl_step73_swe_pivot_v1_len40k/nebius/SWE-rebench-V2",
)


def standing_refresh_rules() -> tuple[SourceRefreshRule, ...]:
    """Return explicit user rulings; waiver lists are not an inclusion authority."""
    batch = InclusionObligation(
        ruling=(
            "Coordinator user ruling 2026-11-28, messages 152 and 166: "
            "include the thirteen named Excluded rows in the next strict refresh"
        )
    )
    litmus = InclusionObligation(
        ruling=(
            "Coordinator user ruling 2026-11-28, message 248 and Litmus registration "
            "d402396a319fc7d40aef25e7b9362e117db25d34: include in the next strict refresh"
        )
    )
    return (
        *(SourceRefreshRule(source_id=source_id, inclusion_obligation=batch) for source_id in _NEXT_REFRESH_SOURCE_IDS),
        SourceRefreshRule(source_id="Nvidia:Nemotron-RL-litmus-bench-v0.2/train", inclusion_obligation=litmus),
    )


def require_refresh_inclusions(
    candidate_source_ids: Iterable[str], published_source_ids: Iterable[str], rules: Iterable[SourceRefreshRule]
) -> tuple[InclusionCheck, ...]:
    """Refuse an omitted explicit obligation before any release work or writes."""
    candidate, published = set(candidate_source_ids), set(published_source_ids)
    checks, missing = [], []
    seen = set()
    for rule in rules:
        if rule.source_id in seen:
            raise ValueError(f"Repeated refresh rule: {rule.source_id}")
        seen.add(rule.source_id)
        if rule.inclusion_obligation is None:
            continue
        if rule.source_id in published:
            state = InclusionState.FULFILLED
        elif rule.source_id in candidate:
            state = InclusionState.INCLUDED
        else:
            missing.append(rule.source_id)
            continue
        checks.append(InclusionCheck(source_id=rule.source_id, obligation=rule.inclusion_obligation, state=state))
    if missing:
        raise ValueError(f"Explicit next-strict-refresh inclusion obligations are missing: {sorted(missing)}")
    return tuple(sorted(checks, key=lambda row: row.source_id))
