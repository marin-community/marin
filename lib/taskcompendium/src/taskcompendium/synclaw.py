# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The BioNeMo-SynClaw retrosynthesis tool contract.

A task declares ``synclaw:v1`` and pins the actor image's BioNeMo-SynClaw release, eMolecules
stock, database digest and scoring settings in its initial state. The seven tool definitions are
the v0.1.1 contracts; ``excluded_tools`` removes any listed optional tool while the required
``submit_pathway`` always remains available. The actor image contains the pinned SQLite database and executes each call;
no request reaches a live service.
"""

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from taskcompendium.models import FunctionDefinition, ProviderRequirement

SYNCLAW_ACTION_INTERFACE = "synclaw:v1"
SYNCLAW_TOOL_MODULE = "synclaw_runtime.tool"
SYNCLAW_STATE_PATH = "/opt/synclaw/state.json"
SYNCLAW_DB_PATH = "/opt/synclaw/synclaw.sqlite"
SYNCLAW_PYTHONPATH = "/opt/synclaw/src:/opt/synclaw/runtime"
SYNCLAW_PROMPT_FINGERPRINT = "aa06507088fa"
"""The v0.1.1 prompt fingerprint carried by every published Tier 7 row."""
SYNCLAW_MAX_SIMILARITY_REWARD = 0.5
"""The image's pinned partial credit for an accepted pathway that is not an exact reconstruction."""


def _load_tool_schemas() -> tuple[dict[str, Any], ...]:
    schemas = json.loads(Path(__file__).with_name("synclaw_tools.json").read_text(encoding="utf-8"))
    return tuple(schemas)


SYNCLAW_TOOLS: tuple[FunctionDefinition, ...] = tuple(
    FunctionDefinition(**schema["function"]) for schema in _load_tool_schemas()
)
"""The v0.1.1 tool schemas, copied byte-for-byte from ``synclaw.tools.contracts``."""
SYNCLAW_TOOL_NAMES = tuple(tool.name for tool in SYNCLAW_TOOLS)
REQUIRED_TOOL_NAMES = frozenset({"submit_pathway"})


class SynClawImageState(BaseModel):
    """The immutable actor image state every task requirement repeats."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    implementation_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    synclaw_version: Literal["0.1.1"]
    emolecules_release: Literal["2026-12-01"]
    database_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    prompt_fingerprint: Literal["aa06507088fa"]
    hide_target_building_block: Literal[True] = True
    max_similarity_reward: float = SYNCLAW_MAX_SIMILARITY_REWARD

    @field_validator("max_similarity_reward")
    @classmethod
    def validate_max_similarity_reward(cls, value: float) -> float:
        if value != SYNCLAW_MAX_SIMILARITY_REWARD:
            raise ValueError(f"The SynClaw image pins max_similarity_reward to {SYNCLAW_MAX_SIMILARITY_REWARD}")
        return value


class SynClawTaskState(SynClawImageState):
    """One task's target and excluded tools over the pinned actor image state."""

    target_smiles: str = Field(min_length=1)
    excluded_tools: tuple[str, ...] = ()

    @field_validator("excluded_tools")
    @classmethod
    def validate_excluded_tools(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        unknown = sorted(set(values) - set(SYNCLAW_TOOL_NAMES))
        if unknown:
            raise ValueError(f"Unknown SynClaw tools cannot be excluded: {unknown}")
        required = sorted(set(values) & REQUIRED_TOOL_NAMES)
        if required:
            raise ValueError(f"Required SynClaw tools cannot be excluded: {required}")
        if len(set(values)) != len(values):
            raise ValueError("Excluded SynClaw tools must be unique")
        return values

    @property
    def available_tool_names(self) -> tuple[str, ...]:
        excluded = set(self.excluded_tools)
        return tuple(name for name in SYNCLAW_TOOL_NAMES if name not in excluded)

    def image_state(self) -> SynClawImageState:
        return SynClawImageState.model_validate(self.model_dump(include=set(SynClawImageState.model_fields)))


def synclaw_state(requirement: ProviderRequirement) -> SynClawTaskState:
    if requirement.action_interface != SYNCLAW_ACTION_INTERFACE:
        raise ValueError(f"Unsupported SynClaw interface: {requirement.action_interface}")
    return SynClawTaskState.model_validate(requirement.initial_state)


def synclaw_requirement(state: SynClawTaskState) -> ProviderRequirement:
    return ProviderRequirement(
        action_interface=SYNCLAW_ACTION_INTERFACE,
        initial_state=state.model_dump(mode="json"),
    )


def synclaw_tools(requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
    """The task's advertised functions, in the pinned contract order."""
    state = synclaw_state(requirement)
    available = set(state.available_tool_names)
    return tuple(tool for tool in SYNCLAW_TOOLS if tool.name in available)
