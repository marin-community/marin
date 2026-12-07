# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Final priced usage, independently of a root's terminal scheduler state."""

from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, Field

from finestore.atlas.types import Record


class MeteringCompletion(Record):
    contract_version: Literal[1]
    id: UUID
    intent_id: UUID
    run_id: UUID
    terminal_observation_id: UUID
    provider: str = Field(pattern=r".*\S.*")
    external_receipt_id: str = Field(pattern=r".*\S.*")
    actual_cost_microunits: int = Field(ge=0)
    usage_event_ids: tuple[UUID, ...] = Field(min_length=1)
    provider_completed_at: AwareDatetime
