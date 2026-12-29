# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The identity of one fixed-floor sample of an SFT source's retained conversations.

A content review, a PII scan and a curriculum classification each read a sample of
one source, and each has to say exactly which sample. They record the same facts —
the retained population, the number of conversations drawn, the seed that ordered
them and the digest of the drawn ids — over the floor their own lane pins, so a
reader can rebuild the sample instead of trusting the counts.
"""

from typing import ClassVar, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from finestore.schema import SHA256_PATTERN

SFT_SAMPLE_SEED = 0
"""The seed the SFT sample orderings are drawn with; one ordering serves every lane."""


class SftSampleRecord(BaseModel):
    """The population, the drawn conversations and their digest, at one lane's floor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    population_size: int = Field(gt=0)
    sample_size: int = Field(gt=0)
    seed: int = Field(ge=0)
    sample_sha256: str = Field(pattern=SHA256_PATTERN)

    panel_floor: ClassVar[int]
    """The conversations a sample holds whenever the source holds at least that many."""

    @model_validator(mode="after")
    def _fixed_floor(self) -> Self:
        if self.sample_size != min(self.population_size, type(self).panel_floor):
            raise ValueError("A sample is the fixed floor over the retained population")
        return self
