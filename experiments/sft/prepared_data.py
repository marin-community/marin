# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import dataclass

import draccus
from levanter.data.text.datasets import LmDataConfig
from marin.execution.lazy import ArtifactStep, StepContext
from rigging.filesystem.storage_path import StoragePath


@dataclass(frozen=True)
class PreparedData:
    """A published LM data manifest and its tokenizer identity."""

    step: ArtifactStep
    file: str
    tokenizer: str

    def load(self, ctx: StepContext) -> LmDataConfig:
        """Read the manifest, checking its declared tokenizer."""
        with (StoragePath(ctx.artifact_path(self.step)) / self.file).open("r") as stream:
            data = draccus.decode(LmDataConfig, json.load(stream))
        if data.tokenizer != self.tokenizer:
            raise ValueError("prepared_data file tokenizer does not match prepared_data.tokenizer")
        return data
