# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FineEnvs native public-input inventory shared by its converter and image builder."""

import hashlib
import json
from decimal import Decimal
from pathlib import PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

INPUT_PREFIX = PurePosixPath("setup_files/inputs")


class NativeInputFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    bytes: int = Field(ge=0)
    mode: int = Field(ge=0, le=0o7777)
    mtime: str
    type: Literal["0"]
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _native_regular_file(self) -> "NativeInputFile":
        path = PurePosixPath(self.path)
        if (
            path.is_absolute()
            or ".." in path.parts
            or path.as_posix() != self.path
            or not path.is_relative_to(INPUT_PREFIX)
            or path == INPUT_PREFIX
        ):
            raise ValueError(f"Invalid native public input: {self.path}")
        Decimal(self.mtime)
        return self

    @property
    def mtime_ns(self) -> int:
        return int(Decimal(self.mtime) * 1_000_000_000)


def input_signature(files: tuple[NativeInputFile, ...]) -> str:
    records = [file.model_dump(mode="json") for file in sorted(files, key=lambda file: file.path)]
    return hashlib.sha256(json.dumps(records, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
