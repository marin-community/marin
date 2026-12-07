# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Separate immutable image production from compatible harness consumption."""

from finestore.atlas.types import Record, Sha256
from pydantic import Field, model_validator

PREFIX = "/benfeuer/atlas-db-recovery-dba5aaeb0d-r1"
RUNTIME_PYTHON = "/opt/atlas/.venv/bin/python"


class RuntimeContext(Record):
    code_revision: str
    uv_lock_sha256: Sha256
    build_digest: str
    archive_sha256: Sha256
    archive_bytes: int
    file_count: int


class RuntimeEquivalence(Record):
    producer_context: RuntimeContext
    consumer_context: RuntimeContext
    producer_normalized_sha256: Sha256
    consumer_normalized_sha256: Sha256
    file_count: int = Field(gt=0)

    @model_validator(mode="after")
    def check_equivalence(self) -> "RuntimeEquivalence":
        if (
            self.producer_normalized_sha256 != self.consumer_normalized_sha256
            or self.producer_context.file_count != self.file_count
            or self.consumer_context.file_count != self.file_count
            or self.producer_context.uv_lock_sha256 != self.consumer_context.uv_lock_sha256
        ):
            raise ValueError("runtime package contexts must match after only the code-revision label normalization")
        return self
