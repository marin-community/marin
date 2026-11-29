# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Typed image-build provenance shared with the scratch evidence importer."""

from typing import Literal

from finestore.atlas.types import CodeIdentity, Record, Sha256
from pydantic import AwareDatetime, model_validator

from experiments.post_training.task_curation.atlas_recovery.metering import JobMetering


class RuntimeContext(Record):
    code_revision: str
    uv_lock_sha256: Sha256
    build_digest: str
    archive_sha256: Sha256
    archive_bytes: int
    file_count: int


class ImageBuildSpec(Record):
    contract_version: Literal[1]
    code: CodeIdentity
    context: RuntimeContext
    context_uri: str
    context_version: str
    receipt_uri: str
    repository: Literal["marin-community/rollout-images"]
    deadline: AwareDatetime

    @model_validator(mode="after")
    def check_sources(self) -> "ImageBuildSpec":
        if not self.code.clean or self.context.code_revision != self.code.revision:
            raise ValueError("the build context and reviewed code identity must agree")
        prefix = "s3://marin-us-east-02a/atlas-db-recovery/"
        if not self.context_uri.startswith(prefix) or not self.receipt_uri.startswith(prefix):
            raise ValueError("build artifacts must stay in the dedicated regional prefix")
        return self


class RuntimePublished(Record):
    contract_version: Literal[1]
    code: CodeIdentity
    context: RuntimeContext
    image: str
    build_job_id: str
    push_job_id: str
    seconds_to_built: float
    seconds_total: float
    build_metering: JobMetering
    push_metering: JobMetering
    root_metering: JobMetering
