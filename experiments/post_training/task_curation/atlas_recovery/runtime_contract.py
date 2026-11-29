# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Typed image-build provenance shared with the scratch evidence importer."""

from typing import Literal

from finestore.atlas.types import CodeIdentity, Record
from pydantic import AwareDatetime, model_validator

from experiments.post_training.task_curation.atlas_recovery.history import RecoveryHistory
from experiments.post_training.task_curation.atlas_recovery.manifest import (
    CPU_BUDGET_MILLISECONDS,
    PRIOR_BUILD_ATTEMPT_UID,
    PRIOR_BUILD_ROOT,
    build_and_recovery_cpu_milliseconds,
)
from experiments.post_training.task_curation.atlas_recovery.metering import CompletedBuild, JobMetering, PriorBuildWindow
from experiments.post_training.task_curation.atlas_recovery.runtime_identity import RuntimeContext


class ImageBuildSpec(Record):
    contract_version: Literal[4]
    code: CodeIdentity
    context: RuntimeContext
    context_uri: str
    context_version: str
    receipt_uri: str
    repository: Literal["marin-community/rollout-images"]
    deadline: AwareDatetime
    prior_build: PriorBuildWindow
    completed_build: CompletedBuild
    history: RecoveryHistory

    @model_validator(mode="after")
    def check_sources(self) -> "ImageBuildSpec":
        if not self.code.clean or self.context.code_revision != self.code.revision:
            raise ValueError("the build context and reviewed code identity must agree")
        if (
            self.prior_build.job_name != PRIOR_BUILD_ROOT
            or self.prior_build.attempt_uid != PRIOR_BUILD_ATTEMPT_UID
            or self.prior_build.cpu_millicores != 1000
        ):
            raise ValueError("the prior bound does not identify the approved failed build attempt")
        if (
            build_and_recovery_cpu_milliseconds(self.prior_build, self.completed_build, self.history)
            > CPU_BUDGET_MILLISECONDS
        ):
            raise ValueError("prior native allocation bounds and this build exceed the CPU-hour cap")
        prefix = "s3://marin-us-east-02a/atlas-db-recovery/"
        if not self.context_uri.startswith(prefix) or not self.receipt_uri.startswith(prefix):
            raise ValueError("build artifacts must stay in the dedicated regional prefix")
        return self


class RuntimePublished(Record):
    contract_version: Literal[4]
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
    prior_build: PriorBuildWindow
    completed_build: CompletedBuild
    history: RecoveryHistory
