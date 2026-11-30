# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Versioned values shared by Atlas database commands and their callers."""

from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
OpaqueActor = Annotated[str, Field(pattern=r".*\S.*")]


class Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Workflow(StrEnum):
    INGEST = "ingest"
    REPAIR = "repair"
    DRIFT = "drift"
    BUILD = "build"
    QC = "qc"
    DIFFICULTY = "difficulty"


class AdmissionState(StrEnum):
    """Admission states; catalog display labels remain SourceStatus values."""

    UNKNOWN = "Unknown"
    PENDING = "Pending"
    ADMITTED = "Admitted"
    EXCLUDED = "Excluded"


class DefinitionKind(StrEnum):
    CONVERTER = "converter"
    GRADER = "grader"
    ENVIRONMENT = "environment_image"
    REVIEWER = "reviewer"
    SOLVER = "solver"
    JUDGE = "judge"
    POLICY = "policy"
    TAXONOMY = "taxonomy"
    CONFIG = "config"
    BACKEND = "backend_profile"
    OUTPUT_CONTRACT = "output_contract"
    PROTOCOL = "protocol"
    RUBRIC = "rubric"
    SAMPLING = "sampling"


class MeasurementKind(StrEnum):
    CENSUS = "census"
    DEDUP = "dedup"
    OVERLAP = "overlap"
    ORACLE = "oracle_control"
    CONTAMINATION = "contamination"
    QC = "qc"
    DIFFICULTY = "difficulty"
    CURRICULUM = "curriculum"
    BACKEND = "backend_qualification"
    DRIFT = "drift_check"


class Outcome(StrEnum):
    MEASURED = "measured"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"
    INFRA = "infra"


class ErrorClass(StrEnum):
    DATA = "data"
    POLICY = "policy"
    INFRA = "infra"
    INTEGRATION = "integration"


class DispatchFence(Record):
    request_id: UUID
    claim_epoch: int = Field(ge=1)
    incarnation_id: UUID


class CommandContext(Record):
    contract_version: Literal[2]
    request_id: UUID
    actor: OpaqueActor
    policy_id: UUID
    policy_sha256: Sha256
    dispatch_fence: DispatchFence | None


class Lease(Record):
    work_item_id: UUID
    revision: int = Field(ge=1)
    fencing_token: int = Field(ge=1)
    owner: OpaqueActor
    expires_at: AwareDatetime


class ExpectedHead(Record):
    aggregate_id: UUID
    revision: int = Field(ge=0)


class CodeIdentity(Record):
    revision: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    tree_sha256: Sha256
    clean: bool


class VerifiedObject(Record):
    """An uploader's attestation; handlers independently verify its authority."""

    artifact_id: UUID
    uri: str = Field(min_length=1)
    region: str = Field(min_length=1)
    object_version: str
    sha256: Sha256
    bytes: int = Field(ge=0)
    rows: int | None = Field(default=None, ge=0)
    output_contract_id: UUID
    verified_at: AwareDatetime


class CommandReceipt(Record):
    request_id: UUID
    request_sha256: Sha256
    event_ids: tuple[UUID, ...]
    recorded_at: AwareDatetime
