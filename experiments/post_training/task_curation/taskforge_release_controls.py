# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Versioned private controls carried alongside a Taskforge release row."""

import hashlib
import json
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from shellbox.image import TaskResource
from taskcompendium.models import CONVERSATION_ANSWERS, AnswerType
from taskcompendium.pipeline.repair_records import SHA256

from experiments.post_training.task_curation.lowered_envelope import LOWERED_TASK_SPEC_COLUMN
from experiments.post_training.task_curation.prebuilt import TASK_SPEC_COLUMN

CONTROLS_COLUMN = "controls"
type NegativeOutcome = Literal["no_credit", "rejected"]


def supports_authored_replies(answer_type: AnswerType) -> bool:
    """Whether a released answer type can be checked with an authored reply alone."""
    return answer_type in CONVERSATION_ANSWERS and answer_type != AnswerType.NATIVE_ACTION


class ReleaseSubmission(BaseModel):
    """An authored final reply and workspace files, if any."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reply: str
    files: tuple[TaskResource, ...] = ()


class ReleaseControls(BaseModel):
    """One authored golden and negative, bound to the published task and runtime.

    The indices locate the original controls in the accepted workpiece. These
    submissions are private verifier inputs, not resources in the TaskSpec.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1]
    row_payload_sha256: SHA256
    workpiece_sha256: SHA256
    """Hash of the exact archive object: record, state snapshot, or workpiece."""
    golden_index: int = Field(ge=0, strict=True)
    negative_index: int = Field(ge=0, strict=True)
    golden: ReleaseSubmission
    negative: ReleaseSubmission
    negative_outcome: NegativeOutcome

    @model_validator(mode="after")
    def check_pair(self) -> "ReleaseControls":
        if self.golden_index == self.negative_index:
            raise ValueError("golden and negative must refer to different authored controls")
        if not (self.golden.reply or self.golden.files):
            raise ValueError("golden must contain a submission")
        return self


def released_task_payload(row: Mapping[str, Any]) -> tuple[str, str | None]:
    """Return the exact one-of task column and the optional separate runtime."""
    columns = [column for column in (TASK_SPEC_COLUMN, LOWERED_TASK_SPEC_COLUMN) if column in row]
    if len(columns) != 1:
        raise ValueError("authored controls require exactly one serialized task column")
    task_payload, runtime_payload = row[columns[0]], row.get("runtime")
    if not isinstance(task_payload, str) or (runtime_payload is not None and not isinstance(runtime_payload, str)):
        raise ValueError("authored controls require serialized task and runtime documents")
    return task_payload, runtime_payload


def row_payload_sha256(task_payload: str, runtime_payload: str | None = None) -> str:
    """Bind the exact serialized task column and any separately serialized runtime."""
    payload = json.dumps([task_payload, runtime_payload], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def encode_release_controls(
    *,
    task_payload: str,
    runtime_payload: str | None = None,
    workpiece_sha256: str,
    golden_index: int,
    negative_index: int,
    golden: ReleaseSubmission,
    negative: ReleaseSubmission,
    negative_outcome: NegativeOutcome,
) -> str:
    """Serialize a previously selected authored pair without changing the task payload."""
    return ReleaseControls(
        version=1,
        row_payload_sha256=row_payload_sha256(task_payload, runtime_payload),
        workpiece_sha256=workpiece_sha256,
        golden_index=golden_index,
        negative_index=negative_index,
        golden=golden,
        negative=negative,
        negative_outcome=negative_outcome,
    ).model_dump_json()


def decode_release_controls(payload: str, *, task_payload: str, runtime_payload: str | None = None) -> ReleaseControls:
    """Read a present controls field and reject controls bound to another row payload."""
    controls = ReleaseControls.model_validate_json(payload)
    if controls.row_payload_sha256 != row_payload_sha256(task_payload, runtime_payload):
        raise ValueError("authored controls do not match the released task and runtime")
    return controls
