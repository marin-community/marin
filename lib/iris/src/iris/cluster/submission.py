# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submission identity shared by admission and federation persistence."""

import hashlib
import uuid
from dataclasses import dataclass

from iris.cluster.bundle import content_id
from iris.cluster.types import JobName
from iris.rpc import controller_pb2


@dataclass(frozen=True)
class SubmissionIdentity:
    caller_scope: str
    request_id: str
    request_sha256: str


def request_sha256(request: controller_pb2.Controller.LaunchJobRequest) -> str:
    """Hash a spec, normalizing content references and excluding hop freshness."""
    canonical = controller_pb2.Controller.LaunchJobRequest()
    canonical.CopyFrom(request)
    canonical.ClearField("submission_id")
    canonical.ClearField("client_revision_date")
    if canonical.bundle_blob:
        canonical.bundle_id = content_id(canonical.bundle_blob)
        canonical.ClearField("bundle_blob")
    overlap = canonical.entrypoint.workdir_files.keys() & canonical.entrypoint.workdir_file_refs.keys()
    if overlap:
        raise ValueError("Workdir paths cannot contain both inline bytes and a reference")
    for name, data in canonical.entrypoint.workdir_files.items():
        canonical.entrypoint.workdir_file_refs[name] = content_id(data)
    canonical.entrypoint.ClearField("workdir_files")
    return hashlib.sha256(canonical.SerializeToString(deterministic=True)).hexdigest()


def validate_receipt(
    request: controller_pb2.Controller.LaunchJobRequest,
    receipt: controller_pb2.Controller.SubmissionReceipt,
) -> None:
    """Validate receipt identities, treating the server digest as opaque."""
    if receipt.request_id != uuid.UUID(request.submission_id).hex or not receipt.request_sha256:
        raise ValueError("Submission receipt does not match the request")
    uuid.UUID(receipt.admission_id)
    if JobName.from_wire(receipt.job_id) != JobName.from_wire(request.name) or receipt.submitted_at_ms <= 0:
        raise ValueError("Submission receipt is missing its admitted job identity")
