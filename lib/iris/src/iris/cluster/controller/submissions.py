# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Durable admission receipts, independent of job-history retention."""

import json
import uuid
from dataclasses import dataclass

from connectrpc.code import Code
from connectrpc.errors import ConnectError
from rigging.server_auth import ANONYMOUS_ADMIN, get_verified_identity
from rigging.timing import Timestamp
from sqlalchemy import insert, select

from iris.cluster.controller.db import Tx
from iris.cluster.controller.schema import submission_receipts_table
from iris.cluster.submission import SubmissionIdentity, request_sha256
from iris.cluster.types import JobName
from iris.rpc import controller_pb2, job_pb2


def prepare_submission(request: controller_pb2.Controller.LaunchJobRequest) -> SubmissionIdentity:
    """Hash the submitted spec before admission resolves runtime defaults."""
    try:
        request_id = uuid.UUID(request.submission_id).hex
    except ValueError as exc:
        raise ConnectError(Code.INVALID_ARGUMENT, "submission_id must be a UUID") from exc
    if request.existing_job_policy != job_pb2.EXISTING_JOB_POLICY_ERROR:
        raise ConnectError(Code.INVALID_ARGUMENT, "SubmitJob requires existing_job_policy ERROR")
    identity = get_verified_identity() or ANONYMOUS_ADMIN
    # Permission changes do not create a new principal. Native jobs are separate
    # callers, while their retries/restarts keep the same job-scoped identity.
    scope = ["principal", identity.user_id, identity.job_id]
    if request.HasField("federation"):
        if not request.federation.submission_scope:
            raise ConnectError(Code.INVALID_ARGUMENT, "Durable handoff requires the original caller scope")
        scope = ["peer", identity.user_id, request.federation.submitting_user, request.federation.submission_scope]
    try:
        digest = request_sha256(request)
    except ValueError as exc:
        raise ConnectError(Code.INVALID_ARGUMENT, str(exc)) from exc
    return SubmissionIdentity(
        caller_scope=json.dumps(scope, separators=(",", ":")),
        request_id=request_id,
        request_sha256=digest,
    )


def receipt_proto(receipt: "SubmissionReceipt") -> controller_pb2.Controller.SubmissionReceipt:
    return controller_pb2.Controller.SubmissionReceipt(
        request_id=receipt.request_id,
        request_sha256=receipt.request_sha256,
        admission_id=receipt.admission_id,
        job_id=receipt.job_id,
        submitted_at_ms=receipt.submitted_at_ms,
    )


@dataclass(frozen=True)
class SubmissionReceipt:
    request_id: str
    request_sha256: str
    admission_id: str
    job_id: str
    submitted_at_ms: int


def find_receipt(tx: Tx, submission: SubmissionIdentity) -> SubmissionReceipt | None:
    """Return the original receipt, rejecting reuse for a different request."""
    row = tx.execute(
        select(submission_receipts_table).where(
            submission_receipts_table.c.caller_scope == submission.caller_scope,
            submission_receipts_table.c.request_id == submission.request_id,
        )
    ).first()
    if row is None:
        return None
    if row.request_sha256 != submission.request_sha256:
        raise ConnectError(Code.ALREADY_EXISTS, "Submission identity was already used for a different request")
    return SubmissionReceipt(
        request_id=row.request_id,
        request_sha256=row.request_sha256,
        admission_id=row.admission_id,
        job_id=row.job_id,
        submitted_at_ms=row.submitted_at_ms,
    )


def record_receipt(
    tx: Tx, submission: SubmissionIdentity, job_id: JobName, submitted_at: Timestamp
) -> SubmissionReceipt:
    """Insert a receipt inside the transaction that admits its job.

    Receipts never expire when job history is pruned. They contain only
    identities and digests, without the submitted payload.
    """
    receipt = SubmissionReceipt(
        request_id=submission.request_id,
        request_sha256=submission.request_sha256,
        admission_id=uuid.uuid4().hex,
        job_id=job_id.to_wire(),
        submitted_at_ms=submitted_at.epoch_ms(),
    )
    tx.execute(
        insert(submission_receipts_table).values(
            caller_scope=submission.caller_scope,
            request_id=receipt.request_id,
            request_sha256=receipt.request_sha256,
            admission_id=receipt.admission_id,
            job_id=receipt.job_id,
            submitted_at_ms=receipt.submitted_at_ms,
        )
    )
    return receipt


def replay_response(tx: Tx, submission: SubmissionIdentity | None) -> controller_pb2.Controller.LaunchJobResponse | None:
    """Return a launch response for a matching receipt, or None if there is no receipt."""
    if submission is None:
        return None
    receipt = find_receipt(tx, submission)
    if receipt is None:
        return None
    return controller_pb2.Controller.LaunchJobResponse(job_id=receipt.job_id)
