# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Durable admission receipts, independent of job-history retention."""

import uuid
from dataclasses import dataclass

from connectrpc.code import Code
from connectrpc.errors import ConnectError
from rigging.timing import Timestamp
from sqlalchemy import insert, select

from iris.cluster.controller.db import Tx
from iris.cluster.controller.schema import submission_receipts_table
from iris.cluster.submission import SubmissionIdentity
from iris.cluster.types import JobName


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

    Receipts have no job foreign key and no expiry. Pruning a job must never
    make its submission identity reusable. They contain no request payload.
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
