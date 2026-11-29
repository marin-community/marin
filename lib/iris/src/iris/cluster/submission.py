# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submission identity shared by admission and federation persistence."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SubmissionIdentity:
    caller_scope: str
    request_id: str
    request_sha256: str
