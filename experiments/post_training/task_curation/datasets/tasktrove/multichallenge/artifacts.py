# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The S3 roots the MultiChallenge classification, release and QC artifacts live under."""

RNO2A_ARTIFACT_ROOT = "s3://marin-rno2a/marin/users/benfeuer/atlas-repair-multichallenge/20261227-v1"
"""The ``cw-rno2a`` root the classification artifact, the release receipt and the QC receipt are written under."""

EAST_08A_EVIDENCE_ROOT = "s3://marin-us-east-08a/marin/users/benfeuer/atlas-repair-multichallenge/20261227-v1"
"""The ``us-east-08a`` root the Atlas reads the published QC evidence and classification copy from."""
