# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The shared-source contract's known residual risk, recorded on repaired sources.

Coordinator ruling 2026-11-28 (SharedIntegrityContract v2 support): the
protected root's writes are refused by the image (the backend stage's
in-sandbox probe gates that), while test-path tampering is detection-enforced
at grading — a tampering agent scores 0 through the grader's own integrity
checks rather than being filesystem-blocked. Every repaired shared-source
population lists this on its declaration notes and cites the tamper-agent QA
receipts measured on the pinned source images.
"""

TEST_PATH_DETECTION_GAP = (
    "Shared-source contract: test-path writes are detected at grading (reward 0), not "
    "filesystem-blocked. Tamper-agent QA on the pinned source images scored 0 for every "
    "tampering trial (scale-lego-protected-qa report v15: "
    "s3://marin-us-east-02a/marin/rl-data/atlas/shared-grader-adapters/2026.11.15.1/"
    "scale-lego-protected-qa-report-v15.json, evidence "
    "s3://marin-us-east-02a/marin/rl-data/atlas/shared-grader-adapters/2026.11.15.1/"
    "scale-lego-protected-qa-v15-daytona/evidence.tar.gz)."
)
