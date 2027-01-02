# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reusable judge contracts, grouped by the kind of question the judge answers.

Each module holds one contract's prompts, verdict table and deterministic gates as a builder that
returns a :class:`verifyit.spec.JudgeSpec`. The judge runtime stays in
:mod:`verifyit.modes.grade_judge`; a builder only decides what the judge is shown and how its
verdict scores.
"""

JUDGE_REQUEST_TIMEOUT = 120.0
