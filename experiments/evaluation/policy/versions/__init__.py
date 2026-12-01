# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Eval policies by version."""

from collections.abc import Mapping

from experiments.evaluation.policy.schema import Policy
from experiments.evaluation.policy.versions.marin_2026_11_20_trial.policy import POLICY as MARIN_2026_11_20_TRIAL
from experiments.evaluation.policy.versions.marin_2026_11_30.policy import POLICY as MARIN_2026_11_30
from experiments.evaluation.policy.versions.marin_2026_11_30_mini.policy import POLICY as MARIN_2026_11_30_MINI

POLICIES: Mapping[str, Policy] = {
    policy.version: policy for policy in (MARIN_2026_11_20_TRIAL, MARIN_2026_11_30, MARIN_2026_11_30_MINI)
}
