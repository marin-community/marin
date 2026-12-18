# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Policy declarations validate against the model and benchmark catalogs."""

from dataclasses import replace

import pytest

from experiments.evaluation.curated import load_evaluations
from experiments.evaluation.policy.plan import select_evaluations
from experiments.evaluation.policy.schema import Policy, validate_policy
from experiments.evaluation.policy.tests.support import EVALUATIONS, POLICY, with_run_overrides
from experiments.evaluation.policy.versions import POLICIES


@pytest.mark.parametrize("policy", list(POLICIES.values()), ids=lambda policy: policy.version)
def test_registered_policies_validate_against_catalogs_and_baselines(policy: Policy):
    validate_policy(policy)
    for name in policy.baselines:
        model = policy.baseline(name)
        selected = select_evaluations(policy, model, baseline=True)
        assert selected.evaluations


def test_load_evaluations_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "evaluations.yaml"
    path.write_text("evaluations:\n  aime24:\n    benchmark: aime24\n  aime24:\n    benchmark: math500\n")
    with pytest.raises(ValueError, match="aime24"):
        load_evaluations(path)


@pytest.mark.parametrize(
    ("name", "updates"),
    [
        pytest.param("financebench", {"judge": None}, id="missing-required-judge"),
        pytest.param(
            "aime24",
            {
                "judge": EVALUATIONS["financebench"].run.judge,
                "judge_endpoint": EVALUATIONS["financebench"].run.judge_endpoint,
                "judge_api_key": EVALUATIONS["financebench"].run.judge_api_key,
            },
            id="unexpected-judge",
        ),
    ],
)
def test_validate_policy_rejects_mismatched_judge_configuration(name, updates):
    target = EVALUATIONS[name]
    changed = with_run_overrides(target, **updates)
    policy = replace(POLICY, evaluations=tuple(changed if e is target else e for e in POLICY.evaluations))
    with pytest.raises(ValueError, match=name):
        validate_policy(policy)
