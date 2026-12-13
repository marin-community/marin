# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from shellbox.machine import Backend
from taskcompendium.grading_result import Outcome

from experiments.post_training.task_curation.swesmith_migration import Replay, Verdict, verdict
from experiments.post_training.task_curation.swesmith_shellsim import Control


def test_controls_reject_shared_false_positives_and_incomplete_runs() -> None:
    results = [
        Replay(
            backend=backend,
            control=control,
            status=Outcome.GRADED,
            reward=reward,
            elapsed=1,
            error=None,
            edit_sha256="a" * 64,
        )
        for backend in (Backend.DOCKER, Backend.SHELLSIM)
        for control, reward in ((Control.EMPTY, 0), (Control.ORACLE, 1), (Control.INCORRECT, 0))
    ]
    assert verdict(results) == Verdict.MATCH
    assert verdict(results[:-1]) == Verdict.INFRA

    wrongly_accepted = results[-1].model_copy(update={"reward": 1})
    assert verdict([*results[:-1], wrongly_accepted]) == Verdict.DISAGREE
    both_wrong = [r.model_copy(update={"reward": 1}) if r.control == Control.INCORRECT else r for r in results]
    assert verdict(both_wrong) == Verdict.BAD_REFERENCE

    failed = results[-1].model_copy(update={"status": Outcome.INFRA_ERROR})
    assert verdict([*results[:-1], failed]) == Verdict.INFRA
