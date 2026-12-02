# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Idempotent attempt writes: one attempt identity carries one row of evidence."""

from dataclasses import replace

import pytest

from experiments.post_training.task_curation.difficulty import ledger_worker
from experiments.post_training.task_curation.difficulty.ledger_worker import journal_attempt
from experiments.post_training.task_curation.difficulty.state import Outcome, Solver
from experiments.post_training.task_curation.tests.test_difficulty_reconciler import row


@pytest.fixture(autouse=True)
def fresh_journal():
    saved = dict(ledger_worker._ATTEMPT_JOURNAL)
    ledger_worker._ATTEMPT_JOURNAL.clear()
    yield
    ledger_worker._ATTEMPT_JOURNAL.clear()
    ledger_worker._ATTEMPT_JOURNAL.update(saved)


def test_identical_replay_is_an_idempotent_no_op():
    journal_attempt("ledger", row("attempt-1"))
    journal_attempt("ledger", row("attempt-1"))
    assert len(ledger_worker._ATTEMPT_JOURNAL) == 1


def test_one_attempt_identity_cannot_carry_two_rewards():
    journal_attempt("ledger", row("attempt-1"))
    conflicting = replace(row("attempt-1"), reward=0.25)
    with pytest.raises(ValueError, match="different evidence"):
        journal_attempt("ledger", conflicting)


def test_distinct_attempt_ids_may_carry_different_rewards():
    # Stochastic rollouts at attempts_per_task > 1 legitimately produce distinct
    # rewards across distinct attempt identities for the same task.
    journal_attempt("ledger", row("attempt-1"))
    journal_attempt("ledger", replace(row("attempt-2"), reward=0.0))
    journal_attempt("ledger", row("attempt-3", outcome=Outcome.UNSCORED))
    assert len(ledger_worker._ATTEMPT_JOURNAL) == 3


def test_journals_are_scoped_per_ledger():
    journal_attempt("ledger-a", row("attempt-1"))
    # The same attempt identity in a different ledger is a different write stream.
    journal_attempt("ledger-b", replace(row("attempt-1"), reward=0.25))
    assert len(ledger_worker._ATTEMPT_JOURNAL) == 2


def test_journal_preserves_solver_and_attempt_identity():
    scored = row("attempt-1")
    journal_attempt("ledger", scored)
    assert ledger_worker._ATTEMPT_JOURNAL[("ledger", "attempt-1")].solver == Solver.SMALL
