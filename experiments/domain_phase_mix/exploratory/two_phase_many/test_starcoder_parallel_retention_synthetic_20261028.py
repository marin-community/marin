# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Regression checks for profile provenance and the amplitude-relaxation ablation."""

import numpy as np
import pytest

from experiments.domain_phase_mix.exploratory.two_phase_many import (
    run_starcoder_parallel_retention_synthetic_20261028 as run,
)


def test_zero_plus_and_positive_two_preserve_the_same_single_mode_controls():
    candidates = tuple(run.model.Candidate(str(i), modes, {}, np.zeros((3, 2))) for i, modes in enumerate(run.MODES))
    profile = [{"candidate_index": i} for i in range(len(candidates))]
    single = {r["candidate_index"] for r in run.family_profile(candidates, profile, "one")}
    protected = {r["candidate_index"] for r in run.family_profile(candidates, profile, "zero_plus")}
    positive = {r["candidate_index"] for r in run.family_profile(candidates, profile, "positive_two")}
    assert protected & positive == single
    assert protected | positive == set(range(len(candidates)))
    assert len(protected - single) == 6 and len(positive - single) == 15


def test_stale_winner_score_cannot_silently_select_a_model():
    generator = np.random.default_rng(20261031)
    matrix = generator.normal(size=(45, 4))
    response = 0.3 + np.exp(0.1 + matrix @ np.array([0.2, 0.1, 0.1, 0.2]))
    splits = tuple(run.model.temporal.inner_splits(np.arange(45) % 3))
    candidates = (run.model.Candidate("native", (0.0,), {}, matrix),)
    predicted = run.model.inner_prediction(matrix, response, splits, 0.1, np.eye(4), 2.5)
    value = run.model.response_rmse(predicted, response)
    profile = [{"candidate_index": 0, "ridge_index": 0, "ridge": 0.1, "rmse": value}]
    assert run.winner_profile_error(candidates, profile, response, splits, None) < 1e-12
    profile[0]["rmse"] = value + 0.01
    with pytest.raises(ValueError, match="does not reproduce"):
        run.winner_profile_error(candidates, profile, response, splits, None)


def test_nonfinite_predictions_are_failed_scores_without_response_clipping():
    head = run.model.mariner.Head(1.0, np.array([1.0]), 0.5)
    prediction = run.model.predict_unclipped(head, np.array([[1000.0], [-1000.0]]))
    assert np.isinf(prediction[0]) and prediction[1] == 0.5
    assert np.isinf(run.model.response_rmse(prediction, np.array([1.0, 1.0])))
