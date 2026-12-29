# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Check the private floor-search adapter and its unclipped prediction interface."""

import numpy as np

from experiments.domain_phase_mix.exploratory.two_phase_many import diagnose_parallel_retention_floor_20261028 as run
from experiments.domain_phase_mix.exploratory.two_phase_many import round6_floor_cv_20260921 as original


def test_private_floor_search_keeps_the_frozen_public_solver_unchanged():
    public = original.fixed_floor_head
    private = run.private_floor_search()
    private.fixed_floor_head = lambda *args: None
    assert original.fixed_floor_head is public
    assert private.FLOOR_BOUNDS == original.FLOOR_BOUNDS
    assert private.FLOOR_GRID == original.FLOOR_GRID
    run.private_floor_search.cache_clear()


def test_adapter_preserves_unclipped_predictions_and_native_duplicate_cost():
    generator = np.random.default_rng(20261101)
    benefit = generator.uniform(0, 1, (1, 60, 2))
    harm = generator.uniform(0, 0.2, (60, 2))
    native = run.model.design_matrix(benefit, harm)
    duplicate = run.model.design_matrix(np.concatenate((benefit, benefit)), harm)
    response = 0.6 + np.exp(0.3 + native @ np.array([0.3, 0.7, 0.1, 0.2]))
    single = run.model.fit_head(native, response, 0.1, run.model.amplitude_penalty(2, 1), 2.5, 0.6)
    double = run.model.fit_head(duplicate, response, 0.1, run.model.amplitude_penalty(2, 2), 2.5, 0.6)
    wrapped = run.ConditionalHead(double)
    np.testing.assert_allclose(
        wrapped.predict(duplicate, np.empty((60, 0))), single.predict(native), rtol=1e-11, atol=1e-11
    )
    overflow = run.ConditionalHead(run.model.mariner.Head(1000, np.zeros(6), 0.6))
    assert np.isinf(overflow.predict(duplicate, np.empty((60, 0)))).all()
