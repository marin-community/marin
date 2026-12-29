# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Behavior checks for factorization reuse in the joint-floor diagnostic."""

import numpy as np

from experiments.domain_phase_mix.exploratory.two_phase_many import run_parallel_retention_joint_floor_20261028 as joint


def test_cached_qr_preserves_native_fit_with_coupled_and_rank_deficient_columns():
    rng = np.random.default_rng(127)
    benefit = rng.uniform(0, 1, (2, 60, 2))
    harm = rng.uniform(0, 0.05, (60, 2))
    for tied in (False, True):
        features = benefit.copy()
        if tied:
            features[1] = features[0]
        matrix = joint.model.design_matrix(features, harm)
        response = 0.4 + np.exp(0.3 + matrix @ np.array([0.7, 0.4, 0.2, 0.8, 0.1, 0.3]))
        penalty = joint.model.amplitude_penalty(2, 2)
        for ridge in joint.model.mariner.RIDGE_GRID:
            system = joint.fixed_system(matrix, response, ridge, penalty)
            for floor in (-2.0, 0.4, float(response.min())):
                cached = joint.fit_fixed_system(system, floor)
                direct = joint.model.fit_head(matrix, response, ridge, penalty, 2.5, floor)
                np.testing.assert_allclose(
                    joint.model.predict_unclipped(cached, matrix),
                    joint.model.predict_unclipped(direct, matrix),
                    atol=2e-11,
                    rtol=2e-11,
                )


def test_common_floor_search_is_unchanged_by_factorization_reuse():
    rng = np.random.default_rng(43)
    matrix = rng.uniform(-0.5, 0, (47, 4))
    response = 0.2 + np.exp(0.4 + matrix @ np.array([0.5, 1.2, 0.2, 0.7]))
    labels = np.arange(len(response)) % 3
    splits = tuple((np.flatnonzero(labels != k), np.flatnonzero(labels == k)) for k in range(3))
    penalty = np.eye(4)
    cached = joint.floor_search(matrix, response, 0.0, penalty, splits)
    module = joint.fixed.private_floor_search()

    def conditional(x, y, ridge, floor):
        return joint.fixed.ConditionalHead(joint.model.fit_head(x, y, ridge, penalty, 2.5, floor))

    module.fixed_floor_head = conditional
    direct = module.search_floor_cv(matrix, response, 0.0, splits)
    np.testing.assert_allclose(cached.floor, direct.floor, atol=2e-8, rtol=0)
    assert abs(cached.inner_rmse - direct.inner_rmse) < 2e-9
