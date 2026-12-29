# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Behavior checks for exact native nesting and the coupled amplitude penalty."""

import numpy as np

from experiments.domain_phase_mix.exploratory.two_phase_many import tpp40_parallel_retention_20261028 as model


def test_one_mode_head_matches_native_for_every_registered_ridge():
    generator = np.random.default_rng(20261028)
    exposures = generator.lognormal(size=(70, 2))
    matrix = model.mariner.design_matrix(exposures, {"rate": 0.5, "power": 0.7, "threshold": 2.0})
    observed = 0.6 + np.exp(0.2 + matrix @ np.array([0.7, 1.1, 0.08, 0.12]))
    observed += generator.normal(0, 0.002, len(observed))
    for ridge in model.mariner.RIDGE_GRID:
        native = model.mariner.fit_head(matrix, observed, ridge, model.mariner.FloorSpec(float("nan"), 0, 2.5))
        fitted = model.fit_head(matrix, observed, ridge, model.amplitude_penalty(2, 1), 2.5)
        np.testing.assert_allclose(fitted.coefficients, native.coefficients, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(fitted.predict(matrix), native.predict(matrix), rtol=1e-12, atol=1e-12)


def test_tied_two_mode_fit_has_native_predictions_and_native_ridge_cost():
    generator = np.random.default_rng(20261028)
    exposures = generator.lognormal(size=(70, 2))
    native = model.mariner.design_matrix(exposures, {"rate": 0.5, "power": 0.7, "threshold": 2.0})
    repeated = np.column_stack((native[:, :2], native[:, :2], native[:, 2:]))
    observed = 0.6 + np.exp(0.2 + native @ np.array([0.7, 1.1, 0.08, 0.12]))
    for ridge in model.mariner.RIDGE_GRID:
        reference = model.fit_head(native, observed, ridge, np.eye(4), 2.5)
        fitted = model.fit_head(repeated, observed, ridge, model.amplitude_penalty(2, 2), 2.5)
        collapsed = model.amplitude_penalty(2, 2) @ fitted.coefficients
        np.testing.assert_allclose(fitted.predict(repeated), reference.predict(native), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(collapsed, reference.coefficients, rtol=1e-8, atol=1e-10)


def test_known_floor_recovers_parallel_head_on_unseen_features():
    generator = np.random.default_rng(20261029)
    benefits = generator.uniform(0, 1, (2, 100, 2))
    harm = generator.uniform(0, 0.2, (100, 2))
    matrix = model.design_matrix(benefits, harm)
    coefficients = np.array([0.4, 0.1, 0.3, 0.7, 0.2, 0.3])
    observed = 0.3 + np.exp(0.5 + matrix @ coefficients)
    fitted = model.fit_head(matrix[:60], observed[:60], 0, model.amplitude_penalty(2, 2), 2.5, 0.3)
    np.testing.assert_allclose(model.predict_unclipped(fitted, matrix[60:]), observed[60:], rtol=1e-11, atol=1e-11)


def test_inner_predictions_use_only_each_training_fold_for_floor():
    generator = np.random.default_rng(20261030)
    matrix = generator.normal(size=(60, 4))
    observed = 1 + np.exp(matrix @ np.array([0.1, 0.2, 0.1, 0.2]))
    split = tuple((np.flatnonzero(np.arange(60) % 3 != k), np.flatnonzero(np.arange(60) % 3 == k)) for k in range(3))
    original = model.inner_prediction(matrix, observed, split, 0.1, np.eye(4), 2.5)
    changed = observed.copy()
    changed[split[0][1]] += 1
    perturbed = model.inner_prediction(matrix, changed, split, 0.1, np.eye(4), 2.5)
    np.testing.assert_array_equal(original[split[0][1]], perturbed[split[0][1]])
