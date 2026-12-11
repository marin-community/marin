# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regression and behavior-sign metrics for the distilled rubric reward."""

import numpy as np

from experiments.datakit.cluster.quality.fast_transformer.metrics import spearman_rho


def regression_metrics(predictions: np.ndarray, targets: np.ndarray) -> dict:
    """Report scalar error, zero-threshold sign accuracy and tie-aware correlations."""
    predictions = np.asarray(predictions, dtype=np.float64).reshape(-1)
    targets = np.asarray(targets, dtype=np.float64).reshape(-1)
    assert predictions.shape == targets.shape and np.isfinite(predictions).all() and np.isfinite(targets).all()
    if not len(targets):
        return {"n": 0, "mse": None, "sign_accuracy": None, "pearson": None, "spearman": None}
    varying = np.ptp(predictions) > 0 and np.ptp(targets) > 0
    return {
        "n": len(targets),
        "mse": float(np.mean((predictions - targets) ** 2)),
        "sign_accuracy": float(np.mean((predictions < 0) == (targets < 0))),
        "pearson": float(np.corrcoef(predictions, targets)[0, 1]) if varying else None,
        "spearman": spearman_rho(predictions.tolist(), targets.tolist()) if varying else None,
    }
