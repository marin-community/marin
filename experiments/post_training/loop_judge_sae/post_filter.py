# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Post-filter: turn SAE features (or raw residuals) into a false-flag filter.

Labels enter ONLY here (coordinator plan): the judge's DEV flags on passing
traces are false-flag candidates; on reference-positive traces they are true
positives. The filter is fit on the OPT split only, kept SMALL (L1 logistic
on SAE activations; a linear probe on the same activations is the baseline
the SAE must beat), and evaluated on VAL under the §12.14 bar:
recall >= 0.30, precision >= 0.90, pass false-flag <= 0.03.

Inputs are lane artifacts (not in the repo): the judge's DEV rows (jsonl),
the layer_<n>.npz residuals, the trained SAE npz, and the OPT/VAL split.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def fit_l1_logistic(x: np.ndarray, y: np.ndarray, l1: float, steps: int = 4000,
                    lr: float = 0.05) -> tuple[np.ndarray, float]:
    """Plain proximal-gradient logistic regression with L1 penalty.

    Returns (weights, bias). n is small (~tens), so full-batch is fine.
    """
    w = np.zeros(x.shape[1], dtype=np.float32)
    b = 0.0
    for _ in range(steps):
        p = sigmoid(x @ w + b)
        g_w = x.T @ (p - y) / len(y)
        g_b = float(np.mean(p - y))
        w -= lr * g_w
        b -= lr * g_b
        # soft-threshold (prox of L1)
        w = np.sign(w) * np.maximum(np.abs(w) - lr * l1, 0.0)
    return w, b


def top_features(w: np.ndarray, k: int = 10) -> list[tuple[int, float]]:
    """(latent index, weight) for the largest-|w| entries."""
    order = np.argsort(-np.abs(w))[:k]
    return [(int(i), float(w[i])) for i in order]


def evaluate(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict:
    """§12.14-style metrics for the post-filtered flags."""
    y_pred = y_score >= threshold
    tp = int((y_pred & (y_true == 1)).sum())
    fp = int((y_pred & (y_true == 0)).sum())
    fn = int((~y_pred & (y_true == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
            "threshold": threshold}


def main():
    parser = argparse.ArgumentParser(description="SAE post-filter fit (OPT) and eval (VAL)")
    parser.add_argument("--activations", type=Path, required=True,
                        help="per-row activations npz: acts [n], trace_idx, row keys")
    parser.add_argument("--labels", type=Path, required=True,
                        help="JSONL: {uid, split(OPT/VAL), is_false_flag} judge-flag rows")
    parser.add_argument("--l1", type=float, default=0.01)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    acts = np.load(args.activations)
    x = acts["acts"].astype(np.float32)
    labels = [json.loads(line) for line in args.labels.read_text().splitlines()]
    y = np.asarray([1 if r["is_false_flag"] else 0 for r in labels], dtype=np.float32)
    split = np.asarray([r["split"] for r in labels])
    opt = split == "OPT"
    val = split == "VAL"

    w, b = fit_l1_logistic(x[opt], y[opt], l1=args.l1)
    val_score = sigmoid(x[val] @ w + b)
    # threshold swept on OPT only (the operating point is chosen without VAL)
    opt_score = sigmoid(x[opt] @ w + b)
    best = None
    for t in np.linspace(0.1, 0.9, 17):
        m = evaluate(y[opt], opt_score, float(t))
        # operating point: maximize OPT recall at precision >= 0.6 (small n)
        if m["precision"] >= 0.6 and (best is None or m["recall"] > best[1]["recall"]):
            best = (float(t), m)
    threshold = best[0] if best else 0.5
    val_metrics = evaluate(y[val], sigmoid(x[val] @ w + b), threshold)
    result = {
        "n_opt": int(opt.sum()), "n_val": int(val.sum()),
        "nonzero_weights": int((w != 0).sum()),
        "opt_operating_point": best[1] if best else None,
        "val": val_metrics,
        "top_features": top_features(w),
    }
    print(json.dumps(result, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
