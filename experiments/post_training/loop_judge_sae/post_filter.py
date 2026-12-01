# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Post-filter: turn SAE activations into a false-flag filter for judge flags.

Labels enter ONLY here (coordinator plan). The judge's flags on passing traces
(d U a') are false-flag candidates; on reference-positive traces they are true
positives. The filter is fit on the OPT split only, kept SMALL (L1 logistic),
and evaluated on VAL under the §12.14 bar: recall >= 0.30, precision >= 0.90,
pass false-flag <= 0.03. A linear probe on the same activations (no SAE) is
the baseline the SAE must beat.

Artifact join: extraction trace_ids are "<dump>:<uid>" (see serialize.py);
judge rows carry (dump, uid) — sample.jsonl rows supply the mapping.

Design: per-trace activation = the MEAN over that trace's sampled token
positions (one row per episode). False flags are episode-level decisions, so
per-token rows would be a leak (the same episode's tokens share its label).
"""

import argparse
import json
from pathlib import Path

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def trace_mean(x: np.ndarray, trace_idx: np.ndarray, n_traces: int) -> np.ndarray:
    """Per-trace mean over sampled positions -> [n_traces, d]."""
    sums = np.zeros((n_traces, x.shape[1]), dtype=np.float64)
    counts = np.zeros(n_traces, dtype=np.int64)
    np.add.at(sums, trace_idx, x.astype(np.float64))
    np.add.at(counts, trace_idx, 1)
    return sums / np.maximum(counts[:, None], 1)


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
    """§12.14-style metrics for the post-filter's episode-level decisions."""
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
                        help="layer_<n>.npz from extract.py (residuals + trace_idx)")
    parser.add_argument("--sample", type=Path, required=True,
                        help="s11 sample.jsonl: dump/uid/stratum/cls keys for the join")
    parser.add_argument("--judge-rows", type=Path, required=True,
                        help="judge rows JSONL (sweep/gepa cells) with dump/uid/verdict")
    parser.add_argument("--gepa-split", type=Path, required=True,
                        help="gepa_split.jsonl: (dump, uid) -> OPT/VAL")
    parser.add_argument("--labels", type=Path, required=True,
                        help="labels_v2.jsonl + adjudicated_v2.jsonl dir or reference row builder")
    loader = parser.add_mutually_exclusive_group(required=True)
    loader.add_argument("--sae", type=Path, help="trained SAE npz (SAE feature path)")
    loader.add_argument("--probe", action="store_true",
                        help="linear probe on raw residuals (the baseline)")
    parser.add_argument("--l1", type=float, default=0.01)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    acts = np.load(args.activations)
    sample = [json.loads(l) for l in args.sample.read_text().splitlines()]
    judge_rows = [json.loads(l) for l in args.judge_rows.read_text().splitlines()]
    gepa = {(r["dump"], r["uid"]): r["gepa"] for r in
            (json.loads(l) for l in args.gepa_split.read_text().splitlines())}

    # episode-level activations (per-trace mean)
    meta = json.loads((args.activations.parent / "meta.json").read_text())
    n_traces = len(meta["trace_ids"])
    x_all = trace_mean(acts["residuals"], acts["trace_idx"], n_traces)
    trace_pos = {tid: i for i, tid in enumerate(meta["trace_ids"])}

    # SAE encoding (if not the probe baseline): z = topk(relu(W_enc (x - mean)/std - b_pre))
    if args.sae:
        sae = np.load(args.sae)
        z = (x_all - sae["x_mean"]) / sae["x_std"]
        z = sae["b_latent"] + (z - sae["b_pre"]) @ sae["w_enc"]
        k = int(sae["k"])
        topk_idx = np.argpartition(z, -k, axis=1)[:, -k:]
        zt = np.zeros_like(z)
        np.put_along_axis(zt, topk_idx, np.take_along_axis(z, topk_idx, axis=1), axis=1)
        x_all = np.maximum(zt, 0.0)

    # labels: judge-flagged episodes, split OPT/VAL, false-flag vs true positive
    def flagged_verdict(row):
        v = row.get("verdict")
        return any(isinstance(v, dict) and isinstance(v.get(c), dict) and v[c].get("flag")
                   for c in ("looping", "rambling"))

    keys = []
    y = []
    splits = []
    for r in judge_rows:
        key = (r["dump"], r["uid"])
        if key not in gepa:
            continue
        split = gepa[key]
        if split not in ("OPT", "VAL"):
            continue
        if not flagged_verdict(r):
            continue  # post-filter applies only to judge-flagged rows
        # false flag iff the episode is a passing stratum (d U a')
        is_ff = r.get("stratum") in ("d", "a_prime")
        keys.append(key)
        y.append(1 if is_ff else 0)
        splits.append(split)

    x = np.stack([x_all[trace_pos[f"{d}:{u}"]] for d, u in keys])
    y = np.asarray(y, dtype=np.float32)
    splits = np.asarray(splits)
    opt = splits == "OPT"
    val = splits == "VAL"

    w, b = fit_l1_logistic(x[opt], y[opt], l1=args.l1)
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
        "mode": "sae" if args.sae else "probe",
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
