"""§12.18 grown post-filter fit: DEV + Micro210 corpora merged, confirmed-FF
labels (§11.7 reference), OPT fit / VAL eval under §12.14.

Mirrors post_filter.py's design exactly (per-trace mean activations, L1
logistic, threshold picked on OPT at precision >= 0.6, VAL eval), with three
growths over the original:
  1. TWO activation sources: DEV residuals (layers/) + micro210 residuals
     (layers_micro210/), merged by trace key. The SAE is applied BEFORE the
     merge (trained on DEV; the same encoder must transform both corpora).
  2. Confirmed-FF labels (the coordinator-directive fit label): among
     judge-flagged rows, is_ff = the labeler reference confirms neither
     looping nor rambling. The stratum rule stays as the reported baseline.
  3. Two label policies side by side: stratum rule (DEV comparability) and
     confirmed rule (§12.19) — same fit protocol for both.

Positives = false flags (the post-filter should RECOVER them: keep the
judge's flag when the behavior is real, suppress it when it is not).
Negatives = true flags. The filter's job: suppress confirmed false flags
without suppressing confirmed true flags.

Usage: grown_post_filter.py [--l1 0.01] [--layer 22|38]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DEV_LAYERS = Path("/tmp/glm53_layers")
MICRO_LAYERS = Path("/tmp/glm53_layers_micro210")
SPLIT_DEV = HERE / "gepa_split.jsonl"
SPLIT_MICRO = HERE / "micro210_gepa_split.jsonl"
LABELS = HERE / "micro210_labels.jsonl"
ADJ = HERE / "micro210_adjudicated.jsonl"
SAE_TEMPLATE = str(DEV_LAYERS / "sae_layer_{n}.npz")

LR = ("looping", "rambling")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def trace_mean(x, trace_idx, n_traces):
    sums = np.zeros((n_traces, x.shape[1]), dtype=np.float64)
    counts = np.zeros(n_traces, dtype=np.int64)
    np.add.at(sums, trace_idx, x.astype(np.float64))
    np.add.at(counts, trace_idx, 1)
    return sums / np.maximum(counts[:, None], 1)


def fit_l1_logistic(x, y, l1, steps=4000, lr=0.05):
    w = np.zeros(x.shape[1], dtype=np.float32)
    b = 0.0
    for _ in range(steps):
        p = sigmoid(x @ w + b)
        g_w = x.T @ (p - y) / len(y)
        g_b = float(np.mean(p - y))
        w -= lr * g_w
        b -= lr * g_b
        w = np.sign(w) * np.maximum(np.abs(w) - lr * l1, 0.0)
    return w, b


def evaluate(y_true, y_score, threshold):
    y_pred = y_score >= threshold
    tp = int((y_pred & (y_true == 1)).sum())
    fp = int((y_pred & (y_true == 0)).sum())
    fn = int((~y_pred & (y_true == 1)).sum())
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "threshold": float(threshold)}


def jf(r, c):
    v = r.get("verdict")
    return bool(isinstance(v, dict) and isinstance(v.get(c), dict) and v[c].get("flag"))


def load_confirmed_ref():
    labels = {(r["dump"], r["uid"]): r for r in
              (json.loads(l) for l in LABELS.read_text().splitlines())}
    adj = {(r["dump"], r["uid"], r["category"]): r["adjudicated"] for r in
           (json.loads(l) for l in ADJ.read_text().splitlines()) if r["adjudicated"] is not None}
    sampled = [r for r in (json.loads(l) for l in ADJ.read_text().splitlines())
               if r["adjudicated"] is not None]
    rate = (sum(1 for x in sampled if x["adjudicated"] is True) / len(sampled)) if sampled else 0.0

    def side(v, c):
        return bool(isinstance(v, dict) and isinstance(v.get(c), dict) and v[c].get("flag"))

    def ref(key):
        r = labels.get(key)
        if r is None:
            return None
        out = {}
        for c in LR:
            ds = side(r["deepseek"]["verdict"], c)
            ki = side(r["kimi"]["verdict"], c)
            if ds == ki:
                out[c] = ds
            elif (key[0], key[1], c) in adj:
                out[c] = adj[(key[0], key[1], c)]
            else:
                h = int(hashlib.sha256(f"{key[0]}|{key[1]}|{c}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                out[c] = h < rate
        return out

    return ref


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--l1", type=float, default=0.01)
    parser.add_argument("--layer", type=int, default=22, choices=(22, 38))
    args = parser.parse_args()
    layer = args.layer

    dev_acts = np.load(DEV_LAYERS / f"layer_{layer}.npz")
    micro_acts = np.load(MICRO_LAYERS / f"layer_{layer}.npz")
    dev_meta = json.loads((DEV_LAYERS / "meta.json").read_text())
    micro_meta = json.loads((MICRO_LAYERS / "meta.json").read_text())

    x_dev = trace_mean(dev_acts["residuals"], dev_acts["trace_idx"], len(dev_meta["trace_ids"]))
    x_micro = trace_mean(micro_acts["residuals"], micro_acts["trace_idx"], len(micro_meta["trace_ids"]))
    dev_pos = {t: i for i, t in enumerate(dev_meta["trace_ids"])}
    micro_pos = {t: i for i, t in enumerate(micro_meta["trace_ids"])}

    def sae_encode(x):
        sae = np.load(SAE_TEMPLATE.format(n=layer))
        z = (x - sae["x_mean"]) / sae["x_std"]
        z = sae["b_latent"] + (z - sae["b_pre"]) @ sae["w_enc"]
        k = int(sae["k"])
        topk_idx = np.argpartition(z, -k, axis=1)[:, -k:]
        zt = np.zeros_like(z)
        np.put_along_axis(zt, topk_idx, np.take_along_axis(z, topk_idx, axis=1), axis=1)
        return np.maximum(zt, 0.0)

    X = {"probe": {"dev": x_dev, "micro210": x_micro},
         "sae": {"dev": sae_encode(x_dev), "micro210": sae_encode(x_micro)}}

    # judge-flagged rows with labels, both corpora
    confirmed_ref = load_confirmed_ref()
    dev_judge = [json.loads(l) for l in (HERE / "sweep_R2_glm53flash-low_dev.jsonl").read_text().splitlines()]
    micro_judge = [json.loads(l) for l in (HERE / "sweep_R2_glm53flash-low_micro210pass.jsonl").read_text().splitlines()]
    gepa_dev = {(r["dump"], r["uid"]): r["gepa"] for r in
                (json.loads(l) for l in SPLIT_DEV.read_text().splitlines())}
    gepa_micro = {(r["dump"], r["uid"]): r["gepa"] for r in
                  (json.loads(l) for l in SPLIT_MICRO.read_text().splitlines())}

    rows = []
    for r in dev_judge:
        if not (jf(r, "looping") or jf(r, "rambling")):
            continue
        key = (r["dump"], r["uid"])
        rows.append({"key": key, "split": gepa_dev.get(key), "stratum": r["stratum"],
                     "pos_table": dev_pos, "corpus": "dev"})
    for r in micro_judge:
        if not (jf(r, "looping") or jf(r, "rambling")):
            continue
        key = (r["dump"], r["uid"])
        rows.append({"key": key, "split": gepa_micro.get(key), "stratum": r["stratum"],
                     "pos_table": micro_pos, "corpus": "micro210"})

    for label_policy in ("stratum", "confirmed"):
        y = []
        for row in rows:
            if label_policy == "stratum":
                y.append(1 if row["stratum"] in ("d", "a_prime") else 0)
            else:
                rf = confirmed_ref(row["key"])
                y.append(1 if rf is not None and not (rf["looping"] or rf["rambling"]) else 0)
        y = np.asarray(y, dtype=np.float32)
        split_arr = np.asarray([r["split"] for r in rows])
        for mode in ("probe", "sae"):
            x = np.stack([X[mode][r["corpus"]][r["pos_table"][f"{r['key'][0]}:{r['key'][1]}"]] for r in rows])
            opt, val = split_arr == "OPT", split_arr == "VAL"
            w, b = fit_l1_logistic(x[opt], y[opt], l1=args.l1)
            opt_score = sigmoid(x[opt] @ w + b)
            best = None
            for t in np.linspace(0.1, 0.9, 17):
                m = evaluate(y[opt], opt_score, float(t))
                if m["precision"] >= 0.6 and (best is None or m["recall"] > best[1]["recall"]):
                    best = (float(t), m)
            threshold = best[0] if best else 0.5
            val_m = evaluate(y[val], sigmoid(x[val] @ w + b), threshold)
            n_pos_opt, n_pos_val = int(((y == 1) & opt).sum()), int(((y == 1) & val).sum())
            result = {"layer": layer, "label_policy": label_policy, "mode": mode, "l1": args.l1,
                      "n_opt": int(opt.sum()), "n_val": int(val.sum()),
                      "n_pos_opt": n_pos_opt, "n_pos_val": n_pos_val,
                      "nonzero_weights": int((w != 0).sum()),
                      "opt_operating_point": best[1] if best else None,
                      "val": val_m}
            print(json.dumps(result))
            (HERE / f"grown_post_filter_L{layer}_{label_policy}_{mode}.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
