# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Feature interpretation: top-activating spans for a chosen SAE latent.

For each requested latent, report the trace windows whose encoded activation
is highest, with enough surrounding text to read what the feature responds to
(coordinator plan: "report feature interpretations (top-activating spans) so
we can see what each feature means").

Lane artifacts in, a small JSON report out; local CPU only.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def spans_for_latent(sae_path: Path, residuals_path: Path, latent: int,
                     top_k: int, traces_path: Path | None, context_chars: int) -> list[dict]:
    sae = np.load(sae_path)
    data = np.load(residuals_path)
    w_enc, b_pre, b_latent = sae["w_enc"], sae["b_pre"], sae["b_latent"]
    mean, std = sae["x_mean"], sae["x_std"]
    k = int(sae["k"])

    x = (data["residuals"].astype(np.float32) - mean) / std
    pre = b_latent + (x - b_pre) @ w_enc
    # activation of `latent` as it would appear in a top-k encoding: value if
    # selected, else 0. Ranking by raw pre-activation is equivalent for
    # finding the strongest drivers.
    act = pre[:, latent]
    order = np.argsort(-act)[:top_k]
    trace_idx = data["trace_idx"]
    window_start = data["window_start"]

    traces = None
    if traces_path is not None:
        traces = {r["trace_id"]: r["text"] for r in
                  (json.loads(line) for line in traces_path.read_text().splitlines())}
    meta = json.loads((residuals_path.parent / "meta.json").read_text())
    out = []
    for i in order:
        row = {"latent": latent, "rank": int(i), "activation": float(act[i]),
               "trace_id": meta["trace_ids"][int(trace_idx[i])],
               "window_start_token": int(window_start[i])}
        if traces and row["trace_id"] in traces:
            text = traces[row["trace_id"]]
            # approximate: 4 chars/token around the window
            center = row["window_start_token"] * 4
            row["context"] = text[max(0, center - context_chars // 2):
                                  center + context_chars // 2]
        out.append(row)
    return out


def main():
    parser = argparse.ArgumentParser(description="Top-activating spans for SAE latents")
    parser.add_argument("--sae", type=Path, required=True)
    parser.add_argument("--residuals", type=Path, required=True)
    parser.add_argument("--latents", type=int, nargs="+", required=True)
    parser.add_argument("--traces", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--context-chars", type=int, default=400)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    report = {}
    for latent in args.latents:
        report[f"latent_{latent}"] = spans_for_latent(
            args.sae, args.residuals, latent, args.top_k, args.traces, args.context_chars)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}: {len(report)} latents x top-{args.top_k} spans")


if __name__ == "__main__":
    main()
