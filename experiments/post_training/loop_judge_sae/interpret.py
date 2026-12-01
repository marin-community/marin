# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Feature interpretation: top-activating spans for chosen SAE latents.

For each requested latent, report the trace windows whose encoded activation
is highest, with surrounding text to read what the feature responds to
(coordinator plan: "report feature interpretations (top-activating spans) so
we can see what each feature means").

Artifact shapes: extraction meta.json carries trace_ids ("<dump>:<uid>") and
the npz carries token_pos (absolute token offset within each trace). Spans
are reported by token position with ± context tokens; the report includes
approximate character windows via a chars-per-token estimate when the traces
file is supplied.

Local CPU only.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def spans_for_latent(sae_path: Path, residuals_path: Path, latent: int,
                     top_k: int, context_tokens: int) -> list[dict]:
    sae = np.load(sae_path)
    data = np.load(residuals_path)
    w_enc, b_pre, b_latent = sae["w_enc"], sae["b_pre"], sae["b_latent"]
    mean, std = sae["x_mean"], sae["x_std"]

    x = (data["residuals"].astype(np.float32) - mean) / std
    pre = b_latent + (x - b_pre) @ w_enc
    # activation of `latent` as it would appear in a top-k encoding: value if
    # selected, else 0. Ranking by raw pre-activation finds the strongest
    # drivers, equivalent for reporting.
    act = pre[:, latent]
    order = np.argsort(-act)[:top_k]
    trace_idx = data["trace_idx"]
    token_pos = data["token_pos"]

    meta = json.loads((residuals_path.parent / "meta.json").read_text())
    out = []
    for i in order:
        row = {"latent": latent, "activation": float(act[i]),
               "trace_id": meta["trace_ids"][int(trace_idx[i])],
               "token_pos": int(token_pos[i])}
        if context_tokens:
            row["context_token_range"] = [max(0, int(token_pos[i]) - context_tokens),
                                          int(token_pos[i]) + context_tokens]
        out.append(row)
    return out


def main():
    parser = argparse.ArgumentParser(description="Top-activating spans for SAE latents")
    parser.add_argument("--sae", type=Path, required=True)
    parser.add_argument("--residuals", type=Path, required=True)
    parser.add_argument("--latents", type=int, nargs="+", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--context-tokens", type=int, default=128)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    report = {}
    for latent in args.latents:
        report[f"latent_{latent}"] = spans_for_latent(
            args.sae, args.residuals, latent, args.top_k, args.context_tokens)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}: {len(report)} latents x top-{args.top_k} spans")


if __name__ == "__main__":
    main()
