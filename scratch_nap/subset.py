"""Restrict next-action items to those whose largest chat prompt (any hint level) fits a token budget.

Writes the subset item ids, per-item prompt lengths, and the subset chat requests (all hint levels, and H=0 only).
"""

import argparse
import gzip
import json
from pathlib import Path

from tokenizers import Tokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--budget", type=int, default=20000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tok = Tokenizer.from_file(args.tokenizer)
    reqs = json.load(gzip.open(args.requests))
    encodings = tok.encode_batch([r["prompt"] for r in reqs], add_special_tokens=False)
    longest: dict[str, int] = {}
    for r, enc in zip(reqs, encodings, strict=True):
        longest[r["item_id"]] = max(longest.get(r["item_id"], 0), len(enc.ids))
    keep = {i for i, n in longest.items() if n <= args.budget}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"budget": args.budget, "lengths": longest, "keep": sorted(keep)}, open(out / "subset.json", "w"))
    sub = [r for r in reqs if r["item_id"] in keep]
    with gzip.open(out / "requests_chat_subset.json.gz", "wt") as f:
        json.dump(sub, f)
    h0 = [r for r in sub if r["hint"] == 0]
    with gzip.open(out / "requests_chat_subset_h0.json.gz", "wt") as f:
        json.dump(h0, f)
    lengths = sorted(longest.values())
    quantiles = [lengths[int(q * len(lengths)) - 1] for q in (0.25, 0.5, 0.75, 0.9, 1.0)]
    print(f"items {len(longest)} -> {len(keep)} (<= {args.budget} tokens), episodes {len({r['episode'] for r in sub})}, "
          f"requests {len(sub)}, h0 requests {len(h0)}, length quantiles 25/50/75/90/100 {quantiles}")


if __name__ == "__main__":
    main()
