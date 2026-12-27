# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Where chat special tokens (ids above <|end_of_text|>) occur in the Harrier pretraining stores.

For each store and each of its 200 ``cluster=/quality=`` cells, reads about ``--tokens-per-cell`` tokens of whole
documents from a random start, counts every id from 128002 up, counts the plain-text spellings of
``<|eot_id|>`` and ``<tool_call>``, and prints a few decoded windows around each special id it finds.

    python -m experiments.grug.fast_track.special_token_scan --store s3://... --tokens-per-cell 300000
"""

import argparse
import collections

import numpy as np
from levanter.store.cache import TreeCache
from rigging.filesystem.storage_path import StoragePath
from transformers import AutoTokenizer

from experiments.marin_tokenizer import marin_tokenizer

FIRST_SPECIAL = 128002
EXAMPLES_PER_ID = 3
WINDOW = 40
CLUSTERS = 40
SEARCH_STRINGS = (
    "<|eot_id|>",
    "<|start_header_id|>",
    "<tool_call>",
    "</tool_call>",
    "<|im_start|>",
    "<think>",
    "<|reserved_special_token",
)
QUALITIES = 5


def text_pattern_count(ids: np.ndarray, pattern: list[int]) -> int:
    if len(ids) < len(pattern):
        return 0
    windows = np.lib.stride_tricks.sliding_window_view(ids, len(pattern))
    return int(np.all(windows == np.asarray(pattern), axis=1).sum())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--store", action="append", required=True)
    parser.add_argument("--tokens-per-cell", type=int, required=True)
    parser.add_argument("--text-search-cells", default="", help="Comma-separated cells whose decoded text is searched.")
    args = parser.parse_args()
    search_cells = set(filter(None, args.text_search_cells.split(",")))
    tok = AutoTokenizer.from_pretrained(marin_tokenizer)
    patterns = {
        text: tok.encode(text, add_special_tokens=False, split_special_tokens=True)
        for text in ("<|eot_id|>", "<tool_call>", "<|start_header_id|>")
    }
    print("plain-text patterns:", patterns, flush=True)
    rng = np.random.default_rng(0)
    for store in args.store:
        probe = StoragePath(f"{store}/cluster=0/quality=2/shard_ledger.json")
        print(f"STORE {store}: exists={probe.exists()}", flush=True)
        if not probe.exists():
            continue
        totals = collections.Counter()
        text_totals = collections.Counter()
        examples = collections.defaultdict(list)
        read = 0
        for c in range(CLUSTERS):
            for q in range(QUALITIES):
                cell = f"c{c:02d}q{q}"
                cache = TreeCache.load(
                    f"{store}/cluster={c}/quality={q}", {"input_ids": np.zeros(0, np.int32)}
                ).as_sync_dataset()
                rows = len(cache)
                i = int(rng.integers(0, max(1, rows - 1)))
                counts = collections.Counter()
                text_counts = collections.Counter()
                n = 0
                while n < args.tokens_per_cell and i < rows:
                    ids = np.asarray(cache[i]["input_ids"], np.int64)
                    i += 1
                    n += len(ids)
                    for p in np.flatnonzero(ids >= FIRST_SPECIAL):
                        t = int(ids[p])
                        counts[t] += 1
                        if len(examples[t]) < EXAMPLES_PER_ID:
                            window = ids[max(0, p - WINDOW) : p + WINDOW]
                            examples[t].append((cell, tok.decode(window.tolist())))
                    for text, pattern in patterns.items():
                        text_counts[text] += text_pattern_count(ids, pattern)
                    if cell in search_cells:
                        decoded = tok.decode(ids.tolist())
                        for needle in SEARCH_STRINGS:
                            at = decoded.find(needle)
                            if at >= 0:
                                text_counts[f"str:{needle}"] += decoded.count(needle)
                                if len(examples[needle]) < EXAMPLES_PER_ID:
                                    examples[needle].append((cell, decoded[max(0, at - 200) : at + 200]))
                read += n
                totals.update(counts)
                text_totals.update(text_counts)
                if counts or any(text_counts.values()):
                    print(f"  {cell}: read {n} special {dict(counts)} text {dict(text_counts)}", flush=True)
        print(f"STORE {store}: read {read} tokens; special ids {dict(totals)}; plain text {dict(text_totals)}")
        for t, items in sorted(examples.items(), key=lambda kv: str(kv[0])):
            label = t if isinstance(t, str) else f"{t} {tok.convert_ids_to_tokens(t)!r}"
            for cell, text in items:
                print(f"EXAMPLE {label} {cell}: {text!r}", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
