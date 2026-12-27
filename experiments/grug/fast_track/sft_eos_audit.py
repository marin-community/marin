# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""How the SFT stores end assistant turns and documents, and which of those tokens the SFT loss scores.

Pretraining documents end ``' ', <|end_of_text|>`` because the batch tokenizer appends ``" " + eos``. This reads
documents from the largest SFT stores of ``sft_eos_audit_stores.json`` and reports, per store and pooled by
packed-sequence weight: the token before each ``<|eot_id|>``, the last tokens of each document, and whether the
serialized-chat mask (assistant bodies through the next header) scores the trailing space and end-of-text.

    python -m experiments.grug.fast_track.sft_eos_audit --stores 24 --tokens-per-store 1000000
"""

import argparse
import collections
import json
from pathlib import Path

import numpy as np
from levanter.store.cache import TreeCache
from rigging.filesystem.storage_path import StoragePath
from transformers import AutoTokenizer

from experiments.marin_tokenizer import marin_tokenizer

STORES = Path(__file__).with_name("sft_eos_audit_stores.json")
HEADER_START = 128006
EOT = 128009
END_OF_TEXT = 128001
LONE_SPACE = 220
ASSISTANT_PREFIX = (128006, 78191, 128007, 198)
SFT_TOKENIZER = "s3://marin-us-east-02a/marin/grug_sft/tokenizer/2026.09.18"


def assistant_scored(ids: np.ndarray) -> np.ndarray:
    """``scored[i]``: the loss scores predicting ``ids[i]`` (one packed document, as ``mask_serialized_chat``)."""
    n = len(ids)
    k = len(ASSISTANT_PREFIX)
    header_end = np.zeros(n, bool)
    if n >= k:
        windows = np.lib.stride_tricks.sliding_window_view(ids, k)
        header_end[k - 1 :] = np.all(windows == np.asarray(ASSISTANT_PREFIX), axis=1)
    latest_message = np.maximum.accumulate(np.where(ids == HEADER_START, np.arange(n), -1))
    latest_assistant = np.maximum.accumulate(np.where(header_end, np.arange(n), -1))
    inside = (latest_assistant >= latest_message) & (np.arange(n) > latest_assistant) & (latest_assistant >= 0)
    return inside


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stores", type=int, required=True)
    parser.add_argument("--tokens-per-store", type=int, required=True)
    args = parser.parse_args()
    for name in ("tokenizer_config.json", "special_tokens_map.json"):
        path = StoragePath(SFT_TOKENIZER) / name
        if path.exists():
            config = json.loads(path.read_text())
            print(name, {k: config.get(k) for k in ("bos_token", "eos_token", "pad_token", "add_bos_token")})
            template = config.get("chat_template")
            if template:
                print("chat_template tail:", repr(template[-600:]))
    tok = AutoTokenizer.from_pretrained(marin_tokenizer)
    stores = json.loads(STORES.read_text())["stores"]
    chosen = sorted(stores.items(), key=lambda kv: -kv[1]["packed_sequences"])[: args.stores]
    total_weight = sum(v["packed_sequences"] for _, v in chosen)
    pooled = collections.Counter()
    before_eot = collections.Counter()
    endings = collections.Counter()
    rng = np.random.default_rng(0)
    for name, store in chosen:
        try:
            cache = TreeCache.load(store["cache_path"], {"input_ids": np.zeros(0, np.int32)}).as_sync_dataset()
        except Exception as error:
            print(f"{name}: unreadable ({type(error).__name__}: {error})", flush=True)
            continue
        rows = len(cache)
        start = int(rng.integers(0, max(1, rows - 1)))
        counts = collections.Counter()
        total = 0
        i = start
        while total < args.tokens_per_store and i < rows:
            ids = np.asarray(cache[i]["input_ids"], np.int64)
            i += 1
            total += len(ids)
            counts["docs"] += 1
            scored = assistant_scored(ids)
            eots = np.flatnonzero(ids == EOT)
            for p in eots:
                counts["eot"] += 1
                counts["eot_scored"] += bool(scored[p])
                prev = int(ids[p - 1])
                counts["eot_after_lone_space"] += prev == LONE_SPACE
                counts["eot_after_trailing_ws"] += tok.decode([prev])[-1:].isspace()
                if scored[p]:
                    before_eot[prev] += store["packed_sequences"]
            tail = tuple(int(t) for t in ids[-3:])
            endings[tail] += store["packed_sequences"]
            counts["end_space_eos"] += tail[-2:] == (LONE_SPACE, END_OF_TEXT)
            counts["end_space_eos_scored"] += tail[-2:] == (LONE_SPACE, END_OF_TEXT) and bool(scored[-1] and scored[-2])
            counts["end_eot_space_eos"] += tail == (EOT, LONE_SPACE, END_OF_TEXT)
            counts["lone_space_scored"] += int(np.sum(scored & (ids == LONE_SPACE)))
            counts["scored"] += int(scored.sum())
            counts["tokens"] += len(ids)
        weight = store["packed_sequences"] / total_weight
        for key, value in counts.items():
            pooled[key] += weight * value / max(counts["docs"], 1)
        print(f"{name}: {dict(counts)}", flush=True)
    print("POOLED per document (packed-sequence weighted):", {k: round(v, 4) for k, v in pooled.items()})
    top = before_eot.most_common(15)
    norm = sum(before_eot.values())
    print("TOKEN BEFORE SCORED EOT:", [(t, repr(tok.decode([t])), round(c / norm, 4)) for t, c in top])
    norm = sum(endings.values())
    print("DOC ENDINGS:", [([repr(tok.decode([t])) for t in e], round(c / norm, 4)) for e, c in endings.most_common(8)])


if __name__ == "__main__":
    main()
