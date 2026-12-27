# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""How the SFT stores end assistant turns and documents, and which of those tokens the SFT loss scores.

Pretraining documents end ``' ', <|end_of_text|>`` because the batch tokenizer appends ``" " + eos``. This reads
documents from the highest-weight chat components of an SFT release manifest (``data.json``) and reports, per
component and pooled by mixture weight: the token before each ``<|eot_id|>``, the last tokens of each document,
and whether the serialized-chat mask (assistant bodies through the next header) scores the trailing space and
end-of-text.

    python -m experiments.grug.fast_track.sft_eos_audit --release <dir> --stores 24 --tokens-per-store 1000000
"""

import argparse
import collections
import json

import numpy as np
from levanter.store.cache import CacheCatalog, TreeCache
from rigging.filesystem.storage_path import StoragePath
from transformers import AutoTokenizer

from experiments.marin_tokenizer import marin_tokenizer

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
    parser.add_argument("--release", required=True, help="Directory holding the release's data.json.")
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
    manifest = json.loads((StoragePath(args.release) / "data.json").read_text())
    print("manifest keys:", sorted(manifest), flush=True)
    components = manifest["components"]
    print("component example:", next(iter(components.items())), flush=True)
    print("enforce_eos:", manifest["enforce_eos"], "train_weights type:", type(manifest["train_weights"]).__name__)
    weights = manifest["train_weights"]
    if isinstance(weights, list):  # staged weights: [[start_step, {name: weight}], ...]; the first stage
        weights = weights[0][1]
    catalog = CacheCatalog.load(manifest["cache_catalog"])
    chat = {k: float(weights.get(k, 0.0)) for k in components if k.startswith("sft/")}
    chosen = sorted(chat.items(), key=lambda kv: -kv[1])[: args.stores]
    print(f"chat weight share covered: {sum(w for _, w in chosen) / sum(weights.values()):.3f}", flush=True)
    total_weight = sum(w for _, w in chosen)
    pooled = collections.Counter()
    before_eot = collections.Counter()
    endings = collections.Counter()
    rng = np.random.default_rng(0)
    for name, mix_weight in chosen:
        entry = catalog.entry("train", name)
        exemplar = {"input_ids": np.zeros(0, np.int32), "loss_weights": np.zeros(0, np.float32)}
        try:
            cache = TreeCache.load_from_ledger(entry.cache_dir, exemplar, entry.ledger).as_sync_dataset()
        except Exception as error:
            print(f"{name}: unreadable ({type(error).__name__}: {error})", flush=True)
            continue
        rows = len(cache)
        start = int(rng.integers(0, max(1, rows - 1)))
        counts = collections.Counter()
        total = 0
        i = start
        while total < args.tokens_per_store and i < rows:
            row = cache[i]
            ids = np.asarray(row["input_ids"], np.int64)
            stored = np.asarray(row["loss_weights"], np.float32) > 0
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
                    before_eot[prev] += mix_weight
            tail = tuple(int(t) for t in ids[-3:])
            endings[tail] += mix_weight
            counts["end_space_eos"] += tail[-2:] == (LONE_SPACE, END_OF_TEXT)
            counts["end_space_eos_scored"] += tail[-2:] == (LONE_SPACE, END_OF_TEXT) and bool(scored[-1] and scored[-2])
            counts["end_eot_space_eos"] += tail == (EOT, LONE_SPACE, END_OF_TEXT)
            counts["stored_weight_on_last_two"] += int(stored[-2:].sum())
            counts["stored_weight_on_final_eot"] += bool(len(eots)) and bool(stored[eots[-1]])
            counts["stored_weight_before_final_eot"] += bool(len(eots)) and bool(stored[eots[-1] - 1])
            counts["lone_space_scored"] += int(np.sum(scored & (ids == LONE_SPACE)))
            counts["scored"] += int(scored.sum())
            counts["tokens"] += len(ids)
        weight = mix_weight / total_weight
        for key, value in counts.items():
            pooled[key] += weight * value / max(counts["docs"], 1)
        print(f"{name}: {dict(counts)}", flush=True)
    print("POOLED per document (mixture weighted):", {k: round(v, 4) for k, v in pooled.items()})
    top = before_eot.most_common(15)
    norm = sum(before_eot.values())
    print("TOKEN BEFORE SCORED EOT:", [(t, repr(tok.decode([t])), round(c / norm, 4)) for t, c in top])
    norm = sum(endings.values())
    print("DOC ENDINGS:", [([repr(tok.decode([t])) for t in e], round(c / norm, 4)) for e, c in endings.most_common(8)])


if __name__ == "__main__":
    main()
