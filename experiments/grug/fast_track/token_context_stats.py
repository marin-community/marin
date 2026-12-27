# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-token context statistics of the mvb-d2048 training mixture, for the AttnRes embedding probe.

Reads about ``--tokens`` tokens from the Harrier store's cells in proportion to the main-phase mixture weights (the
phase run 3 trains on), counts unigrams and within-document bigrams, and uploads per vocabulary token: its count,
the entropy and top probability of the next token given it, the same for the previous token, how often the next
token equals it, and how often it, or the token after it, already occurred in the previous ``REPEAT_WINDOW`` tokens
of the document (how copyable it is from context), and how often the next token opens a new word (starts with
whitespace or is punctuation): whether the token tends to end a word.

    python -m experiments.grug.fast_track.token_context_stats --artifact <name>
"""

import argparse
import json
import logging
import os
import tempfile
from pathlib import Path

import numpy as np
import wandb
from levanter.store.cache import TreeCache
from rigging.secrets import require_secret
from transformers import AutoTokenizer

from experiments.grug.fast_track.launch import MARIN_TOKENIZER_VOCAB
from experiments.grug.moe_hero_ep.harrier_mix_2026_08_18 import HARRIER_2026_08_16_STORE_US_EAST_06A
from experiments.marin_tokenizer import marin_tokenizer

logger = logging.getLogger(__name__)

MIX_SPEC = Path(__file__).parents[1] / "moe_hero_ep" / "harrier_mix_2026_08_18.json"
MAIN_PHASE = 1
ROWS_PER_READ = 2048
SEED = 0
REPEAT_WINDOW = 256


def cell_tokens(store: str, cell: str, quota: int, rng: np.random.Generator) -> list[np.ndarray]:
    """About ``quota`` tokens of ``cell``, as whole documents from a contiguous run of rows at a random start."""
    cache = TreeCache.load(
        f"{store}/cluster={int(cell[1:3])}/quality={int(cell[4])}", {"input_ids": np.zeros(0, np.int32)}
    )
    rows = len(cache.as_sync_dataset())
    start = int(rng.integers(0, max(1, rows - 1)))
    docs, total = [], 0
    while total < quota and start < rows:
        batch = cache.get_batch_sync(list(range(start, min(rows, start + ROWS_PER_READ))))
        for example in batch:
            ids = np.asarray(example["input_ids"], np.int64)
            docs.append(ids)
            total += len(ids)
            if total >= quota:
                break
        start += ROWS_PER_READ
    return docs


def conditional_stats(codes: np.ndarray, counts: np.ndarray, vocab: int, key_is_first: bool):
    """Entropy (nats) and top probability of the other token given the key token, from bigram ``codes``."""
    key = codes // vocab if key_is_first else codes % vocab
    order = np.argsort(key, kind="stable")
    key, counts = key[order], counts[order].astype(np.float64)
    totals = np.bincount(key, weights=counts, minlength=vocab)
    p = counts / totals[key]
    entropy = np.bincount(key, weights=-p * np.log(p), minlength=vocab)
    top = np.zeros(vocab)
    np.maximum.at(top, key, p)
    return entropy, top, totals


def repeat_flags(docs: list[np.ndarray]) -> np.ndarray:
    """Per position of the concatenated documents: whether its token occurred in the previous ``REPEAT_WINDOW``
    positions of the same document."""
    ids = np.concatenate(docs)
    doc = np.repeat(np.arange(len(docs)), [len(d) for d in docs])
    pos = np.arange(len(ids))
    order = np.lexsort((pos, ids, doc))
    gap = np.diff(pos[order], prepend=-1)
    same = np.concatenate([[False], (doc[order][1:] == doc[order][:-1]) & (ids[order][1:] == ids[order][:-1])])
    flags = np.zeros(len(ids), bool)
    flags[order] = same & (gap <= REPEAT_WINDOW)
    return flags


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--tokens", type=int, default=200_000_000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    spec = json.loads(MIX_SPEC.read_text())
    weights = dict(spec["phases"][MAIN_PHASE]["weights"])
    store = HARRIER_2026_08_16_STORE_US_EAST_06A.adopt_source
    vocab = MARIN_TOKENIZER_VOCAB
    rng = np.random.default_rng(SEED)
    unigram = np.zeros(vocab, np.int64)
    pair_codes: list[np.ndarray] = []
    all_docs: list[np.ndarray] = []
    read = 0
    for cell, weight in sorted(weights.items()):
        quota = int(args.tokens * weight)
        if quota < 1000:
            continue
        for ids in cell_tokens(store, cell, quota, rng):
            unigram += np.bincount(ids, minlength=vocab)
            pair_codes.append(ids[:-1] * vocab + ids[1:])
            all_docs.append(ids)
            read += len(ids)
        print(f"CELL {cell} weight={weight:.4f} quota={quota} total_read={read}", flush=True)
    codes, counts = np.unique(np.concatenate(pair_codes), return_counts=True)
    print(f"tokens={read} distinct_bigrams={len(codes)}", flush=True)
    h_next, p_next, _ = conditional_stats(codes, counts, vocab, key_is_first=True)
    h_prev, p_prev, _ = conditional_stats(codes, counts, vocab, key_is_first=False)
    same = codes // vocab == codes % vocab
    next_same = np.bincount(codes[same] // vocab, weights=counts[same], minlength=vocab) / np.maximum(unigram, 1)
    tokenizer = AutoTokenizer.from_pretrained(marin_tokenizer)
    texts = [tokenizer.decode([i]) for i in range(vocab)]
    opens_word = np.array([t[:1].isspace() or (t.strip() != "" and not any(c.isalnum() for c in t)) for t in texts])
    word_end = opens_word[codes % vocab]
    next_opens_word = np.bincount(codes[word_end] // vocab, weights=counts[word_end], minlength=vocab) / np.maximum(
        np.bincount(codes // vocab, weights=counts, minlength=vocab), 1
    )
    flags = repeat_flags(all_docs)
    ids = np.concatenate(all_docs)
    repeat_rate = np.bincount(ids, weights=flags, minlength=vocab) / np.maximum(unigram, 1)
    # The next position's flag, keyed by the current token, within documents.
    last = np.cumsum([len(d) for d in all_docs]) - 1
    has_next = np.ones(len(ids), bool)
    has_next[last] = False
    next_flags = np.zeros(len(ids))
    next_flags[:-1] = flags[1:]
    next_count = np.bincount(ids[has_next], minlength=vocab)
    next_repeat_rate = np.bincount(ids[has_next], weights=next_flags[has_next], minlength=vocab) / np.maximum(
        next_count, 1
    )

    with tempfile.TemporaryDirectory() as tmp:
        np.savez_compressed(
            os.path.join(tmp, "token_context_stats.npz"),
            count=unigram,
            h_next=h_next,
            p_next_top=p_next,
            h_prev=h_prev,
            p_prev_top=p_prev,
            p_next_same=next_same,
            next_opens_word=next_opens_word,
            repeat_rate=repeat_rate,
            next_repeat_rate=next_repeat_rate,
            tokens=np.asarray(read),
        )
        wandb.login(key=require_secret("WANDB_API_KEY"))
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "marin_moe"), job_type="analysis", name=args.artifact)
        artifact = wandb.Artifact(args.artifact, type="analysis")
        artifact.add_dir(tmp)
        run.log_artifact(artifact)
        run.finish()
    print("DONE")


if __name__ == "__main__":
    main()
