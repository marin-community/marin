# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit the Harrier cells the mvb-d2048 runs read: ledger token counts and sample-based duplication.

For every cell it prints a ``LEDGER`` JSON line with the ledger's row and ``input_ids`` counts. For the selected
cells (``--cells``) it reads random whole documents, up to ``--docs`` documents or ``--tokens`` tokens per cell, and
prints one ``DUP`` JSON line per cell with:

- exact duplicates (identical token sequences) and shared 32-token prefixes within the sample;
- near duplicates from MinHash (5-token shingles, 32 hashes, 8 bands of 4) with estimated Jaccard >= 0.7;
- the share of characters in lines of 40+ characters that recur in two or more sampled documents (boilerplate);
- the share of documents shorter than 64 tokens.

After all cells it prints ``CROSS`` lines for near-duplicate pairs whose documents come from different cells.

    python -m experiments.grug.fast_track.mixture_audit --cells c28q4,c30q4 --docs 3000 --tokens 1800000
"""

import argparse
import collections
import hashlib
import json
import logging

import numpy as np
from levanter.store.cache import CacheLedger, TreeCache
from transformers import AutoTokenizer

from experiments.grug.moe_hero_ep.harrier_mix_2026_08_18 import HARRIER_2026_08_16_STORE_US_EAST_06A
from experiments.marin_tokenizer import marin_tokenizer

logger = logging.getLogger(__name__)

SEED = 0
SHINGLE = 5
NUM_HASHES = 32
BANDS = 8
ROWS_PER_BAND = NUM_HASHES // BANDS
NEAR_DUP_JACCARD = 0.7
MAX_SHINGLE_TOKENS = 2048
PREFIX_TOKENS = 32
MIN_LINE_CHARS = 40
SHORT_DOC_TOKENS = 64
MERSENNE = (1 << 61) - 1
EXAMPLES = 3


def cell_dir(store: str, cell: str) -> str:
    return f"{store}/cluster={int(cell[1:3])}/quality={int(cell[4])}"


def minhash(ids: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """MinHash signature over token 5-gram shingles."""
    ids = ids[:MAX_SHINGLE_TOKENS].astype(np.uint64)
    if len(ids) < SHINGLE:
        ids = np.pad(ids, (0, SHINGLE - len(ids)))
    shingles = np.zeros(len(ids) - SHINGLE + 1, np.uint64)
    for j in range(SHINGLE):
        shingles = shingles * np.uint64(1_000_003) + ids[j : len(ids) - SHINGLE + 1 + j]
    shingles = np.unique(shingles % np.uint64(MERSENNE))
    hashed = (shingles[None, :] * a[:, None] + b[:, None]) % np.uint64(MERSENNE)
    return hashed.min(axis=1)


def near_dup_pairs(signatures: np.ndarray) -> list[tuple[int, int, float]]:
    """Pairs of rows that share a band and agree on at least NEAR_DUP_JACCARD of the hashes."""
    candidates: set[tuple[int, int]] = set()
    for band in range(BANDS):
        buckets: dict[bytes, list[int]] = collections.defaultdict(list)
        cols = signatures[:, band * ROWS_PER_BAND : (band + 1) * ROWS_PER_BAND]
        for row, key in enumerate(cols):
            buckets[key.tobytes()].append(row)
        for rows in buckets.values():
            if len(rows) > 1:
                candidates.update((x, y) for i, x in enumerate(rows) for y in rows[i + 1 :])
    pairs = []
    for x, y in candidates:
        jaccard = float((signatures[x] == signatures[y]).mean())
        if jaccard >= NEAR_DUP_JACCARD:
            pairs.append((x, y, jaccard))
    return pairs


def read_docs(cache: TreeCache, max_docs: int, max_tokens: int, rng: np.random.Generator) -> list[np.ndarray]:
    rows = len(cache.as_sync_dataset())
    order = rng.permutation(rows)[: max_docs * 2] if rows < 50_000_000 else rng.integers(0, rows, max_docs * 2)
    docs: list[np.ndarray] = []
    total = 0
    for start in range(0, len(order), 64):
        batch = cache.get_batch_sync([int(i) for i in order[start : start + 64]])
        for example in batch:
            ids = np.asarray(example["input_ids"], np.int64)
            docs.append(ids)
            total += len(ids)
            if len(docs) >= max_docs or total >= max_tokens:
                return docs
    return docs


def boilerplate_share(texts: list[str]) -> float:
    """Share of characters in long lines that recur in two or more documents of the sample."""
    doc_count: collections.Counter = collections.Counter()
    per_doc = []
    for text in texts:
        lines = {line.strip() for line in text.split("\n") if len(line.strip()) >= MIN_LINE_CHARS}
        per_doc.append(lines)
        doc_count.update(lines)
    total = sum(len(t) for t in texts)
    repeated = sum(len(line) for lines in per_doc for line in lines if doc_count[line] >= 2)
    return repeated / max(1, total)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", required=True)
    parser.add_argument("--docs", type=int, default=3000)
    parser.add_argument("--tokens", type=int, default=1_800_000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    store = HARRIER_2026_08_16_STORE_US_EAST_06A.adopt_source
    all_cells = [f"c{c:02d}q{q}" for c in range(40) for q in range(5)]
    for cell in all_cells:
        ledger = CacheLedger.load(cell_dir(store, cell))
        print(
            "LEDGER "
            + json.dumps(
                {
                    "cell": cell,
                    "rows": ledger.total_num_rows,
                    "input_ids": ledger.field_counts.get("input_ids"),
                    "finished": ledger.is_finished,
                }
            ),
            flush=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(marin_tokenizer)
    rng = np.random.default_rng(SEED)
    a = rng.integers(1, MERSENNE, NUM_HASHES, dtype=np.uint64)
    b = rng.integers(0, MERSENNE, NUM_HASHES, dtype=np.uint64)
    all_signatures = []
    owners: list[tuple[str, int]] = []
    texts_by_cell: dict[str, list[str]] = {}
    read = 0
    for cell in args.cells.split(","):
        cache = TreeCache.load(cell_dir(store, cell), {"input_ids": np.zeros(0, np.int32)})
        docs = read_docs(cache, args.docs, args.tokens, rng)
        read += sum(len(d) for d in docs)
        texts = tokenizer.batch_decode(docs, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        texts_by_cell[cell] = texts
        full = collections.Counter(hashlib.md5(d.tobytes()).hexdigest() for d in docs)
        prefixes = collections.Counter(d[1 : 1 + PREFIX_TOKENS].tobytes() for d in docs if len(d) > PREFIX_TOKENS)
        signatures = np.stack([minhash(d[1:-1], a, b) for d in docs])
        pairs = near_dup_pairs(signatures)
        in_pair = {x for x, _, _ in pairs} | {y for _, y, _ in pairs}
        top_prefix = prefixes.most_common(1)[0] if prefixes else (b"", 0)
        result = {
            "cell": cell,
            "docs": len(docs),
            "tokens": int(sum(len(d) for d in docs)),
            "exact_dup_docs": int(sum(c - 1 for c in full.values() if c > 1)),
            "prefix_dup_docs": int(sum(c for c in prefixes.values() if c > 1)),
            "top_prefix_count": int(top_prefix[1]),
            "top_prefix": tokenizer.decode(np.frombuffer(top_prefix[0], np.int64)) if top_prefix[1] > 1 else "",
            "near_dup_pairs": len(pairs),
            "near_dup_docs": len(in_pair),
            "boilerplate_char_share": boilerplate_share(texts),
            "short_docs": int(sum(len(d) < SHORT_DOC_TOKENS for d in docs)),
            "examples": [[texts[x][:200], texts[y][:200], j] for x, y, j in pairs[:EXAMPLES]],
        }
        print("DUP " + json.dumps(result), flush=True)
        all_signatures.append(signatures)
        owners.extend((cell, i) for i in range(len(docs)))
        logger.info("cell %s docs=%d total_read=%d", cell, len(docs), read)

    signatures = np.concatenate(all_signatures)
    cross = collections.Counter()
    shown = 0
    for x, y, j in near_dup_pairs(signatures):
        (cx, ix), (cy, iy) = owners[x], owners[y]
        if cx == cy:
            continue
        cross[tuple(sorted((cx, cy)))] += 1
        if shown < 20:
            print("CROSSEX " + json.dumps([cx, cy, j, texts_by_cell[cx][ix][:200], texts_by_cell[cy][iy][:200]]))
            shown += 1
    print("CROSS " + json.dumps({f"{p[0]}|{p[1]}": n for p, n in cross.most_common()}), flush=True)
    print(f"DONE tokens={read}", flush=True)


if __name__ == "__main__":
    main()
