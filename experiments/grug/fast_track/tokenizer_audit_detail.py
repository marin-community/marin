# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Follow-up measurements to ``tokenizer_audit`` on the mvb-d2048 main-phase mixture.

Reads ``--tokens`` tokens in proportion to the main-phase weights and prints ``DETAIL`` JSON lines with:
characters and tokens per Unicode script (each token attributed to the script of its first character, from the
canonical encoding's offsets); the partial-UTF-8 byte tokens that occur most and the characters they spell;
how many tokens live in documents longer than the tokenizer's 10k-character long-string split, and how many of
those splits fall where the canonical encoding has no token boundary; and tokens per word by case pattern.

    python -m experiments.grug.fast_track.tokenizer_audit_detail --tokens 15000000
"""

import argparse
import collections
import json
import logging
import re
import unicodedata

import numpy as np
from levanter.data.text._batch_tokenizer import LONG_STRING_WORKAROUND
from levanter.store.cache import TreeCache
from transformers import AutoTokenizer

from experiments.grug.fast_track.tokenizer_audit import BOS, EOS, MAIN_PHASE, MIX_SPEC, read_cell
from experiments.grug.moe_hero_ep.harrier_mix_2026_08_18 import HARRIER_2026_08_16_STORE_US_EAST_06A
from experiments.marin_tokenizer import marin_tokenizer

logger = logging.getLogger(__name__)

SEED = 1
FOCUS_CELLS = ("c00q1", "c00q2", "c11q4", "c37q4", "c33q3", "c35q3", "c20q3")
FOCUS_TOKENS = 300_000
TOP_PARTIAL = 80
WHITESPACE = re.compile(r"\s")
WORD = re.compile(r"(?<= )[A-Za-z]+(?![A-Za-z])")


def char_script(ch: str) -> str:
    if ch.isspace():
        return "SPACE"
    if ch.isascii():
        return "ASCII_ALNUM" if ch.isalnum() else "ASCII_PUNCT"
    name = unicodedata.name(ch, "UNKNOWN")
    first = name.split()[0]
    if first in ("CJK", "HIRAGANA", "KATAKANA", "HANGUL", "FULLWIDTH", "HALFWIDTH"):
        return first
    if unicodedata.category(ch) == "So":
        return "SYMBOL_EMOJI"
    if unicodedata.category(ch).startswith("P"):
        return "PUNCT_NONASCII"
    return first


def split_offsets(text: str) -> list[int]:
    """Character offsets where levanter's long-string workaround splits ``text``."""
    splits, pos = [], 0
    while len(text) - pos > LONG_STRING_WORKAROUND:
        match = WHITESPACE.search(text, pos + LONG_STRING_WORKAROUND)
        if match is None:
            break
        splits.append(match.start())
        pos = match.start()
    return splits


def case_class(word: str) -> str:
    if word.islower():
        return "lower"
    if word.isupper():
        return "upper" if len(word) > 1 else "single_cap"
    if word[0].isupper() and word[1:].islower():
        return "title"
    return "mixed"


def audit(docs, tokenizer, partial_ids, stats, partial_counts, partial_chars, word_cache) -> None:
    texts = tokenizer.batch_decode(docs, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    encoded = tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True)
    for doc, text, ids, offsets in zip(docs, texts, encoded["input_ids"], encoded["offset_mapping"], strict=True):
        body = doc[(doc != BOS) & (doc != EOS)]
        stats["tokens"] += len(body)
        stats["chars"] += len(text)
        scripts = collections.Counter(char_script(ch) for ch in text)
        for name, count in scripts.items():
            stats[f"chars_{name}"] += count
        for token, (start, end) in zip(ids, offsets, strict=True):
            name = char_script(text[start]) if start < len(text) else "NONE"
            stats[f"tokens_{name}"] += 1
            if token in partial_ids:
                stats[f"partial_{name}"] += 1
                partial_counts[token] += 1
                if len(partial_chars[token]) < 5:
                    partial_chars[token][text[start:end]] += 1
        if len(text) > LONG_STRING_WORKAROUND:
            stats["long_docs"] += 1
            stats["long_doc_tokens"] += len(body)
            boundaries = {start for start, _ in offsets}
            for split in split_offsets(text):
                stats["splits"] += 1
                stats["splits_noncanonical"] += split not in boundaries
        stats["docs"] += 1
        for match in WORD.finditer(text):
            word = match.group()
            if word not in word_cache:
                word_cache[word] = (
                    len(tokenizer.encode(" " + word, add_special_tokens=False)),
                    len(tokenizer.encode(" " + word.lower(), add_special_tokens=False)),
                )
            actual, lowered = word_cache[word]
            kind = case_class(word)
            stats[f"word_{kind}_n"] += 1
            stats[f"word_{kind}_tokens"] += actual
            stats[f"word_{kind}_lower_tokens"] += lowered


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=15_000_000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    weights = dict(json.loads(MIX_SPEC.read_text())["phases"][MAIN_PHASE]["weights"])
    store = HARRIER_2026_08_16_STORE_US_EAST_06A.adopt_source
    tokenizer = AutoTokenizer.from_pretrained(marin_tokenizer)
    partial_ids = {i for i in range(BOS) if "\ufffd" in tokenizer.decode([i])}
    rng = np.random.default_rng(SEED)
    word_cache: dict = {}
    mixture: collections.Counter = collections.Counter()
    partial_counts: collections.Counter = collections.Counter()
    partial_chars: dict = collections.defaultdict(collections.Counter)
    for cell, weight in sorted(weights.items(), key=lambda kv: -kv[1]):
        quota = int(args.tokens * weight)
        focus = cell in FOCUS_CELLS
        if quota < 2000 and not focus:
            continue
        cache = TreeCache.load(
            f"{store}/cluster={int(cell[1:3])}/quality={int(cell[4])}", {"input_ids": np.zeros(0, np.int32)}
        )
        docs = read_cell(cache, max(quota, FOCUS_TOKENS if focus else 0), rng)
        cell_stats: collections.Counter = collections.Counter()
        audit(docs, tokenizer, partial_ids, cell_stats, partial_counts, partial_chars, word_cache)
        print("DETAIL " + json.dumps({"cell": cell, "weight": weight, "stats": dict(cell_stats)}), flush=True)
        mixture.update(cell_stats)
    top = [
        {
            "id": token,
            "count": count,
            "piece": tokenizer.convert_ids_to_tokens(token),
            "chars": dict(partial_chars[token]),
        }
        for token, count in partial_counts.most_common(TOP_PARTIAL)
    ]
    print("PARTIAL " + json.dumps(top, ensure_ascii=False), flush=True)
    print(f"DONE tokens={mixture['tokens']}", flush=True)


if __name__ == "__main__":
    main()
