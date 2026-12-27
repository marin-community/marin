# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit how the Marin tokenizer serves the mvb-d2048 main-phase mixture.

Reads documents from every Harrier cell (``--tokens`` in proportion to the main-phase weights, plus a floor of
``--floor`` tokens per cell), decodes them and prints one ``RESULT`` JSON line per cell with: bytes, characters,
words and tokens; token mass by vocabulary category; special-token placement; decode/re-encode round-trip
failures; bytes per token by the document's dominant script; and characters and tokens inside pathological
patterns (URLs, base64, hex, DNA, LaTeX, tables, character runs, long numbers, emoji). It also prints example
documents and spans so each finding can be checked by eye, and optionally the same counts under a reference
tokenizer.

    python -m experiments.grug.fast_track.tokenizer_audit --tokens 40000000 --floor 60000
"""

import argparse
import collections
import json
import logging
import re
from pathlib import Path

import numpy as np
from levanter.store.cache import TreeCache
from transformers import AutoTokenizer

from experiments.grug.fast_track.launch import MARIN_TOKENIZER_VOCAB
from experiments.grug.moe_hero_ep.harrier_mix_2026_08_18 import HARRIER_2026_08_16_STORE_US_EAST_06A
from experiments.marin_tokenizer import marin_tokenizer

logger = logging.getLogger(__name__)

MIX_SPEC = Path(__file__).parents[1] / "moe_hero_ep" / "harrier_mix_2026_08_18.json"
MAIN_PHASE = 1
ROWS_PER_READ = 256
SEED = 0
BOS = 128000
EOS = 128001
SPACE = 220
SNIPPETS_PER_CLUSTER = 3
EXAMPLES_PER_PATTERN = 6
WORD_SAMPLE_DOCS = 40

PATTERNS = {
    "url": re.compile(r"https?://\S+"),
    "base64": re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{40,}={0,2}"),
    "hex": re.compile(r"(?<![0-9A-Za-z])(?:0x)?[0-9a-fA-F]{16,}(?![0-9A-Za-z])"),
    "dna": re.compile(r"[ACGTN]{30,}|[acgtn]{30,}"),
    "latex_cmd": re.compile(r"\\[A-Za-z]+"),
    "md_table_row": re.compile(r"(?m)^\|.*\|[ \t]*$"),
    "char_run": re.compile(r"(\S)\1{9,}"),
    "long_number": re.compile(r"(?<![\d.])\d{6,}(?![\d.])"),
    "decimal": re.compile(r"(?<![\d.])\d+\.\d{3,}"),
    "year": re.compile(r"(?<!\d)(?:1[5-9]|20)\d\d(?!\d)"),
    "emoji": re.compile("[\U0001f300-\U0001faff\u2600-\u27bf]+"),
    "indent_line": re.compile(r"(?m)^(?: {2,}|\t+)\S"),
    "smiles": re.compile(r"(?<!\S)[CNOScnos0-9=#()\[\]@+\-/\\]{20,}(?!\S)"),
}

SCRIPT_RANGES = [
    ("LATIN", 0x0041, 0x024F),
    ("GREEK", 0x0370, 0x03FF),
    ("CYRILLIC", 0x0400, 0x052F),
    ("HEBREW", 0x0590, 0x05FF),
    ("ARABIC", 0x0600, 0x06FF),
    ("DEVANAGARI", 0x0900, 0x097F),
    ("BENGALI", 0x0980, 0x09FF),
    ("TAMIL", 0x0B80, 0x0BFF),
    ("THAI", 0x0E00, 0x0E7F),
    ("GEORGIAN", 0x10A0, 0x10FF),
    ("HANGUL", 0x1100, 0x11FF),
    ("JA_KANA", 0x3040, 0x30FF),
    ("CJK", 0x3400, 0x9FFF),
    ("HANGUL", 0xAC00, 0xD7AF),
    ("CJK", 0xF900, 0xFAFF),
    ("EMOJI", 0x1F300, 0x1FAFF),
]


def script_table() -> np.ndarray:
    table = np.full(0x20000, "OTHER", dtype=object)
    for name, lo, hi in SCRIPT_RANGES:
        table[lo : hi + 1] = name
    return table


def dominant_script(text: str, table: np.ndarray) -> str:
    codes = np.frombuffer(text.encode("utf-32-le"), np.uint32)
    codes = codes[codes >= 0x41]
    codes = codes[codes < len(table)]
    if len(codes) == 0:
        return "NONE"
    names, counts = np.unique(table[codes], return_counts=True)
    best = int(np.argmax(counts))
    if counts[best] < 0.6 * len(codes):
        return "MIXED"
    return str(names[best])


def token_categories(texts: list[str]) -> np.ndarray:
    """One category per vocabulary id, from its decoded string."""
    cats = []
    for i, text in enumerate(texts):
        if i >= BOS:
            cats.append("special")
        elif "\ufffd" in text:
            cats.append("partial_utf8")
        elif text == " ":
            cats.append("lone_space")
        elif text.strip(" \t") == "" and text:
            cats.append("space_run" if " " in text else "tab_run")
        elif text.strip() == "":
            cats.append("newline_ws")
        elif text.isdigit() and text.isascii():
            cats.append(f"digits{len(text)}")
        elif not any(ch.isalnum() for ch in text):
            cats.append("punct")
        elif text[0] in " \t" and text[1:].isalpha():
            cats.append("space_word")
        elif text.isalpha():
            cats.append("bare_letters")
        elif text[0].isalnum():
            cats.append("bare_mixed")
        elif text[0] not in " \t\n" and text[1:].isalpha():
            cats.append("punct_word")
        else:
            cats.append("other")
    return np.array(cats)


def read_cell(cache: TreeCache, quota: int, rng: np.random.Generator) -> list[np.ndarray]:
    """About ``quota`` tokens of whole documents, from random runs of ``ROWS_PER_READ`` rows."""
    dataset = cache.as_sync_dataset()
    rows = len(dataset)
    docs: list[np.ndarray] = []
    total = 0
    while total < quota:
        start = int(rng.integers(0, max(1, rows - ROWS_PER_READ)))
        batch = cache.get_batch_sync(list(range(start, min(rows, start + ROWS_PER_READ))))
        for example in batch:
            ids = np.asarray(example["input_ids"], np.int64)
            docs.append(ids)
            total += len(ids)
            if total >= quota:
                break
    return docs


def word_split_stats(texts: list[str], tokenizer, cache: dict) -> collections.Counter:
    """Per ASCII word occurrence: whether it follows a space, and how many tokens it costs in its real context
    (with its one-character prefix) versus the space-prefixed form."""
    stats: collections.Counter = collections.Counter()
    for text in texts:
        for match in re.finditer(r"[A-Za-z]+", text):
            start = match.start()
            prefix = text[start - 1] if start > 0 else "\n"
            word = match.group()
            if prefix.isalnum():
                continue
            context = prefix if prefix in " \t" or not prefix.isspace() else ""
            key = (context, word)
            if key not in cache:
                in_context = len(tokenizer.encode(context + word, add_special_tokens=False))
                if context and context != " ":
                    in_context -= len(tokenizer.encode(context, add_special_tokens=False))
                spaced = len(tokenizer.encode(" " + word, add_special_tokens=False))
                cache[key] = (in_context, spaced)
            in_context, spaced = cache[key]
            kind = "space" if context == " " else ("line_start" if context == "" else "after_punct")
            stats[f"{kind}_n"] += 1
            stats[f"{kind}_tokens"] += in_context
            stats[f"{kind}_spaced_tokens"] += spaced
            stats[f"{kind}_worse"] += in_context > spaced
    return stats


def audit_cell(cell, docs, tokenizer, categories, table, reference, word_cache, rng) -> dict:
    texts = tokenizer.batch_decode(docs, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    ids = np.concatenate(docs)
    lengths = np.array([len(d) for d in docs])
    out: dict = {"cell": cell, "docs": len(docs), "tokens": len(ids)}
    out["bytes"] = sum(len(t.encode("utf-8")) for t in texts)
    out["chars"] = sum(len(t) for t in texts)
    out["words"] = sum(len(t.split()) for t in texts)
    out["doc_len_p50"] = int(np.median(lengths))
    out["doc_len_p99"] = int(np.quantile(lengths, 0.99))
    names, counts = np.unique(categories[ids], return_counts=True)
    out["category_tokens"] = {str(n): int(c) for n, c in zip(names, counts, strict=True)}

    first = np.array([d[0] for d in docs])
    last = np.array([d[-1] for d in docs])
    inner = np.concatenate([d[1:-1] for d in docs])
    out["bos_first"] = int((first == BOS).sum())
    out["eos_last"] = int((last == EOS).sum())
    out["inner_special"] = int((inner >= BOS).sum())
    out["fffd_docs"] = sum("\ufffd" in t for t in texts)
    out["fffd_chars"] = sum(t.count("\ufffd") for t in texts)

    # The token after a lone space: a number or emoji cannot carry its own leading space.
    after_space = ids[1:][ids[:-1] == SPACE]
    names, counts = np.unique(categories[after_space], return_counts=True)
    out["after_lone_space"] = {str(n): int(c) for n, c in zip(names, counts, strict=True)}

    mismatched, mismatch_tokens = 0, 0
    encoded = tokenizer(texts, add_special_tokens=False)["input_ids"]
    for doc, re_ids in zip(docs, encoded, strict=True):
        body = doc[(doc != BOS) & (doc != EOS)]
        if len(body) != len(re_ids) or not np.array_equal(body, re_ids):
            mismatched += 1
            mismatch_tokens += len(body) - len(re_ids)
            if mismatched <= 2:
                diff = next((k for k in range(min(len(body), len(re_ids))) if body[k] != re_ids[k]), None)
                if diff is not None:
                    stored = tokenizer.convert_ids_to_tokens(body[max(0, diff - 3) : diff + 4].tolist())
                    fresh = tokenizer.convert_ids_to_tokens(re_ids[max(0, diff - 3) : diff + 4])
                    print(f"ROUNDTRIP {cell} stored={stored} reencoded={fresh}", flush=True)
    out["roundtrip_mismatch_docs"] = mismatched
    out["roundtrip_token_delta"] = int(mismatch_tokens)

    by_script: dict = collections.defaultdict(lambda: [0, 0, 0, 0])
    for doc, text in zip(docs, texts, strict=True):
        entry = by_script[dominant_script(text, table)]
        entry[0] += 1
        entry[1] += len(doc) - 2
        entry[2] += len(text.encode("utf-8"))
        entry[3] += len(text)
    out["by_script"] = {k: v for k, v in by_script.items()}

    pattern_stats = {}
    for name, pattern in PATTERNS.items():
        spans = [m.group() for t in texts for m in pattern.finditer(t)]
        span_tokens = tokenizer(spans, add_special_tokens=False)["input_ids"] if spans else []
        pattern_stats[name] = [len(spans), sum(len(s) for s in spans), sum(len(x) for x in span_tokens)]
        if spans and cell.endswith(("q3", "q4")):
            for k in rng.choice(len(spans), min(2, len(spans)), replace=False):
                print(f"PATTERN {name} {cell} {spans[k][:120]!r} -> {len(span_tokens[k])} tokens", flush=True)
    out["patterns"] = pattern_stats

    sample = [texts[k] for k in rng.choice(len(texts), min(WORD_SAMPLE_DOCS, len(texts)), replace=False)]
    out["words_ctx"] = dict(word_split_stats(sample, tokenizer, word_cache))

    if reference is not None:
        out["reference_tokens"] = sum(len(x) for x in reference(texts, add_special_tokens=False)["input_ids"])
    return out, texts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=40_000_000)
    parser.add_argument("--floor", type=int, default=60_000)
    parser.add_argument("--reference-tokenizer", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    spec = json.loads(MIX_SPEC.read_text())
    weights = dict(spec["phases"][MAIN_PHASE]["weights"])
    store = HARRIER_2026_08_16_STORE_US_EAST_06A.adopt_source
    tokenizer = AutoTokenizer.from_pretrained(marin_tokenizer)
    reference = AutoTokenizer.from_pretrained(args.reference_tokenizer) if args.reference_tokenizer else None
    vocab = MARIN_TOKENIZER_VOCAB
    vocab_texts = [tokenizer.decode([i]) for i in range(vocab)]
    categories = token_categories(vocab_texts)
    table = script_table()
    rng = np.random.default_rng(SEED)
    word_cache: dict = {}
    read = 0
    shown_clusters: collections.Counter = collections.Counter()
    for cell, weight in sorted(weights.items(), key=lambda kv: -kv[1]):
        quota = max(args.floor, int(args.tokens * weight))
        cache = TreeCache.load(
            f"{store}/cluster={int(cell[1:3])}/quality={int(cell[4])}", {"input_ids": np.zeros(0, np.int32)}
        )
        docs = read_cell(cache, quota, rng)
        result, texts = audit_cell(cell, docs, tokenizer, categories, table, reference, word_cache, rng)
        result["weight"] = weight
        read += result["tokens"]
        print("RESULT " + json.dumps(result), flush=True)
        cluster = cell[:3]
        while shown_clusters[cluster] < SNIPPETS_PER_CLUSTER:
            text = texts[int(rng.integers(len(texts)))]
            print(f"SNIPPET {cell} {text[:300]!r}", flush=True)
            shown_clusters[cluster] += 1
        logger.info("cell %s weight=%.4f quota=%d total_read=%d", cell, weight, quota, read)
    print(f"DONE tokens={read}", flush=True)


if __name__ == "__main__":
    main()
