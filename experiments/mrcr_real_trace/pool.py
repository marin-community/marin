"""Sample a pinned pool of real SFT conversations for the MRCR real-trace job (local, CPU, read-only).

Reads random rows from the pinned V10.2 release cache catalog, decodes them, strips old think spans and keeps:
  A: conversations of 8k-60k tokens after stripping (chat: >=3 user turns; agent/SWE: >=2 assistant turns);
  thread: multi-turn chat (>=3 user turns, 1.5k-12k tokens, ASCII-dominant) used as Mode B thread A;
  filler: chat rows 1.5k-12k tokens, ASCII-dominant, used as intervening Mode B threads.
Rows are prefiltered by raw token length from the cache offsets, then drawn at random; buckets that share a
leaf take disjoint rows. Output: <out>/<bucket>.jsonl.gz plus manifest.json.
"""
import argparse, asyncio, gzip, hashlib, json, os, random, re, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from levanter.store.cache import CacheCatalog, TreeCache
from tokenizers import Tokenizer

# V10.2 release catalog (the current trained SFT mix): only rows V10.2 already trains on are used.
CATALOG = Path("/mnt/storage/karan-scratchpad/v10-2-survival-check/evidence/cache_catalog.json")
CATALOG_SHA = "41a52e338ab3b68c84632e9fc6174b1fa3e1d161d325b746618f8d899e8946fc"
CATALOG_URI = "s3://marin-us-east-08a/marin/users/benfeuer/exp3-data-mix/2026.11.25-v10-1-balanced-toolconv/release-v10.2/cache_catalog.json"
TOKENIZER = Path("/mnt/storage/karan-scratchpad/task-12675-agent-traces/tokenizer.json")
SEED = "mrcr-real-trace-pool-20261203"
READERS = 6
# raw (pre-strip) token windows used to prefilter rows from the cache offsets before download
RAW_LENGTH = {"A_chat": (10000, 120000), "A_swe": (8000, 90000), "A_opencode": (8000, 90000),
              "thread": (1500, 25000), "filler": (1500, 25000)}
S = "sft/source/"
# leaf -> (bucket, quota, max rows to read)
PLAN = [
    (S + "nemotron_sft_v3/instruction_following_chat_v3/chat", "A_chat", 1000, 30000),
    (S + "nemotron_sft_v3/swe_v1/r2e_gym", "A_swe", 80, 2000),
    (S + "nemotron_sft_v3/swe_v2/openhands_swe", "A_swe", 80, 2000),
    (S + "open_swe_traces/v1_0/openhands/minimax_m25/swe_rebench_v2", "A_swe", 60, 2000),
    (S + "open_swe_traces/v1_0/openhands/qwen35_122b/swe_rebench_v2", "A_swe", 50, 2000),
    (S + "open_swe_traces/v1_0/sweagent/minimax_m25/swe_rebench_v2", "A_swe", 60, 2000),
    (S + "open_swe_traces/v1_0/sweagent/qwen35_122b/swe_rebench_v2", "A_swe", 40, 2000),
    (S + "open_swe_traces/v1_1/sweagent/qwen36_27b/scale_swe", "A_swe", 50, 2000),
    (S + "nemotron_sft_v3/opencode_v1/question_tool", "A_opencode", 150, 6000),
    (S + "nemotron_sft_v3/instruction_following_chat_v3/chat", "thread", 1300, 30000),
    (S + "nemotron_sft_v3/instruction_following_chat_v3/chat", "filler", 5000, 40000),
    (S + "nemotron_sft_v3/instruction_following_chat_v2/reasoning_off", "filler", 2500, 40000),
    (S + "ultrachat-persona-conversations", "filler", 1500, 40000),
]
HDR = re.compile(r"<\|start_header_id\|>(\w+)<\|end_header_id\|>")
THINK = re.compile(r"<\|start_think\|>.*?<\|end_think\|>", re.S)
HEADER_LINE = re.compile(r"^Reasoning: /\w+\s*$", re.M)
SPECIAL = re.compile(r"<\|[a-z_]+\|>")
ROLES = {"system": "system", "user": "user", "assistant": "assistant", "tool": "tool", "ipython": "tool"}


def parse(text):
    parts = HDR.split(text)
    out = []
    for k in range(1, len(parts) - 1, 2):
        role = ROLES.get(parts[k])
        if role is None:
            return None
        body = THINK.sub("", parts[k + 1].replace("<|eot_id|>", "").replace("<|begin_of_text|>", ""))
        if role == "system":
            body = HEADER_LINE.sub("", body)
        body = body.strip().removesuffix("<|end_of_text|>").strip()  # document EOS after the last turn
        if SPECIAL.search(body):
            return None  # any other special-token text in a message: skip the row
        if role == "system" and not body:
            continue
        out.append(dict(role=role, content=body))
    return out or None


def clean_row(row):
    """Apply the current parse rules to an already sampled row (used to repair a pool sampled before them)."""
    msgs = []
    for m in row["messages"]:
        body = m["content"].strip().removesuffix("<|end_of_text|>").strip()
        if SPECIAL.search(body):
            return None
        msgs.append(dict(m, content=body))
    return dict(row, messages=msgs)


def eligible(bucket, msgs, ntok):
    users = sum(m["role"] == "user" for m in msgs)
    assistants = sum(m["role"] == "assistant" for m in msgs)
    if msgs[-1]["role"] != "assistant" or not any(m["role"] == "user" for m in msgs):
        return False
    if bucket == "A_chat":
        return 8000 <= ntok <= 60000 and users >= 3
    if bucket.startswith("A_"):
        return 8000 <= ntok <= 60000 and assistants >= 2
    text = "".join(m["content"] for m in msgs)
    if sum(c.isascii() for c in text) < .99 * len(text) or any(m["role"] == "tool" for m in msgs):
        return False
    if bucket == "thread":
        return 1500 <= ntok <= 12000 and users >= 3
    return 1500 <= ntok <= 12000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    os.umask(0o077)
    from dotenv import dotenv_values
    from rigging.filesystem.s3_compat import configure_coreweave_s3
    creds = dotenv_values("/home/karan/oa/marin/.env")
    os.environ.update(MARIN_CLUSTER="coreweave", AWS_ACCESS_KEY_ID=creds["CW_KEY_ID"], AWS_SECRET_ACCESS_KEY=creds["CW_KEY_SECRET"])
    configure_coreweave_s3()
    blob = CATALOG.read_bytes()
    assert hashlib.sha256(blob).hexdigest() == CATALOG_SHA
    cat = CacheCatalog.from_json(blob.decode()).splits["train"]
    tok = Tokenizer.from_file(str(TOKENIZER))
    args.out.mkdir(parents=True, exist_ok=True)
    streams = {b: gzip.open(args.out / f"{b}.jsonl.gz.part", "wt") for b in {p[1] for p in PLAN}}
    manifest, lock = [], threading.Lock()
    # buckets that share a leaf read disjoint row ranges, so no row is used twice
    slots = {}
    for leaf, bucket, _, _ in PLAN:
        slots.setdefault(leaf, []).append(bucket)

    def run(item):
        leaf, bucket, quota, budget = item
        entry = cat[leaf]
        store = TreeCache(entry.cache_dir, {"input_ids": np.zeros(0, np.int32)}, entry.ledger)
        ends = np.asarray(store._ensure_flat_field_offsets("input_ids")[1:], dtype=np.int64)
        lengths = np.diff(np.concatenate([[0], ends]))
        lo_len, hi_len = RAW_LENGTH[bucket]
        candidates = np.flatnonzero((lengths >= lo_len) & (lengths <= hi_len))
        # buckets sharing a leaf take disjoint candidates (row index modulo the number of such buckets)
        k, n = slots[leaf].index(bucket), len(slots[leaf])
        candidates = [int(i) for i in candidates if i % n == k]
        rng = random.Random(f"{SEED}/{leaf}/{bucket}")
        order = rng.sample(candidates, min(len(candidates), budget))
        kept, read = [], 0

        def fetch(rows):
            return rows, asyncio.run(store.get_batch(rows))

        with ThreadPoolExecutor(READERS) as pool:
            futures = [pool.submit(fetch, order[i:i + 64]) for i in range(0, len(order), 64)]
            for fut in futures:
                if len(kept) >= quota:
                    fut.cancel()
                    continue
                rows, data = fut.result()
                for idx, rec in zip(rows, data):
                    read += 1
                    msgs = parse(tok.decode(rec["input_ids"].tolist(), skip_special_tokens=False))
                    if not msgs:
                        continue
                    ntok = sum(len(tok.encode(m["content"], add_special_tokens=False).ids) + 5 for m in msgs)
                    if eligible(bucket, msgs, ntok) and len(kept) < quota:
                        kept.append(dict(row_id=f"v10.2/{leaf[len(S):]}/{idx}", bucket=bucket, tokens_est=ntok, messages=msgs))
                print(json.dumps(dict(progress=bucket, leaf=leaf[len(S):], read=read, kept=len(kept))), flush=True)
        with lock:
            for row in kept:
                streams[bucket].write(json.dumps(row, ensure_ascii=False) + "\n")
            manifest.append(dict(leaf=leaf, bucket=bucket, quota=quota, kept=len(kept), read=read,
                                 candidates=len(candidates), raw_length=[lo_len, hi_len]))
            print(json.dumps(manifest[-1]), flush=True)

    with ThreadPoolExecutor(len(PLAN)) as pool:
        list(pool.map(run, PLAN))
    for b, s in streams.items():
        s.close()
        (args.out / f"{b}.jsonl.gz.part").replace(args.out / f"{b}.jsonl.gz")
    (args.out / "manifest.json").write_text(json.dumps(dict(seed=SEED, catalog=CATALOG_URI, catalog_sha256=CATALOG_SHA, leaves=manifest), indent=1))


if __name__ == "__main__":
    main()
