"""Sample a pinned pool of real SFT conversations for the MRCR real-trace job (local, CPU, read-only).

Reads random rows from the pinned 6164 cache catalog, decodes them, strips old think spans and keeps:
  A: conversations of 8k-60k tokens after stripping (chat: >=3 user turns; agent/SWE: >=2 assistant turns);
  thread: multi-turn chat (>=3 user turns, 1.5k-12k tokens, ASCII-dominant) used as Mode B thread A;
  filler: chat rows 1.5k-12k tokens, ASCII-dominant, used as intervening Mode B threads.
Rows are read in 32-row blocks at random offsets, at most 3 per block for A (8 for thread/filler);
each row is used at most once across buckets. Output: <out>/<bucket>.jsonl.gz plus manifest.json.
"""
import argparse, asyncio, gzip, hashlib, json, os, random, re, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from levanter.store.cache import CacheCatalog, TreeCache
from tokenizers import Tokenizer

CATALOG = Path("/mnt/storage/karan-scratchpad/task-12675-agent-traces/catalog.json")
CATALOG_SHA = "6071134b35409d7464474271344c947b8882cc1a83e6166ccf93ad8d88eeffa9"
TOKENIZER = Path("/mnt/storage/karan-scratchpad/task-12675-agent-traces/tokenizer.json")
SEED = "mrcr-real-trace-pool-20261203"
BLOCK = 32
READERS = 8
PER_BLOCK = {"thread": 8, "filler": 8}  # Mode A buckets: 3 (neighbouring rows can be near-duplicates)
S = "sft/source/"
# leaf -> (bucket, quota, max rows to read)
PLAN = [
    (S + "nemotron_sft_v3/instruction_following_chat_v3/chat", "A_chat", 1000, 80000),
    (S + "open_swe_traces/v1_1/minisweagent/qwen36_27b/scale_swe", "A_swe", 120, 600),
    (S + "open_swe_traces/v1_0/openhands/minimax_m25/swe_rebench_v2", "A_swe", 100, 600),
    (S + "nemotron_sft_v3/swe_v1/r2e_gym", "A_swe", 100, 600),
    (S + "open_swe_traces/v1_1/sweagent/qwen36_27b/scale_swe", "A_swe", 80, 600),
    (S + "nemotron_sft_v3/agentic_v1/interactive_agent", "A_agent", 120, 6000),
    (S + "nemotron_sft_v3/agentic_v1/tool_calling", "A_agent", 80, 8000),
    (S + "nemotron_sft_v3/agentic_v2/interactive_agent", "A_agent", 80, 6000),
    (S + "nemotron_sft_v3/opencode_v1/question_tool", "A_opencode", 150, 6000),
    (S + "nemotron_sft_v3/instruction_following_chat_v3/chat", "thread", 1300, 30000),
    (S + "nemotron_sft_v3/instruction_following_chat_v3/chat", "filler", 5000, 40000),
    (S + "nemotron_sft_v3/instruction_following_chat_v2/reasoning_off", "filler", 2500, 40000),
    (S + "ultrachat-persona-conversations", "filler", 1500, 40000),
]
HDR = re.compile(r"<\|start_header_id\|>(\w+)<\|end_header_id\|>")
THINK = re.compile(r"<\|start_think\|>.*?<\|end_think\|>", re.S)
HEADER_LINE = re.compile(r"^Reasoning: /\w+\s*$", re.M)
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
        body = body.strip()
        if role == "system" and not body:
            continue
        out.append(dict(role=role, content=body))
    return out or None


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

    def read_block(store, start, stop):
        rows = list(range(start, stop))
        return rows, asyncio.run(store.get_batch(rows))

    def run(item):
        leaf, bucket, quota, budget = item
        entry = cat[leaf]
        store = TreeCache(entry.cache_dir, {"input_ids": np.zeros(0, np.int32)}, entry.ledger)
        total = entry.ledger.total_num_rows
        k, n = slots[leaf].index(bucket), len(slots[leaf])
        lo, hi = total * k // n, total * (k + 1) // n
        rng = random.Random(f"{SEED}/{leaf}/{bucket}")
        nblocks = max(1, (hi - lo) // BLOCK)
        starts = [lo + b * BLOCK for b in rng.sample(range(nblocks), min(nblocks, max(1, budget // BLOCK)))]
        kept, read = [], 0
        with ThreadPoolExecutor(READERS) as pool:
            futures = [pool.submit(read_block, store, s, min(hi, s + BLOCK)) for s in starts]
            for fut in futures:
                if len(kept) >= quota:
                    fut.cancel()
                    continue
                rows, data = fut.result()
                in_block = 0
                for idx, rec in zip(rows, data):
                    if in_block >= PER_BLOCK.get(bucket, 3):
                        break
                    read += 1
                    msgs = parse(tok.decode(rec["input_ids"].tolist(), skip_special_tokens=False))
                    if not msgs:
                        continue
                    ntok = sum(len(tok.encode(m["content"], add_special_tokens=False).ids) + 5 for m in msgs)
                    if eligible(bucket, msgs, ntok) and len(kept) < quota:
                        kept.append(dict(row_id=f"6164/{leaf[len(S):]}/{idx}", bucket=bucket, tokens_est=ntok, messages=msgs))
                        in_block += 1
                print(json.dumps(dict(progress=bucket, leaf=leaf[len(S):], read=read, kept=len(kept))), flush=True)
        with lock:
            for row in kept:
                streams[bucket].write(json.dumps(row, ensure_ascii=False) + "\n")
            manifest.append(dict(leaf=leaf, bucket=bucket, quota=quota, kept=len(kept), read=read, rows=[lo, hi]))
            print(json.dumps(manifest[-1]), flush=True)

    with ThreadPoolExecutor(len(PLAN)) as pool:
        list(pool.map(run, PLAN))
    for b, s in streams.items():
        s.close()
        (args.out / f"{b}.jsonl.gz.part").replace(args.out / f"{b}.jsonl.gz")
    (args.out / "manifest.json").write_text(json.dumps(dict(seed=SEED, catalog_sha256=CATALOG_SHA, leaves=manifest), indent=1))


if __name__ == "__main__":
    main()
