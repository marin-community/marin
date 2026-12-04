"""Sample a pinned pool of real SFT conversations for the MRCR real-trace job (local, CPU, read-only).

Reads random rows from the pinned V10.2 release cache catalog, decodes them, strips old think spans and keeps:
  A: conversations of 8k-60k tokens after stripping (chat: >=3 user turns; agent/SWE: >=2 assistant turns);
  thread: multi-turn chat (>=3 user turns, 1.5k-12k tokens, ASCII-dominant) used as Mode B thread A;
  filler: chat rows 1.5k-12k tokens, ASCII-dominant, used as intervening Mode B threads.
Rows are prefiltered by raw token length from the cache offsets, then drawn at random; buckets that share a
leaf take disjoint rows. Output: <out>/<bucket>.jsonl.gz plus manifest.json.
"""
import argparse, asyncio, gzip, hashlib, importlib.util, json, os, random, re, threading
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
SEED = "mrcr-real-trace-pool-run4-20261204"
READERS = 6
# V10.3 IF filter (#650), applied to the original rendered row (reasoning included) before parsing: rows V10.3 drops
# are not used as sources.
IF_FILTER = Path("/mnt/storage/karan-scratchpad/burndown-v10-2-if-finance/if_v10_3_filter.py")
IF_FILTER_SHA = "1bfd2670eea374399868d0d4167c0967c2b3741910395c94096596a1e9dabc82"
S = "sft/source/"
CHAT = S + "nemotron_sft_v3/instruction_following_chat_v3/chat"
IF3 = S + "nemotron_sft_v3/instruction_following_chat_v3/instruction_following"
OFF = S + "nemotron_sft_v3/instruction_following_chat_v2/reasoning_off"
ON = S + "nemotron_sft_v3/instruction_following_chat_v2/reasoning_on"
ULTRA = S + "ultrachat-persona-conversations"
# (leaf, bucket, quota, max rows to read, raw (pre-strip) token window). The raw window prefilters rows from the cache
# offsets before download; buckets that share a leaf use disjoint windows, so no row can serve two buckets.
# run4 is mostly Mode B: Mode A supply on IF v3 chat is nearly used, so every remaining long row is read and two
# unsampled IF leaves are added as Mode A sources. All short IF v3 chat rows go to threads; fillers come from the
# other leaves. Budgets scale run3's yields (A_chat 8.6% kept of rows read, thread 10.7%, reasoning_off 65%,
# ultrachat 94%); the new leaves' yields are unknown, so their budgets are their whole window.
PLAN = [
    (CHAT, "A_chat", 6000, 80000, (10000, 120000)),
    (IF3, "A_chat", 3000, 9175, (8000, 120000)),
    (ON, "A_chat", 3000, 16609, (8000, 120000)),
    (CHAT, "thread", 20000, 200000, (1500, 9999)),
    (OFF, "filler", 150000, 240000, (1500, 25000)),
    (ULTRA, "filler", 30000, 50000, (1500, 25000)),
    (ON, "filler", 80000, 160000, (1500, 7999)),
    (IF3, "filler", 30000, 70000, (1500, 7999)),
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
    if msgs[-1]["role"] != "assistant" or not any(m["role"] == "user" for m in msgs):
        return False
    if bucket == "A_chat":
        return 8000 <= ntok <= 60000 and users >= 3
    text = "".join(m["content"] for m in msgs)
    if sum(c.isascii() for c in text) < .99 * len(text) or any(m["role"] == "tool" for m in msgs):
        return False
    if bucket == "thread":
        return 1500 <= ntok <= 12000 and users >= 3
    return 1500 <= ntok <= 12000


def load_if_filter():
    if hashlib.sha256(IF_FILTER.read_bytes()).hexdigest() != IF_FILTER_SHA:
        raise ValueError("V10.3 IF filter differs from the spec")
    spec = importlib.util.spec_from_file_location("if_v10_3_filter", IF_FILTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select_row(text, bucket, tok, if_filter):
    """The sampler's whole per-row decision on the raw rendered row: (status, messages, tokens).

    The V10.3 IF filter runs on the raw text (reasoning included) before any parsing or stripping.
    """
    if if_filter.drop_reasons(text):
        return "v10_3_if", None, 0
    msgs = parse(text)
    if not msgs:
        return "unparsed", None, 0
    ntok = sum(len(tok.encode(m["content"], add_special_tokens=False).ids) + 5 for m in msgs)
    return ("ok" if eligible(bucket, msgs, ntok) else "ineligible"), msgs, ntok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--exclude", type=Path, action="append", default=[],
                    help="earlier pool directory; none of its row_ids is sampled again")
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
    if_filter = load_if_filter()
    excluded = set()
    for folder in args.exclude:
        for path in sorted(folder.glob("*.jsonl.gz")):
            excluded.update(json.loads(line)["row_id"] for line in gzip.open(path, "rt"))
    print(json.dumps(dict(excluded_row_ids=len(excluded))), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    streams = {b: gzip.open(args.out / f"{b}.jsonl.gz.part", "wt") for b in {p[1] for p in PLAN}}
    manifest, lock = [], threading.Lock()
    windows = {}
    for leaf, _, _, _, (lo, hi) in PLAN:  # buckets sharing a leaf must use disjoint windows
        assert all(hi < a or lo > b for a, b in windows.get(leaf, [])), leaf
        windows.setdefault(leaf, []).append((lo, hi))

    def run(item):
        leaf, bucket, quota, budget, (lo_len, hi_len) = item
        entry = cat[leaf]
        store = TreeCache(entry.cache_dir, {"input_ids": np.zeros(0, np.int32)}, entry.ledger)
        ends = np.asarray(store._ensure_flat_field_offsets("input_ids")[1:], dtype=np.int64)
        lengths = np.diff(np.concatenate([[0], ends]))
        candidates = np.flatnonzero((lengths >= lo_len) & (lengths <= hi_len))
        candidates = [int(i) for i in candidates if f"v10.2/{leaf[len(S):]}/{i}" not in excluded]
        rng = random.Random(f"{SEED}/{leaf}/{bucket}")
        order = rng.sample(candidates, min(len(candidates), budget))
        kept, read, if_drops = [], 0, [0]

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
                    status, msgs, ntok = select_row(tok.decode(rec["input_ids"].tolist(), skip_special_tokens=False),
                                                    bucket, tok, if_filter)
                    if_drops[0] += status == "v10_3_if"
                    if status == "ok" and len(kept) < quota:
                        kept.append(dict(row_id=f"v10.2/{leaf[len(S):]}/{idx}", bucket=bucket, tokens_est=ntok, messages=msgs))
                print(json.dumps(dict(progress=bucket, leaf=leaf[len(S):], read=read, kept=len(kept))), flush=True)
        with lock:
            for row in kept:
                streams[bucket].write(json.dumps(row, ensure_ascii=False) + "\n")
            manifest.append(dict(leaf=leaf, bucket=bucket, quota=quota, kept=len(kept), read=read, v10_3_if_drops=if_drops[0],
                                 candidates=len(candidates), raw_length=[lo_len, hi_len]))
            print(json.dumps(manifest[-1]), flush=True)

    with ThreadPoolExecutor(len(PLAN)) as pool:
        list(pool.map(run, PLAN))
    for b, s in streams.items():
        s.close()
        (args.out / f"{b}.jsonl.gz.part").replace(args.out / f"{b}.jsonl.gz")
    (args.out / "manifest.json").write_text(json.dumps(dict(seed=SEED, catalog=CATALOG_URI, catalog_sha256=CATALOG_SHA,
                                                            excluded_from=[str(f) for f in args.exclude],
                                                            excluded_row_ids=len(excluded), leaves=manifest), indent=1))


if __name__ == "__main__":
    main()
