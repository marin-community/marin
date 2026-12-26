#!/usr/bin/env python3
"""In-region inspection of openbmb/UltraData-RL-2609 at one pinned revision.

Writes a JSON summary (pin, card license, per-config row counts, field schema and
answer-shape statistics) to the Atlas lane's results prefix. Streams each config's
JSONL files from the Hub; nothing is downloaded to a laptop.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import fsspec
from huggingface_hub import HfFileSystem
from huggingface_hub.hf_api import HfApi

REPO = "openbmb/UltraData-RL-2609"
EXPECTED_REVISION = "e6ecfa733708a4c54b5a98c3ca0fd16fc6923790"
CONFIGS = {
    "Math": "data/Math/*.jsonl",
    "Knowledge": "data/Knowledge/*.jsonl",
    "Long-Context": "data/Long_Context/*.jsonl",
}
SHORT_ANSWER_MAX_CHARS = 120
BOXED_DEMAND = re.compile(r"boxed\{\}")
OPTION_BLOCK = re.compile(r"\n[a-j]: ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def answer_kind(ground_truth: object) -> str:
    if not isinstance(ground_truth, str) or not ground_truth.strip():
        return "empty_or_nonstring"
    text = ground_truth.strip()
    try:
        float(text.replace(",", ""))
    except ValueError:
        pass
    else:
        return "numeric"
    if len(text) > SHORT_ANSWER_MAX_CHARS:
        return "long_text"
    return "short_text"


def inspect_config(fs: HfFileSystem, pattern: str) -> dict[str, object]:
    paths = sorted(fs.glob(f"datasets/{REPO}/{pattern}"))
    sizes = {path: fs.info(path).get("size") for path in paths}
    rows = 0
    fields: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    empty_query = 0
    boxed_rows = 0
    option_rows = 0
    domains: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    uuids: set[str] = set()
    duplicate_uuids = 0
    query_chars = 0
    query_chars_max = 0
    samples: list[dict[str, object]] = []
    for path in paths:
        with fs.open(path, "rb") as handle:
            for line_number, raw in enumerate(handle, start=1):
                if not raw.strip():
                    continue
                row = json.loads(raw)
                rows += 1
                fields.update(row.keys())
                uuid = str(row.get("uuid", ""))
                if uuid in uuids:
                    duplicate_uuids += 1
                uuids.add(uuid)
                query, answer = row.get("query"), row.get("ground_truth")
                if not isinstance(query, str) or not query.strip():
                    empty_query += 1
                if isinstance(query, str):
                    query_chars += len(query)
                    query_chars_max = max(query_chars_max, len(query))
                    if BOXED_DEMAND.search(query):
                        boxed_rows += 1
                    if OPTION_BLOCK.search(query):
                        option_rows += 1
                kinds[answer_kind(answer)] += 1
                domains[str(row.get("domain"))] += 1
                sources[str(row.get("source"))] += 1
                if len(samples) < 3:
                    samples.append(
                        {
                            "uuid": uuid,
                            "query_head": (query or "")[:400] if isinstance(query, str) else None,
                            "query_chars": len(query) if isinstance(query, str) else None,
                            "ground_truth": (answer if isinstance(answer, str) else json.dumps(answer))[:400],
                        }
                    )
                if line_number % 5000 == 0:
                    print(f"[inspect] {path} line {line_number}", flush=True)
    return {
        "files": [{"path": path.split(f"datasets/{REPO}/", 1)[-1], "bytes": sizes[path]} for path in paths],
        "rows": rows,
        "fields": dict(fields),
        "answer_kinds": dict(kinds),
        "empty_query_rows": empty_query,
        "duplicate_uuid_rows": duplicate_uuids,
        "boxed_instruction_rows": boxed_rows,
        "option_block_rows": option_rows,
        "mean_query_chars": round(query_chars / rows, 1) if rows else None,
        "max_query_chars": query_chars_max,
        "domains": dict(domains),
        "sources": dict(sources),
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-uri", required=True)
    args = parser.parse_args()

    api = HfApi()
    info = api.dataset_info(REPO)
    revision = info.sha
    if revision != EXPECTED_REVISION:
        raise SystemExit(f"{REPO} moved: {revision} != {EXPECTED_REVISION}")
    fs = HfFileSystem()
    readme = fs.cat_file(f"datasets/{REPO}/README.md")
    license_text = fs.cat_file(f"datasets/{REPO}/LICENSE")
    card = info.card_data.to_dict() if info.card_data is not None else {}
    summary: dict[str, object] = {
        "repo": REPO,
        "pinned_revision": revision,
        "readme_sha256": sha256_bytes(readme),
        "license_file_sha256": sha256_bytes(license_text),
        "card_license": card.get("license"),
        "card_configs": [c.get("config_name") for c in card.get("configs", [])],
        "configs": {},
    }
    for name, pattern in CONFIGS.items():
        print(f"[inspect] streaming {name}", flush=True)
        summary["configs"][name] = inspect_config(fs, pattern)
        print(f"[inspect] {name}: {summary['configs'][name]['rows']} rows", flush=True)

    payload = json.dumps(summary, indent=2, sort_keys=True).encode("utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    storage = fsspec.core.url_to_fs(args.results_uri)
    store_fs, store_path = storage
    Path("/tmp").mkdir(exist_ok=True)
    with store_fs.open(store_path, "wb") as out:
        out.write(payload)
    print(f"[inspect] wrote {args.results_uri}", flush=True)


if __name__ == "__main__":
    main()
