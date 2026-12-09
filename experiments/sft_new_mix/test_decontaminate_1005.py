# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from levanter.store.cache import TreeCache, consolidate_shard_cache_ledgers, write_levanter_cache

from experiments.grug.moe_hero_ep.launch_hero_sft import SftStore
from experiments.sft_new_mix import decontaminate_1005
from experiments.sft_new_mix.decontaminate_1005 import TOKEN_EXEMPLAR, contaminated_stores

MAX_LENGTH = 8
SHARDS = {
    "part-00000-of-00002": [[1, 2, 3], [4, 5], [6, 7, 8, 9]],
    "part-00001-of-00002": [[10], [11, 12], [13, 14, 15]],
}


def _write_store(cache_path, shards=SHARDS) -> None:
    train = cache_path / "train"
    paths = []
    for shard, conversations in shards.items():
        records = [{"input_ids": np.array(tokens, dtype=np.int32)} for tokens in conversations]
        write_levanter_cache(records, str(train / shard), metadata={})
        paths.append(str(train / shard))
    consolidate_shard_cache_ledgers(paths, str(train), TOKEN_EXEMPLAR)


def _conversations(cache_path: str) -> list[list[int]]:
    cache = TreeCache.load(f"{cache_path}/train", TOKEN_EXEMPLAR)
    return [cache[row]["input_ids"].tolist() for row in range(len(cache))]


def _record(cache_path) -> dict:
    return {"cache_path": str(cache_path), "tokenizer": "tokenizer", "max_length": MAX_LENGTH, "packed_sequences": 3}


def test_run_drops_listed_conversations_and_keeps_clean_stores(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "prefix"))
    _write_store(tmp_path / "dirty")
    _write_store(tmp_path / "clean")
    manifest = tmp_path / "manifest.json"
    stores = {"dirty": _record(tmp_path / "dirty"), "clean": _record(tmp_path / "clean")}
    manifest.write_text(json.dumps({"stores": stores, "adopted_caches": {"extra": 1}}))
    drop_list = tmp_path / "drop.parquet"
    # The second conversation of the first shard matches two evaluation records.
    pairs = [
        {"store": "dirty", "shard": "part-00000-of-00002", "row": 1, "record": "eval-a"},
        {"store": "dirty", "shard": "part-00000-of-00002", "row": 1, "record": "eval-b"},
        {"store": "dirty", "shard": "part-00001-of-00002", "row": 0, "record": "eval-a"},
        {"store": "left-out", "shard": "part-00000-of-00001", "row": 0, "record": "eval-a"},
    ]
    pq.write_table(pa.Table.from_pylist(pairs), drop_list)
    output = tmp_path / "decontaminated.json"
    arguments = ["--manifest", str(manifest), "--scanned-manifest", str(manifest), "--drop-list", str(drop_list)]
    monkeypatch.setattr(sys, "argv", ["decontaminate_1005.py", *arguments, "--manifest-output", str(output)])

    decontaminate_1005.main()

    written = json.loads(output.read_text())
    assert written["stores"]["clean"] == stores["clean"]
    assert written["adopted_caches"] == {"extra": 1}
    assert written["decontamination"]["stores"] == ["dirty"]
    dirty = written["stores"]["dirty"]
    assert dirty["cache_path"] != stores["dirty"]["cache_path"]
    assert _conversations(dirty["cache_path"]) == [[1, 2, 3], [6, 7, 8, 9], [11, 12], [13, 14, 15]]
    # Twelve tokens remain and no conversation is longer than the context of eight, so they pack into two sequences.
    assert dirty["packed_sequences"] == 2
    assert _conversations(stores["dirty"]["cache_path"]) == [c for shard in SHARDS.values() for c in shard]


def test_drop_rows_for_a_rebuilt_store_are_refused():
    scanned = {"leaf": SftStore("s3://bucket/leaf_aaaa", "tokenizer", MAX_LENGTH, 3)}
    rebuilt = {"leaf": SftStore("s3://bucket/leaf_bbbb", "tokenizer", MAX_LENGTH, 3)}
    drop_rows = {"leaf": {"part-00000-of-00001": frozenset({0})}}

    assert contaminated_stores(scanned, scanned, drop_rows) == drop_rows
    with pytest.raises(ValueError, match="Scan them again"):
        contaminated_stores(rebuilt, scanned, drop_rows)


def test_drop_rows_outside_a_shard_are_refused(tmp_path):
    _write_store(tmp_path / "store")

    with pytest.raises(ValueError, match="rows outside"):
        decontaminate_1005.decontaminate_store(
            str(tmp_path / "store"), str(tmp_path / "out"), {"part-00001-of-00002": frozenset({3})}
        )
