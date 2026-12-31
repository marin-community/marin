# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import asdict, replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from levanter.store.cache import consolidate_shard_cache_ledgers, write_levanter_cache

from experiments.grug.moe_hero_ep.launch_hero_sft import SftStore
from experiments.sft_new_mix import scan_sft_stores
from experiments.sft_new_mix.scan_sft_stores import (
    DROP_SCHEMA,
    EarlierScan,
    all_chunks,
    build_index,
    collect,
    scan_chunks,
    write_drop_list,
    write_index,
)

SHARD = "part-00000-of-00001"
VOCABULARY = [f"word{n}" for n in range(400)]
EVAL_ITEM = " ".join(VOCABULARY[100:160])
TEMPLATE = " ".join(VOCABULARY[200:230])
REFERENCE = [
    {"id": "item", "eval": "bench", "text": EVAL_ITEM},
    # The same instructions open three records of one evaluation, so they are template text.
    *({"id": f"templated-{n}", "eval": "forms", "text": f"{TEMPLATE} {VOCABULARY[300 + n]}"} for n in range(3)),
]


class WordTokenizer:
    def decode(self, ids: list[int], skip_special_tokens: bool) -> str:
        return " ".join(VOCABULARY[i] for i in ids)


def _tokens(text: str) -> np.ndarray:
    return np.array([VOCABULARY.index(word) for word in text.split()], dtype=np.int32)


def _write_store(cache_path, conversations: list[str]) -> SftStore:
    shard = cache_path / "train" / SHARD
    write_levanter_cache([{"input_ids": _tokens(text)} for text in conversations], str(shard), metadata={})
    consolidate_shard_cache_ledgers([str(shard)], str(cache_path / "train"), {"input_ids": np.zeros(0, np.int32)})
    return SftStore(str(cache_path), "tokenizer", max_length=8, packed_sequences=1)


def _scan(tmp_path, stores: dict[str, SftStore], reference: list[dict[str, str]] = REFERENCE) -> str:
    """Scan ``stores`` against ``reference`` and return the directory of the collected scan."""
    pq.write_table(pa.Table.from_pylist(reference), tmp_path / "reference.parquet")
    index = str(tmp_path / "index.npz")
    write_index(build_index(reference), index)
    chunks = all_chunks(stores)
    scan_chunks(chunks, index, "tokenizer", str(tmp_path / "chunks"), workers=0, worker_ram="1g")
    collect(chunks, str(tmp_path / "chunks"), str(tmp_path / "scan"))
    return str(tmp_path / "scan")


@pytest.fixture(autouse=True)
def word_tokenizer(monkeypatch):
    monkeypatch.setattr(scan_sft_stores, "load_tokenizer", lambda path: WordTokenizer())
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "unused")


def _drop_positions(path) -> list[tuple[str, int]]:
    table = pq.read_table(path)
    return sorted(zip(table["store"].to_pylist(), table["row"].to_pylist(), strict=True))


def test_drop_list_names_rows_that_copy_an_eval_item_and_not_rows_that_share_a_template(tmp_path):
    filler = " ".join(VOCABULARY[:40])
    conversations = [filler, f"{filler} {EVAL_ITEM}", f"{filler} {TEMPLATE} {VOCABULARY[300]}"]
    stores = {"mixed": _write_store(tmp_path / "mixed", conversations)}

    write_drop_list(_scan(tmp_path, stores), str(tmp_path / "reference.parquet"), stores, None, str(tmp_path / "drop"))

    assert _drop_positions(tmp_path / "drop") == [("mixed", 1)]


def test_drop_list_keeps_earlier_rows_of_unchanged_stores_only(tmp_path):
    kept = _write_store(tmp_path / "kept-build", [EVAL_ITEM])
    earlier_manifest = tmp_path / "earlier.json"
    old_build = replace(kept, cache_path="old-build")
    earlier_manifest.write_text(json.dumps({"stores": {"kept": asdict(kept), "rebuilt": asdict(old_build)}}))
    pair = {"shard": SHARD, "record": "item", "eval": "bench", "share": 1.0, "matched": 48, "run": 60, "alpha": 60}
    earlier_pairs = [{"store": "kept", "row": 7, **pair}, {"store": "rebuilt", "row": 9, **pair}]
    pq.write_table(pa.Table.from_pylist(earlier_pairs, schema=DROP_SCHEMA), tmp_path / "earlier.parquet")
    earlier = EarlierScan(str(earlier_manifest), str(tmp_path / "earlier.parquet"))
    rebuilt = _write_store(tmp_path / "new-build", [EVAL_ITEM])
    # The scan also reads the unchanged store; its rows still come only from the earlier drop list.
    scan = _scan(tmp_path, {"rebuilt": rebuilt, "kept": kept})
    reference = str(tmp_path / "reference.parquet")

    write_drop_list(scan, reference, {"kept": kept, "rebuilt": rebuilt}, earlier, str(tmp_path / "drop"))

    assert _drop_positions(tmp_path / "drop") == [("kept", 7), ("rebuilt", 0)]

    added = {"kept": kept, "rebuilt": rebuilt, "added": replace(kept, cache_path="added-build")}
    with pytest.raises(ValueError, match="not finished"):
        write_drop_list(scan, reference, added, earlier, str(tmp_path / "drop"))


def test_drop_list_verifies_a_copy_that_follows_an_earlier_match_by_more_than_a_snippet(tmp_path, monkeypatch):
    monkeypatch.setattr(scan_sft_stores, "SNIPPET_CHARS", 1_000)
    later_item = " ".join(VOCABULARY[330:390])
    reference = [*REFERENCE, {"id": "later", "eval": "bench", "text": later_item}]
    filler = " ".join(VOCABULARY[:40] * 5)
    # Half of one eval item, then text longer than a snippet, then a whole copy of another.
    conversation = f"{' '.join(VOCABULARY[100:130])} {filler} {later_item}"
    stores = {"long": _write_store(tmp_path / "long", [conversation])}
    scan = _scan(tmp_path, stores, reference)

    write_drop_list(scan, str(tmp_path / "reference.parquet"), stores, None, str(tmp_path / "drop"))

    assert sorted(pq.read_table(tmp_path / "drop")["record"].to_pylist()) == ["item", "later"]


def test_rescan_into_the_same_directory_reads_only_the_current_store_build_and_index(tmp_path):
    reference = str(tmp_path / "reference.parquet")
    copied = {"store": _write_store(tmp_path / "first-build", [EVAL_ITEM])}
    _scan(tmp_path, copied)
    # The rebuilt store has the same name, shard and row positions but no eval text.
    clean = {"store": _write_store(tmp_path / "second-build", [" ".join(VOCABULARY[:60])])}

    write_drop_list(_scan(tmp_path, clean), reference, clean, None, str(tmp_path / "drop"))

    assert _drop_positions(tmp_path / "drop") == []

    # A chunk written with another index is scanned again rather than reused.
    wider = [*REFERENCE, {"id": "other", "eval": "bench", "text": " ".join(VOCABULARY[:60])}]
    write_drop_list(_scan(tmp_path, clean, wider), reference, clean, None, str(tmp_path / "drop"))

    assert _drop_positions(tmp_path / "drop") == [("store", 0)]
