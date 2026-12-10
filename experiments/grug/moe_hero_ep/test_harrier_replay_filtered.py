# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import random
import string
from pathlib import Path

import numpy as np
import pytest
from fray.local_backend import LocalClient
from fray.types import ResourceConfig
from levanter.store.cache import TreeCache, write_levanter_cache
from tokenizers import Tokenizer
from zephyr.context import ZephyrContext

from experiments.grug.moe_hero_ep import harrier_replay_filtered
from experiments.grug.moe_hero_ep.harrier_length_stats import write_length_stats
from experiments.grug.moe_hero_ep.harrier_replay_filtered import (
    ReplayFilterConfig,
    cell_slice_tokens,
    slice_blocks,
    write_filtered_replay,
)

TOKENIZER = Path(__file__).parents[3] / "lib/levanter/tests/gpt2_tokenizer.json"
MARKER = "<|endoftext|>"
PAYLOAD = "a1BdG5/+0c=" * 400


@pytest.fixture
def zephyr_context(tmp_path):
    client = LocalClient()
    context = ZephyrContext(
        client=client,
        max_workers=2,
        resources=ResourceConfig(cpu=1, ram="512m"),
        chunk_storage_prefix=str(tmp_path / "chunks"),
        name="replay-filter-test",
    )
    yield context
    context.shutdown()
    client.shutdown(wait=True)


def test_slice_size_follows_the_long_partition():
    # Without long documents the cell needs only its share of the draws.
    assert cell_slice_tokens(1000, 0, 0.5, 400, skew=4) == 200
    # Skew reads long documents four times as often, so the slice grows until they last.
    assert cell_slice_tokens(600, 400, 0.5, 400, skew=4) == 364
    assert cell_slice_tokens(600, 400, 0.5, 4000, skew=4) == 1000


def test_blocks_are_spread_over_the_cell_without_overlap():
    blocks = slice_blocks(rows=1000, tokens=8000, slice_tokens=800, blocks=10)
    assert blocks == [(start, start + 10) for start in range(0, 1000, 100)]
    assert slice_blocks(rows=3, tokens=30, slice_tokens=30, blocks=10) == [(0, 1), (1, 2), (2, 3)]
    assert slice_blocks(rows=0, tokens=0, slice_tokens=0, blocks=10) == []


def test_writes_a_filtered_slice_of_each_cell(tmp_path, monkeypatch, zephyr_context):
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    monkeypatch.setattr(harrier_replay_filtered, "_load_tokenizer", lambda _: tokenizer)

    def encode(text):
        return np.array(tokenizer.encode(MARKER + text + MARKER).ids, dtype=np.int32)

    rng = random.Random(5)

    def sentence(words):
        return " ".join("".join(rng.choices(string.ascii_lowercase, k=rng.randint(2, 9))) for _ in range(words)) + ". "

    # Varied text, so the repetition rule keeps every one of these documents.
    prose = [encode("".join(sentence(12) for _ in range(3 + index % 4))) for index in range(40)]
    payload = encode(PAYLOAD)
    store = tmp_path / "store"
    documents = {"c01q0": prose, "c02q3": [payload if index % 2 else document for index, document in enumerate(prose)]}
    for cell, rows in documents.items():
        path = store / f"cluster={int(cell[1:3])}/quality={cell[4]}"
        write_levanter_cache([{"input_ids": row} for row in rows], str(path), metadata={})
    stats = tmp_path / "stats"
    write_length_stats(
        str(stats), str(store), tuple(documents), thresholds=(65_536,), chunk_rows=8, zephyr_context=zephyr_context
    )
    tokens = {cell: sum(map(len, rows)) for cell, rows in documents.items()}
    config = ReplayFilterConfig(
        output_path=str(tmp_path / "filtered"),
        store=str(store),
        stats_path=str(stats),
        # The draws ask for half of the first cell and all of the second.
        weights=(("c01q0", tokens["c01q0"] / 2), ("c02q3", tokens["c02q3"])),
        draw_tokens=tokens["c01q0"] // 2 + tokens["c02q3"],
        skew=4,
        tokenizer="unused",
        document_markers=(MARKER,),
    )
    write_filtered_replay(config, blocks=8, part_tokens=tokens["c01q0"] // 8, context=zephyr_context)

    def read(cell):
        cache = TreeCache.load(
            str(tmp_path / f"filtered/cluster={int(cell[1:3])}/quality={cell[4]}"), {"input_ids": payload}
        )
        return [row["input_ids"] for row in cache.get_batch_sync(range(len(cache)))]

    sliced = read("c01q0")
    assert 0.35 * tokens["c01q0"] < sum(map(len, sliced)) < 0.65 * tokens["c01q0"]
    assert {row.tobytes() for row in sliced} <= {row.tobytes() for row in prose}
    # Parts interleave the blocks, so the documents come back in a different order.
    assert sorted(row.tobytes() for row in read("c02q3")) == sorted(row.tobytes() for row in prose[::2])
