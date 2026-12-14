# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner
from levanter.store.cache import TreeCache

from experiments.data_belay import lookahead
from experiments.data_belay.lookahead import EXEMPLAR

LEDGER = "shard_ledger.json"
# (tokens, score, prior loss) of each doc of one cell, in doc order: 30 tokens in all.
DOCS = [(8, -0.50, 3.0), (2, -0.10, 1.0), (6, -0.40, 2.5), (4, -0.05, 1.5), (10, -0.30, 2.0)]


@pytest.fixture
def scored_root(tmp_path) -> str:
    """A `select` output root with the saved scores of one cell; doc i is the token i repeated."""
    cell = tmp_path / "cell"
    lookahead._write_cache(str(cell), [np.full(n, i, dtype=np.int32) for i, (n, _, _) in enumerate(DOCS)])
    # Split the cell into two shards, with per-shard counts, as in the tokenize pipeline's caches.
    ledger = json.loads((cell / LEDGER).read_text())
    ledger["shard_rows"] = {"s0": 2, "s1": 3}
    ledger["finished_shards"] = ["s0", "s1"]
    ledger["field_counts_by_shard"] = {"s0": {"input_ids": 10}, "s1": {"input_ids": 20}}
    (cell / LEDGER).write_text(json.dumps(ledger))
    table = pa.table(
        {
            "cell": [str(cell)] * len(DOCS),
            "doc": list(range(len(DOCS))),
            "tokens": [n for n, _, _ in DOCS],
            "score": [s for _, s, _ in DOCS],
            "prior_loss": [p for _, _, p in DOCS],
        }
    )
    root = tmp_path / "arms"
    (root / "scores").mkdir(parents=True)
    pq.write_table(table, root / "scores" / "base.parquet")
    return str(root)


def _rebuild(root: str, *args: str) -> None:
    result = CliRunner().invoke(
        lookahead.cli, ["rebuild", "--root", root, "--unit", "base", *args], catch_exceptions=False
    )
    assert result.exit_code == 0


def _arm_docs(path: str) -> list[list[int]]:
    cache = TreeCache.load(path, EXEMPLAR)
    return [row["input_ids"].tolist() for row in cache.get_batch_sync(slice(0, len(cache)))]


def test_rebuild_writes_the_lowest_scored_and_the_shortest_docs_until_half_the_tokens(scored_root):
    _rebuild(scored_root, "bottom", "short")

    # Docs 0 (score -0.50) and 2 (-0.40) hold 14 of the 15 tokens, so doc 4 (-0.30) also goes in, in doc order.
    assert _arm_docs(f"{scored_root}/bottom/base") == [[0] * 8, [2] * 6, [4] * 10]
    # Shortest first: docs 1, 3 and 2 hold 12 tokens, so doc 0 (8 tokens) also goes in.
    assert _arm_docs(f"{scored_root}/short/base") == [[0] * 8, [1] * 2, [2] * 6, [3] * 4]


def test_rebuild_names_an_arm_by_the_fraction_of_tokens_that_it_keeps(scored_root):
    _rebuild(scored_root, "--fraction", "0.25", "bottom")

    # A quarter of 30 tokens: doc 0 (8 tokens, the lowest score) holds it alone.
    assert _arm_docs(f"{scored_root}/bottom-f25/base") == [[0] * 8]


def test_rebuild_samples_a_shuffled_bottom_arm_only_from_the_bottom_half(scored_root):
    _rebuild(scored_root, "--fraction", "0.25", "bottom-shuffled")

    # The bottom half is docs 0, 2 and 4; a quarter of the tokens (7.5) is a random part of it.
    docs = _arm_docs(f"{scored_root}/bottom-shuffled-f25/base")
    assert {d[0] for d in docs} <= {0, 2, 4}
    assert sum(len(d) for d in docs) >= 7.5
