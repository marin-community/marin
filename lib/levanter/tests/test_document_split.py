# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import haliax as hax
import jax
import numpy as np

from levanter.data.text.datasets import DatasetComponent, LmDataConfig
from levanter.data.text.formats import PrebuiltLmDatasetFormat, TextLmDatasetFormat
from levanter.store.cache import write_levanter_cache

DOC_END = 1
VOCAB_SIZE = 4096
"""Token ids stay below this, inside the test tokenizer's vocabulary."""
Pos = hax.Axis("position", 64)


def _document(i: int, length: int) -> tuple[int, ...]:
    """A document of distinct content: its id, then filler tokens, then DOC_END."""
    return (2 + i,) + tuple(2 + (i * 7 + j) % (VOCAB_SIZE - 2) for j in range(length - 2)) + (DOC_END,)


def _build(
    root, docs: list[tuple[int, ...]], fmt, tokenizer: str, loss_weights: list[np.ndarray] | None = None
) -> LmDataConfig:
    rows = [{"input_ids": np.array(doc, dtype=np.int32)} for doc in docs]
    if loss_weights is not None:
        for row, weights in zip(rows, loss_weights, strict=True):
            row["loss_weights"] = weights
    write_levanter_cache(rows, str(root), metadata={})
    return LmDataConfig(
        components={"src": DatasetComponent(cache_dir=str(root), format=fmt, pack=True, flat_cache=True)},
        tokenizer=tokenizer,
        validation_document_fraction={"src": 0.2},
    )


def _documents_in(examples) -> list[tuple[int, ...]]:
    """Split every example's tokens at DOC_END, dropping padding."""
    docs = []
    for tokens in examples:
        tokens = np.asarray(tokens)
        ends = np.flatnonzero(tokens == DOC_END)
        start = 0
        for end in ends:
            docs.append(tuple(int(t) for t in tokens[start : end + 1]))
            start = end + 1
    return docs


def _split(config: LmDataConfig) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    train = config.train_sets(Pos, key=jax.random.PRNGKey(0))["src"].as_sync_dataset()
    validation = config.validation_sets(Pos)["src"].as_sync_dataset()
    train_tokens = (train[i].tokens for i in range(len(train)))
    validation_tokens = (validation[i].tokens.array for i in range(len(validation)))
    return _documents_in(train_tokens), _documents_in(validation_tokens)


def _rebuilt(
    docs: list[tuple[int, ...]], rng: np.random.Generator, first_new_id: int, length: int | None = None
) -> list[tuple[int, ...]]:
    """Delete a tenth of the documents, append new ones (of ``length`` tokens, or varied), and reorder."""
    kept = [doc for i, doc in enumerate(docs) if i % 10 != 3]
    added = [_document(first_new_id + i, length or 8 + i % 20) for i in range(40)]
    rebuilt = kept + added
    rng.shuffle(rebuilt)
    return rebuilt


def test_packed_documents_keep_their_side_across_rebuilds(tmp_path, local_gpt2_tokenizer_path):
    rng = np.random.default_rng(0)
    docs = [_document(i, 8 + i % 23) for i in range(300)]
    train, validation = _split(_build(tmp_path / "v1", docs, TextLmDatasetFormat(), local_gpt2_tokenizer_path))

    assert sorted(train + validation) == sorted(docs)
    assert set(train).isdisjoint(validation)
    assert 0.1 < len(validation) / len(docs) < 0.3

    held_out_dup, train_dup = validation[0], train[0]
    rebuilt = _rebuilt(docs, rng, first_new_id=1000) + [held_out_dup, train_dup]
    train2, validation2 = _split(_build(tmp_path / "v2", rebuilt, TextLmDatasetFormat(), local_gpt2_tokenizer_path))

    assert sorted(train2 + validation2) == sorted(rebuilt)
    assert set(train2).isdisjoint(validation2)
    surviving = set(docs) & set(rebuilt)
    assert {doc for doc in surviving if doc in validation} == {doc for doc in surviving if doc in validation2}
    assert validation2.count(held_out_dup) == 2 and train2.count(train_dup) == 2


def test_prebuilt_rows_keep_their_side_across_rebuilds(tmp_path, local_gpt2_tokenizer_path):
    rng = np.random.default_rng(1)
    rows = [_document(i, Pos.size) for i in range(200)]
    fmt = PrebuiltLmDatasetFormat()
    train, validation = _split(_build(tmp_path / "v1", rows, fmt, local_gpt2_tokenizer_path))

    assert sorted(train + validation) == sorted(rows)

    rebuilt = _rebuilt(rows, rng, first_new_id=1000, length=Pos.size)
    train2, validation2 = _split(_build(tmp_path / "v2", rebuilt, fmt, local_gpt2_tokenizer_path))

    assert sorted(train2 + validation2) == sorted(rebuilt)
    surviving = set(rows) & set(rebuilt)
    assert {row for row in surviving if row in validation} == {row for row in surviving if row in validation2}


def test_loss_weight_changes_keep_membership(tmp_path, local_gpt2_tokenizer_path):
    rows = [_document(i, Pos.size) for i in range(200)]
    fmt = PrebuiltLmDatasetFormat(loss_weights_key="loss_weights")
    ones = [np.ones(Pos.size, dtype=np.float32) for _ in rows]
    halves = [np.full(Pos.size, 0.5 if i % 2 else 0.0, dtype=np.float32) for i in range(len(rows))]
    _, validation = _split(_build(tmp_path / "v1", rows, fmt, local_gpt2_tokenizer_path, ones))
    _, validation2 = _split(_build(tmp_path / "v2", rows, fmt, local_gpt2_tokenizer_path, halves))

    assert validation and sorted(validation) == sorted(validation2)
