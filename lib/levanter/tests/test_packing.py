# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import tempfile
from typing import Generator

import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from levanter.data.loader import stack_batches
from levanter.data.packing import (
    GreedyPrepackedDataset,
    PromptCompletion,
    greedy_pack_prompt_completions,
    pack_documents,
    per_segment_correct,
    per_segment_loss,
)
from levanter.layers.attention import AttentionMask
from levanter.models.lm_model import LmExample
from levanter.store.jagged_array import JaggedArrayStore
from levanter.testing.helpers import use_test_mesh
from levanter.utils.background_iterable import BackgroundIterator


@pytest.mark.parametrize("count", [2, 3])
def test_greedy_packing_stages_cpu_batches_inside_model_mesh(count):
    if jax.default_backend() == "cpu" and jax.device_count() < 2:
        pytest.skip("Requires distinct model and staging meshes; set JAX_NUM_CPU_DEVICES=4")
    Pos, Batch = hax.Axis("pos", 4), hax.Axis("batch", 2)
    sequences = [PromptCompletion(ids=[i + 1, i + 2], prompt_length=1, segment_id=i) for i in range(count)]
    cpu = jax.local_devices(backend="cpu")[0]
    with use_test_mesh():
        packed = greedy_pack_prompt_completions(Pos, sequences, pad_token=0, max_segments_per_example=1)
        batches = list(BackgroundIterator(stack_batches(iter(packed), Pos, Batch), max_capacity=2))
        for batch in batches:
            assert all(leaf.devices() == {cpu} for leaf in jax.tree.leaves(batch))

    tokens = np.concatenate([np.asarray(batch.tokens.array) for batch in batches])
    weights = np.concatenate([np.asarray(batch.loss_weight.array) for batch in batches])
    segments = np.concatenate([np.asarray(batch.attn_mask.segment_ids[0].array) for batch in batches])
    np.testing.assert_array_equal(tokens[:count], [[i + 1, i + 2, 0, 0] for i in range(count)])
    np.testing.assert_array_equal(weights[:count], [[1, 0, 0, 0]] * count)
    np.testing.assert_array_equal(segments[:count], [[i, i, -1, -1] for i in range(count)])
    if count % Batch.size:
        np.testing.assert_array_equal(tokens[count:], 0)
        np.testing.assert_array_equal(weights[count:], 0)
        np.testing.assert_array_equal(segments[count:], -1)


def test_per_segment_loss():
    # Two segments of 3 and 2 tokens, followed by padding
    Pos = hax.Axis("pos", size=10)
    tokens = hax.named(jnp.array([1, 2, 3, 4, 5, 0, 0, 0, 0, 0]), Pos)
    segment_ids = hax.named(jnp.array([0, 0, 0, 1, 1, -1, -1, -1, -1, -1]), Pos)
    loss_weight = hax.named(jnp.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0]), Pos)

    attn_mask = AttentionMask.causal().with_segment_ids(segment_ids=segment_ids)
    packed = LmExample(tokens=tokens, loss_weight=loss_weight, attn_mask=attn_mask)

    losses = hax.named(jnp.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]), Pos)

    Segments = hax.Axis("segments", size=3)

    unique_ids, segment_losses = per_segment_loss(packed, losses, max_Segments=Segments)

    assert list(unique_ids.array) == [-1, 0, 1]
    assert list(segment_losses.array) == [0.0, 0.6, 0.9]


def test_per_segment_loss_preserves_explicit_noncontiguous_segment_ids():
    Pos = hax.Axis("pos", size=10)
    sequences = [
        PromptCompletion(ids=[1, 2, 3], prompt_length=0, segment_id=4),
        PromptCompletion(ids=[4, 5], prompt_length=0, segment_id=9),
    ]
    (packed,) = greedy_pack_prompt_completions(Pos, sequences, pad_token=0)
    packed = jax.tree_util.tree_map(lambda x: jax.device_put(x) if isinstance(x, jax.Array) else x, packed)
    losses = hax.named(jnp.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]), Pos)
    Segments = hax.Axis("segments", size=3)

    unique_ids, segment_losses = per_segment_loss(packed, losses, max_Segments=Segments)

    # Each completion's final token has no next-token target, so it carries zero loss weight.
    assert list(unique_ids.array) == [-1, 4, 9]
    np.testing.assert_allclose(segment_losses.array, [0.0, 0.3, 0.4], rtol=1e-6)


def test_segment_correct():
    # Mock segment_ids and loss_weight
    Pos = hax.Axis("pos", size=10)
    tokens = hax.named(jnp.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), Pos)
    segment_ids = hax.named(jnp.array([0, 0, 1, 1, 1, 2, 2, 2, 2, 2]), Pos)
    loss_weight = hax.named(jnp.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0]), Pos)

    # Create a packed example
    attn_mask = AttentionMask.causal().with_segment_ids(segment_ids=segment_ids)
    packed_example = LmExample(tokens=tokens, loss_weight=loss_weight, attn_mask=attn_mask)

    # Mock correctness array (True for correct, False for incorrect)
    correct = hax.named(jnp.array([True, True, True, False, True, False, True, True, True, True]), Pos)

    max_Segments = hax.Axis("segments", size=4)

    # Call the function
    unique_ids, segment_correct = per_segment_correct(packed_example, correct, max_Segments)

    assert list(unique_ids.array) == [0, 1, 2, -1]
    assert list(segment_correct.array) == [True, False, True, True]


####################################
# tests for GreedyPrepackedDataset #
####################################


# TEST 1: Single-leaf dataset.
@pytest.fixture
def simple_dataset() -> Generator[tuple[dict[str, JaggedArrayStore], dict[str, int], np.ndarray], None, None]:
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a single JaggedArrayStore with four documents.
        # Let document lengths be: 100, 200, 150, 150 tokens.
        offsets = np.array([0, 100, 300, 450, 600])
        store = JaggedArrayStore.open(tmpdir, item_rank=1, dtype=jnp.int64)

        # Fill the store with data
        for i in range(len(offsets) - 1):
            start = offsets[i]
            end = offsets[i + 1]
            data = np.arange(start, end)
            store.append(data)

        # Build dataset as a PyTree; here a dict with one key.
        dataset = {"store": store}
        # Set allowed max tokens (per leaf) as 300.
        max_length = {"store": 300}
        yield dataset, max_length, offsets


@pytest.mark.asyncio
async def test_simple_pack(simple_dataset):
    dataset, max_length, offsets = simple_dataset
    tester = GreedyPrepackedDataset(dataset, max_length)
    packs = tester._pack_indices
    # We expect, given document lengths [100,200,150,150] and budget 300,
    # that the first pack covers docs 0 and 1: token range = [offsets[0], offsets[2]) = [0,300),
    # and the second pack covers docs 2 and 3: [offsets[2], offsets[4]) = [300,600).
    assert len(packs) == 2
    pack0 = packs[0]  # Expect {"store": range(0,2)}
    pack1 = packs[1]  # Expect {"store": range(2,4)}
    assert pack0 == range(0, 2)
    assert pack1 == range(2, 4)

    # now check that we can get the data out
    batch = tester.as_sync_dataset()[0]
    data, segment_ids = batch
    expected_data = np.arange(0, 300)
    expected_segment_ids = np.concatenate([np.full(100, 0), np.full(200, 1)])  # global doc indices 0 and 1
    assert np.array_equal(data["store"], expected_data)
    assert np.array_equal(segment_ids["store"], expected_segment_ids)

    batch = tester.as_sync_dataset()[1]
    data, segment_ids = batch
    expected_data = np.arange(300, 600)
    expected_segment_ids = np.concatenate([np.full(150, 2), np.full(150, 3)])
    assert np.array_equal(data["store"], expected_data)
    assert np.array_equal(segment_ids["store"], expected_segment_ids)


def test_simple_pack_max_examples(simple_dataset):
    dataset, max_length, offsets = simple_dataset
    tester = GreedyPrepackedDataset(dataset, max_length, max_segments_per_example=1, pad_with_zeros=False)
    packs = tester._pack_indices
    # We expect, given document lengths [100,200,150,150] and budget 300,
    # that each pack covers exactly one document
    assert len(packs) == 4
    assert list(packs[0]) == [0]
    assert list(packs[1]) == [1]
    assert list(packs[2]) == [2]
    assert list(packs[3]) == [3]

    # now check that we can get the data out
    batch = tester.as_sync_dataset()[0]
    data, segment_ids = batch
    expected_data = np.arange(0, 100)  # first document
    expected_segment_ids = np.full(100, 0)  # global doc index 0
    assert np.array_equal(data["store"], expected_data)
    assert np.array_equal(segment_ids["store"], expected_segment_ids)

    batch = tester.as_sync_dataset()[1]
    data, segment_ids = batch
    expected_data = np.arange(100, 300)  # second document
    expected_segment_ids = np.full(200, 1)  # global doc index 1
    assert np.array_equal(data["store"], expected_data)
    assert np.array_equal(segment_ids["store"], expected_segment_ids)

    batch = tester.as_sync_dataset()[2]
    data, segment_ids = batch
    expected_data = np.arange(300, 450)  # third document
    expected_segment_ids = np.full(150, 2)  # global doc index 2
    assert np.array_equal(data["store"], expected_data)
    assert np.array_equal(segment_ids["store"], expected_segment_ids)

    batch = tester.as_sync_dataset()[3]
    data, segment_ids = batch
    expected_data = np.arange(450, 600)  # fourth document
    expected_segment_ids = np.full(150, 3)  # global doc index 3
    assert np.array_equal(data["store"], expected_data)
    assert np.array_equal(segment_ids["store"], expected_segment_ids)


def test_simple_pack_max_examples_padded(simple_dataset):
    dataset, max_length, offsets = simple_dataset
    tester = GreedyPrepackedDataset(dataset, max_length, max_segments_per_example=1, pad_with_zeros=True)
    packs = tester._pack_indices
    # We expect, given document lengths [100,200,150,150] and budget 300,
    # that each pack covers exactly one document
    assert len(packs) == 4
    assert list(packs[0]) == [0]
    assert list(packs[1]) == [1]
    assert list(packs[2]) == [2]
    assert list(packs[3]) == [3]

    # now check that we can get the data out, with padding
    batch = tester.as_sync_dataset()[0]
    data, segment_ids = batch
    expected_data = np.pad(np.arange(0, 100), (0, max_length["store"] - 100))  # first document padded to max_length
    expected_segment_ids = np.pad(np.full(100, 0), (0, max_length["store"] - 100), constant_values=-1)
    assert np.array_equal(data["store"], expected_data)
    assert np.array_equal(segment_ids["store"], expected_segment_ids)

    batch = tester.as_sync_dataset()[1]
    data, segment_ids = batch
    expected_data = np.pad(np.arange(100, 300), (0, max_length["store"] - 200))  # second document padded to max_length
    expected_segment_ids = np.pad(np.full(200, 1), (0, max_length["store"] - 200), constant_values=-1)
    assert np.array_equal(data["store"], expected_data)
    assert np.array_equal(segment_ids["store"], expected_segment_ids)

    batch = tester.as_sync_dataset()[2]
    data, segment_ids = batch
    expected_data = np.pad(np.arange(300, 450), (0, max_length["store"] - 150))  # third document padded to max_length
    expected_segment_ids = np.pad(np.full(150, 2), (0, max_length["store"] - 150), constant_values=-1)
    assert np.array_equal(data["store"], expected_data)
    assert np.array_equal(segment_ids["store"], expected_segment_ids)

    batch = tester.as_sync_dataset()[3]
    data, segment_ids = batch
    expected_data = np.pad(np.arange(450, 600), (0, max_length["store"] - 150))  # fourth document padded to max_length
    expected_segment_ids = np.pad(np.full(150, 3), (0, max_length["store"] - 150), constant_values=-1)
    assert np.array_equal(data["store"], expected_data)
    assert np.array_equal(segment_ids["store"], expected_segment_ids)


# TEST 2: Multi-leaf dataset.
@pytest.fixture
def multi_leaf_dataset():
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create two leaves.
        # Leaf1: document lengths: [100,200,150,150] => offsets: [0,100,300,450,600]
        # Leaf2: document lengths: [90,190,150,150]  => offsets: [0,90,280,430,580]
        offsets1 = np.array([0, 100, 300, 450, 600])
        offsets2 = np.array([0, 90, 280, 430, 580])

        store1 = JaggedArrayStore.open(tmpdir + "/store1", item_rank=1, dtype=jnp.int64)
        store2 = JaggedArrayStore.open(tmpdir + "/store2", item_rank=1, dtype=jnp.int64)

        # Fill the stores with data
        for i in range(len(offsets1) - 1):
            start = offsets1[i]
            end = offsets1[i + 1]
            data = np.arange(start, end)
            store1.append(data)

        for i in range(len(offsets2) - 1):
            start = offsets2[i]
            end = offsets2[i + 1]
            data = np.arange(start, end)
            store2.append(data)

        dataset = {"store1": store1, "store2": store2}
        # Allowed max per leaf: for store1: 300 tokens, for store2: 250 tokens.
        max_length = {"store1": 300, "store2": 250}
        yield dataset, max_length, (offsets1, offsets2)


def test_multi_leaf_pack(multi_leaf_dataset):
    dataset, max_length, _ = multi_leaf_dataset
    tester = GreedyPrepackedDataset(dataset, max_length, pad_with_zeros=False)
    packs = tester._pack_indices
    # Here the effective allowed max is computed per leaf:
    # For store1: budget = 300, for store2: budget = 250. Thus the pack must satisfy both.
    # Document lengths for store1: [100,200,150,150]; for store2: [90,190,150,150].
    # For pack 1: starting at doc0, adding doc0 yields (100 and 90) which are within allowed.
    # Trying to add doc1: store1 becomes 100+200=300 (okay) but store2 becomes 90+190=280 (>250);
    # so pack 1 covers doc0 only.
    # Similarly, pack 2 covers doc1 only; pack 3 covers doc2 only; pack 4 covers doc3 only.
    assert len(packs) == 4
    expected_docs = [[0], [1], [2], [3]]
    for pack, expected in zip(packs, expected_docs):
        assert list(pack) == expected

    # now check that we can get the data out
    batch = tester.as_sync_dataset()[0]
    data, segment_ids = batch
    expected_data1 = np.arange(0, 100)  # first document in store1
    expected_data2 = np.arange(0, 90)  # first document in store2
    expected_segment_ids1 = np.full(100, 0)  # global doc index 0
    expected_segment_ids2 = np.full(90, 0)  # global doc index 0
    assert np.array_equal(data["store1"], expected_data1)
    assert np.array_equal(data["store2"], expected_data2)
    assert np.array_equal(segment_ids["store1"], expected_segment_ids1)
    assert np.array_equal(segment_ids["store2"], expected_segment_ids2)

    batch = tester.as_sync_dataset()[1]
    data, segment_ids = batch
    expected_data1 = np.arange(100, 300)  # second document in store1
    expected_data2 = np.arange(90, 280)  # second document in store2
    expected_segment_ids1 = np.full(200, 1)  # global doc index 1
    expected_segment_ids2 = np.full(190, 1)  # global doc index 1
    assert np.array_equal(data["store1"], expected_data1)
    assert np.array_equal(data["store2"], expected_data2)
    assert np.array_equal(segment_ids["store1"], expected_segment_ids1)
    assert np.array_equal(segment_ids["store2"], expected_segment_ids2)

    batch = tester.as_sync_dataset()[2]
    data, segment_ids = batch
    expected_data1 = np.arange(300, 450)  # third document in store1
    expected_data2 = np.arange(280, 430)  # third document in store2
    expected_segment_ids1 = np.full(150, 2)  # global doc index 2
    expected_segment_ids2 = np.full(150, 2)  # global doc index 2
    assert np.array_equal(data["store1"], expected_data1)
    assert np.array_equal(data["store2"], expected_data2)
    assert np.array_equal(segment_ids["store1"], expected_segment_ids1)
    assert np.array_equal(segment_ids["store2"], expected_segment_ids2)

    batch = tester.as_sync_dataset()[3]
    data, segment_ids = batch
    expected_data1 = np.arange(450, 600)  # fourth document in store1
    expected_data2 = np.arange(430, 580)  # fourth document in store2
    expected_segment_ids1 = np.full(150, 3)  # global doc index 3
    expected_segment_ids2 = np.full(150, 3)  # global doc index 3
    assert np.array_equal(data["store1"], expected_data1)
    assert np.array_equal(data["store2"], expected_data2)
    assert np.array_equal(segment_ids["store1"], expected_segment_ids1)
    assert np.array_equal(segment_ids["store2"], expected_segment_ids2)


def test_multi_leaf_pack_padded(multi_leaf_dataset):
    dataset, max_length, _ = multi_leaf_dataset
    tester = GreedyPrepackedDataset(dataset, max_length, pad_with_zeros=True)
    packs = tester._pack_indices
    # Here the effective allowed max is computed per leaf:
    # For store1: budget = 300, for store2: budget = 250. Thus the pack must satisfy both.
    # Document lengths for store1: [100,200,150,150]; for store2: [90,190,150,150].
    # For pack 1: starting at doc0, adding doc0 yields (100 and 90) which are within allowed.
    # Trying to add doc1: store1 becomes 100+200=300 (okay) but store2 becomes 90+190=280 (>250);
    # so pack 1 covers doc0 only.
    # Similarly, pack 2 covers doc1 only; pack 3 covers doc2 only; pack 4 covers doc3 only.
    assert len(packs) == 4
    expected_docs = [[0], [1], [2], [3]]
    for pack, expected in zip(packs, expected_docs):
        assert list(pack) == expected

    # now check that we can get the data out, with padding
    batch = tester.as_sync_dataset()[0]
    data, segment_ids = batch
    expected_data1 = np.pad(
        np.arange(0, 100), (0, max_length["store1"] - 100)
    )  # first document in store1 padded to max_length
    expected_data2 = np.pad(
        np.arange(0, 90), (0, max_length["store2"] - 90)
    )  # first document in store2 padded to max_length
    expected_segment_ids1 = np.pad(np.full(100, 0), (0, max_length["store1"] - 100), constant_values=-1)
    expected_segment_ids2 = np.pad(np.full(90, 0), (0, max_length["store2"] - 90), constant_values=-1)
    assert np.array_equal(data["store1"], expected_data1)
    assert np.array_equal(data["store2"], expected_data2)
    assert np.array_equal(segment_ids["store1"], expected_segment_ids1)
    assert np.array_equal(segment_ids["store2"], expected_segment_ids2)

    batch = tester.as_sync_dataset()[1]
    data, segment_ids = batch
    expected_data1 = np.pad(
        np.arange(100, 300), (0, max_length["store1"] - 200)
    )  # second document in store1 padded to max_length
    expected_data2 = np.pad(
        np.arange(90, 280), (0, max_length["store2"] - 190)
    )  # second document in store2 padded to max_length
    expected_segment_ids1 = np.pad(np.full(200, 1), (0, max_length["store1"] - 200), constant_values=-1)
    expected_segment_ids2 = np.pad(np.full(190, 1), (0, max_length["store2"] - 190), constant_values=-1)
    assert np.array_equal(data["store1"], expected_data1)
    assert np.array_equal(data["store2"], expected_data2)
    assert np.array_equal(segment_ids["store1"], expected_segment_ids1)
    assert np.array_equal(segment_ids["store2"], expected_segment_ids2)

    batch = tester.as_sync_dataset()[2]
    data, segment_ids = batch
    expected_data1 = np.pad(
        np.arange(300, 450), (0, max_length["store1"] - 150)
    )  # third document in store1 padded to max_length
    expected_data2 = np.pad(
        np.arange(280, 430), (0, max_length["store2"] - 150)
    )  # third document in store2 padded to max_length
    expected_segment_ids1 = np.pad(np.full(150, 2), (0, max_length["store1"] - 150), constant_values=-1)
    expected_segment_ids2 = np.pad(np.full(150, 2), (0, max_length["store2"] - 150), constant_values=-1)
    assert np.array_equal(data["store1"], expected_data1)
    assert np.array_equal(data["store2"], expected_data2)
    assert np.array_equal(segment_ids["store1"], expected_segment_ids1)
    assert np.array_equal(segment_ids["store2"], expected_segment_ids2)

    batch = tester.as_sync_dataset()[3]
    data, segment_ids = batch
    expected_data1 = np.pad(
        np.arange(450, 600), (0, max_length["store1"] - 150)
    )  # fourth document in store1 padded to max_length
    expected_data2 = np.pad(
        np.arange(430, 580), (0, max_length["store2"] - 150)
    )  # fourth document in store2 padded to max_length
    expected_segment_ids1 = np.pad(np.full(150, 3), (0, max_length["store1"] - 150), constant_values=-1)
    expected_segment_ids2 = np.pad(np.full(150, 3), (0, max_length["store2"] - 150), constant_values=-1)
    assert np.array_equal(data["store1"], expected_data1)
    assert np.array_equal(data["store2"], expected_data2)
    assert np.array_equal(segment_ids["store1"], expected_segment_ids1)
    assert np.array_equal(segment_ids["store2"], expected_segment_ids2)


# TEST 3: max_segments_per_example constraint.
@pytest.fixture
def dataset_with_segments():
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a single-leaf dataset of 4 documents (as in test 1) with offsets [0,100,300,450,600].
        offsets = np.array([0, 100, 300, 450, 600])
        store = JaggedArrayStore.open(tmpdir, item_rank=1, dtype=jnp.int64)

        # Fill the store with data
        for i in range(len(offsets) - 1):
            start = offsets[i]
            end = offsets[i + 1]
            data = np.arange(start, end)
            store.append(data)

        dataset = {"store": store}
        max_length = {"store": 1000}  # large enough so that token count doesn't force a break.
        yield dataset, max_length, offsets


def test_max_segments_constraint(dataset_with_segments):
    dataset, max_length, offsets = dataset_with_segments
    # With max_segments_per_example set to 1, each pack must cover exactly one document.
    tester = GreedyPrepackedDataset(dataset, max_length, max_segments_per_example=1, pad_with_zeros=False)
    packs = tester._pack_indices
    # There are 4 documents so expect 4 packs.
    assert len(packs) == 4
    # For each document, the returned range should be exactly one document index
    for i, pack in enumerate(packs):
        assert list(pack) == [i]

    # now check that we can get the data out
    for i in range(4):
        batch = tester.as_sync_dataset()[i]
        data, segment_ids = batch
        start = offsets[i]
        end = offsets[i + 1]
        expected_data = np.arange(start, end)
        expected_segment_ids = np.full(end - start, i)
        assert np.array_equal(data["store"], expected_data)
        assert np.array_equal(segment_ids["store"], expected_segment_ids)


def test_max_segments_constraint_padded(dataset_with_segments):
    dataset, max_length, offsets = dataset_with_segments
    # With max_segments_per_example set to 1, each pack must cover exactly one document.
    tester = GreedyPrepackedDataset(dataset, max_length, max_segments_per_example=1, pad_with_zeros=True)
    packs = tester._pack_indices
    # There are 4 documents so expect 4 packs.
    assert len(packs) == 4
    # For each document, the returned range should be exactly one document index
    for i, pack in enumerate(packs):
        assert list(pack) == [i]

    # now check that we can get the data out, with padding
    for i in range(4):
        batch = tester.as_sync_dataset()[i]
        data, segment_ids = batch
        start = offsets[i]
        end = offsets[i + 1]
        length = end - start
        expected_data = np.pad(np.arange(start, end), (0, max_length["store"] - length))
        expected_segment_ids = np.pad(np.full(length, i), (0, max_length["store"] - length), constant_values=-1)
        assert np.array_equal(data["store"], expected_data)
        assert np.array_equal(segment_ids["store"], expected_segment_ids)


def test_too_long_to_pack(multi_leaf_dataset):
    dataset, _, _ = multi_leaf_dataset
    max_length = {"store1": 10, "store2": 5000}

    with pytest.raises(
        ValueError, match="Document 0 in leaf 'store1' has length 100 which exceeds maximum allowed length 10"
    ):
        GreedyPrepackedDataset(dataset, max_length)

    tester = GreedyPrepackedDataset(dataset, max_length, slice_strategy="right", pad_with_zeros=False)
    pack2 = tester._pack_indices[2]
    assert list(pack2) == [2]

    # now check that we can get the data out
    batch = tester.as_sync_dataset()[2]
    data, segment_ids = batch
    expected_data1 = np.arange(450 - 10, 450)  # third document in store1, sliced to last 10 tokens
    expected_data2 = np.arange(280, 430)  # third document in store2
    expected_segment_ids1 = np.full(10, 2)  # global doc index 2 for the sliced portion
    expected_segment_ids2 = np.full(150, 2)  # global doc index 2 for the full document
    assert np.array_equal(data["store1"], expected_data1)
    assert np.array_equal(data["store2"], expected_data2)
    assert np.array_equal(segment_ids["store1"], expected_segment_ids1)
    assert np.array_equal(segment_ids["store2"], expected_segment_ids2)


def test_too_long_to_pack_padded(multi_leaf_dataset):
    dataset, _, _ = multi_leaf_dataset
    max_length = {"store1": 10, "store2": 5000}

    with pytest.raises(
        ValueError, match="Document 0 in leaf 'store1' has length 100 which exceeds maximum allowed length 10"
    ):
        GreedyPrepackedDataset(dataset, max_length)

    tester = GreedyPrepackedDataset(dataset, max_length, slice_strategy="right", pad_with_zeros=True)
    pack2 = tester._pack_indices[2]
    assert list(pack2) == [2]

    # now check that we can get the data out, with padding
    batch = tester.as_sync_dataset()[2]
    data, segment_ids = batch
    expected_data1 = np.arange(450 - 10, 450)  # third document in store1, sliced to last 10 tokens
    expected_data2 = np.pad(
        np.arange(280, 430), (0, max_length["store2"] - (430 - 280))
    )  # third document in store2 padded
    expected_segment_ids1 = np.full(10, 2)  # global doc index 2 for the sliced portion
    expected_segment_ids2 = np.pad(
        np.full(150, 2), (0, max_length["store2"] - 150), constant_values=-1
    )  # segment IDs for the full document with padding
    assert np.array_equal(data["store1"], expected_data1)
    assert np.array_equal(data["store2"], expected_data2)
    assert np.array_equal(segment_ids["store1"], expected_segment_ids1)
    assert np.array_equal(segment_ids["store2"], expected_segment_ids2)


def test_slicing_strategies():
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a dataset with a single document that's too long
        store = JaggedArrayStore.open(tmpdir, item_rank=1, dtype=jnp.int64)
        doc_length = 100
        store.append(np.arange(doc_length))
        dataset = {"store": store}
        max_length = {"store": 50}  # Document is twice as long as allowed

        # Test right slicing (default behavior)
        tester_right = GreedyPrepackedDataset(dataset, max_length, slice_strategy="right", pad_with_zeros=False)
        batch = tester_right.as_sync_dataset()[0]
        data, segment_ids = batch
        # Should take last 50 tokens
        expected_data = np.arange(doc_length - max_length["store"], doc_length)
        expected_segment_ids = np.full(max_length["store"], 0)
        assert np.array_equal(data["store"], expected_data)
        assert np.array_equal(segment_ids["store"], expected_segment_ids)

        # Test left slicing
        tester_left = GreedyPrepackedDataset(dataset, max_length, slice_strategy="left", pad_with_zeros=False)
        batch = tester_left.as_sync_dataset()[0]
        data, segment_ids = batch
        # Should take first 50 tokens
        expected_data = np.arange(0, max_length["store"])
        expected_segment_ids = np.full(max_length["store"], 0)
        assert np.array_equal(data["store"], expected_data)
        assert np.array_equal(segment_ids["store"], expected_segment_ids)

        # Test raise strategy
        with pytest.raises(
            ValueError, match="Document 0 in leaf 'store' has length 100 which exceeds maximum allowed length 50"
        ):
            GreedyPrepackedDataset(dataset, max_length, slice_strategy="raise")

        # Test invalid strategy
        with pytest.raises(ValueError, match="slice_strategy must be one of 'left', 'right', 'raise', or 'drop'"):
            GreedyPrepackedDataset(dataset, max_length, slice_strategy="invalid")


def test_invalid_max_segments():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = JaggedArrayStore.open(tmpdir, item_rank=1, dtype=jnp.int64)
        store.append(np.arange(100))

        # Test non-positive max_segments
        with pytest.raises(ValueError, match="max_segments_per_example must be a positive integer"):
            GreedyPrepackedDataset({"store": store}, max_length={"store": 300}, max_segments_per_example=0)

        # Test non-integer max_segments
        with pytest.raises(ValueError, match="max_segments_per_example must be a positive integer"):
            GreedyPrepackedDataset({"store": store}, max_length={"store": 300}, max_segments_per_example="1")


def test_mismatched_document_counts():
    with tempfile.TemporaryDirectory() as tmpdir:
        store1 = JaggedArrayStore.open(tmpdir + "/store1", item_rank=1, dtype=jnp.int64)
        store2 = JaggedArrayStore.open(tmpdir + "/store2", item_rank=1, dtype=jnp.int64)

        # Add different numbers of documents to each store
        store1.append(np.arange(100))
        store1.append(np.arange(100))
        store2.append(np.arange(100))

        with pytest.raises(ValueError, match="All leaves must have the same number of documents"):
            GreedyPrepackedDataset({"store1": store1, "store2": store2}, max_length={"store1": 300, "store2": 300})


def test_too_long_document_error():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = JaggedArrayStore.open(tmpdir, item_rank=1, dtype=jnp.int64)
        store.append(np.arange(1000))  # Document longer than max_length

        with pytest.raises(
            ValueError, match="Document 0 in leaf 'store' has length 1000 which exceeds maximum allowed length 300"
        ):
            GreedyPrepackedDataset({"store": store}, max_length={"store": 300}, slice_strategy="raise")

        # Should not raise when slice_strategy is not "raise"
        tester = GreedyPrepackedDataset({"store": store}, max_length={"store": 300}, slice_strategy="right")
        assert len(tester._pack_indices) == 1


def test_greedy_pack_prompt_completions_simple():
    Pos = hax.Axis("pos", size=10)
    pad_token = 0
    max_segments_per_example = 2

    sequences = [
        PromptCompletion(ids=[1, 2, 3], prompt_length=2),
        PromptCompletion(ids=[4, 5], prompt_length=1),
        PromptCompletion(ids=[6, 7, 8], prompt_length=1),
    ]

    results = list(greedy_pack_prompt_completions(Pos, sequences, pad_token, max_segments_per_example))

    assert len(results) == 2  # Expect two packed LmExamples

    # Check the first packed example
    packed_1 = results[0]
    expected_tokens_1 = [1, 2, 3, 4, 5, 0, 0, 0, 0, 0]
    expected_segment_ids_1 = [0, 0, 0, 1, 1, -1, -1, -1, -1, -1]
    expected_loss_weight_1 = [0, 1, 0, 1, 0, 0, 0, 0, 0, 0]

    np.testing.assert_array_equal(packed_1.tokens.array, expected_tokens_1)
    np.testing.assert_array_equal(packed_1.attn_mask.segment_ids[0].array, expected_segment_ids_1)
    np.testing.assert_array_equal(packed_1.loss_weight.array, expected_loss_weight_1)

    # Check the second packed example
    packed_2 = results[1]
    expected_tokens_2 = [6, 7, 8, 0, 0, 0, 0, 0, 0, 0]
    expected_segment_ids_2 = [2, 2, 2, -1, -1, -1, -1, -1, -1, -1]
    expected_loss_weight_2 = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]

    np.testing.assert_array_equal(packed_2.tokens.array, expected_tokens_2)
    np.testing.assert_array_equal(packed_2.attn_mask.segment_ids[0].array, expected_segment_ids_2)
    np.testing.assert_array_equal(packed_2.loss_weight.array, expected_loss_weight_2)


def test_greedy_pack_prompt_completions_max_segments():
    Pos = hax.Axis("pos", size=10)
    pad_token = 0
    max_segments_per_example = 1

    sequences = [
        PromptCompletion(ids=[1, 2, 3], prompt_length=2),
        PromptCompletion(ids=[4, 5], prompt_length=1),
        PromptCompletion(ids=[6, 7, 8], prompt_length=1),
    ]

    results = list(greedy_pack_prompt_completions(Pos, sequences, pad_token, max_segments_per_example))

    assert len(results) == 3  # Each sequence should be in its own pack

    # Check the first packed example
    packed_1 = results[0]
    expected_tokens_1 = [1, 2, 3, 0, 0, 0, 0, 0, 0, 0]
    expected_segment_ids_1 = [0, 0, 0, -1, -1, -1, -1, -1, -1, -1]
    expected_loss_weight_1 = [0, 1, 0, 0, 0, 0, 0, 0, 0, 0]

    np.testing.assert_array_equal(packed_1.tokens.array, expected_tokens_1)
    np.testing.assert_array_equal(packed_1.attn_mask.segment_ids[0].array, expected_segment_ids_1)
    np.testing.assert_array_equal(packed_1.loss_weight.array, expected_loss_weight_1)

    # Check the second packed example
    packed_2 = results[1]
    expected_tokens_2 = [4, 5, 0, 0, 0, 0, 0, 0, 0, 0]
    expected_segment_ids_2 = [1, 1, -1, -1, -1, -1, -1, -1, -1, -1]
    expected_loss_weight_2 = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]

    np.testing.assert_array_equal(packed_2.tokens.array, expected_tokens_2)
    np.testing.assert_array_equal(packed_2.attn_mask.segment_ids[0].array, expected_segment_ids_2)
    np.testing.assert_array_equal(packed_2.loss_weight.array, expected_loss_weight_2)

    # Check the third packed example
    packed_3 = results[2]
    expected_tokens_3 = [6, 7, 8, 0, 0, 0, 0, 0, 0, 0]
    expected_segment_ids_3 = [2, 2, 2, -1, -1, -1, -1, -1, -1, -1]
    expected_loss_weight_3 = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]

    np.testing.assert_array_equal(packed_3.tokens.array, expected_tokens_3)
    np.testing.assert_array_equal(packed_3.attn_mask.segment_ids[0].array, expected_segment_ids_3)
    np.testing.assert_array_equal(packed_3.loss_weight.array, expected_loss_weight_3)


def test_greedy_pack_prompt_completions_too_long():
    Pos = hax.Axis("pos", size=5)  # Small position size to force slicing
    pad_token = 0
    max_segments_per_example = 2

    sequences = [
        PromptCompletion(ids=[1, 2, 3, 4, 5, 6], prompt_length=2),  # Too long, will be sliced
        PromptCompletion(ids=[7, 8], prompt_length=1),
    ]

    results = greedy_pack_prompt_completions(Pos, sequences, pad_token, max_segments_per_example)

    assert len(results) == 2  # Each sequence should be in its own pack due to length

    # Check the first packed example (sliced)
    packed_1 = results[0]
    expected_tokens_1 = [2, 3, 4, 5, 6]  # Sliced to last 5 tokens
    expected_segment_ids_1 = [0, 0, 0, 0, 0]
    expected_loss_weight_1 = [1, 1, 1, 1, 0]  # Only the last token is not in loss weight

    np.testing.assert_array_equal(packed_1.tokens.array, expected_tokens_1)
    np.testing.assert_array_equal(packed_1.attn_mask.segment_ids[0].array, expected_segment_ids_1)
    np.testing.assert_array_equal(packed_1.loss_weight.array, expected_loss_weight_1)

    # Check the second packed example
    packed_2 = results[1]
    expected_tokens_2 = [7, 8, 0, 0, 0]
    expected_segment_ids_2 = [1, 1, -1, -1, -1]
    expected_loss_weight_2 = [1, 0, 0, 0, 0]

    np.testing.assert_array_equal(packed_2.tokens.array, expected_tokens_2)
    np.testing.assert_array_equal(packed_2.attn_mask.segment_ids[0].array, expected_segment_ids_2)
    np.testing.assert_array_equal(packed_2.loss_weight.array, expected_loss_weight_2)


def test_greedy_pack_prompt_completions_empty():
    Pos = hax.Axis("pos", size=10)
    pad_token = 0
    max_segments_per_example = 2

    # Empty sequence list
    results = list(greedy_pack_prompt_completions(Pos, [], pad_token, max_segments_per_example))
    assert len(results) == 0

    # Single empty sequence (should raise error due to PromptCompletion validation)
    with pytest.raises(ValueError, match="PromptCompletion must have at least one token"):
        list(
            greedy_pack_prompt_completions(
                Pos, [PromptCompletion(ids=[], prompt_length=0)], pad_token, max_segments_per_example
            )
        )


####################################
# tests for lookahead packing      #
####################################


def test_pack_documents_lookahead_basic():
    # docs [200, 160, 100, 150], budget 350: the sequential packer wastes the tail of the
    # first pack (160 does not fit after 200), while a window-2 lookahead pairs 100 with 200.
    lengths = {"store": np.array([200, 160, 100, 150])}
    sequential = pack_documents(lengths, {"store": 350})
    assert [list(p) for p in sequential] == [[0], [1, 2], [3]]

    # window 1 is equivalent to the sequential packer
    assert [list(p) for p in pack_documents(lengths, {"store": 350}, lookahead_window=1)] == [
        list(p) for p in sequential
    ]

    lookahead = pack_documents(lengths, {"store": 350}, lookahead_window=2)
    assert [list(p) for p in lookahead] == [[0, 2], [1, 3]]


def test_pack_documents_lookahead_refills_after_each_take():
    lengths = np.array([6, 9, 3, 1, 8, 2])
    # Doc 3 starts beyond the window, but enters it when doc 2 joins the first pack.
    packs = pack_documents(lengths, 10, lookahead_window=2)
    assert packs == [[0, 2, 3], [1], [4, 5]]


def test_pack_documents_lookahead_default_is_sequential():
    # Without a lookahead the results are contiguous ranges, identical to the packer's
    # historical behavior.
    lengths = {"store": np.array([100, 200, 150, 150])}
    packs = pack_documents(lengths, {"store": 300})
    assert packs == [range(0, 2), range(2, 4)]


def test_pack_documents_lookahead_respects_max_segments():
    lengths = {"store": np.ones(10, dtype=np.int64)}
    packs = pack_documents(lengths, {"store": 100}, max_segments_per_example=2, lookahead_window=3)
    assert all(len(p) == 2 for p in packs)
    assert sorted(d for p in packs for d in p) == list(range(10))


def test_pack_documents_lookahead_partitions_documents():
    rng = np.random.default_rng(0)
    capacity = 2000
    for trial in range(50):
        n = int(rng.integers(1, 60))
        if trial % 3 == 0:
            lengths = {"store": rng.integers(1, 5000, size=n).astype(np.int64)}
        else:
            lengths = {"store": rng.integers(1, 1000, size=n).astype(np.int64)}
        window = int(rng.integers(1, 10))
        lookahead = pack_documents(
            lengths, {"store": capacity}, max_segments_per_example=64, slice_strategy="left", lookahead_window=window
        )
        sequential = pack_documents(lengths, {"store": capacity}, max_segments_per_example=64, slice_strategy="left")
        # exact partition
        assert sorted(d for p in lookahead for d in p) == list(range(n))
        # every multi-document pack fits by raw token sum
        for p in lookahead:
            assert len(p) >= 1
            if len(p) > 1:
                assert int(lengths["store"][p].sum()) <= capacity
        # lookahead never needs more packs than the sequential packer
        assert len(lookahead) <= len(sequential)


def test_pack_documents_lookahead_multi_leaf():
    # Leaf b constrains the pack: doc 1 fits leaf a alone but not leaf b, while doc 2 fits
    # with doc 0 in both leaves; the window-2 lookahead pairs doc 2 with doc 0.
    lengths = {"a": np.array([100, 200, 150]), "b": np.array([100, 250, 100])}
    sequential = pack_documents(lengths, {"a": 300, "b": 250})
    assert [list(p) for p in sequential] == [[0], [1], [2]]
    lookahead = pack_documents(lengths, {"a": 300, "b": 250}, lookahead_window=2)
    assert [list(p) for p in lookahead] == [[0, 2], [1]]


def test_pack_documents_lookahead_multi_leaf_checks_remaining_capacity():
    lengths = {"a": np.array([100, 200, 100, 100]), "b": np.array([100, 250, 100, 100])}
    sequential = pack_documents(lengths, {"a": 300, "b": 250})
    assert [list(p) for p in sequential] == [[0], [1], [2, 3]]
    # After doc 2 joins doc 0, leaf b prevents doc 3 from joining the same pack.
    lookahead = pack_documents(lengths, {"a": 300, "b": 250}, lookahead_window=3)
    assert [list(p) for p in lookahead] == [[0, 2], [1], [3]]


def test_pack_documents_lookahead_drop_and_raise():
    lengths = {"store": np.array([50, 3000, 40, 40])}
    # drop: over-long doc 1 is skipped entirely
    packs = pack_documents(lengths, {"store": 100}, slice_strategy="drop", lookahead_window=2)
    assert sorted(d for p in packs for d in p) == [0, 2, 3]
    # raise: over-long doc raises
    with pytest.raises(ValueError):
        pack_documents(lengths, {"store": 100}, slice_strategy="raise", lookahead_window=2)
    # left/right: over-long doc is a singleton pack
    for strategy in ("left", "right"):
        packs = pack_documents(lengths, {"store": 100}, slice_strategy=strategy, lookahead_window=2)
        assert sorted(d for p in packs for d in p) == [0, 1, 2, 3]
        assert any(list(p) == [1] for p in packs)


def test_greedy_prepacked_dataset_lookahead():
    # docs [200, 160, 100, 140], budget 350, window 2 -> packs [[0, 2], [1, 3]]
    with tempfile.TemporaryDirectory() as tmpdir:
        offsets = np.array([0, 200, 360, 460, 600])
        store = JaggedArrayStore.open(tmpdir, item_rank=1, dtype=jnp.int64)
        for i in range(len(offsets) - 1):
            store.append(np.arange(offsets[i], offsets[i + 1]))
        dataset = {"store": store}
        max_length = {"store": 350}
        tester = GreedyPrepackedDataset(dataset, max_length, pad_with_zeros=False, lookahead_window=2)

        batch = tester.as_sync_dataset()[0]
        data, segment_ids = batch
        expected_data = np.concatenate([np.arange(0, 200), np.arange(360, 460)])
        expected_segment_ids = np.concatenate([np.full(200, 0), np.full(100, 2)])
        assert np.array_equal(data["store"], expected_data)
        assert np.array_equal(segment_ids["store"], expected_segment_ids)

        batch = tester.as_sync_dataset()[1]
        data, segment_ids = batch
        expected_data = np.concatenate([np.arange(200, 360), np.arange(460, 600)])
        expected_segment_ids = np.concatenate([np.full(160, 1), np.full(140, 3)])
        assert np.array_equal(data["store"], expected_data)
        assert np.array_equal(segment_ids["store"], expected_segment_ids)


def test_greedy_prepacked_dataset_lookahead_padded_and_sliced():
    # Over-long doc handled with slice_strategy="left" inside a lookahead pack; padding to allowed.
    with tempfile.TemporaryDirectory() as tmpdir:
        store = JaggedArrayStore.open(tmpdir, item_rank=1, dtype=jnp.int64)
        store.append(np.arange(100))  # doc 0: length 100 > allowed 50 -> singleton, sliced
        store.append(np.arange(100, 130))  # doc 1: length 30
        dataset = {"store": store}
        max_length = {"store": 50}
        tester = GreedyPrepackedDataset(dataset, max_length, slice_strategy="left", lookahead_window=4)

        batch = tester.as_sync_dataset()[0]
        data, segment_ids = batch
        assert np.array_equal(data["store"], np.arange(0, 50))
        assert np.array_equal(segment_ids["store"], np.full(50, 0))

        batch = tester.as_sync_dataset()[1]
        data, segment_ids = batch
        assert np.array_equal(data["store"], np.pad(np.arange(100, 130), (0, 20)))
        assert np.array_equal(segment_ids["store"], np.pad(np.full(30, 1), (0, 20), constant_values=-1))


if __name__ == "__main__":
    pytest.main()
