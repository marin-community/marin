# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import json
import logging
from types import SimpleNamespace

import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from haliax import Axis
from haliax.partitioning import ResourceAxis
from jax._src import config as jax_config

from levanter.callbacks import ProgressEvent
from levanter.data.dataset import ListAsyncDataset
from levanter.data.passthrough_tokenizer import PassthroughTokenizer
from levanter.data.text.examples import GrugLmExample, LabeledLmExample, LossLabelSpan, loss_labels_from_spans
from levanter.data.text.named_examples import named_lm_example_from_grug
from levanter.eval import (
    EvalResult,
    LabeledEvaluator,
    LabeledLossFnOutput,
    LossFnOutput,
    LossLabelSpec,
    TaggedEvaluator,
    cb_tagged_evaluate,
    construct_log_dict,
)
from levanter.models.lm_model import LmExample
from levanter.tracker import current_tracker
from levanter.tracker.json_logger import JsonLoggerConfig
from levanter.utils.tree_utils import inference_mode

from levanter.testing.helpers import use_test_mesh
from levanter.testing.toy_lm import ToyLmConfig, ToyLmHeadModel


@pytest.mark.asyncio
async def test_tagged_evaluator_shuffle_reorders_combined_dataset_and_preserves_tags():
    EvalBatch = Axis("batch", max(1, len(jax.devices())))
    first_dataset = ListAsyncDataset([jnp.array([i], dtype=jnp.int32) for i in range(8)])
    second_dataset = ListAsyncDataset([jnp.array([100 + i], dtype=jnp.int32) for i in range(8)])
    tagged_eval_sets = [(first_dataset, ["first"]), (second_dataset, ["second"])]

    def loss_fn(_model, batch) -> LossFnOutput:
        weights = jnp.ones_like(batch, dtype=jnp.float32)
        return batch.astype(jnp.float32), weights, batch

    with use_test_mesh(tensor_parallelism=1) as mesh:
        ordered_evaluator = TaggedEvaluator(
            EvalBatch=EvalBatch,
            tagged_eval_sets=tagged_eval_sets,
            loss_fn=loss_fn,
            device_mesh=mesh,
            axis_mapping={EvalBatch.name: ResourceAxis.DATA},
            shuffle=False,
        )
        shuffled_evaluator = TaggedEvaluator(
            EvalBatch=EvalBatch,
            tagged_eval_sets=tagged_eval_sets,
            loss_fn=loss_fn,
            device_mesh=mesh,
            axis_mapping={EvalBatch.name: ResourceAxis.DATA},
            shuffle=True,
        )

    indices = list(range(16))
    ordered = await ordered_evaluator.loader.data_store.get_batch(indices)
    shuffled = await shuffled_evaluator.loader.data_store.get_batch(indices)
    ordered_examples = [int(example.item()) for example, _ in ordered]
    shuffled_examples = [int(example.item()) for example, _ in shuffled]

    assert ordered_examples == list(range(8)) + list(range(100, 108))
    assert shuffled_examples != ordered_examples
    assert sorted(shuffled_examples) == sorted(ordered_examples)
    for example, tags in shuffled:
        expected_tags = [1, 0] if example.item() < 100 else [0, 1]
        assert tags.tolist() == expected_tags


@pytest.mark.parametrize("compute_bpb", [False, True])
def test_tagged_evaluator_excludes_unscored_tags_from_macros_and_logs(compute_bpb):
    EvalBatch = Axis("batch", len(jax.devices()))
    first = ListAsyncDataset([jnp.array([0, 0], dtype=jnp.int32)] * EvalBatch.size)
    second = ListAsyncDataset([jnp.array([4, 4], dtype=jnp.int32)] * (2 * EvalBatch.size))
    empty = ListAsyncDataset([])
    masked = ListAsyncDataset([jnp.array([8, 8], dtype=jnp.int32)] * EvalBatch.size)

    def loss_fn(_model, batch) -> LossFnOutput:
        return batch.astype(jnp.float32), (batch != 8).astype(jnp.float32), batch

    with use_test_mesh(tensor_parallelism=1) as mesh:
        evaluator = TaggedEvaluator(
            EvalBatch=EvalBatch,
            tagged_eval_sets=[
                (first, ["paloma/first"]),
                (second, ["paloma/second"]),
                (empty, ["paloma/empty"]),
                (masked, ["paloma/masked"]),
                (empty, ["other/empty"]),  # a parent with no scored child
            ],
            loss_fn=loss_fn,
            tokenizer=PassthroughTokenizer(10) if compute_bpb else None,
            device_mesh=mesh,
            axis_mapping={EvalBatch.name: ResourceAxis.DATA},
        )
        log_dict = construct_log_dict(evaluator, evaluator.evaluate(jnp.zeros(())), 0.0, prefix="eval")

    # The unequal corpus sizes separate the macro, 2.0, from the micro, 8/3. Unscored tags have no loss.
    assert log_dict["eval/macro_loss"] == pytest.approx(2.0)
    assert log_dict["eval/paloma/macro_loss"] == pytest.approx(2.0)
    assert log_dict["eval/loss"] == pytest.approx(8 / 3)
    if compute_bpb:
        assert log_dict["eval/macro_bpb"] == pytest.approx(2.0 / np.log(2))
        assert log_dict["eval/paloma/macro_bpb"] == pytest.approx(2.0 / np.log(2))
    else:
        assert "eval/macro_bpb" not in log_dict
    assert "eval/paloma/first/loss" in log_dict
    assert not [key for key in log_dict if "empty" in key or "masked" in key or "eval/other" in key]


def _one_nat_per_target(_model, batch) -> LossFnOutput:
    return jnp.ones_like(batch, dtype=jnp.float32), jnp.ones_like(batch, dtype=jnp.float32), batch


def _tagged_eval_log_dict(tagged_eval_sets, loss_fn, tokenizer, *, batch_size: int, shuffle: bool = False):
    EvalBatch = Axis("batch", batch_size)
    with use_test_mesh(tensor_parallelism=1) as mesh:
        evaluator = TaggedEvaluator(
            EvalBatch=EvalBatch,
            tagged_eval_sets=tagged_eval_sets,
            loss_fn=loss_fn,
            tokenizer=tokenizer,
            device_mesh=mesh,
            axis_mapping={EvalBatch.name: ResourceAxis.DATA},
            shuffle=shuffle,
        )
        return construct_log_dict(evaluator, evaluator.evaluate(jnp.zeros(())), 0.0, prefix="eval")


def test_tagged_evaluator_bpb_fixed_is_total_bits_over_total_bytes_while_bpb_stays_token_weighted():
    devices = len(jax.devices())
    # One token is one byte ("5") and the other two bytes ("10"); every target has a loss of one nat.
    one_byte = ListAsyncDataset([jnp.array([5, 5], dtype=jnp.int32)] * devices)
    two_bytes = ListAsyncDataset([jnp.array([10, 10], dtype=jnp.int32)] * devices)

    log_dict = _tagged_eval_log_dict(
        [(one_byte, ["paloma/one_byte"]), (two_bytes, ["paloma/two_bytes"])],
        _one_nat_per_target,
        PassthroughTokenizer(11),
        batch_size=devices,
    )

    # Each set fills one batch. bpb keeps the token-weighted mean of the two batches' ratios, (1 + 1/2) / 2 nats per
    # byte, while bpb_fixed divides the corpus's 2 nats by its 3 bytes.
    bits_per_nat = 1 / np.log(2)
    assert log_dict["eval/bpb"] == pytest.approx(3 / 4 * bits_per_nat)
    assert log_dict["eval/paloma/bpb"] == pytest.approx(3 / 4 * bits_per_nat)
    assert log_dict["eval/bpb_fixed"] == pytest.approx(2 / 3 * bits_per_nat)
    assert log_dict["eval/paloma/bpb_fixed"] == pytest.approx(2 / 3 * bits_per_nat)
    for suffix in ("bpb", "bpb_fixed"):
        assert log_dict[f"eval/paloma/one_byte/{suffix}"] == pytest.approx(bits_per_nat)
        assert log_dict[f"eval/paloma/two_bytes/{suffix}"] == pytest.approx(bits_per_nat / 2)
    assert log_dict["eval/paloma/one_byte/tokens"] == pytest.approx(2 * devices)
    assert log_dict["eval/paloma/one_byte/bytes"] == pytest.approx(2 * devices)
    assert log_dict["eval/paloma/two_bytes/tokens"] == pytest.approx(2 * devices)
    assert log_dict["eval/paloma/two_bytes/bytes"] == pytest.approx(4 * devices)


@dataclasses.dataclass(frozen=True)
class _ZeroIsSpecialTokenizer(PassthroughTokenizer):
    @property
    def all_special_ids(self) -> list[int]:
        return [0]


def test_tagged_evaluator_bpb_fixed_counts_zero_byte_targets_in_their_own_batch():
    devices = len(jax.devices())
    # Token 5 is one byte; token 0 is special and has none. Each set fills a batch of its own, so the zero-byte
    # targets are scored in batches without bytes. Every target has a loss of one nat.
    one_byte = ListAsyncDataset([jnp.array([5, 5], dtype=jnp.int32)] * devices)
    zero_bytes = ListAsyncDataset([jnp.array([0, 0], dtype=jnp.int32)] * devices)

    log_dict = _tagged_eval_log_dict(
        [(one_byte, ["paloma/one_byte"]), (zero_bytes, ["paloma/zero_bytes"])],
        _one_nat_per_target,
        _ZeroIsSpecialTokenizer(6),
        batch_size=devices,
    )

    # All four nats per example pair fall on two bytes, as they would if both sets shared a batch.
    bits_per_nat = 1 / np.log(2)
    assert log_dict["eval/bpb_fixed"] == pytest.approx(2 * bits_per_nat)
    assert log_dict["eval/paloma/bpb_fixed"] == pytest.approx(2 * bits_per_nat)
    # The byte-less set has no bits per byte of its own, so it has no bpb_fixed and stays out of the fixed macros.
    assert log_dict["eval/paloma/zero_bytes/bytes"] == 0
    assert "eval/paloma/zero_bytes/bpb_fixed" not in log_dict
    assert log_dict["eval/paloma/one_byte/bpb_fixed"] == pytest.approx(bits_per_nat)
    assert log_dict["eval/macro_bpb_fixed"] == pytest.approx(bits_per_nat)
    assert log_dict["eval/paloma/macro_bpb_fixed"] == pytest.approx(bits_per_nat)


# Tokens 7, 70 and 700 are one, two and three bytes, mixed within and across examples, so the bytes per token change
# from batch to batch. Every example scores 1 nat on its first target and 2 on its second.
_MIXED_BYTE_SETS = {
    "paloma/a": [[7, 7]] * 4 + [[700, 700]] * 4,  # 24 nats over 32 bytes
    "paloma/b": [[70, 7]] * 8,  # 24 nats over 24 bytes
    "web/c": [[700, 700]] * 4 + [[7, 70]] * 12,  # 48 nats over 60 bytes
}


def _one_then_two_nats(_model, batch) -> LossFnOutput:
    losses = jnp.ones_like(batch, dtype=jnp.float32) * jnp.array([1.0, 2.0])
    return losses, jnp.ones_like(batch, dtype=jnp.float32), batch


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("batch_size", [1, 2, 8])
def test_tagged_evaluator_bpb_fixed_is_total_bits_over_total_bytes_at_any_batch_size_and_order(batch_size, shuffle):
    devices = len(jax.devices())
    tagged_eval_sets = [
        (ListAsyncDataset([jnp.array(example, dtype=jnp.int32) for example in examples] * devices), [tag])
        for tag, examples in _MIXED_BYTE_SETS.items()
    ]

    # The 32 examples per device fill whole batches at every batch size, so every run scores the same targets.
    log_dict = _tagged_eval_log_dict(
        tagged_eval_sets,
        _one_then_two_nats,
        PassthroughTokenizer(701),
        batch_size=batch_size * devices,
        shuffle=shuffle,
    )

    nats_per_byte = {
        "eval/paloma/a/bpb_fixed": 24 / 32,
        "eval/paloma/b/bpb_fixed": 24 / 24,
        "eval/web/c/bpb_fixed": 48 / 60,
        "eval/paloma/bpb_fixed": 48 / 56,
        "eval/web/bpb_fixed": 48 / 60,
        "eval/bpb_fixed": 96 / 116,
        "eval/paloma/macro_bpb_fixed": (24 / 32 + 24 / 24) / 2,
        "eval/web/macro_bpb_fixed": 48 / 60,
        "eval/macro_bpb_fixed": (24 / 32 + 24 / 24 + 48 / 60) / 3,
    }
    for key, expected in nats_per_byte.items():
        np.testing.assert_allclose(log_dict[key], expected / np.log(2), rtol=1e-5, err_msg=key)


def test_tagged_evaluator_accepts_grug_lm_examples():
    cfg = ToyLmConfig(max_seq_len=8, embed_dim=16)
    Vocab = Axis("vocab", 32)
    model = ToyLmHeadModel.init(Vocab, cfg, key=jax.random.PRNGKey(0))

    EvalBatch = Axis("batch", len(jax.devices()))

    examples = []
    for i in range(EvalBatch.size):
        tokens = jnp.arange(cfg.max_seq_len, dtype=jnp.int32) + i
        tokens = jnp.mod(tokens, Vocab.size)
        examples.append(GrugLmExample.causal(tokens))

    dataset = ListAsyncDataset(examples)

    with use_test_mesh(tensor_parallelism=1) as mesh:

        def loss_fn(model, batch) -> LossFnOutput:
            model = inference_mode(model, True)
            if isinstance(batch, LmExample):
                named_batch = batch
            else:
                named_batch = named_lm_example_from_grug(batch, Pos=model.Pos, batch_axis=EvalBatch)
            with hax.axis_mapping({EvalBatch.name: ResourceAxis.DATA}):
                per_pos_loss = model.compute_next_token_loss(named_batch, reduction=None, reduction_axis=()).array
            return per_pos_loss, named_batch.loss_weight.array, jnp.roll(named_batch.tokens.array, -1, axis=-1)

        evaluator = TaggedEvaluator(
            EvalBatch=EvalBatch,
            tagged_eval_sets=[(dataset, ["grug"])],
            loss_fn=loss_fn,
            tokenizer=None,
            device_mesh=mesh,
            axis_mapping={EvalBatch.name: ResourceAxis.DATA},
        )
        result = evaluator.evaluate(model)

    assert np.isfinite(result.micro_avg_loss)
    assert "grug" in result.tag_micro_losses


@pytest.mark.parametrize("first_type", [LmExample, GrugLmExample])
def test_tagged_evaluator_accepts_mixed_lm_example_types(first_type):
    cfg = ToyLmConfig(max_seq_len=8, embed_dim=16)
    Vocab = Axis("vocab", 32)
    model = ToyLmHeadModel.init(Vocab, cfg, key=jax.random.PRNGKey(0))

    batch_size = max(2, len(jax.devices()) * 2)
    EvalBatch = Axis("batch", batch_size)
    Pos = Axis("position", cfg.max_seq_len)

    named_examples = []
    grug_examples = []
    for i in range(batch_size):
        named_tokens = hax.named(jnp.mod(jnp.arange(cfg.max_seq_len, dtype=jnp.int32) + i, Vocab.size), Pos)
        named_examples.append(LmExample.causal(named_tokens))

    for i in range(batch_size):
        grug_tokens = jnp.mod(jnp.arange(cfg.max_seq_len, dtype=jnp.int32) + (batch_size + i), Vocab.size)
        grug_examples.append(GrugLmExample.causal(grug_tokens))

    domains = [(named_examples, ["named"]), (grug_examples, ["grug"])]
    if first_type is GrugLmExample:
        domains.reverse()
    (first_examples, first_tags), (last_examples, last_tags) = domains

    with use_test_mesh(tensor_parallelism=1) as mesh:

        def loss_fn(model, batch) -> LossFnOutput:
            model = inference_mode(model, True)
            if isinstance(batch, LmExample):
                named_batch = batch
            else:
                named_batch = named_lm_example_from_grug(batch, Pos=model.Pos, batch_axis=EvalBatch)
            with hax.axis_mapping({EvalBatch.name: ResourceAxis.DATA}):
                per_pos_loss = model.compute_next_token_loss(named_batch, reduction=None, reduction_axis=()).array
            return per_pos_loss, named_batch.loss_weight.array, jnp.roll(named_batch.tokens.array, -1, axis=-1)

        evaluator = TaggedEvaluator(
            EvalBatch=EvalBatch,
            tagged_eval_sets=[
                (ListAsyncDataset(first_examples), first_tags),
                (ListAsyncDataset(last_examples[:-1]), last_tags),
            ],
            loss_fn=loss_fn,
            tokenizer=None,
            device_mesh=mesh,
            axis_mapping={EvalBatch.name: ResourceAxis.DATA},
        )
        (first, _), (last, _) = evaluator.loader
        assert isinstance(first, first_type)
        assert isinstance(last, type(last_examples[0]))
        weights = last.loss_weight.array if isinstance(last, LmExample) else last.loss_weight
        np.testing.assert_array_equal(weights[-1], 0)
        result = evaluator.evaluate(model)

    assert np.isfinite(result.micro_avg_loss)
    assert "named" in result.tag_micro_losses
    assert "grug" in result.tag_micro_losses


def test_tagged_evaluator_accepts_grug_loss_protocol():
    seq_len = 8
    vocab_size = 32
    EvalBatch = Axis("batch", len(jax.devices()))

    examples = []
    for i in range(EvalBatch.size):
        tokens = jnp.mod(jnp.arange(seq_len, dtype=jnp.int32) + i, vocab_size)
        examples.append(GrugLmExample.causal(tokens))

    dataset = ListAsyncDataset(examples)

    def fake_grug_loss_fn(
        _params,
        token_ids,
        _loss_weight,
        *,
        mask=None,
        reduction="mean",
        logsumexp_weight=None,
        loss_dtype=jnp.float32,
    ):
        del mask, logsumexp_weight
        per_token = jnp.ones_like(token_ids, dtype=loss_dtype)
        if reduction == "none":
            return per_token
        if reduction == "sum":
            return jnp.sum(per_token)
        return jnp.mean(per_token)

    with use_test_mesh(tensor_parallelism=1) as mesh:

        def loss_fn(_model, batch: GrugLmExample) -> LossFnOutput:
            per_pos_loss = fake_grug_loss_fn(
                _model,
                batch.tokens,
                batch.loss_weight,
                mask=batch.attn_mask,
                reduction="none",
                logsumexp_weight=None,
            )
            return per_pos_loss, batch.loss_weight, jnp.roll(batch.tokens, -1, axis=-1)

        evaluator = TaggedEvaluator(
            EvalBatch=EvalBatch,
            tagged_eval_sets=[(dataset, ["grug"])],
            loss_fn=loss_fn,
            tokenizer=None,
            device_mesh=mesh,
            axis_mapping={EvalBatch.name: ResourceAxis.DATA},
        )
        result = evaluator.evaluate(jnp.zeros((), dtype=jnp.float32))

    assert np.isfinite(result.micro_avg_loss)
    assert "grug" in result.tag_micro_losses


def test_labeled_evaluator_aggregates_exclusive_loss_labels():
    EvalBatch = Axis("batch", len(jax.devices()))

    examples = []
    for _ in range(EvalBatch.size):
        examples.append(
            LabeledLmExample(
                tokens=jnp.array([1, 2, 4, 8], dtype=jnp.int32),
                loss_labels=loss_labels_from_spans(
                    4,
                    [
                        LossLabelSpan(start=0, end=1, label=1),
                        LossLabelSpan(start=1, end=2, label=2),
                        LossLabelSpan(start=2, end=3, label=3),
                    ],
                ),
            )
        )

    label_spec = LossLabelSpec(
        id_to_name={
            0: "dont_score",
            1: "assistant_text",
            2: "assistant_tool_call",
            3: "tool_observation",
        },
        aggregates={
            "assistant": [1, 2],
            "assistant_text": [1],
            "tool_observation": [3],
        },
    )

    def loss_fn(_model, batch: LabeledLmExample) -> LabeledLossFnOutput:
        return batch.tokens.astype(jnp.float32), batch.loss_labels, jnp.roll(batch.tokens, -1, axis=-1)

    with use_test_mesh(tensor_parallelism=1) as mesh:
        evaluator = LabeledEvaluator(
            EvalBatch=EvalBatch,
            eval_set=ListAsyncDataset(examples),
            label_spec=label_spec,
            loss_fn=loss_fn,
            tokenizer=None,
            device_mesh=mesh,
            axis_mapping={EvalBatch.name: ResourceAxis.DATA},
        )
        result = evaluator.evaluate(None)

    np.testing.assert_allclose(result.label_losses["assistant"], 1.5)
    np.testing.assert_allclose(result.label_losses["assistant_text"], 1.0)
    np.testing.assert_allclose(result.label_losses["tool_observation"], 4.0)
    np.testing.assert_allclose(result.label_token_counts["assistant"], EvalBatch.size * 2)
    assert "dont_score" not in result.label_losses


def test_labeled_lm_evaluator_accepts_labeled_lm_examples():
    cfg = ToyLmConfig(max_seq_len=8, embed_dim=16)
    Vocab = Axis("vocab", 32)
    model = ToyLmHeadModel.init(Vocab, cfg, key=jax.random.PRNGKey(0))

    EvalBatch = Axis("batch", len(jax.devices()))
    examples = []
    for i in range(EvalBatch.size):
        tokens = jnp.mod(jnp.arange(cfg.max_seq_len, dtype=jnp.int32) + i, Vocab.size)
        loss_labels = jnp.ones_like(tokens)
        loss_labels = loss_labels.at[-1].set(0)
        examples.append(LabeledLmExample(tokens=tokens, loss_labels=loss_labels))

    label_spec = LossLabelSpec(id_to_name={0: "dont_score", 1: "assistant"})

    with use_test_mesh(tensor_parallelism=1) as mesh:
        evaluator = LabeledEvaluator.for_labeled_examples(
            EvalBatch=EvalBatch,
            eval_set=ListAsyncDataset(examples),
            label_spec=label_spec,
            tokenizer=None,
            device_mesh=mesh,
            axis_mapping={EvalBatch.name: ResourceAxis.DATA},
        )
        result = evaluator.evaluate(model)

    assert np.isfinite(result.label_losses["assistant"])
    np.testing.assert_allclose(result.label_token_counts["assistant"], EvalBatch.size * (cfg.max_seq_len - 1))


def test_loss_label_spec_validates_aggregates():
    label_spec = LossLabelSpec(id_to_name={1: "assistant"})
    assert label_spec.aggregate_names == ("assistant",)

    with np.testing.assert_raises_regex(ValueError, "unknown label id"):
        LossLabelSpec(
            id_to_name={0: "dont_score", 1: "assistant"},
            aggregates={"assistant": [2]},
        )

    with np.testing.assert_raises_regex(ValueError, "dont_score_label"):
        LossLabelSpec(
            id_to_name={0: "dont_score", 1: "assistant"},
            aggregates={"assistant": [0, 1]},
        )


def test_loss_labels_from_spans_rejects_overlapping_spans():
    with np.testing.assert_raises_regex(ValueError, "overlaps"):
        loss_labels_from_spans(
            4,
            [
                LossLabelSpan(start=0, end=2, label=1),
                LossLabelSpan(start=1, end=3, label=2),
            ],
        )


def test_cb_tagged_evaluate_dedupes_force_and_logs_ema(caplog):
    pgle_states = []

    class _FakeEvaluator:
        tokenizer = None
        dataset = SimpleNamespace(tag_to_index={"base": 0})

        def evaluate(self, _model):
            pgle_states.append(jax_config.enable_pgle.value)
            return EvalResult(
                micro_avg_loss=1.0,
                macro_avg_loss=1.0,
                tag_macro_losses={},
                tag_micro_losses={},
                total_eval_loading_time=0.0,
            )

    logger_name = "test.cb_tagged_evaluate"
    tracker = JsonLoggerConfig(logger_name=logger_name).init(run_id=None)
    caplog.set_level(logging.INFO, logger=logger_name)

    callback = cb_tagged_evaluate(_FakeEvaluator(), prefix="eval", eval_current=True, eval_ema=True)

    events = []
    with current_tracker(tracker):
        with jax_config.enable_pgle(True):
            step0 = SimpleNamespace(step=0, model=object(), eval_model=object(), emit_event=events.append)
            callback(step0)
            callback(step0, force=True)
            step1 = SimpleNamespace(step=1, model=object(), eval_model=object(), emit_event=events.append)
            callback(step1)
            assert jax_config.enable_pgle.value

    log_events = []
    for record in caplog.records:
        if record.name != logger_name:
            continue
        payload = json.loads(record.message)
        if payload.get("event") == "log":
            log_events.append(payload)

    assert len(log_events) == 4
    assert [event["step"] for event in log_events] == [0, 0, 1, 1]
    assert "eval/loss" in log_events[0]["metrics"]
    assert "eval/ema/loss" in log_events[1]["metrics"]
    assert "eval/loss" in log_events[2]["metrics"]
    assert "eval/ema/loss" in log_events[3]["metrics"]
    assert events == [
        ProgressEvent.EVALUATION_STARTED,
        ProgressEvent.EVALUATION_FINISHED,
        ProgressEvent.EVALUATION_STARTED,
        ProgressEvent.EVALUATION_FINISHED,
    ]
    assert pgle_states == [False, False, False, False]
