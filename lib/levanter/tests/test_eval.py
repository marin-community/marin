# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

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
from levanter.utils.hf_utils import byte_length_of_token
from levanter.utils.tree_utils import inference_mode

from levanter.testing.helpers import use_test_mesh
from levanter.testing.toy_lm import ToyLmConfig, ToyLmHeadModel


@pytest.mark.parametrize("batch_multiplier", [1, 2, 4])
@pytest.mark.parametrize("other_first", [False, True])
def test_tagged_bpb_is_total_bits_per_byte_across_batch_boundaries(
    local_gpt2_tokenizer, batch_multiplier, other_first
):
    tokenizer = local_gpt2_tokenizer
    byte_lengths = [byte_length_of_token(tokenizer, i) for i in range(len(tokenizer))]
    one_byte = byte_lengths.index(1)
    four_bytes = byte_lengths.index(4)
    zero_bytes = byte_lengths.index(0)

    def example(token, bits):
        # The second position is masked: neither its loss nor bytes should count.
        return (
            jnp.array([token, four_bytes], dtype=jnp.int32),
            jnp.array([1.0, 0.0]),
            jnp.array([bits, 100.0]),
        )

    paloma = (
        ListAsyncDataset([example(t, 1.0) for t in [one_byte, four_bytes, zero_bytes, one_byte]]),
        ["suite/paloma"],
    )
    other = (ListAsyncDataset([example(four_bytes, 2.0)]), ["suite/other"])
    datasets = [other, paloma] if other_first else [paloma, other]
    batch_axis = Axis("batch", batch_multiplier * len(jax.devices()))

    def loss_fn(_model, batch):
        tokens, weights, bits = batch
        return bits * jnp.log(2.0), weights, tokens

    with use_test_mesh(tensor_parallelism=1) as mesh:
        evaluator = TaggedEvaluator(
            EvalBatch=batch_axis,
            tagged_eval_sets=datasets,
            loss_fn=loss_fn,
            tokenizer=tokenizer,
            device_mesh=mesh,
            axis_mapping={batch_axis.name: ResourceAxis.DATA},
        )
        result = evaluator.evaluate(None)

    # Four bits over six bytes, including the scored zero-byte special token.
    assert result.tag_micro_bpb["suite/paloma"] == pytest.approx(4 / 6, abs=1e-6)
    assert result.tag_micro_bpb["suite/other"] == pytest.approx(2 / 4, abs=1e-6)
    assert result.micro_bpb == pytest.approx(6 / 10, abs=1e-6)
    assert result.tag_micro_bpb["suite"] == pytest.approx(6 / 10, abs=1e-6)
    assert result.tag_macro_bpb["suite"] == pytest.approx((4 / 6 + 2 / 4) / 2, abs=1e-6)
    assert result.tag_micro_losses["suite/paloma"] == pytest.approx(np.log(2.0), abs=1e-6)
    assert construct_log_dict(evaluator, result, 0.0, "eval")["eval/bpb_schema_version"] == 2


@pytest.mark.parametrize("labeled", [False, True])
def test_bpb_retains_zero_byte_label_losses(local_gpt2_tokenizer, labeled):
    tokenizer = local_gpt2_tokenizer
    byte_lengths = [byte_length_of_token(tokenizer, i) for i in range(len(tokenizer))]
    zero, four = byte_lengths.index(0), byte_lengths.index(4)
    batch_axis = Axis("batch", len(jax.devices()))
    # Each label occupies its own whole batches, including a zero-byte batch.
    examples = [jnp.array([token], dtype=jnp.int32) for token in [zero, four] for _ in range(batch_axis.size)]

    def loss_fn(_model, batch):
        return jnp.full_like(batch, np.log(2.0), dtype=jnp.float32), jnp.ones_like(batch), batch

    with use_test_mesh(tensor_parallelism=1) as mesh:
        if labeled:
            evaluator = LabeledEvaluator(
                EvalBatch=batch_axis,
                eval_set=ListAsyncDataset(examples),
                label_spec=LossLabelSpec(id_to_name={1: "all"}),
                loss_fn=loss_fn,
                tokenizer=tokenizer,
                device_mesh=mesh,
                axis_mapping={batch_axis.name: ResourceAxis.DATA},
            )
            value = evaluator.evaluate(None).label_bpb["all"]
        else:
            evaluator = TaggedEvaluator(
                EvalBatch=batch_axis,
                tagged_eval_sets=[
                    (ListAsyncDataset(examples[: batch_axis.size]), ["parent/special"]),
                    (ListAsyncDataset(examples[batch_axis.size :]), ["parent/text"]),
                ],
                loss_fn=loss_fn,
                tokenizer=tokenizer,
                device_mesh=mesh,
                axis_mapping={batch_axis.name: ResourceAxis.DATA},
            )
            value = evaluator.evaluate(None).tag_micro_bpb["parent"]
    assert value == pytest.approx(2 / 4, abs=1e-6)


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


def test_tagged_evaluator_accepts_mixed_lm_example_types():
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

    named_dataset = ListAsyncDataset(named_examples)
    grug_dataset = ListAsyncDataset(grug_examples)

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
            tagged_eval_sets=[(named_dataset, ["named"]), (grug_dataset, ["grug"])],
            loss_fn=loss_fn,
            tokenizer=None,
            device_mesh=mesh,
            axis_mapping={EvalBatch.name: ResourceAxis.DATA},
        )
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
