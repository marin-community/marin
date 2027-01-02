# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import json
import logging
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from haliax import Axis
from jax.sharding import NamedSharding, PartitionSpec as P
from jax._src import config as jax_config

from levanter.callbacks import ProgressEvent
from levanter.data.dataset import ListAsyncDataset
from levanter.data.passthrough_tokenizer import PassthroughTokenizer
from levanter.data.text.examples import LmExample, LabeledLmExample, LossLabelSpan, loss_labels_from_spans
from levanter.eval import (
    lm_eval_loss,
    EvalResult,
    LabeledEvaluator,
    LabeledLossFnOutput,
    LossFnOutput,
    LossLabelSpec,
    TaggedEvaluator,
    cb_tagged_evaluate,
    construct_log_dict,
)
from levanter.tracker import current_tracker
from levanter.tracker.json_logger import JsonLoggerConfig

from levanter.testing.helpers import use_test_mesh
from levanter.testing.toy_lm import ToyLmConfig, ToyLmHeadModel


@pytest.mark.asyncio
async def test_tagged_evaluator_shuffle_reorders_combined_dataset_and_preserves_tags():
    batch_size = max(1, len(jax.devices()))
    first_dataset = ListAsyncDataset([jnp.array([i], dtype=jnp.int32) for i in range(8)])
    second_dataset = ListAsyncDataset([jnp.array([100 + i], dtype=jnp.int32) for i in range(8)])
    tagged_eval_sets = [(first_dataset, ["first"]), (second_dataset, ["second"])]

    def loss_fn(_model, batch) -> LossFnOutput:
        weights = jnp.ones_like(batch, dtype=jnp.float32)
        return batch.astype(jnp.float32), weights, batch

    with use_test_mesh(tensor_parallelism=1) as mesh:
        ordered_evaluator = TaggedEvaluator(
            batch_size=batch_size,
            tagged_eval_sets=tagged_eval_sets,
            loss_fn=loss_fn,
            batch_sharding=NamedSharding(mesh, P("data")),
            shuffle=False,
        )
        shuffled_evaluator = TaggedEvaluator(
            batch_size=batch_size,
            tagged_eval_sets=tagged_eval_sets,
            loss_fn=loss_fn,
            batch_sharding=NamedSharding(mesh, P("data")),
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
    batch_size = len(jax.devices())
    first = ListAsyncDataset([jnp.array([0, 0], dtype=jnp.int32)] * batch_size)
    second = ListAsyncDataset([jnp.array([4, 4], dtype=jnp.int32)] * (2 * batch_size))
    empty = ListAsyncDataset([])
    masked = ListAsyncDataset([jnp.array([8, 8], dtype=jnp.int32)] * batch_size)

    def loss_fn(_model, batch) -> LossFnOutput:
        # Even the total weight of a full batch can be below one.
        weights = (batch != 8).astype(jnp.float32) / (4 * batch_size)
        return batch.astype(jnp.float32), weights, batch

    with use_test_mesh(tensor_parallelism=1) as mesh:
        evaluator = TaggedEvaluator(
            batch_size=batch_size,
            tagged_eval_sets=[
                (first, ["paloma/first"]),
                (second, ["paloma/second"]),
                (empty, ["paloma/empty"]),
                (masked, ["paloma/masked"]),
                (empty, ["other/empty"]),  # a parent with no scored child
            ],
            loss_fn=loss_fn,
            tokenizer=PassthroughTokenizer(10) if compute_bpb else None,
            batch_sharding=NamedSharding(mesh, P("data")),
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


@pytest.mark.parametrize("packed_first", [True, False])
def test_tagged_evaluator_weights_packed_and_plain_examples_once(packed_first):
    cfg = ToyLmConfig(max_seq_len=8, embed_dim=16)
    model = ToyLmHeadModel.init(Axis("vocab", 32), cfg, key=jax.random.PRNGKey(0))
    batch_size = 2 * len(jax.devices())
    weights = jnp.array([0.25, 0.75, 0, 0, 1, 0.5, 0.25, 0])
    plain = LmExample.causal(jnp.arange(8), loss_weight=weights)
    packed = LmExample.causal(jnp.arange(8) + 1, loss_weight=weights, segment_ids=jnp.arange(8) // 4)
    domains = [(packed, "packed"), (plain, "plain")]
    if not packed_first:
        domains.reverse()
    datasets = [(ListAsyncDataset([example] * (batch_size - i)), [tag]) for i, (example, tag) in enumerate(domains)]

    with use_test_mesh(tensor_parallelism=1) as mesh:
        evaluator = TaggedEvaluator(
            batch_size=batch_size,
            tagged_eval_sets=datasets,
            loss_fn=lambda model, batch: lm_eval_loss(model, batch, mp=None),
            tokenizer=None,
            batch_sharding=NamedSharding(mesh, P("data")),
        )
        (_, _), (last, _) = evaluator.loader
        np.testing.assert_array_equal(last.loss_weight[-1], 0)
        result = evaluator.evaluate(model)
        for example, tag in domains:
            expected = model.compute_next_token_loss(example)
            np.testing.assert_allclose(result.tag_micro_losses[tag], expected, rtol=1e-5)


def test_evaluators_exclude_aux_loss():
    cfg = ToyLmConfig(max_seq_len=8, embed_dim=16)
    Vocab = Axis("vocab", 32)
    model = ToyLmHeadModel.init(Vocab, cfg, key=jax.random.PRNGKey(0))
    model_with_aux = eqx.tree_at(lambda m: m.aux_loss, model, jnp.array(0.75, dtype=jnp.float32))

    batch_size = len(jax.devices())
    examples = [
        LmExample.causal(jnp.mod(jnp.arange(cfg.max_seq_len, dtype=jnp.int32) + i, Vocab.size))
        for i in range(batch_size)
    ]
    labeled_examples = [
        LabeledLmExample(
            tokens=ex.tokens,
            loss_labels=jnp.ones_like(ex.tokens).at[-1].set(0),
        )
        for ex in examples
    ]
    tokenizer = PassthroughTokenizer(Vocab.size)
    label_spec = LossLabelSpec(id_to_name={0: "dont_score", 1: "assistant"})

    with use_test_mesh(tensor_parallelism=1) as mesh:
        sharding = NamedSharding(mesh, P("data"))
        tagged = TaggedEvaluator(
            batch_size=batch_size,
            tagged_eval_sets=[(ListAsyncDataset(examples), ["domain"])],
            loss_fn=lambda m, b: lm_eval_loss(m, b, mp=None),
            tokenizer=tokenizer,
            batch_sharding=sharding,
        )
        base_tagged = tagged.evaluate(model)
        aux_tagged = tagged.evaluate(model_with_aux)

        labeled = LabeledEvaluator.for_labeled_examples(
            batch_size=batch_size,
            eval_set=ListAsyncDataset(labeled_examples),
            label_spec=label_spec,
            tokenizer=tokenizer,
            batch_sharding=sharding,
        )
        base_labeled = labeled.evaluate(model)
        aux_labeled = labeled.evaluate(model_with_aux)

    np.testing.assert_allclose(aux_tagged.micro_avg_loss, base_tagged.micro_avg_loss, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(aux_tagged.micro_bpb, base_tagged.micro_bpb, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        aux_labeled.label_losses["assistant"], base_labeled.label_losses["assistant"], rtol=1e-6, atol=1e-6
    )
    assert base_labeled.label_bpb is not None and aux_labeled.label_bpb is not None
    np.testing.assert_allclose(
        aux_labeled.label_bpb["assistant"], base_labeled.label_bpb["assistant"], rtol=1e-6, atol=1e-6
    )


def test_tagged_evaluator_accepts_grug_loss_protocol():
    seq_len = 8
    vocab_size = 32
    batch_size = len(jax.devices())

    examples = []
    for i in range(batch_size):
        tokens = jnp.mod(jnp.arange(seq_len, dtype=jnp.int32) + i, vocab_size)
        examples.append(LmExample.causal(tokens))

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

        def loss_fn(_model, batch: LmExample) -> LossFnOutput:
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
            batch_size=batch_size,
            tagged_eval_sets=[(dataset, ["grug"])],
            loss_fn=loss_fn,
            tokenizer=None,
            batch_sharding=NamedSharding(mesh, P("data")),
        )
        result = evaluator.evaluate(jnp.zeros((), dtype=jnp.float32))

    assert np.isfinite(result.micro_avg_loss)
    assert "grug" in result.tag_micro_losses


def test_labeled_evaluator_aggregates_exclusive_loss_labels():
    batch_size = len(jax.devices())

    examples = []
    for _ in range(batch_size):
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
            batch_size=batch_size,
            eval_set=ListAsyncDataset(examples),
            label_spec=label_spec,
            loss_fn=loss_fn,
            tokenizer=None,
            batch_sharding=NamedSharding(mesh, P("data")),
        )
        result = evaluator.evaluate(None)

    np.testing.assert_allclose(result.label_losses["assistant"], 1.5)
    np.testing.assert_allclose(result.label_losses["assistant_text"], 1.0)
    np.testing.assert_allclose(result.label_losses["tool_observation"], 4.0)
    np.testing.assert_allclose(result.label_token_counts["assistant"], batch_size * 2)
    assert "dont_score" not in result.label_losses


def test_labeled_lm_evaluator_accepts_labeled_lm_examples():
    cfg = ToyLmConfig(max_seq_len=8, embed_dim=16)
    Vocab = Axis("vocab", 32)
    model = ToyLmHeadModel.init(Vocab, cfg, key=jax.random.PRNGKey(0))

    batch_size = len(jax.devices())
    examples = []
    for i in range(batch_size):
        tokens = jnp.mod(jnp.arange(cfg.max_seq_len, dtype=jnp.int32) + i, Vocab.size)
        loss_labels = jnp.ones_like(tokens)
        loss_labels = loss_labels.at[-1].set(0)
        examples.append(LabeledLmExample(tokens=tokens, loss_labels=loss_labels))

    label_spec = LossLabelSpec(id_to_name={0: "dont_score", 1: "assistant"})

    with use_test_mesh(tensor_parallelism=1) as mesh:
        evaluator = LabeledEvaluator.for_labeled_examples(
            batch_size=batch_size,
            eval_set=ListAsyncDataset(examples),
            label_spec=label_spec,
            tokenizer=None,
            batch_sharding=NamedSharding(mesh, P("data")),
        )
        result = evaluator.evaluate(model)

    assert np.isfinite(result.label_losses["assistant"])
    np.testing.assert_allclose(result.label_token_counts["assistant"], batch_size * (cfg.max_seq_len - 1))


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
