# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score centering must equal the exact full-vocabulary policy gradient minus its expectation under the sampler."""

import math
import socket
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf
from skyrl_train.config.driver_validation import validate_cfg
from skyrl_train.config.objective_spec import rollout_logprobs_required, score_centering_ratio_cap
from skyrl_train.objective.losses import importance_sampling_policy_loss
from skyrl_train.dataset.sampler_topk import SamplerTopK
from skyrl_train.objective.score_centering import ScoreCenteringBatch, score_centering_loss

from tests.cpu.util import example_dummy_config, gloo_process_group, stub_megatron_modules

VOCABULARY = 11
CAP = 2.0
PROMPT_WIDTH, RESPONSE_WIDTH = 4, 6
# (prompt tokens, response tokens) of each left-padded row.
LENGTHS = ((4, 6), (2, 5), (3, 6))


@pytest.fixture
def free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def exact_centered_gradient(trainer_logits, sampler_logits, sampled, advantages, mask, cap):
    """Differentiate ``A * (w_y log p_y - sum_v q_v w_v log p_v)`` over the whole vocabulary."""
    logits = trainer_logits.detach().clone().requires_grad_()
    log_p, log_q = logits.log_softmax(-1), sampler_logits.log_softmax(-1)
    weights = torch.ones_like(log_p) if cap is None else (log_p - log_q).exp().clamp(max=cap).detach()
    weighted = weights * log_p
    centered = weighted.gather(-1, sampled.unsqueeze(-1)).squeeze(-1) - (log_q.exp() * weighted).sum(-1)
    (-(advantages * centered * mask).sum() / mask.sum()).backward()
    return logits.grad


def sampler_head(sampler_logits, top_k, mask):
    scores, ids = sampler_logits.log_softmax(-1).topk(top_k)
    absent = mask.unsqueeze(-1) == 0
    return SamplerTopK(ids.masked_fill(absent, -1), scores.masked_fill(absent, torch.nan))


def matching_tail(trainer_logits, sampler_logits, top_k):
    """Make the sampler proportional to the trainer outside its head, where the tail estimate is exact."""
    log_q, log_p = sampler_logits.log_softmax(-1), trainer_logits.log_softmax(-1)
    head = torch.zeros_like(log_q, dtype=torch.bool).scatter_(-1, log_q.topk(top_k).indices, True)
    tail = torch.where(head, 0, log_p.exp())
    # A tenth of the smallest head probability keeps the tail below the head.
    scale = 0.1 * log_q.exp().masked_fill(~head, 1).amin(-1, keepdim=True)
    mixed = torch.where(head, log_q.exp(), scale * tail / tail.amax(-1, keepdim=True))
    return (mixed / mixed.sum(-1, keepdim=True)).log()


class BigramPolicy(torch.nn.Module):
    """Logits depend only on the current token, so every layout shares one reference.

    The rows of ``table`` are hidden states and the output projection is the identity.
    """

    def __init__(self, context_parallel_size: int = 1):
        super().__init__()
        self.table = torch.nn.Parameter(torch.randn(VOCABULARY, VOCABULARY, generator=torch.Generator().manual_seed(5)))
        self.weight = torch.nn.Parameter(torch.eye(VOCABULARY))
        self.config = SimpleNamespace(
            context_parallel_size=context_parallel_size,
            tensor_model_parallel_size=1,
            sequence_parallel=False,
            defer_embedding_wgrad_compute=False,
            delay_wgrad_compute=False,
            gradient_accumulation_fusion=False,
        )

    def forward(
        self,
        tokens,
        position_ids,
        attention_mask,
        packed_seq_params=None,
        output_processor=None,
        output_processor_context=None,
    ):
        if output_processor is None:
            # Megatron hands the loss a non-leaf that temperature scaling may modify in place.
            return self.table[tokens] @ self.weight
        return output_processor(
            hidden_states=self.table[tokens].transpose(0, 1),
            output_layer=lambda hidden, weight, runtime_gather_output: (hidden @ weight.T, None),
            output_weight=self.weight,
            context=output_processor_context,
            config=self.config,
            scale_logits=lambda logits: logits,
        )


def run_scheduler(*, forward_step_func, data_iterator, model, num_microbatches, **_):
    metrics = []
    for _ in range(num_microbatches):
        output, loss_function = forward_step_func(data_iterator, model[0])
        loss, values = loss_function(output)
        (loss / num_microbatches).backward()
        metrics.append(values)
    return metrics


@contextmanager
def cpu_tensor_transfers():
    """Let the CP gather's backward, which stages its index through pinned memory, run without CUDA."""
    build = torch.tensor
    with (
        patch.object(torch, "tensor", lambda *args, pin_memory=False, **kwargs: build(*args, **kwargs)),
        patch.object(torch.Tensor, "cuda", lambda self, **_: self),
    ):
        yield


def megatron_update(rank, ranks, port, micro_fields, *, packing, chunk_size, cap, temperature):
    """Run production Megatron micro-batches on one CP rank and return its policy gradient and metrics."""
    stub_megatron_modules()
    from skyrl_train.workers.megatron import megatron_model_wrapper as mmw

    cfg = example_dummy_config()
    cfg.trainer.algorithm.update(
        {
            "use_kl_loss": False,
            "policy_loss_type": "importance_sampling",
            "off_policy_correction": "none" if cap is None else "tis",
        }
    )
    cfg.trainer.use_sample_packing = packing
    OmegaConf.update(cfg, "trainer.algorithm.max_seq_len", PROMPT_WIDTH + RESPONSE_WIDTH, force_add=True)
    policy = BigramPolicy(ranks)
    with gloo_process_group(rank, ranks, port):
        own_group = [torch.distributed.new_group([member]) for member in range(ranks)][rank]
        cp_group = torch.distributed.new_group(list(range(ranks)))
        parallel_state = {
            "is_pipeline_first_stage": lambda **_: True,
            "is_pipeline_last_stage": lambda **_: True,
            "get_tensor_model_parallel_world_size": lambda: 1,
            "get_tensor_model_parallel_rank": lambda: 0,
            "get_tensor_model_parallel_group": lambda: own_group,
            "get_context_parallel_world_size": lambda: ranks,
            "get_context_parallel_rank": lambda: rank,
            "get_context_parallel_group": lambda: cp_group,
            "get_data_parallel_group": lambda **_: own_group,
            "get_pipeline_model_parallel_last_rank": lambda: rank,
            "get_pipeline_model_parallel_group": lambda: own_group,
        }
        with (
            patch.multiple(mmw.mpu, create=True, **parallel_state),
            patch.multiple(
                mmw, get_model_config=lambda model: model.config, get_forward_backward_func=lambda: run_scheduler
            ),
            cpu_tensor_transfers(),
        ):
            wrapper = mmw.MegatronModelWrapper(
                cfg,
                [policy],
                policy_loss_fn=importance_sampling_policy_loss,
                logprob_chunk_size=None,
                output_projection_chunk_size=chunk_size,
            )
            metrics = wrapper.forward_backward_mini_batch(
                [mmw.MegatronPolicyMicroBatch(**fields) for fields in micro_fields],
                seq_len=PROMPT_WIDTH + RESPONSE_WIDTH,
                micro_batch_size=len(LENGTHS),
                temperature=temperature,
            )
    return {"table": policy.table.grad, "weight": policy.weight.grad}, metrics


def save_megatron_update(rank, ranks, port, micro_fields, settings, directory):
    torch.save(megatron_update(rank, ranks, port, micro_fields, **settings), directory / f"{rank}.pt")


def policy_batches(cap, temperature):
    """Build left-padded micro-batches and the exact centered gradient of the policy parameters."""
    generator = torch.Generator().manual_seed(11)
    policy = BigramPolicy()
    micro_fields, references = [], []
    for _ in range(2):
        sequences = torch.zeros((len(LENGTHS), PROMPT_WIDTH + RESPONSE_WIDTH), dtype=torch.long)
        attention = torch.zeros_like(sequences)
        for row, (prompt, response) in enumerate(LENGTHS):
            columns = slice(PROMPT_WIDTH - prompt, PROMPT_WIDTH + response)
            attention[row, columns] = 1
            sequences[row, columns] = torch.randint(VOCABULARY, (prompt + response,), generator=generator)
        mask = attention[:, -RESPONSE_WIDTH:].float()
        mask[0, 2] = 0  # A tool token between generated tokens.
        sampled = sequences[:, -RESPONSE_WIDTH:]
        predictors = sequences[:, -RESPONSE_WIDTH - 1 : -1]
        trainer_logits = policy.table.detach()[predictors] / temperature
        sampler_logits = matching_tail(
            trainer_logits, trainer_logits + 1.5 * torch.randn(trainer_logits.shape, generator=generator), 4
        )
        advantages = torch.randn(mask.shape, generator=generator)
        old = trainer_logits.log_softmax(-1).gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
        rollout = sampler_logits.log_softmax(-1).gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
        gradient = exact_centered_gradient(trainer_logits, sampler_logits, sampled, advantages, mask, cap)
        references.append((predictors.flatten(), gradient.flatten(0, 1) * mask.sum() / temperature, mask.sum()))
        micro_fields.append(
            dict(
                sequences=sequences,
                attention_mask=attention,
                position_ids=(attention.cumsum(-1) - 1).clamp(min=0),
                num_actions=RESPONSE_WIDTH,
                old_action_log_probs=old,
                base_action_log_probs=None,
                advantages=advantages,
                loss_mask=mask,
                rollout_action_logprobs=rollout,
                response_span_tags=None,
                correction_weights=None if cap is None else (old - rollout).exp().clamp(max=cap),
                sampler_topk=sampler_head(sampler_logits, 4, mask),
            )
        )
    tokens = sum(count for _, _, count in references)
    expected = {"table": torch.zeros_like(policy.table), "weight": torch.zeros_like(policy.weight)}
    for predictors, gradient, _ in references:
        expected["table"].index_add_(0, predictors, gradient / tokens)
        # The weight is the identity, so d(logits) = hidden @ d(weight) in the unchunked model's orientation.
        expected["weight"] += policy.table.detach()[predictors].T @ gradient / tokens
    return micro_fields, expected


@pytest.mark.parametrize("packing", [False, True], ids=["padded", "packed"])
@pytest.mark.parametrize("chunk_size", [None, 3], ids=["full-logits", "chunked"])
@pytest.mark.parametrize("cap", [None, CAP], ids=["uncorrected", "tis"])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_megatron_update_matches_exact_centered_gradient(packing, chunk_size, cap, temperature, free_port):
    micro_fields, expected = policy_batches(cap, temperature)
    settings = dict(packing=packing, chunk_size=chunk_size, cap=cap, temperature=temperature)
    centered, metrics = megatron_update(0, 1, free_port, micro_fields, **settings)
    assert_gradients(centered, expected, chunk_size)
    assert all(row["score_centering/logit_gradient_l1"] > 0 for row in metrics)

    plain_fields = [{**fields, "sampler_topk": None} for fields in micro_fields]
    plain, _ = megatron_update(0, 1, free_port, plain_fields, **settings)
    assert (plain["table"] - expected["table"]).abs().max() > 1e-2


@pytest.mark.parametrize("ranks", [2, 4])
@pytest.mark.parametrize("chunk_size", [None, 3], ids=["full-logits", "chunked"])
def test_context_parallel_ranks_sum_to_the_exact_centered_gradient(ranks, chunk_size, free_port, tmp_path):
    micro_fields, expected = policy_batches(CAP, 0.7)
    settings = dict(packing=True, chunk_size=chunk_size, cap=CAP, temperature=0.7)
    torch.multiprocessing.spawn(
        save_megatron_update, args=(ranks, free_port, micro_fields, settings, tmp_path), nprocs=ranks
    )
    updates = [torch.load(tmp_path / f"{rank}.pt") for rank in range(ranks)]
    total = {name: sum(gradients[name] for gradients, _ in updates) for name in expected}
    assert_gradients(total, expected, chunk_size)
    # Every rank scores the whole response, so each reports the same centering statistics.
    for _, metrics in updates[1:]:
        for row, first in zip(metrics, updates[0][1], strict=True):
            assert row["score_centering/logit_gradient_l1"] == pytest.approx(first["score_centering/logit_gradient_l1"])


def assert_gradients(actual, expected, chunk_size):
    torch.testing.assert_close(actual["table"], expected["table"], atol=1e-5, rtol=1e-4)
    # The chunked projection computes hidden @ weight.T, as Megatron's output layer does.
    weight = expected["weight"] if chunk_size is None else expected["weight"].T
    torch.testing.assert_close(actual["weight"], weight, atol=1e-5, rtol=1e-4)


def test_centering_vanishes_when_the_sampler_matches_the_trainer():
    logits = torch.randn(2, 3, VOCABULARY, generator=torch.Generator().manual_seed(3))
    log_p = logits.log_softmax(-1)
    sampled = log_p.argmax(-1, keepdim=True)
    sampler = sampler_head(logits, 4, torch.ones(2, 3))
    gaps = logits.gather(-1, sampler.token_ids) - logits.gather(-1, sampled)
    for cap in (None, CAP):
        values, metrics = score_centering_loss(
            log_p.gather(-1, sampled).squeeze(-1), torch.ones(2, 3), ScoreCenteringBatch(sampler, gaps, cap)
        )
        torch.testing.assert_close(values, torch.zeros(2, 3), atol=1e-5, rtol=0)
        assert metrics["score_centering/logit_gradient_l1"] < 1e-5


def test_importance_weights_leave_only_truncated_tokens_to_center():
    """Untruncated weights already remove the drift, so centering adds nothing until p / q passes the cap."""
    trainer = torch.tensor([[[0.5, 0.3, 0.2]]]).log()
    sampled = torch.zeros(1, 1, dtype=torch.long)
    log_probs = trainer[..., 0]
    for sampler, drifts in (([0.4, 0.35, 0.25], False), ([0.2, 0.5, 0.3], True)):
        head = sampler_head(torch.tensor([[sampler]]).log(), 2, torch.ones(1, 1))
        gaps = trainer.gather(-1, head.token_ids) - trainer.gather(-1, sampled.unsqueeze(-1))
        _, metrics = score_centering_loss(log_probs, torch.ones(1, 1), ScoreCenteringBatch(head, gaps, CAP))
        assert (metrics["score_centering/logit_gradient_l1"] > 1e-3) is drifts


@pytest.mark.parametrize(
    ("sampler", "trainer"),
    [
        pytest.param([0.75, 0.2, 0.05], [0.55, 0.2, 0.25], id="spread"),
        pytest.param([1 - 2e-5, 1e-5, 1e-5], [1 - 1.1e-4, 1e-5, 1e-4], id="nearly certain"),
    ],
)
def test_reported_size_is_the_drift_gradient_on_the_logits(sampler, trainer):
    """A nearly certain token has large coefficients but almost no gradient."""
    logits = torch.tensor([[trainer]]).log().requires_grad_()
    head = SamplerTopK(torch.tensor([[[0, 1]]]), torch.tensor([[sampler[:2]]]).log())
    gaps = logits[..., :2] - logits[..., :1]
    values, metrics = score_centering_loss(
        logits.log_softmax(-1)[..., 0], torch.ones(1, 1), ScoreCenteringBatch(head, gaps, CAP)
    )
    values.sum().backward()
    assert metrics["score_centering/logit_gradient_l1"] == pytest.approx(logits.grad.abs().sum().item(), rel=2e-2)


def test_a_head_holding_all_probability_stays_finite():
    """Rounding can leave no tail in either distribution; the tail ratio must not explode."""
    sampler = SamplerTopK(torch.tensor([[[3, 5]]]), torch.tensor([[[math.log(0.7), math.log(0.3)]]]))
    gaps = torch.tensor([[[0.0, math.log(0.4 / 0.6)]]], requires_grad=True)
    log_probs = torch.tensor([[math.log(0.6)]], requires_grad=True)
    values, _ = score_centering_loss(log_probs, torch.ones(1, 1), ScoreCenteringBatch(sampler, gaps, None))
    values.sum().backward()
    # c = q - p on the head: (0.1, -0.1).
    assert log_probs.grad.item() == pytest.approx(0.0, abs=1e-5)
    assert gaps.grad.flatten().tolist() == pytest.approx([0.1, -0.1], abs=1e-5)


def centering_config(**changes):
    cfg = example_dummy_config()
    overrides = {
        "trainer.algorithm.score_centering": True,
        "trainer.algorithm.policy_loss_type": "importance_sampling",
        "trainer.algorithm.off_policy_correction": "tis",
        "trainer.algorithm.use_kl_loss": False,
        "trainer.policy_mini_batch_size": 2,
        "trainer.placement.policy_num_gpus_per_node": 1,
        "trainer.placement.colocate_all": False,
        "generator.sampling_params.logprobs": 32,
        **changes,
    }
    for key, value in overrides.items():
        OmegaConf.update(cfg, key, value, force_add=True)
    return cfg


def test_centering_config_keeps_the_top_k_width_and_uses_the_tis_cap():
    cfg = centering_config()
    validate_cfg(cfg, check_runtime_resources=False)
    assert cfg.generator.sampling_params.logprobs == 32
    assert score_centering_ratio_cap(cfg.trainer.algorithm) == CAP
    # The sampler must report the sampling distribution even when no other term reads rollout scores.
    cfg.trainer.algorithm.off_policy_correction = "none"
    assert score_centering_ratio_cap(cfg.trainer.algorithm) is None
    assert rollout_logprobs_required(cfg.trainer.algorithm)


def test_centering_config_accepts_context_parallel_chunked_training():
    cfg = centering_config(
        **{
            "trainer.policy.megatron_config.context_parallel_size": 2,
            "trainer.policy.megatron_config.output_projection_chunk_size": 1024,
            "trainer.use_sample_packing": True,
            "trainer.placement.policy_num_gpus_per_node": 2,
        }
    )
    validate_cfg(cfg, check_runtime_resources=False)


def test_positive_logprobs_without_a_consumer_stay_rejected():
    cfg = centering_config(**{"trainer.algorithm.score_centering": False})
    with pytest.raises(ValueError, match="score_centering"):
        validate_cfg(cfg, check_runtime_resources=False)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("generator.sampling_params.logprobs", 0, "sampler top-K width"),
        ("trainer.algorithm.policy_loss_type", "regular", "policy_loss_type=importance_sampling"),
        ("trainer.algorithm.off_policy_correction", "icepop", "off_policy_correction"),
        ("trainer.update_epochs_per_batch", 2, "update_epochs_per_batch=1"),
        ("trainer.policy_mini_batch_size", 1, "policy_mini_batch_size"),
        ("trainer.policy.megatron_config.tensor_model_parallel_size", 2, "tensor_model_parallel_size=1"),
        ("trainer.batch_builder", "worker", "score centering"),
    ],
)
def test_unsupported_centering_settings_are_rejected(key, value, message):
    with pytest.raises(ValueError, match=message):
        validate_cfg(centering_config(**{key: value}), check_runtime_resources=False)
