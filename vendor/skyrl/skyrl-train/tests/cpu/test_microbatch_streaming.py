"""Streamed micro-batch staging matches resident staging and frees promptly.

The Megatron policy trainer streams host-resident micro-batch payloads to the
device when the pipeline scheduler pulls them (instead of staging a whole
accumulation window up front). These tests pin the contract:

- normalization counts computed by staging one micro-batch at a time equal the
  resident-input counts bit-for-bit;
- ``MegatronPolicyMicroBatch.to_device`` stages every field with values,
  dtypes, and shapes intact;
- the schedule-driven staging path stages exactly the pulled payload, keeps no
  device tensor alive after the pass, and leaves the source payloads on the
  host;
- the streamed FTPO empty-guard keeps the zero/nonzero verdict of the resident
  stacked sum.
"""

import dataclasses
import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

from skyrl_train.distillation import TeacherTopKInput
from skyrl_train.ftpo import FTPOTargets, ftpo_counts, ftpo_minibatch_is_empty, streamed_ftpo_counts
from skyrl_train.objective.reduction import (
    MicroCountTensors,
    policy_data_weights,
    step_counts,
    streamed_step_counts,
)
from tests.cpu.util import stub_megatron_modules

WRAPPER = "skyrl_train.workers.megatron.megatron_model_wrapper"


def _micro_batch_type():
    stub_megatron_modules()
    # Megatron is optional in CPU CI; load the wrapper after installing its stubs.
    from skyrl_train.workers.megatron.megatron_model_wrapper import MegatronPolicyMicroBatch

    return MegatronPolicyMicroBatch


def _identity_reduce(value):
    return value


def _micro_count_tensors(micros):
    """Mirror the wrapper's count payload construction from micro-batches."""
    for micro in micros:
        teacher = micro.loss_mask * micro.distillation.valid_mask if micro.distillation is not None else None
        yield MicroCountTensors(
            policy_weights=policy_data_weights(micro.loss_mask, micro.response_span_tags, 1.0),
            loss_mask=micro.loss_mask,
            advantages=micro.advantages,
            teacher_weights=teacher,
        )


def _reference_micros(seed=0, count=4, batch=3, response=5, with_optional=True):
    generator = torch.Generator().manual_seed(seed)
    micros = []
    for _ in range(count):
        loss_mask = (torch.rand((batch, response), generator=generator) > 0.4).long()
        optional = {
            "rollout_action_logprobs": None,
            "response_span_tags": None,
        }
        if with_optional:
            optional = {
                "response_span_tags": torch.randint(0, 4, (batch, response), generator=generator),
                "rollout_action_logprobs": torch.randn((batch, response), generator=generator),
                "correction_weights": torch.rand((batch, response), generator=generator),
                "pair_roles": torch.tensor([1.0, -1.0, 1.0]),
                "distillation": TeacherTopKInput(
                    teacher_topk_indices=torch.randint(0, 32, (batch, response, 4), generator=generator),
                    teacher_topk_logprobs=torch.randn((batch, response, 4), generator=generator),
                    retained_mass=torch.rand((batch, response), generator=generator),
                    valid_mask=(torch.rand((batch, response), generator=generator) > 0.3).long(),
                    loss_weights=torch.rand((batch, response), generator=generator),
                ),
                "ftpo": FTPOTargets(
                    candidate_ids=torch.randint(0, 32, (batch, response, 2), generator=generator),
                    chosen_mask=torch.ones((batch, response, 2), dtype=torch.bool),
                    reference_logits=torch.randn((batch, 32), generator=generator),
                    repair_mask=None,
                    weights=torch.rand((batch, response), generator=generator),
                ),
            }
        micros.append(
            _micro_batch_type()(
                sequences=torch.randint(0, 32, (batch, response + 4), generator=generator),
                attention_mask=torch.ones((batch, response + 4), dtype=torch.bool),
                position_ids=torch.arange(response + 4).expand(batch, -1).contiguous(),
                num_actions=response,
                old_action_log_probs=torch.randn((batch, response), generator=generator),
                base_action_log_probs=torch.randn((batch, response), generator=generator),
                advantages=torch.randn((batch, response), generator=generator),
                loss_mask=loss_mask,
                rollout_routed_experts=torch.randint(0, 8, (batch, response, 3, 2), generator=generator),
                **optional,
            )
        )
    return micros


def test_streamed_step_counts_match_resident_counts():
    micros = _reference_micros()

    resident = step_counts(
        [micro.loss_mask for micro in micros],
        [micro.loss_mask for micro in micros],
        [micro.loss_mask * micro.distillation.valid_mask for micro in micros],
        [micro.advantages for micro in micros],
        128,
        _identity_reduce,
    )
    streamed = streamed_step_counts(list(_micro_count_tensors(micros)), 128, _identity_reduce, torch.device("cpu"))

    assert streamed == resident


def test_streamed_step_counts_stage_only_count_tensors(monkeypatch):
    """Count staging moves only each micro-batch's small count tensors.

    The count pass must never stage payload inputs (``sequences``,
    ``rollout_routed_experts``): those stream inside the pipeline scheduler
    instead. Staging four count tensors per micro-batch bounds the count pass
    to one micro-batch's worth of small tensors.
    """
    micros = _reference_micros(count=3)
    count_payloads = list(_micro_count_tensors(micros))
    staged_sources = []

    original_to = torch.Tensor.to

    def tracking_to(self, device, *args, **kwargs):
        staged_sources.append(self)
        return original_to(self, device, *args, **kwargs)

    with monkeypatch.context() as scope:
        scope.setattr(torch.Tensor, "to", tracking_to)
        counts = streamed_step_counts(count_payloads, 128, _identity_reduce, torch.device("cpu"))

    assert counts.policy.tokens > 0
    expected = {id(tensor) for payload in count_payloads for tensor in payload.__dict__.values() if tensor is not None}
    # 4 staged tensors per micro-batch (policy weights, loss mask,
    # advantages, teacher weights), nothing else.
    assert len(staged_sources) == 3 * 4
    assert all(id(source) in expected for source in staged_sources)
    payload_ids = {id(micro.sequences) for micro in micros} | {id(micro.rollout_routed_experts) for micro in micros}
    assert all(id(source) not in payload_ids for source in staged_sources)


def test_streamed_ftpo_counts_match_resident_counts():
    micros = _reference_micros()
    resident = ftpo_counts([micro.ftpo for micro in micros], [micro.loss_mask for micro in micros], _identity_reduce)
    streamed = streamed_ftpo_counts(
        [(micro.ftpo, micro.loss_mask) for micro in micros], _identity_reduce, torch.device("cpu")
    )
    assert streamed == resident


def _zeroed_ftpo_micros(micros):
    """Return copies of the micros with every FTPO-active term zeroed."""
    replaced = []
    for micro in micros:
        ftpo = micro.ftpo
        if ftpo is not None and ftpo.weights is not None:
            ftpo = dataclasses.replace(ftpo, weights=torch.zeros_like(ftpo.weights))
        replaced.append(dataclasses.replace(micro, loss_mask=torch.zeros_like(micro.loss_mask), ftpo=ftpo))
    return replaced


def test_ftpo_minibatch_is_empty_matches_resident_stacked_sum():
    """The streamed guard keeps the zero/nonzero verdict of the old stacked sum."""
    active_micros = _reference_micros(count=2)

    assert ftpo_minibatch_is_empty(_zeroed_ftpo_micros(active_micros), torch.device("cpu"), _identity_reduce)
    assert not ftpo_minibatch_is_empty(active_micros, torch.device("cpu"), _identity_reduce)

    # A nonzero FTPO weight with an all-zero loss mask still counts as active.
    weight_only = dataclasses.replace(active_micros[0], loss_mask=torch.zeros_like(active_micros[0].loss_mask))
    assert not ftpo_minibatch_is_empty([weight_only], torch.device("cpu"), _identity_reduce)


def test_ftpo_minibatch_is_empty_accumulates_across_the_dp_group():
    """The guard reduces over the DP group, not just the local window."""
    calls = []

    def summing_reduce(value):
        calls.append(value)
        return value

    micros = _reference_micros(count=2)
    assert ftpo_minibatch_is_empty(_zeroed_ftpo_micros(micros), torch.device("cpu"), summing_reduce)
    assert len(calls) == 1


def test_micro_batch_to_device_stages_every_field_with_values_intact():
    micros = _reference_micros(count=1)
    staged = micros[0].to_device(torch.device("cpu"))

    assert staged is not micros[0]
    assert staged.num_actions == micros[0].num_actions
    for field in (
        "sequences",
        "attention_mask",
        "position_ids",
        "old_action_log_probs",
        "base_action_log_probs",
        "advantages",
        "loss_mask",
        "rollout_action_logprobs",
        "correction_weights",
        "response_span_tags",
        "rollout_routed_experts",
        "pair_roles",
    ):
        source, moved = getattr(micros[0], field), getattr(staged, field)
        assert moved.dtype == source.dtype
        assert moved.shape == source.shape
        torch.testing.assert_close(moved, source, rtol=0, atol=0)
    # A same-device staging may alias; a cross-device staging must not.
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        restaged = micros[0].to_device(torch.device("cuda"))
        assert restaged.sequences.device.type == "cuda"
        assert restaged.sequences.data_ptr() != micros[0].sequences.data_ptr()
        torch.testing.assert_close(restaged.sequences.cpu(), micros[0].sequences, rtol=0, atol=0)
    assert staged.ftpo is not micros[0].ftpo or not cuda_available
    assert staged.distillation is not micros[0].distillation


def test_micro_batch_to_device_stages_minimal_payload():
    micros = _reference_micros(count=1, with_optional=False)
    staged = micros[0].to_device(torch.device("cpu"))
    assert staged.response_span_tags is None
    assert staged.ftpo is None
    assert staged.distillation is None
    assert staged.rollout_action_logprobs is None
    assert staged.rollout_routed_experts is not None
    torch.testing.assert_close(staged.loss_mask, micros[0].loss_mask, rtol=0, atol=0)


@pytest.fixture
def streaming_wrapper(monkeypatch):
    """Construct the policy wrapper with a complete default algorithm config."""
    stub_megatron_modules()
    from omegaconf import OmegaConf

    from skyrl_train.config.utils import get_default_config
    from skyrl_train.objective.losses import ppo_policy_loss
    from skyrl_train.workers.megatron import megatron_model_wrapper as mmw

    monkeypatch.setattr(mmw, "get_model_config", lambda model: model.config)
    monkeypatch.setattr(mmw.mpu, "is_pipeline_first_stage", lambda **kwargs: True, raising=False)
    monkeypatch.setattr(mmw.mpu, "is_pipeline_last_stage", lambda **kwargs: True, raising=False)
    monkeypatch.setattr(mmw.mpu, "get_context_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(mmw.mpu, "get_context_parallel_rank", lambda: 0, raising=False)
    monkeypatch.setattr(mmw.mpu, "get_tensor_model_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(mmw.mpu, "get_tensor_model_parallel_rank", lambda: 0, raising=False)
    monkeypatch.setattr(mmw.mpu, "get_tensor_model_parallel_group", lambda: None, raising=False)
    monkeypatch.setattr(mmw.mpu, "get_data_parallel_group", lambda **kwargs: None, raising=False)
    monkeypatch.setattr(mmw.mpu, "get_pipeline_model_parallel_last_rank", lambda: 0, raising=False)
    monkeypatch.setattr(mmw.mpu, "get_pipeline_model_parallel_group", lambda: None, raising=False)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda value, **kwargs: value)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)

    config = get_default_config()
    config.trainer.use_sample_packing = False
    # validate_cfg derives this from the generator context; add it directly for the fixture.
    OmegaConf.set_struct(config, False)
    config.trainer.algorithm.max_seq_len = 128
    actor = SimpleNamespace(config=SimpleNamespace(num_moe_experts=8), training=True)
    wrapper = mmw.MegatronModelWrapper(config, [actor], logprob_chunk_size=None)
    wrapper.policy_loss_fn = ppo_policy_loss
    return wrapper


def test_forward_step_stages_only_the_pulled_payload(streaming_wrapper, monkeypatch):
    """The schedule-driven staging path stages exactly one payload per pull.

    Monkeypatches the pipeline schedule with a 1F1B-style pull loop and
    checks that (a) each pull stages the payload that the iterator yielded,
    and (b) no staged device copy outlives the pass.
    """
    wrapper = streaming_wrapper
    micros = _reference_micros(count=3, with_optional=False)
    staged_copies = []
    pulls = []

    def fake_schedule(*, forward_step_func, data_iterator, model, **kwargs):
        collected = []
        for _ in range(len(micros)):
            outputs, loss_func = forward_step_func(data_iterator, model)
            loss, reduced = loss_func(outputs)
            loss.backward()
            collected.append(reduced)
        return collected

    monkeypatch.setattr(f"{WRAPPER}.get_forward_backward_func", lambda: fake_schedule)

    micro_batch_type = _micro_batch_type()
    original_to_device = micro_batch_type.to_device

    def recording_to_device(self, device):
        staged = original_to_device(self, device)
        staged_copies.append(weakref.ref(staged))
        pulls.append(self)
        return staged

    monkeypatch.setattr(micro_batch_type, "to_device", recording_to_device)

    # `_forward_micro_batch` runs the model boundary; stub it to a
    # deterministic logits function so the full loss path is exercised without
    # Megatron. Logits stay differentiable so backward keeps the staged
    # payload alive through the loss, like the real path.
    def fake_forward_micro_batch(model, sequences, attention_mask, position_ids, **kwargs):
        vocab = 32
        logits = torch.zeros(
            (sequences.shape[0], sequences.shape[1], vocab),
            dtype=torch.float32,
            device=sequences.device,
        )
        logits.scatter_(-1, sequences.unsqueeze(-1), 1.0)
        return logits.requires_grad_(True), None

    monkeypatch.setattr(wrapper, "_forward_micro_batch", fake_forward_micro_batch)

    metrics = wrapper.forward_backward_mini_batch(
        micro_batches=micros,
        seq_len=micros[0].sequences.shape[1],
        micro_batch_size=micros[0].sequences.shape[0],
        temperature=1.0,
    )

    assert len(metrics) == len(micros)
    assert pulls == micros
    # Source payloads never moved to the device.
    assert all(micro.sequences.device.type == "cpu" for micro in micros)
    # The scheduler holds no staged copy after the pass returns.
    gc.collect()
    assert all(reference() is None for reference in staged_copies)


def _schedule_and_model(monkeypatch, wrapper, micro_count):
    """Install a 1F1B-style pull schedule and a trainable logits head.

    Returns ``(parameters, schedule)`` where the head's weights receive
    gradients through the full PPO loss path, so streamed and resident runs
    can be compared on loss, gradients, and metrics.
    """
    embedding = torch.nn.Embedding(32, 32)
    head = torch.nn.Linear(32, 32)
    parameters = list(embedding.parameters()) + list(head.parameters())
    with torch.no_grad():
        for parameter in parameters:
            parameter.copy_(torch.randn_like(parameter))

    def fake_forward_micro_batch(model, sequences, attention_mask, position_ids, **kwargs):
        hidden = head(embedding(sequences.long()))
        logits = hidden @ torch.eye(32, dtype=hidden.dtype)
        return logits, None

    monkeypatch.setattr(wrapper, "_forward_micro_batch", fake_forward_micro_batch)

    def fake_schedule(*, forward_step_func, data_iterator, model, **kwargs):
        collected = []
        for _ in range(micro_count):
            outputs, loss_func = forward_step_func(data_iterator, model)
            loss, reduced = loss_func(outputs)
            loss.backward()
            collected.append(reduced)
        return collected

    monkeypatch.setattr(f"{WRAPPER}.get_forward_backward_func", lambda: fake_schedule)
    return parameters, fake_schedule


def _reset_gradients(parameters):
    for parameter in parameters:
        parameter.grad = None


def _run_mini_batch(wrapper, micros):
    return wrapper.forward_backward_mini_batch(
        micro_batches=micros,
        seq_len=micros[0].sequences.shape[1],
        micro_batch_size=micros[0].sequences.shape[0],
        temperature=1.0,
    )


def test_streamed_payloads_match_resident_payloads(streaming_wrapper, monkeypatch):
    """Streamed host payloads and pre-staged device payloads train identically.

    The old path staged every micro-batch on the device before the
    forward-backward pass; the new path stages on pull. Both must produce the
    same losses, gradients, and reported statistics for identical inputs.
    """
    parameters, _ = _schedule_and_model(monkeypatch, streaming_wrapper, 3)
    host_micros = _reference_micros(seed=7, count=3, with_optional=False)

    # Resident baseline: the payloads the old trainer built (already staged).
    resident_micros = [micro.to_device(torch.device("cpu")) for micro in host_micros]
    assert resident_micros[0].sequences is not None

    streamed_metrics = _run_mini_batch(streaming_wrapper, host_micros)
    streamed_grads = [None if p.grad is None else p.grad.clone() for p in parameters]

    _reset_gradients(parameters)
    resident_metrics = _run_mini_batch(streaming_wrapper, resident_micros)
    resident_grads = [None if p.grad is None else p.grad.clone() for p in parameters]

    assert len(streamed_metrics) == len(resident_metrics) == 3
    for streamed, resident in zip(streamed_metrics, resident_metrics, strict=True):
        assert streamed.keys() == resident.keys()
        for key in streamed:
            assert streamed[key] == pytest.approx(resident[key]), f"metric {key} diverged"

    for streamed, resident in zip(streamed_grads, resident_grads, strict=True):
        assert (streamed is None) == (resident is None)
        if streamed is not None:
            torch.testing.assert_close(streamed, resident, rtol=0, atol=0)
