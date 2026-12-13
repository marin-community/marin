"""Probe cadence and consumed diagnostics through the rollout and learner boundaries."""

import asyncio
import inspect
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import ray
import torch
from skyrl_train.config.objective_spec import off_policy_correction, validate_objective
from skyrl_train.distributed.dispatch import ActorInfo, MeshRank
from skyrl_train.objective.correction import compute_correction
from skyrl_train.objective.score_centering_probe import hypothetical_score_probe
from skyrl_train.objective.losses import ppo_policy_loss
from skyrl_train.objective.objective import build_objective_micro_batch, compute_policy_objective
from skyrl_train.objective.reduction import step_counts
from skyrl_train.training_batch import TrainingOutputBatch
from skyrl_train.trajectory_runners.trajectory_processing import concatenate_trajectory_batches
from skyrl_train.config.utils import get_default_config
from skyrl_train.dynamic_sampling import GroupSelectionPolicy
from skyrl_train.group_admission import GroupAdmissionPolicy, GroupAdvantageInvariant
from skyrl_train.rollouts.buffer import (
    BatchPolicy,
    RolloutBuffer,
    RolloutBufferConfig,
    RolloutContentPolicy,
    RolloutGroup,
    RolloutTask,
    RolloutWriter,
)
from skyrl_train.rollouts.context import RolloutRequestSpec, TrainingContext
from skyrl_train.rollouts.loader import PromptLoader, SeededPasses
from skyrl_train.rollouts.payloads import ObjectStorePayloads
from skyrl_train.trainer import RayPPOTrainer
from tests.cpu.task_specs import lowered_task, task_input, text_task
from tests.cpu.util import stub_megatron_modules

stub_megatron_modules()

from skyrl_train.workers.megatron import megatron_model_wrapper as mmw  # noqa: E402


SAMPLES_PER_PROMPT = 2


STALL_TIMEOUT = 10.0


CONTENT_POLICY = RolloutContentPolicy(
    GroupAdmissionPolicy(
        GroupAdvantageInvariant.exact_physical(physical_group_size=SAMPLES_PER_PROMPT),
        rollout_logprobs_required=False,
    ),
    GroupSelectionPolicy(None),
)


class _Prompts:
    def __init__(self, uids: list[str]):
        self._uids = uids

    def __len__(self) -> int:
        return len(self._uids)

    def __getitem__(self, index: int) -> str:
        return self._uids[index]

    def uid(self, index: int) -> str:
        return self._uids[index]

    def collate_fn(self, items: list[str]) -> list[dict]:
        return [_prompt(uid) for uid in items]


def _prompt(uid: str) -> dict:
    return {"uid": uid, "input": task_input(lowered_task(text_task(uid)))}


def _batch() -> dict:
    return {
        "prompt_token_ids": [[1]] * SAMPLES_PER_PROMPT,
        "response_ids": [[2]] * SAMPLES_PER_PROMPT,
        "rewards": [0.0, 1.0],
        "loss_masks": [[1]] * SAMPLES_PER_PROMPT,
        "rollout_logprobs": None,
    }


# Run the real buffer on this event loop; temp-file payloads need no Ray service.
class _InProcessActor:
    """Serve an actor's ``method.remote(...)`` calls on the caller's event loop."""

    def __init__(self, instance):
        self._instance = instance

    def __getattr__(self, name: str) -> SimpleNamespace:
        method = getattr(self._instance, name)

        async def call(*args):
            result = method(*args)
            return await result if inspect.isawaitable(result) else result

        return SimpleNamespace(remote=lambda *args: asyncio.ensure_future(call(*args)))


async def _ignore(groups: list[RolloutGroup]) -> None:
    pass


def _context(config, workers, tmp_path, size, staleness=0, policy=CONTENT_POLICY):
    uids = [str(index) for index in range(16)]
    buffer_config = RolloutBufferConfig(size, size, staleness, BatchPolicy.FULL_BATCH, None, None)
    return TrainingContext(
        PromptLoader(
            _Prompts(uids),
            SeededPasses(len(uids), seed=0, shuffle=False),
            batch_size=size,
            minimum_pool_size=size,
            max_unusable_groups=3,
            max_stale_retries=config.trainer.rollout_buffer.max_stale_retries,
        ),
        buffer_config,
        _InProcessActor(RolloutBuffer(buffer_config)),
        policy,
        RolloutRequestSpec.from_config(config),
        workers,
        ObjectStorePayloads(str(tmp_path)),
        rollout_spans=False,
    )


@pytest.mark.asyncio
async def test_resume_only_uses_compatible_queued_probes(monkeypatch, tmp_path):
    monkeypatch.setattr(ray, "kill", lambda _actor: None)
    config = get_default_config()
    config.generator.n_samples_per_prompt = SAMPLES_PER_PROMPT
    config.generator.sampling_params.logprobs = 0
    config.trainer.algorithm.off_policy_correction = "tis"
    config.trainer.algorithm.score_centering_probe.interval = 1
    config.trainer.algorithm.score_centering_top_k = 32
    ready = asyncio.Event()

    class Workers:
        async def run_task(self, task, writer):
            if not task.request.score_centering_probe_tokens:
                await asyncio.Event().wait()  # Leave later prompts in flight.
            batch = _batch()
            batch.update(
                rewards=[[0.0], [1.0]],
                rollout_logprobs=[np.array([-1.0])] * 2,
                score_probe_positions=[np.array([0]), np.array([0])],
                score_probe_indices=[np.arange(2, 34, dtype=np.int32)[None, :]] * 2,
                score_probe_logprobs=[np.array([[-1.0] + [-5.0] * 31])] * 2,
            )
            await writer.write_rollout(task.lease, RolloutGroup(batch, task.prompt["uid"], 1, task.prompt))
            ready.set()
            return 2

    context = _context(config, Workers(), tmp_path, size=1, staleness=1)
    context.start()
    try:
        await context.publish(1)
        await asyncio.wait_for(ready.wait(), STALL_TIMEOUT)
        state = await context.state_dict()
        assert len(state.ready) == 1
    finally:
        await context.close()
    config.trainer.algorithm.score_centering_probe.interval = 0
    # Enabling full SC instead requires re-sampling. Sparse rows cannot supply dense candidates.
    config.trainer.algorithm.score_centering_enabled = True
    dense_policy = RolloutContentPolicy(
        GroupAdmissionPolicy(
            CONTENT_POLICY.admission.invariant,
            rollout_logprobs_required=True,
            student_topk_width=config.trainer.algorithm.score_centering_top_k,
        ),
        GroupSelectionPolicy(None),
    )
    dense = _context(config, Workers(), tmp_path, size=1, staleness=1, policy=dense_policy)
    try:
        await dense.load_state_dict(state)
        regenerated = await dense.state_dict()
        assert not regenerated.ready
        assert regenerated.loader.retries[0]["uid"] == state.ready[0].verdict.uid
    finally:
        await dense.close()
    config.trainer.algorithm.score_centering_enabled = False
    restored = _context(config, Workers(), tmp_path, size=1, staleness=1)
    await restored.load_state_dict(state)
    restored.start()
    try:
        await restored.publish(1)
        groups, _ = await restored.next_batch(stall_timeout=STALL_TIMEOUT, on_admitted=_ignore)
        trajectory = concatenate_trajectory_batches([groups[0].trajectory_batch], require_rollout_logprobs=True)
        assert "score_probe_positions" in trajectory
        for interval, top_k in ((0, 32), (1, 128), (1, 32)):
            config.trainer.algorithm.score_centering_probe.interval = interval
            config.trainer.algorithm.score_centering_top_k = top_k
            trainer = _trainer(config)
            trainer.global_step = 1
            batch = trainer.convert_to_training_input(trajectory, ["p", "p"], rollout_staleness=[0, 0])
            assert batch["loss_mask"].sum() == 2
            if interval and top_k == 32:
                assert batch["score_topk_indices"].shape == (2, 1, 32)
            else:
                assert not any(key.startswith("score_") for key in batch)
    finally:
        await restored.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("candidate_count", [32, 128])
@pytest.mark.parametrize(
    "interval,centering_enabled,expected_steps",
    [(0, False, []), (None, False, []), (10, False, [1, 11, 21]), (3, False, [1, 4, 7, 10, 20]), (3, True, [])],
)
async def test_periodic_probe_dispatch_is_bounded_across_many_groups_and_repeated_steps(
    tmp_path, monkeypatch, candidate_count, interval, centering_enabled, expected_steps
):
    # The real buffer runs in process; its actor lifetime has no Ray service.
    monkeypatch.setattr(ray, "kill", lambda _actor: None)
    config = get_default_config()
    config.trainer.strategy = "megatron"
    config.trainer.use_sample_packing = True
    config.trainer.policy.sequence_parallel_size = 1
    config.trainer.policy.megatron_config.context_parallel_size = 5
    config.trainer.algorithm.off_policy_correction = "tis"
    config.trainer.algorithm.score_centering_enabled = centering_enabled
    config.trainer.algorithm.score_centering_top_k = candidate_count
    if interval is not None:
        config.trainer.algorithm.score_centering_probe.interval = interval
    config.generator.n_samples_per_prompt = SAMPLES_PER_PROMPT
    config.generator.sampling_params.logprobs = 0
    validate_objective(config)
    requests = []

    class Workers:
        async def run_task(self, task: RolloutTask, writer: RolloutWriter) -> int:
            requests.append(task.request)
            await writer.write_rollout(
                task.lease, RolloutGroup(_batch(), task.prompt["uid"], task.lease.policy_step, task.prompt)
            )
            return SAMPLES_PER_PROMPT

    context = _context(config, Workers(), tmp_path, size=3)
    context.start()
    try:
        for step in (1, 2, 3, 4, 7, 10, 11, 20, 21):
            await context.publish(step)
            groups, _ = await context.next_batch(stall_timeout=STALL_TIMEOUT, on_admitted=_ignore)
            assert len(groups) == 3
        sampled = [request for request in requests if request.score_centering_probe_tokens]
        assert [request.batch_metadata.global_step for request in sampled] == expected_steps
        assert all(
            request.score_centering_probe_tokens == 32 and request.sampling_params["logprobs"] == candidate_count
            for request in sampled
        )
        assert all(
            request.sampling_params["logprobs"] == (candidate_count if centering_enabled else 0)
            for request in requests
            if not request.score_centering_probe_tokens
        )
    finally:
        await context.close()


def _trainer(config):
    trainer = object.__new__(RayPPOTrainer)
    trainer.cfg, trainer.all_metrics, trainer.all_timings = config, {}, {}
    trainer.tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=2)
    trainer.group_advantage_invariant = GroupAdvantageInvariant.exact_physical(physical_group_size=2)
    trainer.policy_model = SimpleNamespace(actor_infos=[ActorInfo(handle=None, rank=MeshRank(0, 0, 0, 0, 1, 1, 1))])
    trainer.critic_model = trainer.ref_model = None
    trainer._training_metrics_enabled = True
    trainer._last_score_probe_time = trainer._last_score_probe_step = None
    trainer.global_step = 7
    trainer.colocate_all = False
    return trainer


def _ppo_loss_and_gradient(batch, algorithm, logits, response):
    logits = logits.detach().requires_grad_()
    mask = batch["loss_mask"]
    old = batch["action_log_probs"]
    behavior = batch["rollout_logprobs"]
    weights = compute_correction(old, behavior, mask, off_policy_correction(algorithm)).weights
    micro = build_objective_micro_batch(
        action_log_probs=logits.log_softmax(-1)[response],
        old_action_log_probs=old,
        base_action_log_probs=None,
        advantages=batch["advantages"],
        loss_mask=mask,
        rollout_logprobs=behavior,
        response_span_tags=None,
        token_entropy=torch.zeros_like(old),
        think_token_weight=1.0,
        teacher=None,
        correction_weights=weights,
    )
    counts = step_counts([mask], [mask], [], [batch["advantages"]], mask.shape[1], lambda x: x)
    objective = compute_policy_objective(
        micro, loss=ppo_policy_loss, counts=counts, config=algorithm, loss_scale=1.0, report_scale=1.0
    )
    loss = objective.optimization_loss
    return loss.detach(), torch.autograd.grad(loss, logits)[0]


@pytest.mark.parametrize("flat_rewards", [False, True])
@pytest.mark.parametrize("candidate_count", [32, 128])
def test_consumed_probe_keeps_alignment_source_context_and_training_inputs_unchanged(
    flat_rewards, candidate_count, megatron_wrapper, monkeypatch, single_rank_group
):
    config = get_default_config()
    config.trainer.strategy = "megatron"
    config.trainer.use_sample_packing = True
    config.trainer.policy.sequence_parallel_size = 1
    config.trainer.algorithm.off_policy_correction = "tis"
    config.trainer.algorithm.score_centering_top_k = candidate_count
    config.trainer.algorithm.use_kl_loss = False
    config.trainer.algorithm.use_entropy_loss = False
    config.trainer.algorithm.eps_clip_low = config.trainer.algorithm.eps_clip_high = 0.2
    positions = np.array([0, 1, 1024, 4095], dtype=np.int32)
    mask = np.zeros(4096, dtype=np.int64)
    mask[[0, 1024, 4095]] = 1  # Trainer filtering removed the sampled position 1.
    sources = np.full(4096, -1, dtype=np.int64)
    sources[[0, 1024]] = [7, 4]
    current = torch.cat(
        (torch.tensor([0.5, 0.25], dtype=torch.float64), torch.full((128,), 0.25 / 128, dtype=torch.float64))
    )
    behavior = torch.cat(
        (torch.tensor([0.125, 0.125], dtype=torch.float64), torch.full((128,), 0.75 / 128, dtype=torch.float64))
    )
    trajectory = {
        "prompt_token_ids": [[1], [1]],
        "response_ids": [[0] * 4096, [129]],
        "rewards": [[0.0] * 4096, [1.0]],
        "loss_masks": [mask.tolist(), [1]],
        "rollout_logprobs": [np.full(4096, np.log(0.125)), np.array([float(behavior[129].log())])],
        "rollout_policy_steps": [sources, np.array([-1])],
    }
    wrapper = megatron_wrapper(packing=True, controller=None, num_experts=8)
    wrapper.actor_module[0].training = False
    monkeypatch.setattr(mmw.mpu, "get_tensor_model_parallel_group", lambda: single_rank_group, raising=False)
    monkeypatch.setattr(mmw.mpu, "get_tensor_model_parallel_rank", lambda: 0, raising=False)
    monkeypatch.setattr(mmw.mpu, "get_context_parallel_group", lambda: single_rank_group, raising=False)
    results = []
    for probe in (False, True):
        config.trainer.algorithm.score_centering_probe.interval = int(probe)
        trainer = _trainer(config)
        evidence = (
            {
                # The second response was queued with a different K.
                "score_probe_positions": [positions, np.array([0])],
                "score_probe_indices": [np.tile(np.arange(candidate_count, dtype=np.int32), (4, 1)), np.array([[0]])],
                "score_probe_logprobs": [np.tile(behavior[:candidate_count].log().numpy(), (4, 1)), np.array([[-1.]])],
            }
            if probe
            else {}
        )
        batch = trainer.convert_to_training_input(
            {**trajectory, **evidence}, ["prompt", "prompt"], rollout_staleness=[3, 3]
        )
        parameters = current.log()
        logprobs = parameters.log_softmax(-1)
        response = torch.zeros((2, 4096), dtype=torch.long)
        response[1, 0] = 129
        old = logprobs.detach()[response]
        advantages = torch.zeros_like(old)
        if not flat_rewards:
            advantages[0, [0, 1024, 4095]] = torch.tensor([2.0, -1.0, 0.0], dtype=advantages.dtype)
        batch["advantages"] = advantages
        if probe:
            torch.testing.assert_close(batch["score_probe_positions"], torch.tensor([[0, 1024, 4095], [0, 0, 0]]))
            torch.testing.assert_close(
                batch["score_probe_source_steps"][0], torch.tensor([7, 4, -1], dtype=torch.int32)
            )
            assert batch["score_topk_indices"].shape == (2, 3, candidate_count)
            assert (batch["score_topk_indices"][1] == -1).all()

        def run_policy(mode, method, data=None):
            if method == "empty_cache":
                return []
            assert method == "forward"
            assert ("score_topk_indices" in data) == ("score_probe_positions" in data) == probe
            tokens, packed = mmw.preprocess_packed_seqs(data["sequences"], data["attention_mask"].bool())
            scored = wrapper._response_logprobs(
                (parameters - parameters[0]).expand(*tokens.shape, len(parameters)),
                data["sequences"],
                data["attention_mask"],
                4096,
                packed,
                data.get("score_topk_indices"),
                data.get("score_probe_positions"),
            )
            output = TrainingOutputBatch({"output": scored.scores})
            if scored.selected_logprobs is not None:
                output["score_old_logprobs"] = scored.selected_logprobs.double()
            return [output]

        trainer.policy_model.async_run_ray_method = run_policy
        monkeypatch.setattr(ray, "get", lambda results: results)
        trainer.fwd_logprobs_values_reward(batch)
        if probe:
            trainer._finish_score_probe(batch)
            metrics = trainer.all_metrics
            prefix = "score_centering_probe/"
            assert metrics[prefix + "zero_advantage_fraction"] == pytest.approx(1 if flat_rewards else 1 / 3)
            reference_logits = current.log().requires_grad_()
            reference_logp = reference_logits.log_softmax(-1)
            # An independent dense expectation of the ordinary clipped loss's
            # pre-update coefficient. The omitted q tail is proportional to p.
            coefficient = torch.minimum(reference_logp.exp().detach(), 2 * behavior)
            reference_correction = (coefficient * reference_logp).sum()
            reference_gradient = torch.autograd.grad(reference_correction, reference_logits)[0]
            unit_l1 = float(reference_gradient.abs().sum())
            assert metrics[prefix + "unit_advantage_logit_correction_l1_mean"] == pytest.approx(unit_l1, abs=1e-7)
            assert metrics[prefix + "logit_correction_l1_mean"] == pytest.approx(
                0 if flat_rewards else unit_l1, abs=1e-7
            )
            assert metrics[prefix + "ordinary_logit_gradient_l1_mean"] == pytest.approx(
                0 if flat_rewards else 2.0, abs=1e-7
            )
            if not flat_rewards:
                assert metrics[prefix + "logit_correction_l1_ratio"] == pytest.approx(unit_l1 / 2, abs=1e-7)
            assert metrics[prefix + "sampled_tis_clipped_fraction"] == 1
            assert metrics[prefix + "student_behavior_log_ratio_abs_mean"] == pytest.approx(float(np.log(4)))
            assert metrics[prefix + "coverage"] == 0.75
            assert metrics[prefix + "source_age_max"] == 3
            assert metrics[prefix + "long_responses"] == 1
            assert metrics[prefix + "first256_tokens"] == metrics[prefix + "last256_tokens"] == 1
            for source in ("fresh", "stale", "unknown"):
                assert metrics[prefix + source + "_source_tokens"] == 1
            omitted = (130 - candidate_count) / 128
            assert metrics[prefix + "student_omitted_mass_mean"] == pytest.approx(0.25 * omitted, abs=1e-7)
            assert metrics[prefix + "behavior_omitted_mass_mean"] == pytest.approx(0.75 * omitted, abs=1e-7)
            assert not any(key.startswith("score_") for key in batch)
        results.append(
            (
                {name: None if tensor is None else tensor.detach().clone() for name, tensor in batch.items()},
                deepcopy(batch.metadata),
                _ppo_loss_and_gradient(batch, config.trainer.algorithm, parameters, response),
            )
        )
    baseline, observed = results
    assert observed[0].keys() == baseline[0].keys()
    for name, tensor in baseline[0].items():
        torch.testing.assert_close(observed[0][name], tensor, atol=0, rtol=0, equal_nan=True)
    assert observed[1] == baseline[1]
    torch.testing.assert_close(observed[2], baseline[2], atol=0, rtol=0)
    if not flat_rewards:
        assert baseline[2][1].abs().sum() > 0


def test_probe_counts_each_response_once_and_excludes_future_samples():
    # Two positions in the long response and only one in the short response.
    scores = torch.full((2, 2), -1.0)
    steps = torch.tensor([[3, 3], [2, -1]])
    valid = steps >= 0

    def measure():
        return hypothetical_score_probe(
            scores.unsqueeze(-1),
            scores.unsqueeze(-1),
            scores,
            scores,
            torch.ones_like(scores),
            valid,
            steps,
            response_positions=torch.tensor([[0, 99], [0, 0]]),
            response_lengths=torch.tensor([100, 2]),
            training_step=3,
            loss_tokens=102,
            tis_cap=2,
            eps_clip_low=0.2,
            eps_clip_high=0.2,
        )

    assert measure()["score_centering_probe/sampled_response_length_mean"] == 51
    steps[1, 0] = 4
    metrics = measure()
    assert metrics["score_centering_probe/future_source_tokens"] == 1
    assert metrics["score_centering_probe/sampled_tokens"] == 2
    assert metrics["score_centering_probe/source_age_max"] == 0
