"""Single-turn sampler evidence through the Levanter by-value path."""

import asyncio

import numpy as np
import pytest
from omegaconf import OmegaConf
from rolloutengine.models import ModelRequest
from taskcompendium.grading_result import GradeResult, Outcome

from marinskyrl.distillation import levanter_score_width, validate_generation_logprobs
from skyrl_train.config.utils import get_default_config
from skyrl_train.group_admission import AdmissionRejection, GroupAdmissionPolicy, GroupAdvantageInvariant
from skyrl_train.inference_engines.inference_engine_client import InferenceEngineClient
from skyrl_train.inference_engines.response_topk import select_response_topk
from skyrl_train.inference_engines.utils import get_sampling_params_for_backend
from skyrl_train.inference_engines.vllm.route_capture import response_routes
from skyrl_train.rollouts.buffer import RolloutGroup
from skyrl_train.rollouts.task_projections import WholeTaskProjection
from skyrl_train.rollouts.task_worker import _model_turn
from skyrl_train.rollouts.training_record import TrainingRollout, TrainingStep, TrainingTransition
from skyrl_train.trajectory_runners.model_clients import DirectModelClient
from skyrl_train.trajectory_runners.types import TaskRequestBatch
from tests.cpu.task_specs import lowered_task, task_input, text_task


@pytest.fixture
def config():
    cfg = get_default_config()
    cfg.trainer.strategy = "levanter"
    cfg.trainer.batch_builder = "driver"
    cfg.generator.r3_transport = "by_value"
    cfg.generator.sampling_params.logprobs = 2
    cfg.generator.enable_http_endpoint = False
    cfg.generator.run_engines_locally = True
    cfg.generator.apply_overlong_filtering = False
    return cfg


@pytest.mark.parametrize(
    "key,value",
    [
        ("trainer.batch_builder", "worker"),
        ("generator.r3_transport", "resident"),
        ("generator.run_engines_locally", False),
        ("generator.backend", "remote"),
        ("trainer.strategy", "megatron"),
    ],
)
def test_only_local_levanter_driver_accepts_undistilled_candidate_scores(config, key, value):
    validate_generation_logprobs(config)
    OmegaConf.update(config, key, value)
    with pytest.raises(ValueError, match=r"Levanter score centering|positive generator"):
        validate_generation_logprobs(config)


class _Sampler:
    """Model the vLLM output boundary across a weight update interrupting one turn."""

    async def generate(self, request):
        prompt = request["prompt_token_ids"][0]
        first = len(prompt) == 2
        chosen, stamp = (5, 3) if first else (8, 4)
        values = {7: -1.0, 8: -2.0, 5: -4.0} if first else {8: -0.5, 9: -3.0}
        ids, scores = select_response_topk(values, request["sampling_params"]["logprobs"])
        routes = np.asarray([[[index, index + 256]] for index in range(len(prompt))])
        return dict(
            responses=["a" if first else "b"],
            response_ids=[[chosen]],
            response_logprobs=[[values[chosen]]],
            stop_reasons=["abort" if first else "length"],
            student_topk_indices=[[ids]],
            behavior_topk_logprobs=[[scores]],
            routed_experts=[response_routes(routes, 1)],
            response_policy_steps=[[stamp]],
        )


class _Tokenizer:
    eos_token_id = 10

    def decode(self, tokens, skip_special_tokens):
        return "".join({5: "a", 8: "b"}[token] for token in tokens)


def test_retry_preserves_natural_topk_routes_and_policy_steps_through_group_admission(config):
    tokenizer = _Tokenizer()
    engine = InferenceEngineClient([_Sampler()], tokenizer, config)
    config.generator.sampling_params.max_generate_length = 2
    turn = asyncio.run(
        _model_turn(
            DirectModelClient(engine),
            ModelRequest(messages=(), options={}, prompt_token_ids=(1, 2)),
            sampling_params=get_sampling_params_for_backend(config.generator.backend, config.generator.sampling_params),
            max_context_length=4,
            max_prompt_length=2,
            chat_template_kwargs={},
            session_id="trial",
        )
    )
    task = text_task("candidate-test")
    sample = TrainingRollout(
        task_id=task.id,
        messages=(turn.message,),
        prompt_token_ids=turn.prompt_token_ids,
        response_token_ids=turn.response_token_ids,
        loss_mask=(1, 1),
        logprobs=turn.logprobs,
        grade=GradeResult(Outcome.GRADED, 1.0),
        stop_reason=turn.stop_reason,
        steps=(TrainingStep(turn, TrainingTransition(done=True, reward=1.0), 1, 0),),
    )
    request = TaskRequestBatch(rows=(task_input(lowered_task(task)),))
    batch = WholeTaskProjection(config.generator, tokenizer).project([sample], request)
    group = RolloutGroup(batch, task.id, 3, {})
    admission = GroupAdmissionPolicy(
        GroupAdvantageInvariant.exact_physical(physical_group_size=1),
        rollout_logprobs_required=True,
        student_topk_width=levanter_score_width(config),
    )
    assert admission.evaluate(group).accepted
    np.testing.assert_array_equal(batch["response_ids"], [[5, 8]])
    np.testing.assert_array_equal(batch["student_topk_indices"], [[[7, 8], [8, 9]]])
    np.testing.assert_array_equal(batch["behavior_topk_logprobs"], [[[-1, -2], [-0.5, -3]]])
    np.testing.assert_array_equal(batch["rollout_routed_experts"], [[[[1, 257]], [[2, 258]]]])
    np.testing.assert_array_equal(batch["rollout_policy_steps"], [[3, 4]])
    del batch["behavior_topk_logprobs"]
    assert admission.evaluate(group).rejections == (AdmissionRejection.MISSING_BEHAVIOR_TOPK,)
