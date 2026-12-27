# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
from dataclasses import replace

import pytest
from marin.evaluation.model_config import AgentConfig, GenerationConfig, ModelConfig, ResourceHint, ServeConfig
from verifyit.judge_contract import validate_judge_spec
from verifyit.spec import JudgeSamplingParams, JudgeSpec, judge_spec_id, parse_spec, render_spec

from experiments.evaluation.judge_binding import judge_spec
from experiments.evaluation.judge_config import MICRO210_JUDGE

SHA = "0123456789abcdef0123456789abcdef01234567"
RUBRIC = JudgeSpec(
    rubric="labels",
    references=("gold answer",),
    system_prompt="Grade the answer as CORRECT or INCORRECT.",
    prompt_template="Reference: {reference}\nAnswer: {candidate}",
    label_scores={"CORRECT": 1.0, "INCORRECT": 0.0},
    label_scan="whole",
    sampling=JudgeSamplingParams(temperature=0.3, top_p=0.8),
    reasoning_effort="high",
    max_completion_tokens=4096,
)
MODEL = ModelConfig(
    name="judge",
    location="org/judge",
    revision=SHA,
    apply_chat_template=True,
    resource_hint=ResourceHint(gpu={"H100": 1}),
    serve=ServeConfig(
        max_model_len=32768,
        vllm_extra_args=("--dtype", "bfloat16", "--quantization", "fp8"),
        auto_overrides=False,
    ),
    generation=GenerationConfig(chat_template_kwargs={"enable_thinking": False}),
    agent=AgentConfig(
        agent_kwargs={"extra_body": '{"chat_template_kwargs":{"enable_thinking":true},"temperature":0.9,"top_p":0.1}'}
    ),
)


def test_judge_spec_copies_the_served_identity_and_keeps_rubric_sampling():
    spec = judge_spec(MODEL, RUBRIC)

    assert spec.model == "org/judge"
    assert spec.model_revision == SHA
    assert spec.endpoint_kind == "vllm"
    assert spec.model_dtype == "bfloat16"
    assert spec.model_quantization == "fp8"
    assert spec.chat_template_kwargs == {"enable_thinking": True}
    assert spec.api == "chat_completions"
    assert spec.max_model_len == 32768
    assert spec.max_completion_tokens == 4096
    # The agent body's temperature, top_p and the generation template options never supply sampling.
    assert spec.sampling == JudgeSamplingParams(temperature=0.3, top_p=0.8)
    assert spec.reasoning_effort == "high"
    assert spec.judge_spec_id == judge_spec_id(spec)
    validate_judge_spec(spec)


def test_judge_spec_bounds_the_request_by_the_served_context():
    model = replace(MODEL, serve=replace(MODEL.serve, max_model_len=2048))

    spec = judge_spec(model, RUBRIC)

    assert spec.max_model_len == 2048
    assert spec.max_completion_tokens == 2048
    assert spec.context_char_limit == 2048


def test_judge_spec_leaves_the_rubric_budget_when_the_model_declares_no_window():
    model = replace(MODEL, serve=replace(MODEL.serve, max_model_len=None))

    spec = judge_spec(model, RUBRIC)

    assert spec.max_model_len == 0
    assert spec.max_completion_tokens == RUBRIC.max_completion_tokens
    assert spec.context_char_limit == RUBRIC.context_char_limit


def test_judge_spec_hashes_a_declared_chat_template():
    model = replace(MODEL, serve=replace(MODEL.serve, chat_template="{{ messages }}"))

    spec = judge_spec(model, RUBRIC)

    assert spec.chat_template_sha256 == "sha256:" + hashlib.sha256(b"{{ messages }}").hexdigest()
    assert spec.judge_spec_id != judge_spec(MODEL, RUBRIC).judge_spec_id


def test_judge_spec_binds_a_hosted_judge_by_provider_and_model_id():
    spec = judge_spec(MICRO210_JUDGE, RUBRIC)

    assert spec.model == MICRO210_JUDGE.model
    assert spec.endpoint_kind == MICRO210_JUDGE.provider.value
    assert spec.model_revision == ""
    assert spec.max_model_len == 0
    assert spec.max_completion_tokens == 4096
    assert spec.sampling == RUBRIC.sampling


def test_judge_spec_id_is_stable_and_sensitive_to_the_served_artifact_rubric_and_sampling():
    bound = judge_spec(MODEL, RUBRIC)

    assert judge_spec(MODEL, RUBRIC) == bound
    variants = (
        bound,
        judge_spec(replace(MODEL, revision="f" * 40), RUBRIC),
        judge_spec(replace(MODEL, location="org/other"), RUBRIC),
        judge_spec(MODEL, replace(RUBRIC, sampling=JudgeSamplingParams(temperature=0.3, top_p=0.7))),
        judge_spec(MODEL, replace(RUBRIC, system_prompt="Other instructions")),
    )
    assert len({variant.judge_spec_id for variant in variants}) == len(variants)
    # The id covers the rubric template, not the task inputs an instance fills in.
    per_task = replace(
        RUBRIC, question="task question", criteria=("criterion",), context="transcript.txt", references=("other",)
    )
    assert judge_spec(MODEL, per_task).judge_spec_id == bound.judge_spec_id


def test_judge_spec_round_trips_the_wire_format():
    bound = judge_spec(MODEL, RUBRIC)

    assert parse_spec(render_spec(bound)) == bound


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"revision": None}, "must pin a revision or export identity"),
        ({"apply_chat_template": False}, "cannot grade as a judge"),
    ],
)
def test_judge_spec_rejects_an_unpinned_or_unusable_served_model(change, message):
    with pytest.raises(ValueError, match=message):
        judge_spec(replace(MODEL, **change), RUBRIC)
