# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind a judge rubric template to a served model or hosted judge.

The serving side supplies the model name, weight pin, chat template and request budget; the
rubric supplies the grading contract and every sampling option. The result is a
:class:`verifyit.spec.JudgeSpec` whose ``judge_spec_id`` hashes the serving identity, the rubric
template and its sampling settings.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace

from marin.evaluation.model_config import ModelConfig, ServeConfig
from verifyit.spec import JudgeSpec, judge_spec_id

from experiments.evaluation.judge_config import JudgeConfig

EXTRA_BODY_KEY = "extra_body"
"""Agent request-body overrides in ``agent_kwargs``; ``chat_template_kwargs`` is read from here."""


@dataclass(frozen=True)
class ServingIdentity:
    """The serving facts a judge spec pins outside its rubric."""

    model: str
    endpoint_kind: str
    revision: str
    quantization: str
    dtype: str
    chat_template_sha256: str
    chat_template_kwargs: dict[str, str | bool]
    max_model_len: int


def judge_spec(identity: ModelConfig | JudgeConfig, rubric: JudgeSpec) -> JudgeSpec:
    """Bind ``rubric`` to ``identity`` and return the pinned, content-addressed judge spec.

    A serving model contributes its request model name, weight revision (or object-store export
    identity), serving backend, declared precision, chat template hash, agent
    ``chat_template_kwargs`` and context window. A hosted judge contributes its provider and model
    id. Sampling always comes from ``rubric``; the serving configuration never supplies it.

    The completion budget and context character limit are bounded by the served
    ``max_model_len`` when the model declares one. A served model must apply a chat template and
    pin a weight revision or export identity.
    """
    if isinstance(identity, ModelConfig):
        serving = _served_identity(identity)
        api = "chat_completions"
    elif isinstance(identity, JudgeConfig):
        serving = _hosted_identity(identity)
        api = rubric.api
    else:
        raise TypeError(f"judge identity must be a ModelConfig or JudgeConfig, not {type(identity).__name__}")

    max_completion_tokens = rubric.max_completion_tokens
    context_char_limit = rubric.context_char_limit
    if serving.max_model_len:
        max_completion_tokens = min(max_completion_tokens, serving.max_model_len)
        # One character per token is a conservative bound: a context this size tokenizes to
        # fewer tokens than the window, leaving room for the reply.
        context_char_limit = min(context_char_limit, serving.max_model_len)
        if rubric.incomplete_retry_tokens > serving.max_model_len:
            raise ValueError(
                f"{serving.model} allows {rubric.incomplete_retry_tokens} retry tokens, above its "
                f"{serving.max_model_len}-token window"
            )

    bound = replace(
        rubric,
        model=serving.model,
        endpoint_kind=serving.endpoint_kind,
        model_revision=serving.revision,
        model_quantization=serving.quantization,
        model_dtype=serving.dtype,
        chat_template_sha256=serving.chat_template_sha256,
        chat_template_kwargs=serving.chat_template_kwargs,
        api=api,
        max_model_len=serving.max_model_len,
        max_completion_tokens=max_completion_tokens,
        context_char_limit=context_char_limit,
    )
    return replace(bound, judge_spec_id=judge_spec_id(bound))


def _served_identity(model: ModelConfig) -> ServingIdentity:
    if not model.apply_chat_template:
        raise ValueError(f"{model.name} serves completions without a chat template and cannot grade as a judge")
    revision = model.revision or model.identity
    if not revision:
        raise ValueError(f"{model.name} must pin a revision or export identity to bind a judge")
    if model.serve.max_model_len is not None and model.serve.max_model_len < 1:
        raise ValueError(f"{model.name} declares a nonpositive serve.max_model_len")
    quantization, dtype = _declared_precision(model.serve)
    return ServingIdentity(
        model=model.location,
        endpoint_kind=model.serve.backend.value,
        revision=revision,
        quantization=quantization,
        dtype=dtype,
        chat_template_sha256=_chat_template_sha256(model.serve.chat_template),
        chat_template_kwargs=_agent_chat_template_kwargs(model),
        max_model_len=model.serve.max_model_len or 0,
    )


def _hosted_identity(config: JudgeConfig) -> ServingIdentity:
    return ServingIdentity(
        model=config.model,
        endpoint_kind=config.provider.value,
        revision="",
        quantization="",
        dtype="",
        chat_template_sha256="",
        chat_template_kwargs={},
        max_model_len=0,
    )


def _declared_precision(serve: ServeConfig) -> tuple[str, str]:
    """Explicit serving precision: ``--quantization`` and ``--dtype``, plus Hub overrides."""
    quantization = _extra_arg(serve.vllm_extra_args, "--quantization") or ""
    dtype = _extra_arg(serve.vllm_extra_args, "--dtype") or ""
    if not quantization and serve.hf_overrides:
        overrides = json.loads(serve.hf_overrides)
        if not isinstance(overrides, dict):
            raise ValueError("serve.hf_overrides must be a JSON object")
        quantization_config = overrides.get("quantization_config")
        if quantization_config:
            quantization = json.dumps(quantization_config, sort_keys=True, separators=(",", ":"))
    return quantization, dtype


def _extra_arg(args: tuple[str, ...], option: str) -> str | None:
    for index, arg in enumerate(args):
        if arg.startswith(f"{option}="):
            return arg.split("=", 1)[1]
        if arg == option:
            if index + 1 == len(args):
                raise ValueError(f"vLLM option {option} has no value")
            return args[index + 1]
    return None


def _chat_template_sha256(template: str | None) -> str:
    if template is None:
        return ""
    return "sha256:" + hashlib.sha256(template.encode()).hexdigest()


def _agent_chat_template_kwargs(model: ModelConfig) -> dict[str, str | bool]:
    raw = model.agent.agent_kwargs.get(EXTRA_BODY_KEY)
    if raw is None:
        return {}
    extra_body = json.loads(raw)
    if not isinstance(extra_body, dict):
        raise ValueError(f"{model.name} agent extra_body must be a JSON object")
    kwargs = extra_body.get("chat_template_kwargs", {})
    if not isinstance(kwargs, dict) or any(
        not isinstance(key, str) or not isinstance(value, str | bool) for key, value in kwargs.items()
    ):
        raise ValueError(f"{model.name} agent chat_template_kwargs must map strings to strings or booleans")
    return dict(kwargs)
