# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One-action closure contracts on captured ordinary-chat requests."""

import hashlib
import json
from enum import StrEnum

from skyrlrecipe import RecipePatch, sections
from taskcompendium.grader import verifyit_package
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    FinalAction,
    FunctionDefinition,
    Source,
    TaskSpec,
)
from verifyit.spec import RUBRIC_LABELS, JudgeSpec

from experiments.post_training.glm import DEFAULT_GLM_RELAY_JOB, GLM_BULK_TOKEN_ENV, GLM_MODEL
from experiments.post_training.task_curation.datasets.nemotron_ultra.graders import (
    JUDGE_REQUEST_TIMEOUT,
    TOOL_ACTION_JUDGE_PROMPT,
    TOOL_ACTION_JUDGE_REASONING_EFFORT,
    TOOL_ACTION_JUDGE_RETRY_TOKENS,
    TOOL_ACTION_JUDGE_SYSTEM,
)


class NextAction(StrEnum):
    CALL = "call"
    TEXT = "text"


def candidate_schema(tools: tuple[FunctionDefinition, ...], action: NextAction) -> dict:
    """Require a typed extracted action before consulting the semantic judge."""
    if action == NextAction.TEXT:
        return {
            "type": "object",
            "properties": {"type": {"const": "message"}, "content": {"type": "string", "minLength": 1}},
            "required": ["type", "content"],
            "additionalProperties": False,
        }
    return {
        "oneOf": [
            {
                "type": "object",
                "properties": {
                    "type": {"const": "function_call"},
                    "name": {"const": tool.name},
                    "arguments": tool.parameters,
                },
                "required": ["type", "name", "arguments"],
                "additionalProperties": False,
            }
            for tool in tools
        ]
    }


def next_action_task(
    *,
    identity: str,
    context: ConversationInput,
    tools: tuple[FunctionDefinition, ...],
    source: Source,
    action: NextAction,
    repository_group: str,
) -> TaskSpec:
    """Bind the public next-action judge behind a deterministic parser/schema gate.

    The caller supplies reviewed captured messages/tools and source allocation.
    This factory does not authorize training, certify independence, or claim that
    semantic action acceptance is execution or episode success.
    """
    reference = json.dumps(
        {
            "conversation": [event.model_dump(mode="json") for event in context.events],
            "functions": [tool.model_dump(mode="json", exclude_none=True) for tool in tools],
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    judge = JudgeSpec(
        references=(reference,),
        rubric=RUBRIC_LABELS,
        candidate_schema=candidate_schema(tools, action),
        transport_attempts=1,
        parse_attempts=1,
        system_prompt=TOOL_ACTION_JUDGE_SYSTEM,
        prompt_template=TOOL_ACTION_JUDGE_PROMPT,
        label_scores={"PASS": 1.0, "FAIL": 0.0},
        label_scan="lines",
        reasoning_effort=TOOL_ACTION_JUDGE_REASONING_EFFORT,
        incomplete_retry_tokens=TOOL_ACTION_JUDGE_RETRY_TOKENS,
        request_timeout=JUDGE_REQUEST_TIMEOUT,
        model=GLM_MODEL,
    )
    package = verifyit_package(judge)
    return TaskSpec(
        id=identity,
        context=context,
        final_tools=tools,
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.NATIVE_ACTION,
        # require_call would also force tool_choice=required in the transport.
        # Enforce the outcome in the grader while preserving natural auto choice.
        answer_format=FinalAction(max_calls=1),
        grader=package.grader,
        source=source,
        tags=("mochi-tool-protocol", action.value),
        labels={"repository_group": repository_group},
    )


def protocol_judge_recipe(base_url: str) -> RecipePatch:
    """Use the same resolved maintained relay endpoint/credential binding in both arms."""
    return RecipePatch(
        environment=sections.Environment(
            task_sessions={"remote_judge": {"base_url": base_url, "api_key_env": GLM_BULK_TOKEN_ENV}}
        )
    )


def protocol_judge_receipt(base_url: str) -> dict:
    binding = {"relay_job": DEFAULT_GLM_RELAY_JOB, "base_url": base_url, "model": GLM_MODEL}
    return {**binding, "sha256": hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()}
