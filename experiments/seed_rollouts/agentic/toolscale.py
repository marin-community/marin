# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve ToolScale fixtures without copying reference data into the task machine."""

import json
from dataclasses import dataclass, field

from pydantic import BaseModel, JsonValue
from rolloutengine.harness.shell import ToolCallResult, ToolContext
from shellbox.machine import Machine
from taskcompendium.models import FunctionDefinition, ProviderRequirement

INTERFACE = "toolscale-offline-v1"
CATALOG = "toolscale_catalog"
INSPECT = "toolscale_inspect"
CALL = "toolscale_call"
SUBMIT = "toolscale_submit"
RESPONSE_PATH = "/app/response.md"
CALLS_PATH = "/app/toolscale_calls.jsonl"


def _definition(name: str, description: str, properties: dict[str, JsonValue]) -> FunctionDefinition:
    return FunctionDefinition(
        name=name,
        description=description,
        parameters={
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    )


TOOLS = (
    _definition(CATALOG, "List the operations and schemas for this task's domain.", {}),
    _definition(INSPECT, "Inspect the task's candidate argument values.", {}),
    _definition(
        CALL,
        "Execute an operation using a JSON object of arguments.",
        {"operation": {"type": "string"}, "arguments": {"type": "object"}},
    ),
    _definition(
        SUBMIT,
        "Submit the final Markdown response, including supporting evidence IDs.",
        {
            "response": {"type": "string"},
        },
    ),
)


class FixtureCall(BaseModel):
    name: str
    arguments: dict[str, JsonValue]
    evidence_id: str


class Fixture(BaseModel):
    task_id: str
    domain: str
    calls: list[FixtureCall]
    assertions: list[str]
    catalog: JsonValue
    candidates: JsonValue


@dataclass
class _Session:
    machine: Machine
    fixture: Fixture
    calls: list[dict[str, JsonValue]] = field(default_factory=list)

    async def close(self) -> None:
        """The harness owns the task machine."""

    async def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult:
        if name == CATALOG:
            return ToolCallResult(json.dumps(self.fixture.catalog))
        if name == INSPECT:
            return ToolCallResult(
                json.dumps(
                    {
                        "task_id": self.fixture.task_id,
                        "domain": self.fixture.domain,
                        "argument_candidates": self.fixture.candidates,
                    }
                )
            )
        if name == CALL:
            return self._execute(arguments)
        if name != SUBMIT:
            raise ValueError(f"Unknown ToolScale tool {name}")
        response = arguments.get("response")
        if not isinstance(response, str) or not response.strip():
            return ToolCallResult("Supply a nonempty Markdown response.")
        log = "\n".join(json.dumps(record) for record in self.calls)
        await self.machine.upload_files(((CALLS_PATH, log.encode()), (RESPONSE_PATH, response.encode())))
        return ToolCallResult("Response submitted.", done=True)

    def _execute(self, request: dict[str, JsonValue]) -> ToolCallResult:
        operation = request.get("operation")
        arguments = request.get("arguments")
        if not isinstance(operation, str) or not isinstance(arguments, dict):
            return ToolCallResult("Supply an operation name and a JSON object of arguments.")
        for index, call in enumerate(self.fixture.calls):
            if call.name == operation and call.arguments == arguments:
                facts = {}
                if index < len(self.fixture.assertions):
                    facts = {"source_assertion": self.fixture.assertions[index]}
                result = {
                    "arguments": arguments,
                    "evidence_id": call.evidence_id,
                    "facts": facts,
                    "operation": operation,
                    "status": "completed",
                    "task_id": self.fixture.task_id,
                }
                self.calls.append(result)
                return ToolCallResult(json.dumps(result))
        return ToolCallResult("No fixture result exists for that operation and argument object.")


class ToolScaleProvider:
    """Bind a private fixture to a task's catalog, lookup, and submission tools."""

    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        return TOOLS

    async def open(self, context: ToolContext) -> _Session:
        if context.machine is None:
            raise ValueError("ToolScale requires a machine for its native script verifier")
        return _Session(context.machine, Fixture.model_validate(context.requirement.initial_state))
