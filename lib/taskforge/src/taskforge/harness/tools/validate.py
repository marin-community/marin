# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import override

from taskforge.effects.context import Context
from taskforge.harness.protocol import ReturnRequest, ToolResult
from taskforge.harness.tools.base import ValidatedTool
from taskforge.harness.tools.submit import Gate, read_submission
from taskforge.model.workpiece import Submission


@dataclass(frozen=True, slots=True)
class ValidateRequest:
    submission: Submission


@dataclass(frozen=True, slots=True)
class ValidateArgs:
    pass


EMPTY_CACHE: Mapping[str, str] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class ValidateTool(ValidatedTool[ValidateArgs]):
    gate: Gate
    task_path: str
    controls_path: str
    remaining_calls: int | None = None
    cached: Mapping[str, str] = EMPTY_CACHE
    name = "validate"
    description = "Validate the current task and controls, then continue with the evidence."
    args_type = ValidateArgs

    @override
    async def run(self, ctx: Context, args: ValidateArgs) -> ToolResult | ReturnRequest[ValidateRequest]:
        if self.remaining_calls is not None and self.remaining_calls <= 0:
            return ToolResult(
                "Validation tool budget for this workpiece is exhausted. Use `grade` to verify controls locally "
                "and call `submit` when ready for final validation and review."
            )
        result = await read_submission(ctx, self.task_path, self.controls_path, "", self.gate)
        if isinstance(result, ToolResult):
            return result
        if (summary := self.cached.get(result.digest)) is not None:
            return ToolResult(summary)
        return ReturnRequest("validate", ValidateRequest(result))
