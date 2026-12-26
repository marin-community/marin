# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Expose the isolated GeoGuesser environment's visual actions to the rollout harness."""

import json
import re
from dataclasses import dataclass

from pydantic import BaseModel, JsonValue
from rolloutengine.harness.shell import ToolCallResult, ToolContext
from shellbox.image import InlineFile
from shellbox.machine import Command, Machine
from taskcompendium.models import FunctionDefinition, ImageInput, ProviderRequirement

INTERFACE = "geoguesser-offline-v1"
WORKDIR = "/workspace/geoguesser"


def _tool(name: str, description: str, properties: dict[str, JsonValue]) -> FunctionDefinition:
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
    _tool(
        "look",
        "Render a view at an absolute compass heading, vertical angle, and horizontal field of view.",
        {
            "heading_deg": {"type": "number", "minimum": 0, "maximum": 360},
            "pitch_deg": {"type": "number", "minimum": -90, "maximum": 90},
            "fov_deg": {"type": "number", "minimum": 10, "maximum": 120},
        },
    ),
    _tool(
        "move",
        "Walk along the recorded panorama sequence and return the next view.",
        {
            "direction": {"type": "string", "enum": ["forward", "backward"]},
            "meters": {"type": "number", "minimum": 1, "maximum": 500},
        },
    ),
    _tool(
        "guess",
        "Commit your final latitude and longitude and end the episode.",
        {
            "lat": {"type": "number", "minimum": -90, "maximum": 90},
            "lon": {"type": "number", "minimum": -180, "maximum": 180},
        },
    ),
)


class Observation(BaseModel):
    feedback: str
    image_base64: str | None
    done: bool


@dataclass(frozen=True)
class GeoGuesserSession:
    machine: Machine

    async def close(self) -> None:
        """The harness owns the isolated task machine."""

    async def call(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallResult:
        result = await self.machine.run(
            Command(
                ("python3", "play.py", name),
                cwd=WORKDIR,
                stdin=json.dumps(arguments).encode(),
                timeout=45,
                output_limit_bytes=2_000_000,
            )
        )
        if result.exit_code != 0 or result.stdout_truncated:
            error = result.stderr.decode(errors="replace")
            failures = re.findall(r"^(\w+(?:Error|Exception)):", error, flags=re.MULTILINE)
            missing = re.search(r"No module named '([a-zA-Z0-9_.]+)'", error)
            failure = f"missing module {missing[1]}" if missing else next(iter(reversed(failures)), str(result.reason))
            raise RuntimeError(f"GeoGuesser action {name!r} failed ({failure}, exit={result.exit_code})")
        observation = Observation.model_validate_json(result.stdout)
        image = None
        if observation.image_base64:
            image = ImageInput(media_type="image/jpeg", file=InlineFile(content_base64=observation.image_base64))
        return ToolCallResult(observation.feedback, observation.done, image)


class GeoGuesserProvider:
    """Serve only the public actions of a private, per-task panorama episode."""

    def tools(self, requirement: ProviderRequirement) -> tuple[FunctionDefinition, ...]:
        return TOOLS

    async def open(self, context: ToolContext) -> GeoGuesserSession:
        if context.machine is None:
            raise ValueError("GeoGuesser needs an isolated machine")
        return GeoGuesserSession(context.machine)
