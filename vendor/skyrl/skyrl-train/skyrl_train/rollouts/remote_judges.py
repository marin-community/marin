"""Connections from a rollout worker to the judge servers that its tasks name."""

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from iris.client.client import iris_ctx
from marinskyrl.runtime_options import JudgeEndpoint, RemoteJudgeSettings
from rigging.secrets import require_secret
from rolloutengine.models import TaskRolloutSpec
from taskcompendium.models import judge_spec
from verifyit.modes.grade_judge import JudgeConnection


@dataclass(frozen=True)
class RemoteJudges:
    settings: RemoteJudgeSettings
    keys: Mapping[str, str] = field(repr=False)
    """Each judge key by the name of its environment variable."""

    @classmethod
    def from_environment(cls, settings: RemoteJudgeSettings) -> "RemoteJudges":
        names = {endpoint.api_key_env for endpoint in settings.endpoints}
        return cls(settings, {name: require_secret(name) for name in names})

    def connect(self, endpoint: JudgeEndpoint) -> JudgeConnection:
        """Look up a cluster endpoint's current address, or use the configured URL."""
        base_url = endpoint.base_url
        if endpoint.iris_endpoint is not None:
            base_url = f"{iris_ctx().client.resolve_endpoint(endpoint.iris_endpoint).rstrip('/')}/v1"
        return JudgeConnection(base_url, self.keys[endpoint.api_key_env])

    async def attach(self, specs: Sequence[TaskRolloutSpec]) -> list[TaskRolloutSpec]:
        """Give each judged task the connection for its judge model. Looks up each server once."""
        judges = [judge_spec(spec.task.grader) for spec in specs]
        endpoints = [
            None if judge is None else self.settings.by_model.get(judge.model, self.settings.default) for judge in judges
        ]
        needed = list(dict.fromkeys(endpoint for endpoint in endpoints if endpoint is not None))
        found = await asyncio.gather(*(asyncio.to_thread(self.connect, endpoint) for endpoint in needed))
        connections = dict(zip(needed, found, strict=True))
        return [
            spec if endpoint is None else spec.model_copy(update={"judge_connection": connections[endpoint]})
            for spec, endpoint in zip(specs, endpoints, strict=True)
        ]
