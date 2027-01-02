"""Bind SkyRL's configured agents to RolloutEngine harnesses."""

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt
from rolloutengine.agents.model_relay import PromptTokenizer
from rolloutengine.agents.pi.agent import PI_HARNESS, PiOptions, PiThinking, PiThinkingFormat, pi_harness
from rolloutengine.agents.pi.install import PiInstall
from rolloutengine.agents.pi.worker import WORKER_PI_HARNESS, WORKER_PI_VERSION, worker_pi_harness
from rolloutengine.agents.terminus.agent import TERMINUS_HARNESS, TerminusOptions, TerminusParser, terminus_harness
from rolloutengine.harness.core import Harness

from marinskyrl.runtime_options import POLICY_MODEL_ID


class PiSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = Field(min_length=1)
    thinking: PiThinking
    thinking_format: PiThinkingFormat
    setup_timeout: PositiveFloat | None
    install: PiInstall | None = None


class WorkerPiSettings(PiSettings):
    version: str = WORKER_PI_VERSION


class TerminusSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_main_turns: PositiveInt
    setup_timeout: PositiveFloat


class AgentHarnessSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    pi: PiSettings | None = None
    worker_pi: WorkerPiSettings | None = Field(default=None, alias=WORKER_PI_HARNESS)
    terminus: TerminusSettings | None = Field(default=None, alias=TERMINUS_HARNESS)


@dataclass(frozen=True)
class TaskAgentHarnesses:
    settings: AgentHarnessSettings
    tokenize: PromptTokenizer

    def bind(self, context_window: int, max_output_tokens: int) -> dict[str, Harness]:
        """Bind the launch settings to the model budget for this batch."""
        harnesses: dict[str, Harness] = {}
        for name, pi, factory in (
            (PI_HARNESS, self.settings.pi, pi_harness),
            (WORKER_PI_HARNESS, self.settings.worker_pi, worker_pi_harness),
        ):
            if pi is None:
                continue
            harnesses[name] = factory(
                PiOptions(
                    model=POLICY_MODEL_ID,
                    thinking_format=pi.thinking_format,
                    max_input_tokens=context_window,
                    max_output_tokens=max_output_tokens,
                    version=pi.version,
                    thinking=pi.thinking,
                    setup_timeout=pi.setup_timeout,
                    install=pi.install,
                ),
                self.tokenize,
            )
        if terminus := self.settings.terminus:
            harnesses[TERMINUS_HARNESS] = terminus_harness(
                TerminusOptions(
                    parser=TerminusParser.JSON,
                    max_input_tokens=context_window,
                    max_output_tokens=max_output_tokens,
                    served_max_model_len=context_window,
                    max_main_turns=terminus.max_main_turns,
                    setup_timeout=terminus.setup_timeout,
                )
            )
        return harnesses
