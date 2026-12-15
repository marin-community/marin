# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Connect published evaluation corpora to model transports and isolated graders."""

import asyncio
import logging
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any
from urllib.parse import urlsplit

from iris.cluster.setup_scripts import default_setup_script
from iris.rpc import job_pb2
from levanter.compat.hf_checkpoints import load_tokenizer
from openai import AsyncOpenAI
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.secrets import get_secret, require_secret
from rolloutengine.agents.mini_swe.agent import MiniSweOptions, mini_swe_harness
from rolloutengine.agents.model_relay import PromptTokenizer, VllmTokenizer
from rolloutengine.agents.pi.agent import PI_HARNESS, PiOptions, PiThinking, pi_harness
from rolloutengine.agents.terminus.agent import TerminusOptions, TerminusParser, terminus_harness
from rolloutengine.chat import ChatModel
from rolloutengine.completion import CompletionModel
from rolloutengine.harness.core import Harness
from rolloutengine.harness.shell import ShellHarness
from rolloutengine.likelihood import VllmLikelihood
from shellbox.deployment import ShellboxConfig
from shellbox.machine import Backend, NetworkPolicy
from shellbox.requirements import MachineRuntimeSpec
from taskcompendium.evaluation.spec import EpisodeAgent, PiAgent
from transformers import PreTrainedTokenizerBase
from verifyit.modes.grade_judge import JudgeConnection

from marin.rollouts.evaluation import (
    EpisodeBudget,
    EvaluationInfrastructureError,
    EvaluationRunConfig,
    HarnessFactory,
    run_evaluation,
)

DEFAULT_MAX_ATTEMPTS = 5
# The wait before a pass over the attempts that the previous pass left failed, such as one episode's failed setup.
RETRY_WAIT = 60.0
# The wait after a pass in which most attempts failed transiently, so that a provider's outage can end. Providers
# retry short outages themselves: Daytona machine creation, the model client and verifyit's judge requests.
OUTAGE_WAIT = 15 * 60.0
# The Iris image's native build exposes the Linux namespace and pidfd APIs Shellbox requires.
WORKER_PYTHON = "/usr/local/bin/python3.12"
WORKER_TIMEOUT = 36 * 60 * 60
SOLVER_ENDPOINT = "EVALUATION_SOLVER_ENDPOINT"
SOLVER_API_KEY = "EVALUATION_SOLVER_API_KEY"
JUDGE_ENDPOINT = "EVALUATION_JUDGE_ENDPOINT"
JUDGE_API_KEY = "EVALUATION_JUDGE_API_KEY"
MODEL_REQUEST_RETRIES = 8
"""Retries of a model request that fails with a rate limit, server error or lost connection.

Harbor's agents retry such a request up to nine times, and the inference proxy answers overload with
429 and ``Retry-After``; without retries, one rejected request ends an agent attempt. The client
backs off between retries, and the session's model-turn timeout bounds them all.
"""
# Records carry these as agent provenance, keyed by agent kind. Bump a harness's revision when its prompts,
# parsing, tools or options change, and every revision when episode scoring changes, so runs get new identities
# instead of resuming older episodes; chat runs do not carry them.
EPISODE_HARNESS_REVISIONS: Mapping[str, str] = MappingProxyType(
    {"shell": "2026.12.04.4", "terminus-2": "2026.12.14.1", PI_HARNESS: "2026.12.04.2", "mini-swe-agent": "2026.12.04.2"}
)

logger = logging.getLogger(__name__)


class PromptTokenizeMode(StrEnum):
    """How Pi and mini-swe-agent count prompt tokens."""

    SERVER = "server"
    LOCAL = "local"


@dataclass(frozen=True)
class LocalPromptTokenizer:
    """Count prompt tokens with the local Hugging Face tokenizer for endpoints without vLLM ``/tokenize``."""

    tokenizer: PreTrainedTokenizerBase
    max_model_len: int
    chat_template: str | None = None

    async def __call__(self, payload: dict[str, Any]) -> dict[str, Any]:
        if "messages" in payload:
            kwargs: dict[str, Any] = dict(payload.get("chat_template_kwargs") or {})
            if self.chat_template is not None:
                kwargs["chat_template"] = self.chat_template
            if payload.get("tools") is not None:
                kwargs["tools"] = payload["tools"]
            rendered = self.tokenizer.apply_chat_template(
                payload["messages"],
                tokenize=False,
                add_generation_prompt=payload.get("add_generation_prompt", True),
                **kwargs,
            )
            if not isinstance(rendered, str):
                raise TypeError("LocalPromptTokenizer expected apply_chat_template(tokenize=False) to return str")
            token_ids = list(self.tokenizer.encode(rendered, add_special_tokens=False))
        elif "prompt" in payload:
            token_ids = list(
                self.tokenizer.encode(
                    payload["prompt"],
                    add_special_tokens=bool(payload.get("add_special_tokens", True)),
                )
            )
        else:
            raise ValueError("Tokenization payload must contain 'messages' or 'prompt'")
        return {"tokens": token_ids, "count": len(token_ids), "max_model_len": self.max_model_len}


def _shell(_agent: EpisodeAgent, _budget: EpisodeBudget) -> Harness:
    return ShellHarness(command_timeout=None)


def episode_harnesses(
    config: EvaluationRunConfig,
    client: AsyncOpenAI,
    *,
    prompt_tokenizer: PromptTokenizer | None = None,
) -> Mapping[str, HarnessFactory]:
    """The harness factory of each agent kind; each attempt builds its own instance for its model budgets.

    Pi and mini-swe-agent count their prompt tokens with ``prompt_tokenizer`` (defaulting to the policy
    server's ``/tokenize`` through ``client``).
    """
    tokenizer = prompt_tokenizer if prompt_tokenizer is not None else VllmTokenizer(client, config.model.name)

    def pi(agent: EpisodeAgent, budget: EpisodeBudget) -> Harness:
        assert isinstance(agent, PiAgent)
        if config.pi_thinking_format is None:
            raise ValueError("Pi episodes require the model's pi_thinking_format")
        options = PiOptions(
            model=config.model.name,
            thinking_format=config.pi_thinking_format,
            max_input_tokens=budget.max_input_tokens,
            max_output_tokens=budget.max_output_tokens,
            compaction_reserve_tokens=agent.compaction_reserve_tokens,
            version=agent.version,
            thinking=None if agent.thinking is None else PiThinking(agent.thinking),
            setup_timeout=agent.setup_timeout,
        )
        return pi_harness(options, tokenizer)

    def terminus(_agent: EpisodeAgent, budget: EpisodeBudget) -> Harness:
        options = TerminusOptions(
            parser=TerminusParser.JSON,
            max_input_tokens=budget.max_input_tokens,
            max_output_tokens=budget.max_output_tokens,
            served_max_model_len=budget.context_window,
            interleaved_thinking=config.terminus_interleaved_thinking,
        )
        return terminus_harness(options)

    def mini_swe(_agent: EpisodeAgent, budget: EpisodeBudget) -> Harness:
        options = MiniSweOptions(
            max_input_tokens=budget.max_input_tokens,
            max_output_tokens=budget.max_output_tokens,
            model_format=config.mini_swe_model_format,
        )
        return mini_swe_harness(options, tokenizer)

    factories = {"shell": _shell, "terminus-2": terminus, PI_HARNESS: pi, "mini-swe-agent": mini_swe}
    # Planning records a revision for each kind it accepts; the worker must build every one of them.
    assert factories.keys() == EPISODE_HARNESS_REVISIONS.keys(), sorted(
        factories.keys() ^ EPISODE_HARNESS_REVISIONS.keys()
    )
    return MappingProxyType(factories)


def execution_config(config: EvaluationRunConfig) -> EvaluationRunConfig:
    """Default to network-denied Shellbox graders, preserving explicit machine settings.

    Agent and verifier requests use the same deployment context.
    """
    verifier = config.verifier_machine or MachineRuntimeSpec(
        network=NetworkPolicy.DENY,
        cpus=None,
        memory_mb=None,
        storage_mb=None,
        gpus=0,
        startup_timeout=600,
        cleanup_timeout=config.limits.cleanup_timeout,
    )
    config = config.model_copy(update={"verifier_machine": verifier})
    return config


def evaluation_worker_egress(deployment: ShellboxConfig, endpoints: Iterable[str | None]) -> tuple[str, ...]:
    """Hosts an evaluation worker connects to: its model endpoints, skipping absent ones, and its machine providers."""
    hosts = (urlsplit(endpoint).hostname for endpoint in endpoints if endpoint)
    return tuple(dict.fromkeys((*(host for host in hosts if host), *deployment.egress())))


def worker_setup_script(config: EvaluationRunConfig) -> str:
    return default_setup_script(
        packages=("marin-core", "marin-shellbox"),
        extras=config.deployment.extras(),
        python_version=WORKER_PYTHON,
    )


def worker_container_profile(deployment: ShellboxConfig) -> job_pb2.ContainerProfile:
    """Request USERNS when the deployment uses in-pod bubblewrap."""
    return (
        job_pb2.CONTAINER_PROFILE_USERNS if Backend.LOCAL in deployment.order else job_pb2.CONTAINER_PROFILE_UNSPECIFIED
    )


def model_client(endpoint: str, api_key: str, timeout: float | None) -> AsyncOpenAI:
    """The served model's client, which retries transient request failures."""
    return AsyncOpenAI(base_url=endpoint, api_key=api_key, max_retries=MODEL_REQUEST_RETRIES, timeout=timeout)


def context_bos_token_id(tokenizer: PreTrainedTokenizerBase) -> int | None:
    """Return the BOS token the model expects before a likelihood context, if any.

    Gemma 4's chat template writes BOS although its tokenizer never adds it, so either signal counts.
    """
    bos = tokenizer.bos_token_id
    if bos is None:
        return None
    adds_bos = tokenizer.encode("a", add_special_tokens=True)[:1] == [bos]
    template = tokenizer.chat_template
    writes_bos = isinstance(template, str) and "bos_token" in template
    return bos if adds_bos or writes_bos else None


async def execute(
    datasets: tuple[str, ...],
    output: str,
    config: EvaluationRunConfig,
    endpoint: str,
    api_key: str,
    judge_connection: JudgeConnection | None,
    *,
    responses_from: str | None = None,
    final_pass: bool = False,
    max_infra_failure_fraction: float = 0.0,
    tokenize_mode: PromptTokenizeMode = PromptTokenizeMode.SERVER,
) -> None:
    """Evaluate the supplied corpora and persist raw results, retaining completed attempts on resume.

    Model responses stored in the result root ``responses_from`` answer identical requests.
    """
    configure_coreweave_s3()
    config = execution_config(config)
    tokenizer = load_tokenizer(config.model.tokenizer, revision=config.model.tokenizer_revision, trust_remote_code=False)
    prefix = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    if prefix is None:
        raise ValueError("Likelihood scoring needs a tokenizer BOS or EOS prefix token")
    bos = context_bos_token_id(tokenizer)
    logger.info("Likelihood contexts start with BOS token %s", bos)
    prompt_tokenizer: PromptTokenizer | None = (
        LocalPromptTokenizer(tokenizer, config.model.context_window, config.model.chat_template)
        if tokenize_mode is PromptTokenizeMode.LOCAL
        else None
    )
    deployment = config.deployment.context(cleanup_timeout=config.limits.cleanup_timeout)
    async with deployment as machines, model_client(endpoint, api_key, config.limits.model_turn_timeout) as client:
        await run_evaluation(
            datasets,
            output,
            config,
            # Each request sets its own output limit: the protocol's, or for Pi, Pi's.
            ChatModel(client, config.model.name, max_tokens=None),
            completion_model=CompletionModel(client, config.model.name),
            likelihood=VllmLikelihood(client, config.model.name, tokenizer, config.model.context_window, prefix, bos),
            machines=machines,
            harnesses=episode_harnesses(config, client, prompt_tokenizer=prompt_tokenizer),
            tokenizer=tokenizer,
            judge_connection=judge_connection,
            reuse_from=responses_from,
            final_pass=final_pass,
            max_infra_failure_fraction=max_infra_failure_fraction,
        )


def pass_wait(failure: EvaluationInfrastructureError) -> float:
    """The outage wait if most of the pass's attempts failed transiently, and the retry wait otherwise."""
    return OUTAGE_WAIT if 2 * failure.transient_failures > failure.attempts else RETRY_WAIT


def execute_with_retries(
    datasets: tuple[str, ...],
    output: str,
    config: EvaluationRunConfig,
    endpoint: str,
    api_key: str,
    judge_connection: JudgeConnection | None,
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    responses_from: str | None = None,
    max_infra_failure_fraction: float = 0.0,
    tokenize_mode: PromptTokenizeMode = PromptTokenizeMode.SERVER,
) -> None:
    """Resume infrastructure failures with the same run identity, in up to ``max_attempts`` passes."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    for passes_left in reversed(range(max_attempts)):
        try:
            asyncio.run(
                execute(
                    datasets,
                    output,
                    config,
                    endpoint,
                    api_key,
                    judge_connection,
                    responses_from=responses_from,
                    final_pass=passes_left == 0,
                    max_infra_failure_fraction=max_infra_failure_fraction,
                    tokenize_mode=tokenize_mode,
                )
            )
            return
        except EvaluationInfrastructureError as failure:
            if not passes_left:
                raise
            wait = pass_wait(failure)
            logger.warning("%s; resuming in %.0f seconds, %d passes left", failure, wait, passes_left)
            time.sleep(wait)


def run_worker(
    datasets: tuple[str, ...],
    output: str,
    config: EvaluationRunConfig,
    max_attempts: int,
    responses_from: str | None = None,
    max_infra_failure_fraction: float = 0.0,
) -> None:
    """Execute the corpora and persist resumable raw results using Iris-provided connections."""
    logging.basicConfig(level=logging.INFO)
    # Iris endpoint URLs can contain scoped credentials.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    judge_endpoint = get_secret(JUDGE_ENDPOINT)
    judge = JudgeConnection(judge_endpoint, require_secret(JUDGE_API_KEY)) if judge_endpoint else None
    execute_with_retries(
        datasets,
        output,
        config,
        require_secret(SOLVER_ENDPOINT),
        require_secret(SOLVER_API_KEY),
        judge,
        max_attempts=max_attempts,
        responses_from=responses_from,
        max_infra_failure_fraction=max_infra_failure_fraction,
    )
