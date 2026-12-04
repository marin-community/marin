# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Connect published evaluation corpora to model transports and isolated graders."""

import asyncio
import functools
import logging
import os
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from types import MappingProxyType
from typing import Any

from iris.cluster.setup_scripts import default_setup_script
from levanter.compat.hf_checkpoints import load_tokenizer
from openai import AsyncOpenAI
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.secrets import get_secret, require_secret
from rolloutengine.agents.mini_swe.agent import MiniSweOptions, mini_swe_harness
from rolloutengine.agents.model_relay import VllmTokenizer
from rolloutengine.agents.pi.agent import PI_HARNESS, PiOptions, PiThinking, pi_harness
from rolloutengine.agents.terminus.agent import TerminusOptions, TerminusParser, terminus_harness
from rolloutengine.chat import ChatModel
from rolloutengine.completion import CompletionModel
from rolloutengine.harness.core import Harness
from rolloutengine.harness.shell import ShellHarness
from rolloutengine.likelihood import VllmLikelihood
from rolloutengine.models import MachineRuntimeSpec
from shellbox.backends.daytona.connection import DaytonaConnection
from shellbox.backends.docker.machine import DockerMachineFactory
from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.machine import Backend, MachineFactory, NetworkPolicy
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
DAYTONA_API_KEY = "DAYTONA_API_KEY"
"""The worker secret holding the Daytona eval-org key; launchers resolve it from ``DAYTONA_EVAL_API_KEY``."""
DAYTONA_EGRESS = ("app.daytona.io", "*.app.daytona.io")
MACHINE_BACKENDS = frozenset({Backend.LOCAL, Backend.DOCKER, Backend.DAYTONA})
MODEL_REQUEST_RETRIES = 8
"""Retries of a model request that fails with a rate limit, server error or lost connection.

Harbor's agents retry such a request up to nine times, and the inference proxy answers overload with
429 and ``Retry-After``; without retries, one rejected request ends an agent attempt. The client
backs off between retries, and the session's model-turn timeout bounds them all.
"""
# Records carry these as agent provenance, keyed by agent kind. Bump a harness's revision when its prompts,
# parsing, tools or options change, and every revision when episode scoring changes, so runs get new identities
# instead of resuming older episodes; chat runs do not carry them.
# tests/evaluation/test_harness_revisions.py pins each revision to a digest of its harness's sources.
EPISODE_HARNESS_REVISIONS: Mapping[str, str] = MappingProxyType(
    {"shell": "2026.12.04.1", "terminus-2": "2026.12.04.1", PI_HARNESS: "2026.12.04.1", "mini-swe-agent": "2026.12.04.1"}
)

logger = logging.getLogger(__name__)


def _shell(_agent: EpisodeAgent, _budget: EpisodeBudget) -> Harness:
    return ShellHarness(command_timeout=None)


def episode_harnesses(config: EvaluationRunConfig, client: AsyncOpenAI) -> Mapping[str, HarnessFactory]:
    """The harness factory of each agent kind; each attempt builds its own instance for its model budgets.

    Pi and mini-swe-agent count their prompt tokens with the policy server's ``/tokenize`` through ``client``.
    """
    tokenizer = VllmTokenizer(client, config.model.name)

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


def machine_backends(config: EvaluationRunConfig) -> frozenset[str]:
    return frozenset(
        selection.backend for selection in (config.task_machine, config.verifier_machine) if selection is not None
    )


def execution_config(config: EvaluationRunConfig) -> EvaluationRunConfig:
    """Default to network-denied Shellbox graders, preserving explicit machine settings.

    A grader runs the agent's changes, so it runs on the task machines' backend; runs without task machines
    grade on the local backend.
    """
    verifier = config.verifier_machine or MachineRuntimeSpec(
        backend=config.task_machine.backend if config.task_machine is not None else Backend.LOCAL,
        network=NetworkPolicy.DENY,
        cpus=None,
        memory_mb=None,
        storage_mb=None,
        gpus=0,
        user=None,
        startup_timeout=600,
        cleanup_timeout=config.limits.cleanup_timeout,
    )
    config = config.model_copy(update={"verifier_machine": verifier})
    if unsupported := machine_backends(config) - MACHINE_BACKENDS:
        raise ValueError(f"This entrypoint has no factories for {sorted(unsupported)}; supply them to run_evaluation")
    return config


def worker_setup_script(config: EvaluationRunConfig) -> str:
    """Install the worker environment, with the Daytona SDK when the run selects Daytona machines."""
    extras = ("daytona",) if Backend.DAYTONA in machine_backends(config) else ()
    return default_setup_script(packages=("marin-core",), extras=extras, python_version=WORKER_PYTHON)


def worker_egress(config: EvaluationRunConfig) -> tuple[str, ...]:
    return DAYTONA_EGRESS if Backend.DAYTONA in machine_backends(config) else ()


class LazyMachineFactories(Mapping[str, MachineFactory]):
    """Build each backend factory on first lookup."""

    def __init__(self, builders: Mapping[str, Callable[[], MachineFactory]]):
        self._builders = dict(builders)
        self._built: dict[str, MachineFactory] = {}
        self._lock = threading.Lock()

    def __getitem__(self, backend: str) -> MachineFactory:
        with self._lock:
            if backend not in self._built:
                self._built[backend] = self._builders[backend]()
            return self._built[backend]

    def __iter__(self) -> Iterator[str]:
        return iter(self._builders)

    def __len__(self) -> int:
        return len(self._builders)


def machine_factories(config: EvaluationRunConfig, daytona: DaytonaConnection | None) -> LazyMachineFactories:
    """The factory of each backend the run selects, each constructed when a task first needs it."""
    builders: dict[str, Callable[[], MachineFactory]] = {}
    for backend in machine_backends(config):
        match backend:
            case Backend.LOCAL:
                builders[backend] = LocalMachineFactory
            case Backend.DOCKER:
                builders[backend] = DockerMachineFactory
            case Backend.DAYTONA:
                if daytona is None:
                    raise ValueError("Daytona machines require an explicit Daytona connection")
                builders[backend] = functools.partial(daytona_machine_factory, config, daytona.client_factory())
            case _:
                raise ValueError(f"Evaluation workers have no factory for {backend!r}")
    return LazyMachineFactories(builders)


def daytona_machine_factory(config: EvaluationRunConfig, client_factory: Callable[[], Any]) -> MachineFactory:
    # The Daytona SDK is optional; marin-core's daytona extra installs it.
    from shellbox.backends.daytona.machine import DaytonaImageBuild, DaytonaMachineFactory  # noqa: PLC0415

    return DaytonaMachineFactory(client_factory=client_factory, image_build=DaytonaImageBuild(config.image_build))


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
    daytona: DaytonaConnection | None = None,
    *,
    responses_from: str | None = None,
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
    machines = machine_factories(config, daytona)
    async with model_client(endpoint, api_key, config.limits.model_turn_timeout) as client:
        await run_evaluation(
            datasets,
            output,
            config,
            # Each request sets its own output limit: the protocol's, or for Pi, Pi's.
            ChatModel(client, config.model.name, max_tokens=None),
            completion_model=CompletionModel(client, config.model.name),
            likelihood=VllmLikelihood(client, config.model.name, tokenizer, config.model.context_window, prefix, bos),
            machine_factories=machines,
            harnesses=episode_harnesses(config, client),
            tokenizer=tokenizer,
            judge_connection=judge_connection,
            reuse_from=responses_from,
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
    daytona: DaytonaConnection | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    responses_from: str | None = None,
) -> None:
    """Resume infrastructure failures with the same run identity, in up to ``max_attempts`` passes."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    for passes_left in reversed(range(max_attempts)):
        try:
            asyncio.run(
                execute(
                    datasets, output, config, endpoint, api_key, judge_connection, daytona, responses_from=responses_from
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
) -> None:
    """Execute the corpora and persist resumable raw results using Iris-provided connections."""
    logging.basicConfig(level=logging.INFO)
    # Iris endpoint URLs can contain scoped credentials.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    # Iris delivers the run's task secrets as files; machine templates read ${NAME} from this process's environment.
    os.environ.update({name: require_secret(name) for name in config.task_secrets})
    judge_endpoint = get_secret(JUDGE_ENDPOINT)
    judge = JudgeConnection(judge_endpoint, require_secret(JUDGE_API_KEY)) if judge_endpoint else None
    daytona = (
        DaytonaConnection(api_key=require_secret(DAYTONA_API_KEY))
        if Backend.DAYTONA in machine_backends(config)
        else None
    )
    execute_with_retries(
        datasets,
        output,
        config,
        require_secret(SOLVER_ENDPOINT),
        require_secret(SOLVER_API_KEY),
        judge,
        daytona=daytona,
        max_attempts=max_attempts,
        responses_from=responses_from,
    )
