# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind real adapters and executable policy at the process boundary."""

import logging
import os
from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import PurePosixPath
from typing import override

import httpx
from iris.client.client import iris_ctx
from iris.cluster.client import get_job_info
from iris.cluster.types import JobName
from iris.rpc.errors import DEFAULT_RETRY_MAX_ELAPSED
from rolloutengine.models import GradedRollout, ModelRequest, ModelTurn
from shellbox.backends.iris.machine import IrisMachineFactory
from shellbox.machine import MachineFactory
from taskcompendium.grading_result import GradeResult
from taskcompendium.models import EnvironmentRequirements

from taskforge.config import TaskforgeConfig
from taskforge.content_hash import digest
from taskforge.coordinator import transitions
from taskforge.effects.context import Context
from taskforge.effects.events import Note, Resolved
from taskforge.effects.issues import Hold
from taskforge.harness.loop import AgenticHarness
from taskforge.harness.protocol import Tool
from taskforge.harness.tools import adversary_tools, standard_tools
from taskforge.llm.glm_client import EndpointSource, FixedEndpoint, GlmClient, GlmEndpoint, Pool
from taskforge.llm.policy import LLMPolicy, LLMProviderConfig
from taskforge.llm.wire import model_turn
from taskforge.lowering import (
    SANDBOX_SCHEDULING_TIMEOUT,
    InvalidTaskSpec,
    LoweringSettings,
    host_requirements,
    lower_with_settings,
    lowering_settings,
    machine_backend,
    machine_runtime,
    rollout_engine,
    shellsim_factory,
)
from taskforge.models import CONTROLS_FILENAME, TASK_FILENAME, Submission
from taskforge.policy import DEFAULTS_DIR, Policy, load_policy, resolution_lines
from taskforge.policy import sampling as policy_sampling
from taskforge.resources.env import Env, EnvFactory, ShellboxEnvFactory
from taskforge.resources.grading import GradeCandidate, GradingResource, grade
from taskforge.resources.inference import CompletionBackend, GlmInference, InferenceRequest, complete
from taskforge.resources.judge import JudgeEngine
from taskforge.resources.provider import WaitingBackend
from taskforge.resources.rollouts import RolloutResource, SolverRollout, run_rollout
from taskforge.resources.runtime import Clock, Now, Resources, now
from taskforge.resources.verifier import RoundVerifier
from taskforge.resources.web import ParallelWeb, WebClient, WebFetch, WebSearch, fetch, search
from taskforge.stages.author import AuthorReference, author_reference
from taskforge.stages.rules import default_review

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RelayEndpoint(EndpointSource):
    """Endpoint resolved lazily from an Iris relay job for ``model``."""

    job: str
    token: str = field(repr=False)
    pool: Pool
    model: str

    @override
    def current(self) -> GlmEndpoint:
        client = iris_ctx().client
        if client is None:
            raise RuntimeError("Iris client is unavailable inside the task")
        endpoints = client.resolver_for_job(JobName.from_string(self.job)).resolve(self.model).endpoints
        if not endpoints:
            raise RuntimeError(f"GLM relay {self.job} has no registered endpoint for {self.model}")
        url = endpoints[0].url.rstrip("/")
        return GlmEndpoint(url if url.endswith("/v1") else f"{url}/v1", self.token, self.pool)


def endpoint_source(base_url: str | None, relay_job: str | None, token: str, model: str, pool: str) -> EndpointSource:
    if bool(base_url) == bool(relay_job):
        raise ValueError("Set exactly one of --glm-relay-job and --glm-base-url")
    if relay_job:
        return RelayEndpoint(relay_job, token, Pool(pool), model)
    assert base_url is not None
    return FixedEndpoint(GlmEndpoint(base_url, token, Pool(pool)))


@dataclass(frozen=True, slots=True)
class PooledEndpoint(EndpointSource):
    source: EndpointSource
    pool: Pool

    @override
    def current(self) -> GlmEndpoint:
        return replace(self.source.current(), pool=self.pool)


def install(ctx: Context, resources: Resources) -> None:
    """Register resource handlers, schema reference handler, and cleanup observers on ``ctx``."""

    async def cleanup_notes(event: Resolved[object]) -> None:
        value = event.value.grade if isinstance(event.value, GradedRollout) else event.value
        if isinstance(value, GradeResult) and value.diagnostics.get("cleanup_errors"):
            ctx.notify(Note(f"Cleanup failed: {value.diagnostics['cleanup_errors']}"))

    rollouts = resources.rollouts
    grading = resources.grading
    if (judge := resources.role_inference.get("judge")) is not None:
        rollouts = replace(rollouts, engine=JudgeEngine(rollouts.engine, ctx, judge))
        grading = replace(
            grading,
            engine=JudgeEngine(grading.engine, ctx, judge),
            fresh_engine=JudgeEngine(grading.fresh_engine, ctx, judge) if grading.fresh_engine else None,
        )
    ctx.observe(Resolved, cleanup_notes)
    if resources.verifiers is not None:
        resources.verifiers.notify = ctx.notify
    ctx.handle(AuthorReference, author_reference)
    for event, execute, resource in (
        (InferenceRequest, partial(complete, notify=ctx.notify), resources.inference_for("author")),
        (SolverRollout, partial(run_rollout, notify=ctx.notify), rollouts),
        (GradeCandidate, partial(grade, notify=ctx.notify), grading),
        (Now, now, resources.clock),
        (WebSearch, partial(search, notify=ctx.notify), resources.web),
        (WebFetch, partial(fetch, notify=ctx.notify), resources.web),
    ):
        ctx.handle(event, execute, resource)


@dataclass(frozen=True, slots=True)
class Environments(EnvFactory):
    factories: Mapping[str, MachineFactory]
    settings: LoweringSettings

    @override
    async def create(self, requirements: EnvironmentRequirements) -> Env:
        requirements = host_requirements(requirements)
        runtime_spec = machine_runtime(self.settings.task_machine, requirements)
        factory = self.factories[machine_backend(requirements).value]
        cleanup = self.settings.limits.cleanup_timeout
        if cleanup is None:
            raise ValueError("Environment cleanup timeout must be explicit")
        return await ShellboxEnvFactory(factory, runtime_spec, cleanup, logger.info).create(requirements)


async def solver_turn(client: CompletionBackend, sampling: LLMPolicy, request: ModelRequest) -> ModelTurn:
    if request.continuation is not None or request.prompt_token_ids is not None:
        raise ValueError("GLM solver requires messages trace")
    return model_turn(await client.complete(request.messages, sampling, request.options))


def build_resources(
    policy: Policy, clients: Mapping[str, CompletionBackend], factories: Mapping[str, MachineFactory], web: WebClient
) -> Resources:
    """Assemble live ``Resources`` from ``policy``, model clients, factories, and web client."""
    settings = lowering_settings(policy)
    command_timeout = policy.settings.solver.command_timeout
    base_engine = rollout_engine(factories, command_timeout=command_timeout)
    verifiers = RoundVerifier(base_engine, settings.limits.cleanup_timeout)
    execution = digest((settings, command_timeout))
    provider = policy.settings.provider
    sampling = policy_sampling(policy)
    inference = {
        role: GlmInference(
            client,
            digest((provider, role, policy.settings.role_context_tokens(role), policy.settings.role_pool(role))),
        )
        for role, client in clients.items()
    }
    return Resources(
        Environments(factories, settings),
        inference["author"],
        RolloutResource(
            verifiers.rollouts,
            partial(solver_turn, clients["solver"], sampling),
            digest((provider, clients["solver"].model, sampling, execution)),
        ),
        GradingResource(verifiers.grades, execution, base_engine),
        Clock(),
        factories,
        web,
        inference,
        verifiers,
    )


def submit_gate(
    submission: Submission, *, settings: LoweringSettings, factories: Mapping[str, MachineFactory]
) -> tuple[str, ...]:
    if not submission.controls:
        return ("Supply at least one control candidate",)
    try:
        lower_with_settings(submission.task, settings, factories)
    except InvalidTaskSpec as error:
        return (str(error),)
    except (ValueError, NotImplementedError) as error:
        raise Hold(f"Lowering failed: {error}") from error
    return ()


def build_config(policy: Policy, factories: Mapping[str, MachineFactory]) -> TaskforgeConfig:
    """Assemble ``TaskforgeConfig`` for the single-arm workflow."""
    cfg = policy.settings
    settings = lowering_settings(policy)
    sampling = policy_sampling(policy)
    gate = partial(submit_gate, settings=settings, factories=factories)
    output_chars = cfg.tools.output_chars
    author = AgenticHarness(cfg.author.context_tokens, sampling, policy.prompt("author.nudge").template, output_chars)
    adversaries = {
        name: AgenticHarness(
            cfg.adversary.context_tokens, sampling, policy.prompt("adversary.nudge").template, output_chars
        )
        for name in cfg.adversary.roster
    }
    root = PurePosixPath(cfg.author.workdir)
    task_path = str(root / TASK_FILENAME)
    controls_path = str(root / CONTROLS_FILENAME)
    tools: dict[str, Mapping[str, Tool[object]]] = {
        "author": standard_tools(
            task_path=task_path,
            controls_path=controls_path,
            policy=policy,
            factories=factories,
            settings=settings,
            gate=gate,
        )
    }
    for name in adversaries:
        tools[name] = adversary_tools(task_path=task_path, policy=policy, factories=factories, settings=settings)
    budget = cfg.budget.to_budget()
    band = cfg.band.to_rules()
    return TaskforgeConfig(
        policy,
        author,
        adversaries,
        tools,
        gate,
        default_review,
        band,
        budget,
        transitions(budget, policy),
    )


@asynccontextmanager
async def runtime(
    policy: Policy,
    source: EndpointSource,
    parallel_api_key: str,
    *,
    controller_url: str | None = None,
) -> AsyncIterator[tuple[TaskforgeConfig, Resources]]:
    """Open live model clients, sandbox factories, and web client for a run."""
    cfg = policy.settings
    declared = load_policy(DEFAULTS_DIR)
    logger.info("\n".join(resolution_lines(declared, policy)))
    logger.info(
        "provider.unavailable_wait declared=%s resolved=%s iris_call_cap=%gs",
        declared.settings.provider.unavailable_wait,
        cfg.provider.unavailable_wait,
        DEFAULT_RETRY_MAX_ELAPSED,
    )
    job = get_job_info()
    controller = controller_url or os.environ.get("IRIS_CONTROLLER_URL") or (job.controller_address if job else None)
    if not controller:
        raise ValueError("Iris sandboxes require a controller URL or an Iris job context")
    container = IrisMachineFactory(controller_url=controller, scheduling_timeout=SANDBOX_SCHEDULING_TIMEOUT)
    factories: dict[str, MachineFactory] = {
        container.backend.value: container,
        "shellsim": shellsim_factory(output_budget_mb=cfg.sandbox.output_budget_mb),
    }
    headers = {"x-api-key": parallel_api_key}
    async with AsyncExitStack() as owned:
        clients: dict[str, CompletionBackend] = {}
        roles = ("author", "solver", "adversary", "judge") if cfg.judge.model else ("author", "solver", "adversary")
        for role in roles:
            model = cfg.role_model(role)
            provider = LLMProviderConfig(
                model=model,
                max_attempts=1,
                hold_timeout=0,
                backoff_initial=cfg.provider.backoff_initial,
                backoff_maximum=cfg.provider.backoff_maximum,
                backoff_factor=cfg.provider.backoff_factor,
                stall_timeout=cfg.provider.stall_timeout,
                max_connections=cfg.provider.max_connections,
            )
            role_source = replace(source, model=model) if isinstance(source, RelayEndpoint) else source
            if role == "judge":
                role_source = PooledEndpoint(role_source, Pool(cfg.judge.pool))
            logger.info("MODEL role=%s model=%s endpoint=%s", role, model, role_source.current().base_url)
            client = await owned.enter_async_context(GlmClient(role_source, provider, limit_output=False))
            clients[role] = WaitingBackend(
                client,
                cfg.provider.unavailable_wait,
                provider.backoff_initial,
                provider.backoff_maximum,
                provider.backoff_factor,
            )
        http = await owned.enter_async_context(
            httpx.AsyncClient(base_url="https://api.parallel.ai/v1/", headers=headers, timeout=60)
        )
        yield build_config(policy, factories), build_resources(policy, clients, factories, ParallelWeb(http))
