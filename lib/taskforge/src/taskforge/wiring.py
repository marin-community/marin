# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind real adapters and executable policy at the process boundary."""

import logging
import os
from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import override

import httpx
from iris.client.client import iris_ctx
from iris.cluster.client import get_job_info
from iris.cluster.types import JobName
from iris.rpc.errors import DEFAULT_RETRY_MAX_ELAPSED
from pydantic import TypeAdapter
from rolloutengine.models import GradedRollout, ModelRequest, ModelTurn
from shellbox.backends.iris.machine import IrisMachineFactory
from shellbox.machine import MachineFactory
from taskcompendium.grading_result import GradeResult
from taskcompendium.models import EnvironmentRequirements, TaskResource

from taskforge.arms import transitions
from taskforge.config import TaskforgeConfig
from taskforge.effects.context import Context
from taskforge.effects.events import Note, Resolved
from taskforge.effects.issues import Hold
from taskforge.harness.loop import AgenticHarness
from taskforge.harness.tools import adversary_tools, standard_tools
from taskforge.harness.tools.validate import ValidateTool
from taskforge.llm.glm_client import EndpointSource, FixedEndpoint, GlmClient, GlmEndpoint, Pool
from taskforge.llm.policy import LLMPolicy, LLMProviderConfig
from taskforge.llm.wire import model_turn
from taskforge.lowering import (
    InvalidTaskSpec,
    LoweringSettings,
    host_requirements,
    lower_with_settings,
    lowering_settings,
    machine_backend,
    machine_runtime,
    rollout_engine,
)
from taskforge.model.content_hash import digest
from taskforge.model.review import BandOutcome, BandRules, Budget
from taskforge.model.workpiece import Submission
from taskforge.policy import GRADER_BASE_IMAGE, Policy, load_policy, resolution_lines
from taskforge.policy import sampling as policy_sampling
from taskforge.resources.bundle import Resources
from taskforge.resources.clock import Clock, Now, now
from taskforge.resources.env import Env, EnvFactory, ShellboxEnvFactory
from taskforge.resources.grading import GradeCandidate, GradingResource, grade
from taskforge.resources.ids import Ids, NewId, new_id
from taskforge.resources.inference import CompletionBackend, GlmInference, InferenceRequest, complete
from taskforge.resources.judge import JudgeEngine
from taskforge.resources.provider import WaitingBackend
from taskforge.resources.rollouts import RolloutResource, SolverRollout, run_rollout
from taskforge.resources.sandbox.factories import (
    SANDBOX_SCHEDULING_TIMEOUT,
    shellsim_factory,
)
from taskforge.resources.sandbox.metered import MachineMeter, metered
from taskforge.resources.sandbox.pool import EnvMachinePool
from taskforge.resources.verifier import RoundVerifier
from taskforge.resources.web import ParallelWeb, UnavailableWeb, WebClient, WebFetch, WebSearch, fetch, search
from taskforge.stages.rules import default_review


@dataclass(frozen=True, slots=True)
class RelayEndpoint(EndpointSource):
    """The endpoint that the Iris relay job ``job`` registers for ``model``, resolved on every call."""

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
        raise ValueError("Set exactly one of GLM_RELAY_JOB and GLM_BASE_URL")
    if relay_job:
        return RelayEndpoint(relay_job, token, Pool(pool), model)
    assert base_url is not None
    return FixedEndpoint(GlmEndpoint(base_url, token, Pool(pool)))


@dataclass(frozen=True, slots=True)
class PooledEndpoint(EndpointSource):
    source: EndpointSource
    pool: Pool

    def current(self) -> GlmEndpoint:
        return replace(self.source.current(), pool=self.pool)


def install(ctx: Context, resources: Resources) -> None:
    async def cleanup_notes(event: Resolved[object]) -> None:
        value = event.value.grade if isinstance(event.value, GradedRollout) else event.value
        if isinstance(value, GradeResult) and value.diagnostics.get("cleanup_errors"):
            await ctx.emit(Note(f"Cleanup failed: {value.diagnostics['cleanup_errors']}"))

    rollouts, grading = resources.rollouts, resources.grading
    if (judge := resources.role_inference.get("judge")) is not None:
        rollouts = replace(rollouts, engine=JudgeEngine(rollouts.engine, ctx, judge))
        grading = replace(
            grading,
            engine=JudgeEngine(grading.engine, ctx, judge),
            fresh_engine=JudgeEngine(grading.fresh_engine, ctx, judge) if grading.fresh_engine else None,
        )
    ctx.observe(Resolved, cleanup_notes)
    if resources.verifiers is not None:
        resources.verifiers.notify = ctx.emit
    if resources.meter is not None:
        resources.meter.notify = ctx.emit
    if resources.env_pool is not None:
        resources.env_pool.notify = ctx.emit
    for event, execute, resource in (
        (InferenceRequest, partial(complete, notify=ctx.emit), resources.inference_for("author")),
        (SolverRollout, partial(run_rollout, notify=ctx.emit), rollouts),
        (GradeCandidate, partial(grade, notify=ctx.emit), grading),
        (Now, now, resources.clock),
        (NewId, new_id, resources.ids),
        (WebSearch, partial(search, notify=ctx.emit), resources.web),
        (WebFetch, partial(fetch, notify=ctx.emit), resources.web),
    ):
        ctx.resource(resource, resource.fingerprint)
        ctx.handle(event, execute, uses=(resource,))


@dataclass(frozen=True, slots=True)
class Environments(EnvFactory):
    factories: Mapping[str, MachineFactory]
    settings: LoweringSettings
    pool: EnvMachinePool | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "factories", MappingProxyType(dict(self.factories)))

    @override
    async def create(
        self, requirements: EnvironmentRequirements, resources: tuple[TaskResource, ...] = (), *, role: str = ""
    ) -> Env:
        requirements = host_requirements(requirements)
        runtime = machine_runtime(self.settings.task_machine, requirements)
        factory = self.factories[machine_backend(requirements).value]
        cleanup = self.settings.limits.cleanup_timeout
        if cleanup is None:
            raise ValueError("Environment cleanup timeout must be explicit")
        if self.pool is not None and self.pool.is_poolable(requirements, runtime, resources):
            return await self.pool.acquire(factory, runtime, requirements, role=role)
        return await ShellboxEnvFactory(factory, runtime, cleanup, logging.info).create(
            requirements, resources, role=role
        )


async def solver_turn(client: CompletionBackend, sampling: LLMPolicy, request: ModelRequest) -> ModelTurn:
    if request.continuation is not None or request.prompt_token_ids is not None:
        raise ValueError("GLM solver requires messages trace")
    return model_turn(await client.complete(request.messages, sampling, request.options))


def build_resources(
    policy: Policy, clients: Mapping[str, CompletionBackend], factories: Mapping[str, MachineFactory], web: WebClient
) -> Resources:
    settings = lowering_settings(policy)
    command_timeout = policy.setting("solver.command_timeout", float)
    base_engine = rollout_engine(factories, command_timeout=command_timeout)
    verifiers = RoundVerifier(base_engine, settings.limits.cleanup_timeout)
    env_pool = EnvMachinePool(settings.limits.cleanup_timeout, frozenset({GRADER_BASE_IMAGE}))
    execution = digest((settings, command_timeout))
    provider = {key: value for key, value in policy.entries.items() if key.startswith("provider.")}
    sampling = policy_sampling(policy)
    inference = {
        role: GlmInference(
            client,
            digest(
                (
                    provider,
                    role,
                    policy.setting(f"{'solver' if role == 'judge' else role}.context_tokens", int),
                    policy.entries.get(f"{role}.pool", policy.setting("provider.pool", str)),
                )
            ),
        )
        for role, client in clients.items()
    }
    return Resources(
        Environments(factories, settings, env_pool),
        inference["author"],
        RolloutResource(
            verifiers.rollouts,
            partial(solver_turn, clients["solver"], sampling),
            digest((provider, clients["solver"].model, sampling, execution)),
        ),
        GradingResource(verifiers.grades, execution, base_engine),
        Clock(),
        Ids(),
        factories,
        web,
        inference,
        verifiers,
        env_pool=env_pool,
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


def prompt_limit(policy: Policy, role: str = "author") -> int:
    """Use the served model context without reserving an output allowance."""
    return policy.setting(f"{role}.context_tokens", int)


def build_config(policy: Policy, arm: str, factories: Mapping[str, MachineFactory]) -> TaskforgeConfig:
    settings = lowering_settings(policy)
    sampling = policy_sampling(policy)
    gate = partial(submit_gate, settings=settings, factories=factories)
    author = AgenticHarness(
        prompt_limit(policy),
        sampling,
        policy.prompt("author.nudge").template,
        policy.setting("tools.output_chars", int),
    )
    adversaries = {
        name: AgenticHarness(
            prompt_limit(policy, "adversary"),
            sampling,
            policy.prompt("adversary.nudge").template,
            policy.setting("tools.output_chars", int),
        )
        for name in policy.setting("adversary.roster", tuple)
    }
    root = PurePosixPath(policy.setting("author.workdir", str))
    task_path, controls_path = str(root / "task.json"), str(root / "controls.json")
    tools = {
        "author": standard_tools(
            task_path=task_path,
            controls_path=controls_path,
            policy=policy,
            factories=factories,
            settings=settings,
            gate=gate,
        )
    }
    if arm == "T":
        tools["author"] = {
            **tools["author"],
            "validate": ValidateTool(gate, task_path, controls_path),
        }
    tools.update(
        {
            name: adversary_tools(task_path=task_path, policy=policy, factories=factories, settings=settings)
            for name in adversaries
        }
    )
    raw_validate_calls = policy.setting("budget.max_validate_calls", int)
    if raw_validate_calls < 0:
        raise ValueError("budget.max_validate_calls must be nonnegative")
    budget = Budget(
        policy.setting("budget.max_modify_rounds", int),
        policy.setting("budget.max_validation_retries", int),
        raw_validate_calls or None,
    )
    band = BandRules(
        policy.setting("band.low", float),
        policy.setting("band.high", float),
        (
            frozenset({BandOutcome.IN_BAND, BandOutcome.TOO_EASY})
            if policy.setting("band.accept_too_easy", bool)
            else frozenset({BandOutcome.IN_BAND})
        ),
        harden_repaired_too_easy=policy.setting("repair.harden_too_easy", bool),
    )
    return TaskforgeConfig(
        policy,
        author,
        adversaries,
        tools,
        gate,
        default_review,
        band,
        budget,
        transitions(arm, band, budget, policy),
    )


def provider_policy(policy: Policy) -> Policy:
    """Reject deadlines that expire before the declared provider availability window."""
    window = policy.setting("provider.unavailable_wait", float)
    turn = policy.setting("solver.turn_timeout", float)
    if turn < window + policy.setting("provider.stall_timeout", float):
        raise ValueError("solver.turn_timeout must cover provider.unavailable_wait plus provider.stall_timeout")
    if policy.setting("solver.attempt_timeout", float) < 2 * turn:
        raise ValueError("solver.attempt_timeout must cover two solver.turn_timeout windows")
    return policy


@asynccontextmanager
async def runtime(
    policy: Policy, arm: str, source: EndpointSource, parallel_api_key: str
) -> AsyncIterator[tuple[TaskforgeConfig, Resources]]:
    policy = provider_policy(policy)
    declared = load_policy(Path(__file__).parent / "policy/defaults")
    logging.info("\n".join(resolution_lines(declared, policy)))
    logging.info(
        "provider.unavailable_wait declared=%s resolved=%s iris_call_cap=%gs",
        declared.setting("provider.unavailable_wait", float),
        policy.setting("provider.unavailable_wait", float),
        DEFAULT_RETRY_MAX_ELAPSED,
    )
    provider_fields = {
        key.removeprefix("provider."): value
        for key, value in policy.entries.items()
        if key.startswith("provider.") and key not in ("provider.unavailable_wait", "provider.pool")
    }
    # The wrapper owns both busy retries and empty-pool waits under one deadline.
    provider_fields.update(max_attempts=1, hold_timeout=0)
    job = get_job_info()
    controller = os.environ.get("IRIS_CONTROLLER_URL") or (job.controller_address if job else None)
    if not controller:
        raise ValueError("Iris sandboxes require a controller URL or an Iris job context")
    container = IrisMachineFactory(controller_url=controller, scheduling_timeout=SANDBOX_SCHEDULING_TIMEOUT)
    meter = MachineMeter()
    factories = metered(
        {
            container.backend.value: container,
            "shellsim": shellsim_factory(output_budget_mb=policy.setting("sandbox.output_budget_mb", int)),
        },
        meter,
    )
    async with AsyncExitStack() as owned:
        clients: dict[str, CompletionBackend] = {}
        roles = (
            ("author", "solver", "adversary", "judge")
            if policy.setting("judge.model", str)
            else ("author", "solver", "adversary")
        )
        for role in roles:
            model = policy.setting(f"{role}.model", str)
            provider = TypeAdapter(LLMProviderConfig).validate_python({**provider_fields, "model": model})
            role_source = replace(source, model=model) if isinstance(source, RelayEndpoint) else source
            if role == "judge":
                role_source = PooledEndpoint(role_source, Pool(policy.setting("judge.pool", str)))
            logging.info("MODEL role=%s model=%s endpoint=%s", role, model, role_source.current().base_url)
            client = await owned.enter_async_context(GlmClient(role_source, provider, limit_output=False))
            clients[role] = WaitingBackend(
                client,
                policy.setting("provider.unavailable_wait", float),
                provider.backoff_initial,
                provider.backoff_maximum,
                provider.backoff_factor,
            )
        web: WebClient
        if parallel_api_key:
            http = await owned.enter_async_context(
                httpx.AsyncClient(
                    base_url="https://api.parallel.ai/v1/", headers={"x-api-key": parallel_api_key}, timeout=60
                )
            )
            web = ParallelWeb(http)
        else:
            logging.warning("PARALLEL_API_KEY is unset; author web tools will return unavailable")
            web = UnavailableWeb()
        resources = replace(build_resources(policy, clients, factories, web), meter=meter)
        owned.push_async_callback(resources.close)
        yield build_config(policy, arm, factories), resources
