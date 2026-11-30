# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind real adapters and executable policy at the process boundary."""

import logging
import os
from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import PurePosixPath
from typing import override

import httpx
from iris.cluster.client import get_job_info
from iris.rpc.errors import DEFAULT_RETRY_MAX_ELAPSED
from rolloutengine.models import GenerationLimitReached, ModelRequest, ModelTurn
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
from taskforge.harness.role import Role
from taskforge.harness.tools import adversary_tools, standard_tools
from taskforge.llm.client import GenerationTimedOut, ModelClient, ModelContextExceeded
from taskforge.llm.glm_provider import GlmProvider
from taskforge.llm.policy import LLMPolicy, RetryPolicy
from taskforge.llm.transport import EndpointSource, Pool, PooledEndpoint, RelayEndpoint
from taskforge.llm.wire import model_turn
from taskforge.lowering import (
    SANDBOX_SCHEDULING_TIMEOUT,
    InvalidTaskSpec,
    LoweringSettings,
    host_requirements,
    lower,
    lowering_settings,
    machine_backend,
    machine_runtime,
    rollout_engine,
    shellsim_factory,
)
from taskforge.models import CONTROLS_FILENAME, TASK_FILENAME, Submission
from taskforge.policy import DEFAULTS_DIR, Policy, load_policy, resolution_lines
from taskforge.policy import sampling as policy_sampling
from taskforge.resources.decision_model import (
    DecisionModel,
    DecisionModelEngine,
    DecisionModelRead,
    clef_reader,
    read_level,
    regraded,
)
from taskforge.resources.env import Env, EnvFactory, ShellboxEnvFactory
from taskforge.resources.grading import GradeCandidate, GradingResource, grade
from taskforge.resources.inference import CompletionBackend, GlmInference, InferenceRequest, complete
from taskforge.resources.judge import JudgeEngine
from taskforge.resources.rollouts import (
    GeneratedRollout,
    GenerateRollout,
    GradedTrial,
    GradeRollout,
    RolloutResource,
    run_generate,
    run_grade,
)
from taskforge.resources.runtime import Clock, Now, Resources, now
from taskforge.resources.verifier import RoundVerifier
from taskforge.resources.web import ParallelWeb, WebClient, WebFetch, WebSearch, fetch, search
from taskforge.stages.author import AuthorReference, author_reference
from taskforge.stages.rules import evaluate_round

logger = logging.getLogger(__name__)


def install(ctx: Context, resources: Resources) -> None:
    """Register resource handlers, schema reference handler, and cleanup observers on ``ctx``."""

    async def cleanup_notes(event: Resolved[object]) -> None:
        value = event.value
        if isinstance(value, GeneratedRollout | GradedTrial):
            value = value.grade
        if isinstance(value, GradeResult) and value.diagnostics.get("cleanup_errors"):
            ctx.notify(Note(f"Cleanup failed: {value.diagnostics['cleanup_errors']}"))

    rollouts = resources.rollouts
    grading = resources.grading
    if (judge := resources.role_inference.get("judge")) is not None:
        rollouts = replace(rollouts, engine=JudgeEngine(rollouts.engine, ctx, judge))
        grading = replace(
            grading,
            engine=JudgeEngine(grading.engine, ctx, judge),
            fresh_engine=JudgeEngine(grading.fresh_engine, ctx, judge) if grading.fresh_engine is not None else None,
        )
    if (decision_model := resources.decision_model) is not None:
        rollouts = replace(rollouts, grader=partial(regraded, ctx=ctx))
        grading = replace(
            grading,
            engine=DecisionModelEngine(grading.engine, ctx),
            fresh_engine=DecisionModelEngine(grading.fresh_engine, ctx) if grading.fresh_engine is not None else None,
        )
        ctx.handle(DecisionModelRead, partial(read_level, notify=ctx.notify), decision_model)
    ctx.observe(Resolved, cleanup_notes)
    if resources.verifiers is not None:
        resources.verifiers.notify = ctx.notify
    ctx.handle(AuthorReference, author_reference)
    for event, execute, resource in (
        (InferenceRequest, partial(complete, notify=ctx.notify), resources.inference_for("author")),
        (GenerateRollout, partial(run_generate, notify=ctx.notify), rollouts),
        (GradeRollout, partial(run_grade, notify=ctx.notify), rollouts),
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
        return await ShellboxEnvFactory(factory, runtime_spec, cleanup).create(requirements)


async def solver_turn(client: CompletionBackend, sampling: LLMPolicy, request: ModelRequest) -> ModelTurn:
    if request.continuation is not None or request.prompt_token_ids is not None:
        raise ValueError("GLM solver requires messages trace")
    try:
        completion = await client.complete(request.messages, sampling, request.options)
    except (GenerationTimedOut, ModelContextExceeded) as error:
        raise GenerationLimitReached(()) from error
    return model_turn(completion)


def retry_policy(policy: Policy, role: str) -> RetryPolicy:
    """Build the ``RetryPolicy`` for ``role``; only solver calls carry a generation ``time_limit``."""
    provider = policy.settings.provider
    return RetryPolicy(
        provider.unavailable_wait,
        provider.backoff_initial,
        provider.backoff_maximum,
        provider.backoff_factor,
        time_limit=policy.settings.solver.time_limit if role == "solver" else None,
    )


def build_resources(
    policy: Policy,
    clients: Mapping[str, CompletionBackend],
    factories: Mapping[str, MachineFactory],
    web: WebClient,
    decision_model: DecisionModel | None = None,
) -> Resources:
    """Assemble live ``Resources`` from ``policy``, model clients, factories, and web client."""
    settings = lowering_settings(policy)
    command_timeout = policy.settings.solver.command_timeout
    base_engine = rollout_engine(factories, command_timeout=command_timeout)
    verifiers = RoundVerifier(base_engine, settings.limits.cleanup_timeout)
    execution = digest((settings, command_timeout))
    sampling = policy_sampling(policy)
    inference = {role: GlmInference(client, role) for role, client in clients.items()}
    return Resources(
        Environments(factories, settings),
        inference["author"],
        RolloutResource(
            verifiers.rollouts,
            partial(solver_turn, clients["solver"], sampling),
            digest((clients["solver"].model, sampling, policy.settings.solver.time_limit, execution)),
        ),
        GradingResource(verifiers.grades, execution, base_engine),
        Clock(),
        factories,
        web,
        inference,
        verifiers,
        decision_model,
    )


def submit_gate(
    submission: Submission, *, settings: LoweringSettings, factories: Mapping[str, MachineFactory]
) -> tuple[str, ...]:
    if not submission.controls:
        return ("Supply at least one control candidate",)
    try:
        lower(submission.task, settings, factories)
    except InvalidTaskSpec as error:
        return (str(error),)
    except (ValueError, NotImplementedError) as error:
        raise Hold(f"Lowering failed: {error}") from error
    return ()


def build_config(policy: Policy, factories: Mapping[str, MachineFactory]) -> TaskforgeConfig:
    """Assemble ``TaskforgeConfig`` for the single-arm workflow."""
    cfg = policy.settings
    if unbriefed := [name for name in cfg.adversary.roster if f"adversary.brief.{name}" not in policy.prompts]:
        raise ValueError(f"adversary.roster names {', '.join(unbriefed)} without a prompt adversary.brief.<name>")
    settings = lowering_settings(policy)
    sampling = policy_sampling(policy)
    gate = partial(submit_gate, settings=settings, factories=factories)
    output_chars = cfg.tools.output_chars
    root = PurePosixPath(cfg.author.workdir)
    task_path = str(root / TASK_FILENAME)
    controls_path = str(root / CONTROLS_FILENAME)
    author = Role(
        "author",
        AgenticHarness(cfg.author.context_tokens, sampling, policy.prompt("author.nudge").template, output_chars),
        standard_tools(
            task_path=task_path,
            controls_path=controls_path,
            policy=policy,
            factories=factories,
            settings=settings,
            gate=gate,
        ),
    )
    adversary = Role(
        "adversary",
        AgenticHarness(
            cfg.adversary.context_tokens,
            sampling,
            policy.prompt("adversary.nudge").template,
            output_chars,
        ),
        adversary_tools(policy=policy),
    )
    solve_review = Role(
        "solve_review",
        AgenticHarness(
            cfg.solve_review.context_tokens, sampling, policy.prompt("solve_review.nudge").template, output_chars
        ),
        {},
        spill=False,
    )
    budget = cfg.budget.to_budget()
    band = cfg.band.to_rules()
    return TaskforgeConfig(
        policy,
        author,
        adversary,
        solve_review,
        gate,
        evaluate_round,
        band,
        budget,
        transitions(band, budget, policy),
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
    stall = cfg.provider.stall_timeout
    connections = cfg.provider.max_connections
    async with AsyncExitStack() as owned:
        clients: dict[str, CompletionBackend] = {}
        roles = (
            ("author", "solver", "adversary", "solve_review", "judge")
            if cfg.judge.model
            else ("author", "solver", "adversary", "solve_review")
        )
        for role in roles:
            model = cfg.role_model(role)
            role_source = replace(source, model=model) if isinstance(source, RelayEndpoint) else source
            if role == "judge":
                role_source = PooledEndpoint(role_source, Pool(cfg.judge.pool))
            logger.info("MODEL role=%s model=%s endpoint=%r", role, model, role_source)
            provider = await owned.enter_async_context(GlmProvider(role_source, model, stall, connections))
            clients[role] = ModelClient(provider, retry_policy(policy, role), role=role)
        http = await owned.enter_async_context(
            httpx.AsyncClient(base_url="https://api.parallel.ai/v1/", headers=headers, timeout=60)
        )
        decision_model = None
        if cfg.decision_model.enabled:
            clef_http = await owned.enter_async_context(httpx.AsyncClient())
            decision_model = DecisionModel(clef_reader(source, cfg.decision_model.route, clef_http), cfg.decision_model)
        resources = build_resources(policy, clients, factories, ParallelWeb(http), decision_model)
        yield build_config(policy, factories), resources
