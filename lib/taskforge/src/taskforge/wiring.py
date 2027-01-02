# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind real adapters and executable policy at the process boundary."""

import logging
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path, PurePosixPath
from typing import override

import httpx
from iris.client.client import iris_ctx
from iris.cluster.types import JobName
from iris.rpc.errors import DEFAULT_RETRY_MAX_ELAPSED
from pydantic import TypeAdapter
from rigging.filesystem.factory import open_url
from rigging.filesystem.storage_path import prefix_join
from rigging.secrets import require_secret
from rolloutengine.agents.model_relay import PromptTokenizer
from rolloutengine.agents.pi.agent import PI_HARNESS, PiOptions, PiThinkingFormat, pi_harness
from rolloutengine.agents.pi.worker import WORKER_PI_HARNESS, worker_pi_harness
from rolloutengine.engine import RolloutEngine
from rolloutengine.harness.core import Harness
from rolloutengine.models import GradedRollout, ModelRequest, ModelTurn
from shellbox.context import ShellboxContext
from shellbox.deployment import ShellboxConfig
from shellbox.image import TaskResource
from shellbox.machine import Backend
from taskcompendium.grading_result import GradeResult
from taskcompendium.models import CONVERSATION_ANSWERS, EnvironmentRequirements, TaskSpec
from taskcompendium.runtime.resources import inline_resource

from taskforge.arms import transitions
from taskforge.config import TaskforgeConfig, WorkspaceHydration
from taskforge.effects.context import Context
from taskforge.effects.events import Note, Resolved
from taskforge.effects.issues import Hold
from taskforge.harness.loop import AgenticHarness
from taskforge.harness.protocol import DraftPreparation
from taskforge.harness.tools import adversary_tools, standard_tools
from taskforge.harness.tools.submit import SubmissionDraft
from taskforge.harness.tools.validate import ValidateTool
from taskforge.llm.glm_client import EndpointSource, FixedEndpoint, GlmClient, GlmEndpoint, Pool
from taskforge.llm.policy import EffortPlacement, LLMPolicy, LLMProviderConfig
from taskforge.llm.wire import model_turn
from taskforge.lowering import (
    SANDBOX_SCHEDULING_TIMEOUT,
    InvalidTaskSpec,
    LoweringSettings,
    host_requirements,
    lower,
    lowering_settings,
    machine_runtime,
    rollout_engine,
)
from taskforge.model.content_hash import digest
from taskforge.model.proposal import PROPOSAL_SUFFIX, TaskProposal
from taskforge.model.quality import QualityProfile
from taskforge.model.review import BandOutcome, BandRules, Budget, DifficultyUse
from taskforge.model.workpiece import Submission, Workpiece
from taskforge.policy import Policy, load_policy, resolution_lines
from taskforge.policy import sampling as policy_sampling
from taskforge.resources.bundle import Resources
from taskforge.resources.clock import Clock, Now, now
from taskforge.resources.env import Env, EnvFactory, ShellboxEnvFactory
from taskforge.resources.grading import GradeCandidate, GradingResource, grade
from taskforge.resources.ids import Ids, NewId, new_id
from taskforge.resources.inference import CompletionBackend, GlmInference, InferenceRequest, complete
from taskforge.resources.judge import JudgeEngine
from taskforge.resources.machine_pool import MachinePool, MachinePoolStatistics
from taskforge.resources.provider import ModelAdmission, WaitingBackend
from taskforge.resources.rollouts import RolloutResource, SolverRollout, run_rollout
from taskforge.resources.verifier import RoundVerifier
from taskforge.resources.web import ParallelWeb, WebClient, WebFetch, WebSearch, fetch, search
from taskforge.stages.quality import (
    CANONICAL_REPLY,
    REQUIRE_CANONICAL_REPLY,
    canonical_control_indices,
    canonical_reply,
    visible_leaks,
    visible_text,
)
from taskforge.stages.quality_contract import (
    QUALITY_PROFILE,
    grader_contract_findings,
    prepare_binary_judge_draft,
    prepare_ifbench_draft,
    prepare_numeric_fields_draft,
    prepare_proof_draft,
    prepare_research_draft,
    prepare_short_answer_draft,
)
from taskforge.stages.rules import default_review
from taskforge.stages.workspace_contract import (
    place_workspace_inputs,
    workspace_contract_findings,
    workspace_control_findings,
)

HOSTED_JUDGE_URL = "judge.hosted_base_url"


def proposal_workspace(path: str, proposal: TaskProposal) -> tuple[WorkspaceHydration, tuple[TaskResource, ...]]:
    """Hydrate the declared seed sidecar and return the immutable inputs for replay identity."""
    root = path.removesuffix(PROPOSAL_SUFFIX) + ".resources"
    files = []
    for name in proposal.header.resources:
        if not name.startswith("seed/"):
            continue
        relative = PurePosixPath(name)
        if relative.as_posix() != name or ".." in relative.parts or len(relative.parts) < 2:
            raise ValueError(f"Invalid proposal seed path: {name}")
        with open_url(prefix_join(root, name), "rb") as stream:
            files.append(inline_resource(name, stream.read()))
    hydrated = tuple(files)

    def rendered(_workpiece: Workpiece, _policy: Policy) -> tuple[TaskResource, ...]:
        return hydrated

    return WorkspaceHydration(rendered=rendered), hydrated


def is_serve_alias(job: str) -> bool:
    return job.startswith("/serve/")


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
        if is_serve_alias(self.job):
            url = client.resolve_endpoint(self.job).rstrip("/")
        else:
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


def judge_endpoint(source: EndpointSource, policy: Policy) -> EndpointSource:
    """Use a configured hosted endpoint or the judge pool on the supplied endpoint."""
    pool = policy.setting("judge.pool", str)
    url = policy.setting(HOSTED_JUDGE_URL, str)
    secret_name = policy.setting("judge.hosted_secret_name", str)
    if bool(url) != bool(secret_name):
        raise ValueError("Set both judge.hosted_base_url and judge.hosted_secret_name")
    if url:
        parsed = httpx.URL(url)
        if (
            parsed.scheme != "https"
            or not parsed.host
            or not parsed.path.endswith("/v1")
            or parsed.userinfo
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("judge.hosted_base_url must be a credential-free HTTPS URL ending in /v1")
        return FixedEndpoint(GlmEndpoint(url, require_secret(secret_name), Pool(pool)))
    return PooledEndpoint(source, Pool(pool))


def install(ctx: Context, resources: Resources) -> None:
    async def cleanup_notes(event: Resolved[object]) -> None:
        value = event.value.grade if isinstance(event.value, GradedRollout) else event.value
        if isinstance(value, GradeResult) and value.diagnostics.get("cleanup_errors"):
            await ctx.emit(Note(f"Cleanup failed: {value.diagnostics['cleanup_errors']}"))

    rollouts, grading = resources.rollouts, resources.grading
    if (judge := resources.role_inference.get("judge")) is not None:
        rollouts = replace(rollouts, engine=JudgeEngine(rollouts.engine, ctx, judge, resources.hosted_judge_url))
        grading = replace(
            grading,
            engine=JudgeEngine(grading.engine, ctx, judge, resources.hosted_judge_url),
            fresh_engine=(
                JudgeEngine(grading.fresh_engine, ctx, judge, resources.hosted_judge_url)
                if grading.fresh_engine else None
            ),
        )
    ctx.observe(Resolved, cleanup_notes)
    if resources.verifiers is not None:
        resources.verifiers.notify = ctx.emit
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
    machines: ShellboxContext
    settings: LoweringSettings

    @override
    async def create(self, requirements: EnvironmentRequirements, resources: tuple[TaskResource, ...] = ()) -> Env:
        requirements = host_requirements(requirements)
        runtime = machine_runtime(self.settings.runtime, requirements)
        cleanup = self.settings.limits.cleanup_timeout
        if cleanup is None:
            raise ValueError("Environment cleanup timeout must be explicit")
        return await ShellboxEnvFactory(self.machines, runtime, cleanup, logging.info).create(requirements, resources)


async def solver_turn(client: CompletionBackend, sampling: LLMPolicy, request: ModelRequest) -> ModelTurn:
    if request.continuation is not None or request.prompt_token_ids is not None:
        raise ValueError("GLM solver requires messages trace")
    return model_turn(await client.complete(request.messages, sampling, request.options))


def build_resources(
    policy: Policy,
    clients: Mapping[str, CompletionBackend],
    machines: ShellboxContext,
    web: WebClient,
    *,
    tokenize: PromptTokenizer | None = None,
    fresh_machines: ShellboxContext | None = None,
    workspace_root: str | None = None,
) -> Resources:
    settings = lowering_settings(policy)
    command_timeout = policy.setting("solver.command_timeout", float)
    sampling = policy_sampling(policy)
    agents: dict[str, Harness] = {}
    if settings.agent_harness == WORKER_PI_HARNESS:
        if tokenize is None:
            raise ValueError("Pi requires the served model's tokenizer")
        context_tokens = policy.setting("solver.context_tokens", int)
        if policy.setting("adversary.roster", tuple):
            if clients["adversary"].model != clients["solver"].model:
                raise ValueError("Pi solver and adversary require the same counterpart model")
            context_tokens = min(context_tokens, policy.setting("adversary.context_tokens", int))
        options = PiOptions(
            model=clients["solver"].model,
            thinking_format=PiThinkingFormat.CHAT_TEMPLATE,
            max_input_tokens=context_tokens,
            max_output_tokens=sampling.max_tokens,
        )
        agents[WORKER_PI_HARNESS] = worker_pi_harness(options, tokenize)
        if settings.pi_images:
            agents[PI_HARNESS] = pi_harness(options, tokenize)
    base_engine = rollout_engine(machines, command_timeout=command_timeout, agents=agents)
    fresh_engine = (
        rollout_engine(fresh_machines, command_timeout=command_timeout, agents=agents)
        if fresh_machines is not None
        else base_engine
    )
    verifiers = RoundVerifier(base_engine, settings.limits.cleanup_timeout)
    judge_url = policy.setting(HOSTED_JUDGE_URL, str)
    execution = digest((settings, command_timeout, judge_url) if judge_url else (settings, command_timeout))
    provider = {key: value for key, value in policy.entries.items() if key.startswith("provider.")}
    inference = {
        role: GlmInference(
            client,
            digest(
                (
                    {**provider, "hosted_judge": judge_url} if role == "judge" and judge_url else provider,
                    role,
                    policy.setting(f"{'solver' if role == 'judge' else role}.context_tokens", int),
                    policy.entries.get(f"{role}.pool", policy.setting("provider.pool", str)),
                    policy.setting(f"{role}.relay_job", str),
                    policy.setting(f"{role}.reasoning_effort_placement", str),
                )
            ),
        )
        for role, client in clients.items()
    }
    return Resources(
        Environments(machines, settings),
        inference["author"],
        RolloutResource(
            verifiers.rollouts,
            partial(solver_turn, clients["solver"], sampling),
            digest((inference["solver"].fingerprint(), inference["adversary"].fingerprint(), sampling, execution)),
            adversary_model=partial(solver_turn, clients["adversary"], sampling),
            workspace_root=workspace_root,
            archive_limit=policy.setting("sandbox.replay_archive_mb", int) * 1024 * 1024,
        ),
        GradingResource(verifiers.grades, execution, fresh_engine),
        Clock(),
        Ids(),
        machines,
        web,
        inference,
        verifiers,
        serial_validation=fresh_machines is not None,
        hosted_judge_url=judge_url,
    )


def submit_gate(
    submission: Submission,
    *,
    settings: LoweringSettings,
    machines: ShellboxContext,
    engine: RolloutEngine | None = None,
    require_canonical_reply: bool = False,
) -> tuple[str, ...]:
    if not submission.controls:
        return ("Supply at least one control candidate",)
    if findings := workspace_control_findings(submission.task, submission.controls):
        return tuple(f"{finding.rule}: {finding.location}" for finding in findings)
    if require_canonical_reply and submission.task.answer_type in CONVERSATION_ANSWERS:
        try:
            reply = canonical_reply(submission.task)
        except UnicodeDecodeError:
            return (f"Encode the private canonical reply in {CANONICAL_REPLY} as UTF-8.",)
        if reply is None or not canonical_control_indices(submission, reply):
            return (f"Use the exact private reply in {CANONICAL_REPLY} as a positive reply-only control.",)
    try:
        lower(submission.task, settings, machines, engine=engine)
    except InvalidTaskSpec as error:
        return (str(error),)
    except (ValueError, NotImplementedError) as error:
        raise Hold(f"Lowering failed: {error}") from error
    return ()


def prompt_limit(policy: Policy, role: str = "author") -> int:
    """Use the served model context without reserving an output allowance."""
    return policy.setting(f"{role}.context_tokens", int)


def check_workspace_draft(task: TaskSpec) -> TaskSpec:
    """Report staging, oracle, and visible-reference errors while the draft is editable."""
    task = place_workspace_inputs(task)
    findings = workspace_contract_findings(task)
    findings += visible_leaks(task, visible_text(task), profile=QualityProfile.WORKSPACE_STATE).findings
    if findings:
        raise ValueError("\n".join(f"{finding.rule}: {finding.location}" for finding in findings))
    return task


def check_physics_draft(task: TaskSpec) -> TaskSpec:
    """Give the author physics grader and leaked-field findings while editing."""
    prepared = prepare_numeric_fields_draft(task)
    profile = QualityProfile.PHYSICS
    findings = grader_contract_findings(prepared, profile)
    findings += visible_leaks(prepared, visible_text(prepared), profile=profile).findings
    if findings:
        raise ValueError("\n".join(f"{finding.rule}: {finding.location}" for finding in findings))
    return prepared


def check_grader_draft(task: TaskSpec, *, profile: QualityProfile, prepare: DraftPreparation | None = None) -> TaskSpec:
    """Surface the family grader requirements while the draft is still editable."""
    prepared = prepare(task) if prepare is not None else task
    findings = grader_contract_findings(prepared, profile)
    if findings:
        raise ValueError("\n".join(f"{finding.rule}: {finding.location}" for finding in findings))
    return prepared


def check_binary_judge_draft(task: TaskSpec, *, profile: QualityProfile) -> TaskSpec:
    """Canonicalize and check a binary judge before any candidate is graded."""
    return check_grader_draft(prepare_binary_judge_draft(task, profile), profile=profile)


def build_config(
    policy: Policy, arm: str, machines: ShellboxContext, *, engine: RolloutEngine | None = None
) -> TaskforgeConfig:
    settings = lowering_settings(policy)
    sampling = policy_sampling(policy)
    gate = partial(
        submit_gate,
        settings=settings,
        machines=machines,
        engine=engine,
        require_canonical_reply=policy.setting(REQUIRE_CANONICAL_REPLY, bool),
    )
    prepare_task = {
        QualityProfile.PROOF: prepare_proof_draft,
        QualityProfile.SHORT_ANSWER: prepare_short_answer_draft,
        QualityProfile.MULTICHALLENGE: partial(check_binary_judge_draft, profile=QualityProfile.MULTICHALLENGE),
        QualityProfile.FACTS_GROUNDING: partial(check_binary_judge_draft, profile=QualityProfile.FACTS_GROUNDING),
        QualityProfile.PHYSICS: check_physics_draft,
        QualityProfile.IFBENCH: partial(
            check_grader_draft, profile=QualityProfile.IFBENCH, prepare=prepare_ifbench_draft
        ),
        QualityProfile.MRCR: partial(check_grader_draft, profile=QualityProfile.MRCR),
        QualityProfile.LIVECODEBENCH: partial(check_grader_draft, profile=QualityProfile.LIVECODEBENCH),
        QualityProfile.LONGBENCH: partial(check_grader_draft, profile=QualityProfile.LONGBENCH),
        QualityProfile.RESEARCH_CHECKLIST: partial(
            check_grader_draft, profile=QualityProfile.RESEARCH_CHECKLIST, prepare=prepare_research_draft
        ),
        QualityProfile.WORKSPACE_STATE: check_workspace_draft,
    }.get(QualityProfile(policy.setting(QUALITY_PROFILE, str)))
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
    draft = SubmissionDraft(task_path, controls_path, gate, prepare_task)
    tools = {
        "author": standard_tools(
            draft=draft,
            policy=policy,
            machines=machines,
            settings=settings,
            engine=engine,
        )
    }
    if arm == "T":
        tools["author"] = {
            **tools["author"],
            "validate": ValidateTool(draft),
        }
    tools.update(
        {
            name: adversary_tools(
                task_path=task_path, policy=policy, machines=machines, settings=settings, engine=engine
            )
            for name in adversaries
        }
    )
    budget = Budget(
        policy.setting("budget.max_modify_rounds", int), policy.setting("budget.max_validation_retries", int)
    )
    band = BandRules(
        policy.setting("band.low", float),
        policy.setting("band.high", float),
        (
            frozenset({BandOutcome.IN_BAND, BandOutcome.TOO_EASY})
            if policy.setting("band.accept_too_easy", bool)
            else frozenset({BandOutcome.IN_BAND})
        ),
        use=DifficultyUse(policy.setting("band.use", str)),
    )
    if policy.setting("band.hardening_rounds", int) < 0:
        raise ValueError("band.hardening_rounds must be nonnegative")
    return TaskforgeConfig(
        policy,
        author,
        adversaries,
        tools,
        gate,
        default_review,
        band,
        budget,
        transitions(arm, budget, policy),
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


def model_admissions(policy: Policy) -> dict[str, ModelAdmission]:
    """Use one admission limit for every role served by the same model."""
    limits: dict[str, tuple[int, str]] = {}
    for role in ("author", "solver", "adversary", "judge"):
        model = policy.setting(f"{role}.model", str)
        slots = policy.setting(f"{role}.model_slots", int)
        metrics = policy.setting(f"{role}.metrics_url", str)
        if slots < 0 or (metrics and not slots):
            raise ValueError(f"{role} requires a positive model slot limit when using scheduler metrics")
        if model and slots:
            if limits.setdefault(model, (slots, metrics)) != (slots, metrics):
                raise ValueError(f"Roles for {model} disagree on model admission settings")
    return {model: ModelAdmission(slots, metrics) for model, (slots, metrics) in limits.items()}


def sandbox_deployment(policy: Policy) -> ShellboxConfig:
    """Use the selected sandbox provider for both pooled and fresh machines."""
    credential = policy.setting("sandbox.daytona_api_key_env", str)
    options: dict[str, object]
    if credential:
        primary = Backend.DAYTONA
        options = {"api_key_env": credential, "image_build": "declarative"}
    else:
        primary = Backend.IRIS
        options = {"scheduling_timeout": SANDBOX_SCHEDULING_TIMEOUT}
    return ShellboxConfig(
        order=(primary, Backend.SHELLSIM),
        options={
            primary: options,
            Backend.SHELLSIM: {"output": policy.setting("sandbox.output_budget_mb", int) * 1024 * 1024},
        },
    )


@asynccontextmanager
async def pooled_machines(
    policy: Policy, capacity: int, *, report_statistics: Callable[[MachinePoolStatistics], None] | None = None
) -> AsyncIterator[ShellboxContext]:
    """Share the selected sandbox pool across workpieces in a driver."""
    primary, shellsim = sandbox_deployment(policy).factories()
    pool = MachinePool(primary, capacity)
    try:
        async with AsyncExitStack() as owned:
            owned.push_async_callback(pool.close)
            yield await owned.enter_async_context(ShellboxContext((pool, shellsim)))
    finally:
        if report_statistics is not None:
            report_statistics(pool.statistics())


@asynccontextmanager
async def runtime(
    policy: Policy,
    arm: str,
    source: EndpointSource,
    parallel_api_key: str,
    *,
    admissions: Mapping[str, ModelAdmission] | None = None,
    shared_machines: ShellboxContext | None = None,
    workspace_root: str | None = None,
) -> AsyncIterator[tuple[TaskforgeConfig, Resources]]:
    policy = provider_policy(policy)
    admissions = model_admissions(policy) if admissions is None else admissions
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
    deployment = sandbox_deployment(policy)
    headers = {"x-api-key": parallel_api_key}
    hosted_judge = bool(policy.setting(HOSTED_JUDGE_URL, str))
    async with AsyncExitStack() as owned:
        clients: dict[str, CompletionBackend] = {}
        tokenize: PromptTokenizer | None = None
        roles = (
            ("author", "solver", "adversary", "judge")
            if policy.setting("judge.model", str)
            else ("author", "solver", "adversary")
        )
        for role in roles:
            model = policy.setting(f"{role}.model", str)
            provider = TypeAdapter(LLMProviderConfig).validate_python({**provider_fields, "model": model})
            role_source = replace(source, model=model) if isinstance(source, RelayEndpoint) else source
            if job := policy.setting(f"{role}.relay_job", str):
                if not isinstance(role_source, RelayEndpoint):
                    raise ValueError("Role relay jobs require a GLM relay endpoint")
                role_source = replace(role_source, job=job)
            if role == "judge":
                role_source = judge_endpoint(role_source, policy)
            logging.info("MODEL role=%s model=%s endpoint=%s", role, model, role_source.current().base_url)
            effort = EffortPlacement(policy.setting(f"{role}.reasoning_effort_placement", str))
            client = await owned.enter_async_context(
                GlmClient(role_source, provider, limit_output=role == "judge" and hosted_judge, effort=effort)
            )
            if role == "solver":
                tokenize = client.tokenize
            clients[role] = WaitingBackend(
                client,
                policy.setting("provider.unavailable_wait", float),
                provider.backoff_initial,
                provider.backoff_maximum,
                provider.backoff_factor,
                admission=admissions.get(model),
                read_metrics=client.metrics_text if model in admissions else None,
            )
        http = await owned.enter_async_context(
            httpx.AsyncClient(base_url="https://api.parallel.ai/v1/", headers=headers, timeout=60)
        )
        machines = (
            shared_machines if shared_machines is not None else await owned.enter_async_context(deployment.context())
        )
        fresh = await owned.enter_async_context(deployment.context()) if shared_machines is not None else None
        resources = build_resources(
            policy,
            clients,
            machines,
            ParallelWeb(http),
            tokenize=tokenize,
            fresh_machines=fresh,
            workspace_root=workspace_root,
        )
        assert resources.verifiers is not None
        owned.push_async_callback(resources.verifiers.shutdown)
        yield build_config(policy, arm, machines, engine=resources.verifiers.engine), resources
