# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run immutable evaluation corpora against a launcher-owned inference session."""

import json
import logging
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from evalrecords.policy_runs import reply_token_budget
from evalrecords.records import CuratedAgentRef, CuratedSettings, RunStatus, TaskMachineSettings
from fray.iris_backend import IrisJobHandle
from iris.client.client import JobFailedError, iris_ctx
from iris.cluster.types import Entrypoint, EnvironmentSpec, JobCategory, ResourceSpec
from iris.rpc import job_pb2
from openai import APIConnectionError, APITimeoutError, OpenAI
from rigging.secrets import SecretSpec
from rolloutengine.agents.mini_swe.agent import MiniSweModelFormat
from rolloutengine.agents.pi.agent import PiThinkingFormat
from rolloutengine.models import RolloutLimits
from shellbox.deployment import ShellboxConfig
from shellbox.machine import Backend, NetworkPolicy
from shellbox.requirements import MachineRuntimeSpec

from marin.evaluation.eval_env import DAYTONA_EVAL_API_KEY_ENV
from marin.evaluation.model_config import ModelConfig
from marin.evaluation.runner import (
    BACKEND_POLL_SECONDS,
    EvaluationError,
    EvaluationOutcome,
    InferenceBackendFinished,
    InferenceUnavailable,
    check_inference_backend,
    job_diagnostics,
)
from marin.evaluation.task_worker import (
    DEFAULT_MAX_ATTEMPTS,
    JUDGE_API_KEY,
    JUDGE_ENDPOINT,
    SOLVER_API_KEY,
    SOLVER_ENDPOINT,
    execution_config,
    run_worker,
    worker_container_profile,
    worker_setup_script,
)
from marin.inference.iris import RemoteInferenceSession
from marin.inference.types import InferenceBackendState
from marin.rollouts.evaluation import EvaluationRunConfig, ModelIdentity

RUN_CLEANUP_TIMEOUT = 60
VERIFIER_TIMEOUT = 600
CURATED_IMAGE_BACKENDS = (Backend.DAYTONA, Backend.DOCKER, Backend.LOCAL)


PI_THINKING_FORMAT = "thinking_format"
MINI_SWE_MODEL_FORMAT = "model_format"
TERMINUS_INTERLEAVED_THINKING = "interleaved_thinking"
AGENT_BOOLEANS = {"true": True, "false": False}
AGENT_EXTRA_BODY = "extra_body"


def run_max_tokens(context: int, settings: CuratedSettings, model: ModelConfig) -> int:
    """The run's reply budget under a served context window."""
    return reply_token_budget(
        context,
        settings_max_tokens=settings.max_tokens,
        model_max_gen_tokens=model.generation.max_gen_toks,
    )


def pi_thinking_format(model: ModelConfig) -> PiThinkingFormat | None:
    """How Pi switches this model's thinking, from the ``thinking_format`` agent argument."""
    value = model.agent.agent_kwargs.get(PI_THINKING_FORMAT)
    return None if value is None else PiThinkingFormat(value)


def mini_swe_model_format(model: ModelConfig) -> MiniSweModelFormat:
    """How mini-swe-agent formats this model's history, from the ``model_format`` agent argument, as in Harbor."""
    return MiniSweModelFormat(model.agent.agent_kwargs.get(MINI_SWE_MODEL_FORMAT, MiniSweModelFormat.OPENAI))


def terminus_interleaved_thinking(model: ModelConfig) -> bool:
    """Whether Terminus resends each reply's reasoning, from Harbor's ``interleaved_thinking`` agent argument."""
    value = model.agent.agent_kwargs.get(TERMINUS_INTERLEAVED_THINKING, "false").lower()
    if value not in AGENT_BOOLEANS:
        raise ValueError(f"{model.name}: agent argument {TERMINUS_INTERLEAVED_THINKING} must be true or false")
    return AGENT_BOOLEANS[value]


def evaluation_deployment(settings: TaskMachineSettings | None) -> ShellboxConfig:
    """Bind curated evaluation settings to Shellbox's deployment schema."""
    if settings is None:
        return ShellboxConfig(order=(Backend.LOCAL,))
    backend = Backend(settings.backend)
    if backend not in CURATED_IMAGE_BACKENDS:
        raise ValueError(f"The curated evaluation launcher does not configure the {backend} image backend")
    options = settings.model_dump(mode="json", include={"image_build"}, exclude_none=True)
    if backend is Backend.DAYTONA:
        options["api_key_env"] = DAYTONA_EVAL_API_KEY_ENV
    if backend is Backend.LOCAL:
        return ShellboxConfig(order=(backend,), options={backend: options})
    return ShellboxConfig(
        order=(backend, Backend.LOCAL),
        options={backend: options, Backend.LOCAL: {"image_mode": "host_only"}},
    )


MODELS_LIST_ATTEMPTS = 6
MODELS_LIST_REQUEST_TIMEOUT_SECONDS = 60.0
MODELS_LIST_BACKOFF_SECONDS = 15.0
MODELS_LIST_MAX_BACKOFF_SECONDS = 300.0


def served_model_entry(endpoint, model_id: str):
    """Read one served model entry, retrying transient endpoint timeouts with bounded backoff.

    A large model server can still be loading weights or temporarily busy when the curated
    launcher reads its model list during setup. The default OpenAI client retries a 10-minute
    request three times and then fails the whole benchmark; instead, bound each request and
    retry the lookup a fixed number of times with exponential backoff.
    """
    logger = logging.getLogger(__name__)
    last_error: APITimeoutError | APIConnectionError | None = None
    for attempt in range(MODELS_LIST_ATTEMPTS):
        try:
            with OpenAI(
                base_url=endpoint.base_url,
                api_key=endpoint.api_key or "local-endpoint",
                timeout=MODELS_LIST_REQUEST_TIMEOUT_SECONDS,
                max_retries=0,
            ) as client:
                return next(model for model in client.models.list().data if model.id == model_id)
        except (APITimeoutError, APIConnectionError) as error:
            last_error = error
            if attempt + 1 == MODELS_LIST_ATTEMPTS:
                break
            delay = min(MODELS_LIST_BACKOFF_SECONDS * 2**attempt, MODELS_LIST_MAX_BACKOFF_SECONDS)
            logger.warning(
                "Served model lookup for %s failed on attempt %d/%d (%s); retrying in %.0f s",
                model_id,
                attempt + 1,
                MODELS_LIST_ATTEMPTS,
                error,
                delay,
            )
            time.sleep(delay)
    assert last_error is not None
    raise last_error


def runtime_config(
    model: ModelConfig, settings: CuratedSettings, session: RemoteInferenceSession
) -> EvaluationRunConfig:
    """Read the running server's context limit before admitting any evaluation rows."""
    endpoint = session.model.endpoint
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    served = served_model_entry(endpoint, endpoint.model)
    context = (served.model_extra or {}).get("max_model_len")
    if not isinstance(context, int) or context < 2:
        raise ValueError(f"Server {endpoint.model} did not report a usable max_model_len")
    assert model.effective_tokenizer_revision is not None
    return EvaluationRunConfig(
        model=ModelIdentity(
            name=endpoint.model,
            revision=model.revision or model.identity or model.location,
            tokenizer=model.tokenizer or model.location,
            tokenizer_revision=model.effective_tokenizer_revision,
            context_window=context,
            serving={"max_model_len": str(context)},
            chat_template=model.serve.chat_template,
        ),
        max_tokens=run_max_tokens(context, settings, model),
        agent_timeout=settings.agent_timeout,
        generation_extra_body={key: json.loads(value) for key, value in model.generation.extra_gen_kwargs.items()},
        chat_template_kwargs=dict(model.generation.chat_template_kwargs),
        thinking_off_template_kwargs=dict(model.generation.thinking_off_template_kwargs),
        agent_extra_body=json.loads(model.agent.agent_kwargs.get(AGENT_EXTRA_BODY, "{}")),
        pi_thinking_format=pi_thinking_format(model),
        mini_swe_model_format=mini_swe_model_format(model),
        terminus_interleaved_thinking=terminus_interleaved_thinking(model),
        concurrency=settings.concurrency,
        source_limit=settings.source_limit,
        source_rows=settings.source_rows,
        seed=settings.seed,
        judge=settings.judge,
        task_evidence=settings.task_evidence,
        limits=RolloutLimits(
            max_turns=1,
            max_total_tokens=None,
            model_turn_timeout=model.evaluation_request_timeout,
            tool_turn_timeout=None,
            total_turn_timeout=model.evaluation_request_timeout,
            attempt_timeout=model.evaluation_request_timeout + VERIFIER_TIMEOUT,
            verifier_timeout=VERIFIER_TIMEOUT,
            cleanup_timeout=RUN_CLEANUP_TIMEOUT,
        ),
        deployment=evaluation_deployment(settings.task_machine),
        task_machine=(
            MachineRuntimeSpec(
                # Agent episodes replace the network policy and GPUs with each task's own.
                network=NetworkPolicy.DENY,
                cpus=settings.task_machine.cpus,
                memory_mb=settings.task_machine.memory_mb,
                storage_mb=settings.task_machine.storage_mb,
                gpus=0,
                startup_timeout=settings.task_machine.startup_timeout,
                cleanup_timeout=RUN_CLEANUP_TIMEOUT,
            )
            if settings.task_machine is not None
            else None
        ),
    )


@dataclass(frozen=True)
class DatasetEvaluator:
    """Execute raw attempts; summary computation belongs to Evaldash."""

    datasets: tuple[str, ...]
    model: ModelConfig
    settings: CuratedSettings
    judge_endpoint: str | None = None
    worker_secret_specs: Mapping[str, SecretSpec] | None = None
    """Secret specs resolved by the worker from inherited refs, or ``None`` when inline secrets are forwarded."""
    agent: CuratedAgentRef | None = None
    """The recorded agent plan, whose budgets assume the server runs ``serve.max_model_len``."""
    task_secrets: tuple[str, ...] = ()
    """Launch variables that task machines read through ``${NAME}``."""
    max_infra_failure_fraction: float = 0.0
    """Maximum fraction of attempted trials per benchmark allowed to remain in infra_error after final retry."""

    def __call__(
        self,
        session: RemoteInferenceSession,
        output_dir: str,
        env_vars: Mapping[str, str],
        *,
        backend_state: Callable[[], InferenceBackendState],
        judge: RemoteInferenceSession | None = None,
    ) -> EvaluationOutcome:
        endpoint = session.model.endpoint
        secrets = {SOLVER_ENDPOINT: endpoint.base_url, SOLVER_API_KEY: endpoint.api_key or "local-endpoint"}
        if self.settings.judge is not None:
            if judge is None:
                assert self.judge_endpoint is not None
                secrets[JUDGE_ENDPOINT] = self.judge_endpoint
                if self.worker_secret_specs is None:
                    secrets[JUDGE_API_KEY] = env_vars[JUDGE_API_KEY]
            else:
                secrets.update(
                    {
                        JUDGE_ENDPOINT: judge.model.endpoint.base_url,
                        JUDGE_API_KEY: judge.model.endpoint.api_key or "local-judge",
                    }
                )
        config = execution_config(
            runtime_config(self.model, self.settings, session).model_copy(update={"task_secrets": self.task_secrets})
        )
        if self.agent is not None and config.model.context_window != self.model.serve.max_model_len:
            raise ValueError(
                f"Server context {config.model.context_window} differs from the planned agent window "
                f"{self.model.serve.max_model_len}"
            )
        if self.worker_secret_specs is None:
            secrets.update({name: env_vars[name] for name in self.task_secrets})
            secrets.update({name: env_vars[name] for name in config.deployment.credentials()})
        job = iris_ctx().client.submit(
            entrypoint=Entrypoint.from_callable(
                run_worker,
                self.datasets,
                output_dir,
                config,
                self.settings.max_attempts or DEFAULT_MAX_ATTEMPTS,
                max_infra_failure_fraction=self.max_infra_failure_fraction,
                secret_specs=self.worker_secret_specs,
            ),
            name=f"curated-eval-{uuid.uuid4().hex[:8]}",
            resources=ResourceSpec(cpu=8, memory="12g", disk="64g"),
            environment=EnvironmentSpec(
                setup_scripts=(worker_setup_script(config),),
                secrets=secrets,
                env_vars={key: value for key, value in env_vars.items() if key not in secrets},
            ),
            egress_allow=config.deployment.egress(),
            container_profile=worker_container_profile(config.deployment),
            max_retries_failure=0,
            tags=job_pb2.JobTags(category=JobCategory.EVALUATION),
        )
        try:
            while True:
                check_inference_backend(backend_state())
                try:
                    job.wait(timeout=BACKEND_POLL_SECONDS)
                    break
                except TimeoutError:
                    continue
            check_inference_backend(backend_state())
        except (InferenceUnavailable, InferenceBackendFinished):
            job.cancel()
            job.wait(timeout=float("inf"), raise_on_failure=False)
            raise
        except JobFailedError as error:
            check_inference_backend(backend_state())
            jobs, tails = job_diagnostics((IrisJobHandle(job),), "eval")
            raise EvaluationError(
                f"Curated evaluation failed: {error}", status=RunStatus.FAILED, jobs=jobs, log_tails=tails
            ) from error
        return EvaluationOutcome(metrics={}, jobs={"eval": str(job.job_id)})
