# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run and score Marin evaluation policies locally against an OpenAI-compatible inference endpoint."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Collection, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit

import click
from evalrecords.records import CuratedSettings, EvaluationSelection, JudgeIdentity, ResolvedEvaluationSelection
from evalrecords.rollout_attempts import RUN_OBJECT
from evalrecords.rollout_results import benchmark_scores
from finestore.reader import ReadView
from fray.current_client import set_current_client
from fray.local_backend import LocalClient
from huggingface_hub import HfApi
from marin.evaluation.dataset_evaluator import (
    CURATED_IMAGE_BACKENDS,
    DEFAULT_LOCAL_API_KEY,
    PI_THINKING_FORMAT,
    TERMINUS_INTERLEAVED_THINKING,
    evaluation_run_config,
    probe_endpoint_models,
)
from marin.evaluation.eval_env import EVALUATION_REQUEST_TIMEOUT_SECONDS
from marin.evaluation.harbor.runner import canonical_served_name
from marin.evaluation.model_config import AgentConfig, ModelConfig, ServeConfig, prompt_format
from marin.evaluation.task_worker import DEFAULT_MAX_ATTEMPTS, execute_with_retries, execution_config
from marin.execution.step_runner import StepRunner
from marin.rollouts.evaluation import EvaluationInfrastructureError, EvaluationRunConfig, PromptTokenizeMode
from openai import APIConnectionError, APIStatusError, APITimeoutError
from rigging.filesystem.cluster_config import DataConfig, use_data_config
from rigging.secrets import SecretResolutionError, get_secret, resolve_secret_spec
from rolloutengine.agents.pi.agent import PiThinkingFormat
from shellbox.machine import Backend
from taskcompendium.identity import canonical_sha256
from verifyit.modes.grade_judge import JudgeConnection
from zephyr.context import ZephyrContext

from experiments.evaluation.cli import resolve_model_config
from experiments.evaluation.curated import (
    agent_ref_for,
    corpus_key,
    corpus_steps,
    pinned_model,
    resolve_selection,
    runs_agent,
    selected_sources,
    settings_for,
)
from experiments.evaluation.policy.plan import select_evaluations
from experiments.evaluation.policy.schema import ComplianceThresholds, Policy, validate_policy
from experiments.evaluation.policy.verify import (
    INFRA_ERROR_KEY,
    LENGTH_STOP_FRACTION_KEY,
    TIMEOUT_STOP_FRACTION_KEY,
    task_warnings,
)
from experiments.evaluation.policy.versions import POLICIES
from experiments.post_training.task_curation.campaign import CampaignRuntime
from experiments.post_training.task_curation.local import artifact_prefix
from experiments.post_training.task_curation.pipeline import UrlSource

logger = logging.getLogger(__name__)

_HEX_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_MIRROR_SCHEME = "mirror://"
_DEFAULT_LOCAL_JUDGE_API_KEY = "local-judge"
_ENDPOINT_PROBE_TIMEOUT = 30.0
_DEFAULT_CORPUS_WORKERS = 4
_SUMMARY_FILENAME = "summary.json"
_SCORE_COLUMNS = ("evaluation", "benchmark", "metric", "score", "scored", "len%", "tmo%", "infra", "warnings")


@dataclass(frozen=True)
class LocalEndpoint:
    """Resolved OpenAI-compatible inference endpoint for local policy runs."""

    base_url: str
    api_model: str
    api_key: str
    context_window: int


@dataclass(frozen=True)
class JudgeOverride:
    """Optional override for judged policy evaluations."""

    endpoint: str | None = None
    api_key_env: str | None = None
    model: str | None = None


@dataclass(frozen=True)
class LocalEvaluationPlan:
    """Resolved local plan for one policy evaluation."""

    selection: EvaluationSelection
    protocol: ResolvedEvaluationSelection
    settings: CuratedSettings
    run_config: EvaluationRunConfig
    judge_endpoint: str | None
    judge_auth: tuple[str, ...] | None
    """Ordered secret references for the judge credential, or ``None`` for an unauthenticated custom judge."""
    output_dir: Path
    max_infra_failure_fraction: float
    mirror_sources: tuple[str, ...]

    @property
    def name(self) -> str:
        return self.selection.name


@dataclass(frozen=True)
class LocalRunPlan:
    """Complete resolved plan for a local policy run."""

    policy: Policy
    model: ModelConfig
    endpoint: LocalEndpoint
    evaluations: tuple[LocalEvaluationPlan, ...]
    excluded: Mapping[str, str]
    cache_dir: Path
    output_dir: Path
    tokenize_mode: PromptTokenizeMode


@dataclass(frozen=True)
class LocalPreflight:
    """Validated runtime connections and resolved task-secret values for a local run."""

    judges: Mapping[str, JudgeConnection | None]
    task_secrets: Mapping[str, Mapping[str, str]]


@dataclass(frozen=True)
class LocalScoreRow:
    """Scored metrics, coverage, and compliance warnings for one local evaluation output."""

    evaluation: str
    benchmark: str
    primary_metric: str
    score: float | None
    n_scored: int
    n_attempted: int
    n_benchmark: int | None
    n_undecided: int
    infra_errors: int
    length_stop_fraction: float | None
    timeout_stop_fraction: float | None
    warnings: tuple[str, ...]
    metrics: Mapping[str, float]


@dataclass(frozen=True)
class LocalRunResult:
    """Scored outputs and per-evaluation failure messages from one local run invocation."""

    rows: tuple[LocalScoreRow, ...]
    failures: Mapping[str, str]


def redacted_endpoint(url: str) -> str:
    """Return ``scheme://host[:port]`` so credential-bearing paths or queries are never echoed or persisted."""
    parts = urlsplit(url.strip())
    if not parts.scheme or not parts.hostname:
        return "<invalid-url>"
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    port = f":{parts.port}" if parts.port is not None else ""
    return f"{parts.scheme}://{host}{port}"


def _url_origin(url: str | None) -> tuple[str, str, int | None] | None:
    if not url:
        return None
    parts = urlsplit(url.strip())
    if not parts.scheme or not parts.hostname:
        return None
    return (parts.scheme.lower(), parts.hostname.lower(), parts.port)


def _pin_tokenizer_revision(tokenizer: str, revision: str | None, *, model_identity: str | None = None) -> str:
    if Path(tokenizer).is_dir():
        return revision or canonical_sha256({"tokenizer": str(Path(tokenizer).resolve())})
    if "://" in tokenizer:
        return revision or canonical_sha256({"tokenizer": tokenizer, "model_identity": model_identity})
    if revision is not None and _HEX_SHA_RE.fullmatch(revision) is not None:
        return revision
    return HfApi().model_info(tokenizer, revision=revision).sha


def prepare_local_model(model: ModelConfig) -> ModelConfig:
    """Pin the model's tokenizer and Hub revisions when they are not already immutable."""
    tokenizer = model.tokenizer or model.location
    tokenizer_pinned = (
        Path(tokenizer).is_dir()
        or "://" in tokenizer
        or (
            model.effective_tokenizer_revision is not None
            and _HEX_SHA_RE.fullmatch(model.effective_tokenizer_revision) is not None
        )
    )
    location_pinned = (
        "://" in model.location
        or Path(model.location).is_dir()
        or (model.revision is not None and _HEX_SHA_RE.fullmatch(model.revision) is not None)
    )
    if not tokenizer_pinned or not location_pinned:
        return pinned_model(model)
    tokenizer_revision = _pin_tokenizer_revision(
        tokenizer, model.effective_tokenizer_revision, model_identity=model.identity
    )
    return replace(model, tokenizer=tokenizer, tokenizer_revision=tokenizer_revision)


def build_ad_hoc_model(
    *,
    tokenizer: str,
    api_model: str,
    tokenizer_revision: str | None = None,
    context_window: int | None = None,
    thinking_format: str | None = None,
    interleaved_thinking: bool = False,
    request_timeout: float | None = None,
    concurrency: int | None = None,
) -> ModelConfig:
    """Build a :class:`ModelConfig` with pinned tokenizer identity for an arbitrary external model."""
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", api_model).strip("-") or "local-model"
    agent_kwargs: dict[str, str] = {}
    if thinking_format is not None:
        agent_kwargs[PI_THINKING_FORMAT] = PiThinkingFormat(thinking_format).value
    if interleaved_thinking:
        agent_kwargs[TERMINUS_INTERLEAVED_THINKING] = "true"
    pinned_tokenizer_revision = _pin_tokenizer_revision(tokenizer, tokenizer_revision)
    return ModelConfig(
        name=safe_name,
        location=api_model,
        revision=None,
        tokenizer=tokenizer,
        tokenizer_revision=pinned_tokenizer_revision,
        apply_chat_template=True,
        serve=ServeConfig(max_model_len=context_window),
        agent=AgentConfig(agent_kwargs=agent_kwargs),
        evaluation_num_concurrent=concurrency,
        evaluation_request_timeout=(
            request_timeout if request_timeout is not None else EVALUATION_REQUEST_TIMEOUT_SECONDS
        ),
    )


def resolve_endpoint(
    *,
    base_url: str,
    api_key: str,
    model: ModelConfig,
    api_model: str | None,
    context_window: int | None,
    probe: bool,
) -> LocalEndpoint:
    """Resolve the served model ID and context window from CLI options, ``/v1/models``, and model config."""
    normalized_url = base_url.strip().rstrip("/")
    if not normalized_url:
        raise ValueError("endpoint URL must not be empty")
    safe_url = redacted_endpoint(normalized_url)
    probed: tuple[tuple[str, int | None], ...] = ()
    if probe:
        try:
            probed = probe_endpoint_models(normalized_url, api_key, timeout=_ENDPOINT_PROBE_TIMEOUT)
        except (APIConnectionError, APIStatusError, APITimeoutError) as error:
            if api_model is None or (context_window is None and model.serve.max_model_len is None):
                raise ValueError(
                    f"Could not query {safe_url}/models ({error}); pass --api-model and --context-window "
                    "explicitly or verify the endpoint is reachable"
                ) from error
            logger.warning("Could not query %s/models (%s); continuing with explicit settings", safe_url, error)

    by_id = dict(probed)
    resolved_model = api_model
    if resolved_model is None:
        candidates = [canonical_served_name(model.name)]
        if "://" not in model.location and not Path(model.location).is_dir():
            candidates.append(model.location)
        matched = next((candidate for candidate in candidates if candidate in by_id), None)
        if matched is not None:
            resolved_model = matched
        elif len(probed) == 1:
            resolved_model = probed[0][0]
        elif not probe:
            resolved_model = canonical_served_name(model.name)
        else:
            served_ids = [model_id for model_id, _ in probed]
            raise ValueError(
                f"Could not match {model.name!r} to a served model on {safe_url} (available: {served_ids}); "
                "pass --api-model explicitly"
            )

    probed_window = by_id.get(resolved_model)
    if context_window is not None and probed_window is not None and context_window != probed_window:
        raise ValueError(
            f"Explicit --context-window {context_window} differs from server-reported max_model_len "
            f"{probed_window} for {resolved_model!r} on {safe_url}"
        )

    resolved_window = context_window
    if resolved_window is None:
        if probed_window is not None:
            resolved_window = probed_window
        elif model.serve.max_model_len is not None:
            resolved_window = model.serve.max_model_len
            if probe:
                logger.info(
                    "Endpoint %s did not report max_model_len for %s; using model config max_model_len=%d",
                    safe_url,
                    resolved_model,
                    resolved_window,
                )
        else:
            raise ValueError(
                f"Endpoint {safe_url} did not report max_model_len for {resolved_model!r}; "
                "pass --context-window explicitly"
            )
    if resolved_window < 2:
        raise ValueError(f"context_window must be at least 2, got {resolved_window}")
    return LocalEndpoint(
        base_url=normalized_url,
        api_model=resolved_model,
        api_key=api_key,
        context_window=resolved_window,
    )


def _mirror_urls(protocol: ResolvedEvaluationSelection) -> tuple[str, ...]:
    urls: list[str] = []
    for source in selected_sources(protocol):
        dataset = source.config
        if dataset is None:
            continue
        for recipe_source in (dataset.recipe.source, *dataset.recipe.inputs.values()):
            if isinstance(recipe_source, UrlSource) and recipe_source.url.startswith(_MIRROR_SCHEME):
                urls.append(recipe_source.url)
    return tuple(dict.fromkeys(urls))


def _override_judge_selection(
    selection: EvaluationSelection, judge_override: JudgeOverride
) -> tuple[EvaluationSelection, tuple[str, ...] | None]:
    """Apply judge overrides and return ``(updated_selection, judge_auth)``.

    Credentials from the policy selection are inherited only when the judge endpoint origin is unchanged;
    switching to a different origin requires ``judge_override.api_key_env`` or uses an unauthenticated client.
    """
    if selection.run.judge is None:
        return selection, None
    judge = selection.run.judge
    endpoint = judge_override.endpoint or selection.run.judge_endpoint
    origin_changed = judge_override.endpoint is not None and _url_origin(judge_override.endpoint) != _url_origin(
        selection.run.judge_endpoint
    )
    if judge_override.model is not None:
        judge = JudgeIdentity(
            deployment="custom",
            models={judge_override.model: f"custom:{judge_override.model}"},
            default_model=judge_override.model,
        )
    elif origin_changed:
        cleaned_extra = {key: value for key, value in judge.extra_body.items() if key != "provider"}
        judge = judge.model_copy(update={"deployment": "custom", "extra_body": cleaned_extra})

    if judge_override.api_key_env:
        judge_auth: tuple[str, ...] | None = (f"secret:{judge_override.api_key_env}",)
    elif origin_changed:
        judge_auth = None
    else:
        judge_auth = selection.run.judge_api_key

    # settings_for validates judge_api_key only as secret references; keep a non-empty placeholder in
    # selection.run.judge_api_key only when the policy already had one, while judge_auth owns actual auth.
    run = selection.run.model_copy(
        update={
            "judge": judge,
            "judge_endpoint": endpoint,
            "judge_api_key": judge_auth if judge_auth is not None else selection.run.judge_api_key,
        }
    )
    return selection.model_copy(update={"run": run}), judge_auth


def plan_local_run(
    policy: Policy,
    model: ModelConfig,
    endpoint: LocalEndpoint,
    *,
    output_dir: Path,
    cache_dir: Path,
    evaluations: Collection[str] | None = None,
    exclude: Collection[str] = (),
    limit: int | None = None,
    seed: int | None = None,
    task_machine_backend: Backend = Backend.DOCKER,
    judge_override: JudgeOverride | None = None,
    tokenize_mode: PromptTokenizeMode = PromptTokenizeMode.SERVER,
) -> LocalRunPlan:
    """Resolve policy selections, compatibility, settings, and worker configs for local execution."""
    validate_policy(policy)
    effective_model = replace(model, serve=replace(model.serve, max_model_len=endpoint.context_window))
    selected = select_evaluations(policy, effective_model, baseline=False, names=evaluations)
    excluded = dict(selected.excluded)
    exclude_set = set(exclude)
    if unknown_exclude := sorted(exclude_set - {evaluation.name for evaluation in policy.evaluations}):
        raise ValueError(f"{policy.version} has no evaluations to exclude: {unknown_exclude}")

    model_format = prompt_format(effective_model)
    plans: list[LocalEvaluationPlan] = []
    for raw_selection in selected.evaluations:
        if raw_selection.name in exclude_set:
            excluded[raw_selection.name] = "excluded via --exclude"
            continue
        if judge_override is not None:
            selection, judge_auth = _override_judge_selection(raw_selection, judge_override)
        else:
            selection = raw_selection
            judge_auth = selection.run.judge_api_key if selection.run.judge is not None else None
        protocol = resolve_selection(selection, model_format)
        settings = settings_for(
            selection,
            protocol,
            effective_model,
            limit=limit,
            seed=seed,
            default_seed=None,
            task_machine_backend=task_machine_backend,
            task_evidence=None,
        )
        if runs_agent(protocol):
            # Validate agent token budgets against the served context window before starting work.
            agent_ref_for(protocol, effective_model, settings)
        run_config = execution_config(
            evaluation_run_config(
                effective_model,
                settings,
                api_model=endpoint.api_model,
                context_window=endpoint.context_window,
                tokenize_mode=tokenize_mode,
            ).model_copy(update={"task_secrets": tuple(selection.run.task_secrets)})
        )
        plans.append(
            LocalEvaluationPlan(
                selection=selection,
                protocol=protocol,
                settings=settings,
                run_config=run_config,
                judge_endpoint=selection.run.judge_endpoint if settings.judge is not None else None,
                judge_auth=judge_auth if settings.judge is not None else None,
                output_dir=output_dir / selection.name,
                max_infra_failure_fraction=policy.thresholds.max_infra_failure_fraction(agent=runs_agent(protocol)),
                mirror_sources=_mirror_urls(protocol),
            )
        )
    return LocalRunPlan(
        policy=policy,
        model=effective_model,
        endpoint=endpoint,
        evaluations=tuple(plans),
        excluded=excluded,
        cache_dir=cache_dir,
        output_dir=output_dir,
        tokenize_mode=tokenize_mode,
    )


def _resolve_judge_connection(item: LocalEvaluationPlan) -> tuple[JudgeConnection | None, str | None]:
    if item.settings.judge is None:
        return None, None
    if not item.judge_endpoint:
        return None, f"{item.name}: judge requires a judge endpoint"
    if item.judge_auth is None:
        return JudgeConnection(item.judge_endpoint, _DEFAULT_LOCAL_JUDGE_API_KEY), None
    try:
        resolved = resolve_secret_spec(item.judge_auth)
    except (KeyError, ValueError, SecretResolutionError) as error:
        return None, f"{item.name}: judge credential unavailable ({error})"
    return JudgeConnection(item.judge_endpoint, resolved.value), None


def preflight_local_run(plan: LocalRunPlan) -> LocalPreflight:
    """Validate mirrors, backend credentials, and secrets, returning resolved judge and task-secret values."""
    problems: list[str] = []
    judges: dict[str, JudgeConnection | None] = {}
    task_secrets: dict[str, dict[str, str]] = {}

    for item in plan.evaluations:
        for url in item.mirror_sources:
            expected = plan.cache_dir / url.removeprefix(_MIRROR_SCHEME)
            if not expected.is_file():
                problems.append(
                    f"{item.name}: requires internal mirror source {url!r} (stage at {expected} or pass "
                    f"--exclude {item.name})"
                )

        judge, judge_error = _resolve_judge_connection(item)
        judges[item.name] = judge
        if judge_error is not None:
            problems.append(judge_error)

        for secret_name in item.run_config.deployment.credentials():
            if not get_secret(secret_name):
                problems.append(f"{item.name}: task machine backend requires environment variable {secret_name}")

        resolved_task_secrets: dict[str, str] = {}
        for secret_name, spec in item.selection.run.task_secrets.items():
            try:
                resolved_task_secrets[secret_name] = resolve_secret_spec(spec).value
            except (KeyError, ValueError, SecretResolutionError) as error:
                problems.append(f"{item.name}: task secret {secret_name} unavailable ({error})")
        task_secrets[item.name] = resolved_task_secrets

    if problems:
        raise ValueError("Pre-flight checks failed:\n  - " + "\n  - ".join(problems))
    return LocalPreflight(judges=judges, task_secrets=task_secrets)


@contextmanager
def _local_storage_prefix(cache_dir: Path) -> Iterator[Path]:
    resolved = cache_dir.resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    with artifact_prefix(str(resolved)), use_data_config(DataConfig(region_buckets={}, root=str(resolved))):
        yield resolved


def materialize_corpora(
    evaluations: tuple[LocalEvaluationPlan, ...],
    cache_dir: Path,
    *,
    corpus_workers: int = _DEFAULT_CORPUS_WORKERS,
) -> dict[str, tuple[str, ...]]:
    """Materialize all selected evaluation corpora locally under ``cache_dir``."""
    with _local_storage_prefix(cache_dir) as root:
        runtime = CampaignRuntime()
        steps_by_key = {}
        dataset_paths: dict[str, tuple[str, ...]] = {}
        for item in evaluations:
            steps = corpus_steps(item.protocol, runtime)
            lowered = tuple(step.lower() for step in steps)
            dataset_paths[item.name] = tuple(spec.output_path for spec in lowered)
            for step, spec in zip(steps, lowered, strict=True):
                steps_by_key[corpus_key(step)] = spec

        if steps_by_key:
            client = LocalClient()
            try:
                with ExitStack() as stack:
                    stack.enter_context(set_current_client(client))
                    context = stack.enter_context(
                        ZephyrContext(
                            client=client,
                            max_workers=corpus_workers,
                            chunk_storage_prefix=str(root / "chunks"),
                            max_concurrent_pipelines=1,
                            name="local-eval-corpora",
                        )
                    )
                    stack.enter_context(runtime.activate(context))
                    StepRunner().run(list(steps_by_key.values()), max_concurrent=1)
            finally:
                client.shutdown()
        return dataset_paths


def score_evaluation_dir(
    evaluation_name: str,
    output_dir: Path,
    thresholds: ComplianceThresholds,
) -> tuple[LocalScoreRow, ...]:
    """Compute policy metrics, coverage, and warning flags from one local FineStore directory."""
    reader = ReadView(str(output_dir))
    raw_run = reader.read_blob(RUN_OBJECT)
    if raw_run is None:
        raise ValueError(f"{output_dir}: archive has no FineStore run descriptor")
    run_descriptor = json.loads(raw_run)
    full_run = run_descriptor.get("config", {}).get("source_limit") is None
    scored = benchmark_scores(reader)
    rows: list[LocalScoreRow] = []
    for benchmark_name, result in sorted(scored.items()):
        primary = result.protocol.primary_metric
        coverage = result.coverage
        warnings = list(task_warnings(benchmark_name, result.metrics, coverage, thresholds))
        if coverage.n_attempted == 0:
            warnings.append(f"{benchmark_name}: selection admitted no trials")
        if unfinished := coverage.errors.get("unfinished", 0):
            warnings.append(f"{benchmark_name}: {unfinished} selected trials never finished")
        if full_run and coverage.n_undecided > 0:
            warnings.append(f"{benchmark_name}: selection left {coverage.n_undecided} items undecided")
        rows.append(
            LocalScoreRow(
                evaluation=evaluation_name,
                benchmark=benchmark_name,
                primary_metric=primary,
                score=result.metrics.get(primary),
                n_scored=coverage.n_scored,
                n_attempted=coverage.n_attempted or 0,
                n_benchmark=coverage.n_benchmark,
                n_undecided=coverage.n_undecided,
                infra_errors=coverage.errors.get(INFRA_ERROR_KEY, 0),
                length_stop_fraction=result.metrics.get(LENGTH_STOP_FRACTION_KEY),
                timeout_stop_fraction=result.metrics.get(TIMEOUT_STOP_FRACTION_KEY),
                warnings=tuple(warnings),
                metrics=dict(result.metrics),
            )
        )
    return tuple(rows)


def score_output_root(output_dir: Path, policy: Policy) -> LocalRunResult:
    """Discover and score every policy evaluation subdirectory under ``output_dir``."""
    policy_names = [evaluation.name for evaluation in policy.evaluations]
    rows: list[LocalScoreRow] = []
    failures: dict[str, str] = {}
    for name in policy_names:
        subdir = output_dir / name
        if not subdir.is_dir():
            continue
        try:
            rows.extend(score_evaluation_dir(name, subdir, policy.thresholds))
        except (FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as error:
            failures[name] = str(error)
    return LocalRunResult(rows=tuple(rows), failures=failures)


def write_summary(plan: LocalRunPlan, result: LocalRunResult) -> Path:
    """Write machine-readable local evaluation summary JSON for the current invocation."""
    plan.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = plan.output_dir / _SUMMARY_FILENAME
    payload = {
        "policy": plan.policy.version,
        "model": plan.model.name,
        "api_model": plan.endpoint.api_model,
        "endpoint": redacted_endpoint(plan.endpoint.base_url),
        "context_window": plan.endpoint.context_window,
        "tokenize_mode": plan.tokenize_mode.value,
        "excluded": dict(plan.excluded),
        "failures": dict(result.failures),
        "results": [
            {
                "evaluation": row.evaluation,
                "benchmark": row.benchmark,
                "primary_metric": row.primary_metric,
                "score": row.score,
                "n_scored": row.n_scored,
                "n_attempted": row.n_attempted,
                "n_benchmark": row.n_benchmark,
                "n_undecided": row.n_undecided,
                "infra_errors": row.infra_errors,
                "warnings": list(row.warnings),
                "metrics": dict(row.metrics),
            }
            for row in result.rows
        ],
    }
    summary_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary_path


def execute_local_run(
    plan: LocalRunPlan,
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    corpus_workers: int = _DEFAULT_CORPUS_WORKERS,
) -> LocalRunResult:
    """Materialize corpora and run all planned evaluations locally, retaining completed results on infra failure."""
    preflight = preflight_local_run(plan)
    if not plan.evaluations:
        empty = LocalRunResult(rows=(), failures={})
        write_summary(plan, empty)
        return empty

    resolved_datasets = materialize_corpora(plan.evaluations, plan.cache_dir, corpus_workers=corpus_workers)
    rows: list[LocalScoreRow] = []
    failures: dict[str, str] = {}
    with _local_storage_prefix(plan.cache_dir):
        for item in plan.evaluations:
            item.output_dir.mkdir(parents=True, exist_ok=True)
            try:
                execute_with_retries(
                    resolved_datasets[item.name],
                    str(item.output_dir),
                    item.run_config,
                    plan.endpoint.base_url,
                    plan.endpoint.api_key,
                    preflight.judges[item.name],
                    max_attempts=max_attempts,
                    max_infra_failure_fraction=item.max_infra_failure_fraction,
                    task_secret_values=preflight.task_secrets[item.name],
                )
            except EvaluationInfrastructureError as error:
                logger.error("Evaluation %s ended with residual infrastructure failures: %s", item.name, error)
                failures[item.name] = str(error)
                if ReadView(str(item.output_dir)).read_blob(RUN_OBJECT) is not None:
                    rows.extend(score_evaluation_dir(item.name, item.output_dir, plan.policy.thresholds))
            else:
                rows.extend(score_evaluation_dir(item.name, item.output_dir, plan.policy.thresholds))
            write_summary(plan, LocalRunResult(rows=tuple(rows), failures=dict(failures)))
    return LocalRunResult(rows=tuple(rows), failures=failures)


def format_scores_table(result: LocalRunResult) -> str:
    """Render scored local evaluation results and any failures as an aligned table."""
    lines: list[str] = []
    if result.rows:

        def _pct(value: float | None) -> str:
            return "-" if value is None else f"{value * 100:.1f}%"

        formatted = [
            (
                row.evaluation,
                row.benchmark,
                row.primary_metric,
                "-" if row.score is None else f"{row.score:.4f}",
                f"{row.n_scored}/{row.n_attempted}",
                _pct(row.length_stop_fraction),
                _pct(row.timeout_stop_fraction),
                str(row.infra_errors),
                "; ".join(row.warnings) if row.warnings else "-",
            )
            for row in result.rows
        ]
        cells = [_SCORE_COLUMNS, *formatted]
        widths = [max(len(line[index]) for line in cells) for index in range(len(_SCORE_COLUMNS))]
        lines.extend(
            "  ".join(value.ljust(width) for value, width in zip(line, widths, strict=True)).rstrip() for line in cells
        )
    elif not result.failures:
        lines.append("No scored evaluations found.")

    if result.failures:
        if lines:
            lines.append("")
        lines.append("Failed evaluations:")
        for name, message in sorted(result.failures.items()):
            lines.append(f"  {name}: {message}")
    return "\n".join(lines)


def _print_plan(plan: LocalRunPlan) -> None:
    click.echo(
        f"policy {plan.policy.version}  model={plan.model.name}  api_model={plan.endpoint.api_model}  "
        f"endpoint={redacted_endpoint(plan.endpoint.base_url)}"
    )
    click.echo(
        f"  context_window={plan.endpoint.context_window}  tokenizer={plan.model.tokenizer}@"
        f"{plan.model.effective_tokenizer_revision}  tokenize={plan.tokenize_mode.value}"
    )
    click.echo(f"  output={plan.output_dir}  cache={plan.cache_dir}")
    for name, reason in sorted(plan.excluded.items()):
        click.echo(f"  excluded {name}: {reason}")
    for item in plan.evaluations:
        sandbox = item.settings.task_machine.backend if item.settings.task_machine is not None else "local"
        judge = (
            f"{item.settings.judge.default_model}@{redacted_endpoint(item.judge_endpoint)}"
            if item.settings.judge is not None and item.judge_endpoint is not None
            else "-"
        )
        mirror_note = f"  WARNING: mirror source {item.mirror_sources[0]}" if item.mirror_sources else ""
        click.echo(
            f"  {item.name:<24} limit={item.settings.source_limit}  max_tokens={item.run_config.max_tokens}  "
            f"concurrency={item.settings.concurrency}  sandbox={sandbox}  judge={judge}{mirror_note}"
        )


def _parse_csv(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    return tuple(name.strip() for name in value.split(",") if name.strip())


def _resolve_solver_api_key(api_key_env: str | None, *, dry_run: bool) -> str:
    if api_key_env is None:
        return DEFAULT_LOCAL_API_KEY
    secret_value = get_secret(api_key_env)
    if not secret_value and not dry_run:
        raise click.ClickException(f"Environment variable {api_key_env} is not set")
    return secret_value or DEFAULT_LOCAL_API_KEY


def _resolve_target_model(
    *,
    model_key: str | None,
    model_config: Path | None,
    tokenizer: str | None,
    tokenizer_revision: str | None,
    api_model: str | None,
    context_window: int | None,
    thinking_format: str | None,
    interleaved_thinking: bool,
    request_timeout: float | None,
    concurrency: int | None,
) -> ModelConfig:
    if (model_key is not None) + (model_config is not None) + (tokenizer is not None) != 1:
        raise click.UsageError("Specify exactly one of --model, --model-config, or --tokenizer")
    if tokenizer is None:
        ad_hoc_only = [
            flag
            for flag, present in (
                ("--tokenizer-revision", tokenizer_revision is not None),
                ("--thinking-format", thinking_format is not None),
                ("--interleaved-thinking", interleaved_thinking),
            )
            if present
        ]
        if ad_hoc_only:
            raise click.UsageError(f"{', '.join(ad_hoc_only)} can only be used with --tokenizer")
        model = prepare_local_model(resolve_model_config(model_key, model_config))
        if request_timeout is not None:
            model = replace(model, evaluation_request_timeout=request_timeout)
        if concurrency is not None:
            model = replace(model, evaluation_num_concurrent=concurrency)
        return model

    if api_model is None:
        raise click.UsageError("--tokenizer requires --api-model")
    return build_ad_hoc_model(
        tokenizer=tokenizer,
        api_model=api_model,
        tokenizer_revision=tokenizer_revision,
        context_window=context_window,
        thinking_format=thinking_format,
        interleaved_thinking=interleaved_thinking,
        request_timeout=request_timeout,
        concurrency=concurrency,
    )


@click.group()
def cli() -> None:
    """Run and score Marin evaluation policies locally against an external endpoint."""


@cli.command("run")
@click.option("--policy", "version", required=True, type=click.Choice(sorted(POLICIES)), help="Eval policy version.")
@click.option(
    "--model", "model_key", default=None, help="Model catalog key (mutually exclusive with --model-config/--tokenizer)."
)
@click.option(
    "--model-config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Model catalog YAML/JSON file.",
)
@click.option(
    "--tokenizer",
    default=None,
    help="Hugging Face tokenizer repo or local directory, for evaluating an arbitrary model without a catalog YAML.",
)
@click.option("--tokenizer-revision", default=None, help="Optional tokenizer revision (only with --tokenizer).")
@click.option("--endpoint", default=None, help="OpenAI-compatible base URL, e.g. http://localhost:8000/v1.")
@click.option(
    "--endpoint-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Read the endpoint base URL (including any scoped credential) from a file.",
)
@click.option("--api-model", default=None, help="Served model ID to send in API requests.")
@click.option(
    "--api-key-env",
    default=None,
    help="Environment variable holding the solver API key (optional for unauthenticated local servers).",
)
@click.option(
    "--context-window",
    type=click.IntRange(min=2),
    default=None,
    help="Served context window. Auto-probed from /v1/models max_model_len if omitted.",
)
@click.option(
    "--evaluations",
    "evaluations_csv",
    default=None,
    help="Comma-separated subset of policy evaluations to run.",
)
@click.option(
    "--exclude",
    "exclude_csv",
    default=None,
    help="Comma-separated policy evaluations to skip (e.g. pdbthink).",
)
@click.option("--limit", type=click.IntRange(min=1), default=None, help="Smoke-test item limit per evaluation.")
@click.option("--seed", type=int, default=None, help="Optional run seed override.")
@click.option(
    "--task-machine-backend",
    type=click.Choice([backend.value for backend in CURATED_IMAGE_BACKENDS]),
    default=Backend.DOCKER.value,
    show_default=True,
    help="Sandbox backend for agent task machines.",
)
@click.option(
    "--tokenize",
    "tokenize_mode",
    type=click.Choice([mode.value for mode in PromptTokenizeMode]),
    default=PromptTokenizeMode.SERVER.value,
    show_default=True,
    help="How Pi and mini-swe-agent count prompt tokens: server (/tokenize) or local (HF tokenizer).",
)
@click.option("--judge-endpoint", default=None, help="Override OpenAI-compatible judge base URL for judged benchmarks.")
@click.option("--judge-api-key-env", default=None, help="Environment variable holding the judge API key.")
@click.option(
    "--judge-model",
    default=None,
    help="Override judge model ID (scores on judged benchmarks will not be directly comparable to policy baselines).",
)
@click.option(
    "--thinking-format",
    type=click.Choice([fmt.value for fmt in PiThinkingFormat]),
    default=None,
    help="Pi agent thinking format (only with --tokenizer).",
)
@click.option(
    "--interleaved-thinking/--no-interleaved-thinking",
    default=False,
    help="Resend reasoning in Terminus history (only with --tokenizer).",
)
@click.option("--request-timeout", type=float, default=None, help="Override per-request timeout in seconds.")
@click.option("--concurrency", type=click.IntRange(min=1), default=None, help="Cap concurrent requests per evaluation.")
@click.option(
    "--max-attempts",
    type=click.IntRange(min=1),
    default=DEFAULT_MAX_ATTEMPTS,
    show_default=True,
    help="Maximum infrastructure-retry passes per evaluation.",
)
@click.option(
    "--corpus-workers",
    type=click.IntRange(min=1),
    default=_DEFAULT_CORPUS_WORKERS,
    show_default=True,
    help="Local Zephyr worker count for corpus preparation.",
)
@click.option(
    "--output-dir",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Local directory for per-evaluation FineStore outputs and summary.json.",
)
@click.option(
    "--cache-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Local MARIN_PREFIX cache for downloaded sources, grader locks, and corpora (default: <output-dir>/.cache).",
)
@click.option("--dry-run", is_flag=True, help="Print the resolved plan without probing the endpoint or running.")
def run_command(
    version: str,
    model_key: str | None,
    model_config: Path | None,
    tokenizer: str | None,
    tokenizer_revision: str | None,
    endpoint: str | None,
    endpoint_file: Path | None,
    api_model: str | None,
    api_key_env: str | None,
    context_window: int | None,
    evaluations_csv: str | None,
    exclude_csv: str | None,
    limit: int | None,
    seed: int | None,
    task_machine_backend: str,
    tokenize_mode: str,
    judge_endpoint: str | None,
    judge_api_key_env: str | None,
    judge_model: str | None,
    thinking_format: str | None,
    interleaved_thinking: bool,
    request_timeout: float | None,
    concurrency: int | None,
    max_attempts: int,
    corpus_workers: int,
    output_dir: Path,
    cache_dir: Path | None,
    dry_run: bool,
) -> None:
    """Materialize policy corpora locally, evaluate against an external endpoint, and print scores."""
    logging.basicConfig(level=logging.INFO)
    if (endpoint is None) == (endpoint_file is None):
        raise click.UsageError("Specify exactly one of --endpoint or --endpoint-file")
    base_url = endpoint_file.read_text(encoding="utf-8").strip() if endpoint_file is not None else (endpoint or "")
    api_key = _resolve_solver_api_key(api_key_env, dry_run=dry_run)
    policy = POLICIES[version]

    try:
        prepared_model = _resolve_target_model(
            model_key=model_key,
            model_config=model_config,
            tokenizer=tokenizer,
            tokenizer_revision=tokenizer_revision,
            api_model=api_model,
            context_window=context_window,
            thinking_format=thinking_format,
            interleaved_thinking=interleaved_thinking,
            request_timeout=request_timeout,
            concurrency=concurrency,
        )
        resolved_endpoint = resolve_endpoint(
            base_url=base_url,
            api_key=api_key,
            model=prepared_model,
            api_model=api_model,
            context_window=context_window,
            probe=not dry_run,
        )
        judge_override = (
            JudgeOverride(endpoint=judge_endpoint, api_key_env=judge_api_key_env, model=judge_model)
            if any((judge_endpoint, judge_api_key_env, judge_model))
            else None
        )
        if judge_override is not None and (judge_override.model is not None or judge_override.endpoint is not None):
            logger.warning(
                "Using custom judge override; scores on judged benchmarks are not directly comparable to %s baselines",
                policy.version,
            )
        resolved_output = output_dir.resolve()
        resolved_cache = (cache_dir if cache_dir is not None else resolved_output / ".cache").resolve()
        plan = plan_local_run(
            policy,
            prepared_model,
            resolved_endpoint,
            output_dir=resolved_output,
            cache_dir=resolved_cache,
            evaluations=_parse_csv(evaluations_csv) or None,
            exclude=_parse_csv(exclude_csv),
            limit=limit,
            seed=seed,
            task_machine_backend=Backend(task_machine_backend),
            judge_override=judge_override,
            tokenize_mode=PromptTokenizeMode(tokenize_mode),
        )
        if not dry_run:
            preflight_local_run(plan)
    except ValueError as error:
        raise click.ClickException(str(error)) from error

    _print_plan(plan)
    if dry_run:
        return

    result = execute_local_run(plan, max_attempts=max_attempts, corpus_workers=corpus_workers)
    click.echo()
    click.echo(format_scores_table(result))
    click.echo(f"\nWrote summary to {resolved_output / _SUMMARY_FILENAME}")
    if result.failures:
        raise click.ClickException(f"{len(result.failures)} evaluation(s) finished with failures")


@cli.command("score")
@click.option("--policy", "version", required=True, type=click.Choice(sorted(POLICIES)), help="Eval policy version.")
@click.option(
    "--output-dir",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Local output directory produced by `local run`.",
)
def score_command(version: str, output_dir: Path) -> None:
    """Print metrics, coverage, and compliance warnings for local evaluation outputs."""
    policy = POLICIES[version]
    result = score_output_root(output_dir.resolve(), policy)
    click.echo(format_scores_table(result))
    if result.failures:
        raise click.ClickException(f"{len(result.failures)} evaluation output(s) could not be scored")


if __name__ == "__main__":
    cli()
