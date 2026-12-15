# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run Marin evaluation policies locally against any OpenAI-compatible inference endpoint.

This standalone entrypoint reuses the policy declarations, corpus preparation recipes, worker
runtime, and score aggregation without requiring Iris, CoreWeave S3, or Marin-managed serving.
Results are written to local FineStore directories and do not enter EvalDash or policy release
manifests.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Collection, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit

import click
from evalrecords.records import CuratedSettings, EvaluationSelection, JudgeIdentity, ResolvedEvaluationSelection
from evalrecords.rollout_results import BenchmarkScores, benchmark_scores
from finestore.reader import ReadView
from fray.local_backend import LocalClient
from huggingface_hub import HfApi
from marin.evaluation.dataset_evaluator import (
    CURATED_IMAGE_BACKENDS,
    PI_THINKING_FORMAT,
    TERMINUS_INTERLEAVED_THINKING,
    evaluation_run_config,
)
from marin.evaluation.eval_env import EVALUATION_REQUEST_TIMEOUT_SECONDS
from marin.evaluation.harbor.runner import canonical_served_name
from marin.evaluation.model_config import AgentConfig, ModelConfig, ServeConfig, load_model_config, prompt_format
from marin.evaluation.task_worker import (
    DEFAULT_MAX_ATTEMPTS,
    PromptTokenizeMode,
    execute_with_retries,
    execution_config,
)
from marin.execution.step_runner import StepRunner
from marin.rollouts.evaluation import EvaluationRunConfig
from openai import OpenAI
from rigging.filesystem.cluster_config import DataConfig, use_data_config
from rigging.secrets import SecretResolutionError, get_secret, resolve_secret_spec
from rolloutengine.agents.pi.agent import PiThinkingFormat
from shellbox.machine import Backend
from taskcompendium.identity import canonical_sha256
from verifyit.modes.grade_judge import JudgeConnection
from zephyr.context import ZephyrContext

from experiments.evaluation.curated import (
    agent_ref_for,
    corpus_key,
    corpus_steps,
    resolve_selection,
    runs_agent,
    selected_sources,
    settings_for,
)
from experiments.evaluation.models import models
from experiments.evaluation.policy.plan import select_evaluations
from experiments.evaluation.policy.schema import ComplianceThresholds, Policy, validate_policy
from experiments.evaluation.policy.versions import POLICIES
from experiments.post_training.task_curation.campaign import CampaignRuntime
from experiments.post_training.task_curation.pipeline import UrlSource

logger = logging.getLogger(__name__)

_HEX_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_MIRROR_SCHEME = "mirror://"
_DEFAULT_LOCAL_API_KEY = "local-endpoint"
_ENDPOINT_PROBE_TIMEOUT = 30.0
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
    judge_api_key: tuple[str, ...]
    judge_api_key_env: str | None
    output_dir: Path
    max_infra_failure_fraction: float
    mirror_sources: tuple[str, ...]

    @property
    def name(self) -> str:
        return self.selection.name

    @property
    def is_agent(self) -> bool:
        return runs_agent(self.protocol)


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
class LocalScoreRow:
    """Scored metrics, coverage, and compliance warnings for one local evaluation output."""

    evaluation: str
    benchmark: str
    primary_metric: str
    score: float | None
    n_scored: int
    n_attempted: int
    n_benchmark: int | None
    infra_errors: int
    length_stop_fraction: float | None
    timeout_stop_fraction: float | None
    warnings: tuple[str, ...]
    metrics: Mapping[str, float]


def prepare_local_model(model: ModelConfig) -> ModelConfig:
    """Pin the model's tokenizer revision for local execution without touching Marin storage or serving config."""
    tokenizer = model.tokenizer or model.location
    tokenizer_revision = model.effective_tokenizer_revision
    if Path(tokenizer).is_dir():
        tokenizer_revision = tokenizer_revision or canonical_sha256({"tokenizer": str(Path(tokenizer).resolve())})
    elif "://" in tokenizer:
        tokenizer_revision = tokenizer_revision or canonical_sha256(
            {"tokenizer": tokenizer, "model_identity": model.identity}
        )
    elif tokenizer_revision is None or _HEX_SHA_RE.fullmatch(tokenizer_revision) is None:
        tokenizer_revision = HfApi().model_info(tokenizer, revision=tokenizer_revision).sha
    revision = model.revision or model.identity or tokenizer_revision
    return replace(model, revision=revision, tokenizer=tokenizer, tokenizer_revision=tokenizer_revision)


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
    """Construct a minimal :class:`ModelConfig` for an arbitrary model not in Marin's catalog."""
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", api_model).strip("-") or "local-model"
    agent_kwargs: dict[str, str] = {}
    if thinking_format is not None:
        agent_kwargs[PI_THINKING_FORMAT] = PiThinkingFormat(thinking_format).value
    if interleaved_thinking:
        agent_kwargs[TERMINUS_INTERLEAVED_THINKING] = "true"
    return ModelConfig(
        name=safe_name,
        location=api_model,
        tokenizer=tokenizer,
        tokenizer_revision=tokenizer_revision,
        apply_chat_template=True,
        serve=ServeConfig(max_model_len=context_window),
        agent=AgentConfig(agent_kwargs=agent_kwargs),
        evaluation_num_concurrent=concurrency,
        evaluation_request_timeout=(
            request_timeout if request_timeout is not None else EVALUATION_REQUEST_TIMEOUT_SECONDS
        ),
    )


def _probe_endpoint_models(base_url: str, api_key: str) -> tuple[tuple[str, int | None], ...]:
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    with OpenAI(base_url=base_url, api_key=api_key, timeout=_ENDPOINT_PROBE_TIMEOUT) as client:
        listed = client.models.list().data
    results: list[tuple[str, int | None]] = []
    for item in listed:
        raw_len = (item.model_extra or {}).get("max_model_len")
        max_len = raw_len if isinstance(raw_len, int) and not isinstance(raw_len, bool) and raw_len >= 2 else None
        results.append((item.id, max_len))
    return tuple(results)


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
    probed: tuple[tuple[str, int | None], ...] = ()
    if probe:
        try:
            probed = _probe_endpoint_models(normalized_url, api_key)
        except Exception as error:
            if api_model is None or (context_window is None and model.serve.max_model_len is None):
                raise ValueError(
                    f"Could not query {normalized_url}/models ({error}); pass --api-model and --context-window "
                    "explicitly or verify the endpoint is reachable"
                ) from error
            logger.warning("Could not query %s/models (%s); continuing with explicit settings", normalized_url, error)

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
                f"Could not match {model.name!r} to a served model on {normalized_url} (available: {served_ids}); "
                "pass --api-model explicitly"
            )

    probed_window = by_id.get(resolved_model)
    resolved_window = context_window
    if resolved_window is None:
        if probed_window is not None:
            resolved_window = probed_window
        elif model.serve.max_model_len is not None:
            resolved_window = model.serve.max_model_len
            if probe:
                logger.info(
                    "Endpoint did not report max_model_len for %s; using model config max_model_len=%d",
                    resolved_model,
                    resolved_window,
                )
        else:
            raise ValueError(
                f"Endpoint {normalized_url} did not report max_model_len for {resolved_model!r}; "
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


def _override_judge_selection(selection: EvaluationSelection, judge_override: JudgeOverride) -> EvaluationSelection:
    if selection.run.judge is None:
        return selection
    judge = selection.run.judge
    endpoint = judge_override.endpoint or selection.run.judge_endpoint
    custom_host = (
        judge_override.endpoint is not None and (urlsplit(judge_override.endpoint).hostname or "") != "openrouter.ai"
    )
    if judge_override.model is not None:
        judge = JudgeIdentity(
            deployment="custom",
            models={judge_override.model: f"custom:{judge_override.model}"},
            default_model=judge_override.model,
        )
    elif custom_host:
        cleaned_extra = {key: value for key, value in judge.extra_body.items() if key != "provider"}
        judge = judge.model_copy(update={"deployment": "custom", "extra_body": cleaned_extra})
    if judge_override.api_key_env:
        api_key: tuple[str, ...] = (f"secret:{judge_override.api_key_env}",)
    elif custom_host:
        api_key = ("secret:LOCAL_JUDGE_UNUSED",)
    else:
        api_key = selection.run.judge_api_key
    run = selection.run.model_copy(update={"judge": judge, "judge_endpoint": endpoint, "judge_api_key": api_key})
    return selection.model_copy(update={"run": run})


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
        selection = (
            _override_judge_selection(raw_selection, judge_override) if judge_override is not None else raw_selection
        )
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
            ).model_copy(update={"task_secrets": tuple(selection.run.task_secrets)})
        )
        plans.append(
            LocalEvaluationPlan(
                selection=selection,
                protocol=protocol,
                settings=settings,
                run_config=run_config,
                judge_endpoint=selection.run.judge_endpoint if settings.judge is not None else None,
                judge_api_key=selection.run.judge_api_key if settings.judge is not None else (),
                judge_api_key_env=(
                    judge_override.api_key_env
                    if judge_override is not None and judge_override.api_key_env and settings.judge is not None
                    else None
                ),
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


def preflight_local_run(plan: LocalRunPlan) -> dict[str, JudgeConnection | None]:
    """Validate credentials and local mirror prerequisites before materializing corpora."""
    missing_mirrors: list[str] = []
    missing_secrets: list[str] = []
    judges: dict[str, JudgeConnection | None] = {}

    for item in plan.evaluations:
        for url in item.mirror_sources:
            relpath = url.removeprefix(_MIRROR_SCHEME)
            expected = plan.cache_dir / relpath
            if not expected.is_file():
                missing_mirrors.append(
                    f"{item.name}: requires internal mirror source {url!r} (stage at {expected} or pass "
                    f"--exclude {item.name})"
                )
        if item.settings.judge is not None:
            if not item.judge_endpoint:
                missing_secrets.append(f"{item.name}: judge requires a judge endpoint")
                judges[item.name] = None
            elif item.judge_api_key_env:
                value = get_secret(item.judge_api_key_env)
                if not value:
                    missing_secrets.append(f"{item.name}: judge requires environment variable {item.judge_api_key_env}")
                    judges[item.name] = None
                else:
                    judges[item.name] = JudgeConnection(item.judge_endpoint, value)
            elif item.judge_api_key == ("secret:LOCAL_JUDGE_UNUSED",):
                judges[item.name] = JudgeConnection(item.judge_endpoint, "local-judge")
            else:
                try:
                    resolved = resolve_secret_spec(item.judge_api_key)
                except (KeyError, ValueError, SecretResolutionError) as error:
                    missing_secrets.append(f"{item.name}: judge credential unavailable ({error})")
                    judges[item.name] = None
                else:
                    judges[item.name] = JudgeConnection(item.judge_endpoint, resolved.value)
        else:
            judges[item.name] = None

        for secret_name in item.run_config.deployment.credentials():
            if not get_secret(secret_name):
                missing_secrets.append(f"{item.name}: task machine backend requires environment variable {secret_name}")
        for secret_name, spec in item.selection.run.task_secrets.items():
            try:
                resolve_secret_spec(spec)
            except (KeyError, ValueError, SecretResolutionError) as error:
                missing_secrets.append(f"{item.name}: task secret {secret_name} unavailable ({error})")

    problems = [*missing_mirrors, *missing_secrets]
    if problems:
        raise ValueError("Pre-flight checks failed:\n  - " + "\n  - ".join(problems))
    return judges


@contextmanager
def _local_storage_prefix(cache_dir: Path) -> Iterator[Path]:
    resolved = cache_dir.resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    previous = os.environ.get("MARIN_PREFIX")
    os.environ["MARIN_PREFIX"] = str(resolved)
    try:
        with use_data_config(DataConfig(region_buckets={}, root=str(resolved))):
            yield resolved
    finally:
        if previous is None:
            os.environ.pop("MARIN_PREFIX", None)
        else:
            os.environ["MARIN_PREFIX"] = previous


def materialize_corpora(
    evaluations: tuple[LocalEvaluationPlan, ...],
    cache_dir: Path,
    *,
    corpus_workers: int = 4,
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


def _score_warnings(scores: BenchmarkScores, thresholds: ComplianceThresholds) -> tuple[str, ...]:
    warnings: list[str] = []
    metrics = scores.metrics
    coverage = scores.coverage
    length_fraction = metrics.get("length_stop_fraction")
    if length_fraction is not None and length_fraction > thresholds.max_length_stop_fraction:
        count = int(metrics.get("length_stop_count", 0))
        warnings.append(f"length_stop={length_fraction:.1%} ({count})")
    timeout_fraction = metrics.get("timeout_stop_fraction")
    if timeout_fraction is not None and timeout_fraction > thresholds.max_timeout_stop_fraction:
        count = int(metrics.get("timeout_stop_count", 0))
        warnings.append(f"timeout_stop={timeout_fraction:.1%} ({count})")
    infra_errors = coverage.errors.get("infra_error", 0)
    if infra_errors:
        warnings.append(f"infra_error={infra_errors}/{coverage.n_attempted}")
    if (
        coverage.n_attempted is not None
        and coverage.n_attempted > 0
        and coverage.n_scored < thresholds.min_scored_fraction * coverage.n_attempted
    ):
        warnings.append(f"scored={coverage.n_scored}/{coverage.n_attempted}")
    return tuple(warnings)


def score_evaluation_dir(
    evaluation_name: str,
    output_dir: Path,
    thresholds: ComplianceThresholds,
) -> tuple[LocalScoreRow, ...]:
    """Compute policy metrics and warning flags from one local FineStore evaluation directory."""
    reader = ReadView(str(output_dir))
    scored = benchmark_scores(reader)
    rows: list[LocalScoreRow] = []
    for benchmark_name, result in sorted(scored.items()):
        primary = result.protocol.primary_metric
        coverage = result.coverage
        rows.append(
            LocalScoreRow(
                evaluation=evaluation_name,
                benchmark=benchmark_name,
                primary_metric=primary,
                score=result.metrics.get(primary),
                n_scored=coverage.n_scored,
                n_attempted=coverage.n_attempted or 0,
                n_benchmark=coverage.n_benchmark,
                infra_errors=coverage.errors.get("infra_error", 0),
                length_stop_fraction=result.metrics.get("length_stop_fraction"),
                timeout_stop_fraction=result.metrics.get("timeout_stop_fraction"),
                warnings=_score_warnings(result, thresholds),
                metrics=dict(result.metrics),
            )
        )
    return tuple(rows)


def score_output_root(output_dir: Path, policy: Policy) -> tuple[LocalScoreRow, ...]:
    """Discover and score every finished evaluation subdirectory under ``output_dir``."""
    policy_names = [evaluation.name for evaluation in policy.evaluations]
    rows: list[LocalScoreRow] = []
    for name in policy_names:
        subdir = output_dir / name
        if not subdir.is_dir():
            continue
        try:
            rows.extend(score_evaluation_dir(name, subdir, policy.thresholds))
        except (AssertionError, FileNotFoundError, ValueError) as error:
            logger.warning("Skipping unscorable output directory %s: %s", subdir, error)
    return tuple(rows)


def write_summary(plan: LocalRunPlan, rows: tuple[LocalScoreRow, ...]) -> Path:
    """Write machine-readable local evaluation summary JSON under ``plan.output_dir``."""
    plan.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = plan.output_dir / _SUMMARY_FILENAME
    payload = {
        "policy": plan.policy.version,
        "model": plan.model.name,
        "api_model": plan.endpoint.api_model,
        "endpoint": plan.endpoint.base_url,
        "context_window": plan.endpoint.context_window,
        "tokenize_mode": plan.tokenize_mode.value,
        "excluded": dict(plan.excluded),
        "results": [
            {
                "evaluation": row.evaluation,
                "benchmark": row.benchmark,
                "primary_metric": row.primary_metric,
                "score": row.score,
                "n_scored": row.n_scored,
                "n_attempted": row.n_attempted,
                "n_benchmark": row.n_benchmark,
                "infra_errors": row.infra_errors,
                "warnings": list(row.warnings),
                "metrics": dict(row.metrics),
            }
            for row in rows
        ],
    }
    summary_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary_path


def execute_local_run(
    plan: LocalRunPlan,
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    corpus_workers: int = 4,
    datasets_by_eval: Mapping[str, tuple[str, ...]] | None = None,
) -> tuple[LocalScoreRow, ...]:
    """Run all planned evaluations locally against ``plan.endpoint`` and return scored results."""
    judges = preflight_local_run(plan)
    if not plan.evaluations:
        write_summary(plan, ())
        return ()

    resolved_datasets = (
        dict(datasets_by_eval)
        if datasets_by_eval is not None
        else materialize_corpora(plan.evaluations, plan.cache_dir, corpus_workers=corpus_workers)
    )
    rows: list[LocalScoreRow] = []
    with _local_storage_prefix(plan.cache_dir):
        for item in plan.evaluations:
            item.output_dir.mkdir(parents=True, exist_ok=True)
            execute_with_retries(
                resolved_datasets[item.name],
                str(item.output_dir),
                item.run_config,
                plan.endpoint.base_url,
                plan.endpoint.api_key,
                judges[item.name],
                max_attempts=max_attempts,
                max_infra_failure_fraction=item.max_infra_failure_fraction,
                tokenize_mode=plan.tokenize_mode,
            )
            eval_rows = score_evaluation_dir(item.name, item.output_dir, plan.policy.thresholds)
            rows.extend(eval_rows)
            write_summary(plan, score_output_root(plan.output_dir, plan.policy))
    return tuple(rows)


def format_scores_table(rows: tuple[LocalScoreRow, ...]) -> str:
    """Render scored local evaluation results as an aligned table."""
    if not rows:
        return "No scored evaluations found."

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
        for row in rows
    ]
    cells = [_SCORE_COLUMNS, *formatted]
    widths = [max(len(line[index]) for line in cells) for index in range(len(_SCORE_COLUMNS))]
    return "\n".join(
        "  ".join(value.ljust(width) for value, width in zip(line, widths, strict=True)).rstrip() for line in cells
    )


def _print_plan(plan: LocalRunPlan) -> None:
    click.echo(
        f"policy {plan.policy.version}  model={plan.model.name}  api_model={plan.endpoint.api_model}  "
        f"endpoint={plan.endpoint.base_url}"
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
        judge = f"{item.settings.judge.default_model}@{item.judge_endpoint}" if item.settings.judge is not None else "-"
        mirror_note = f"  WARNING: mirror source {item.mirror_sources[0]}" if item.mirror_sources else ""
        click.echo(
            f"  {item.name:<24} limit={item.settings.source_limit}  max_tokens={item.run_config.max_tokens}  "
            f"concurrency={item.settings.concurrency}  sandbox={sandbox}  judge={judge}{mirror_note}"
        )


def _parse_csv(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    return tuple(name.strip() for name in value.split(",") if name.strip())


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
@click.option("--tokenizer-revision", default=None, help="Optional tokenizer revision (used with --tokenizer).")
@click.option("--endpoint", default=None, help="OpenAI-compatible base URL, e.g. http://localhost:8000/v1.")
@click.option(
    "--endpoint-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Read the endpoint base URL from a file.",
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
    help="Pi agent thinking format (for --tokenizer).",
)
@click.option(
    "--interleaved-thinking/--no-interleaved-thinking",
    default=False,
    help="Resend reasoning in Terminus history (for --tokenizer).",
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
    default=4,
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
@click.option("--dry-run", is_flag=True, help="Print the resolved plan without materializing corpora or running.")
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
    if (model_key is not None) + (model_config is not None) + (tokenizer is not None) != 1:
        raise click.UsageError("Specify exactly one of --model, --model-config, or --tokenizer")
    if (endpoint is None) == (endpoint_file is None):
        raise click.UsageError("Specify exactly one of --endpoint or --endpoint-file")
    base_url = endpoint_file.read_text(encoding="utf-8").strip() if endpoint_file is not None else (endpoint or "")

    api_key = _DEFAULT_LOCAL_API_KEY
    if api_key_env is not None:
        secret_val = get_secret(api_key_env)
        if not secret_val and not dry_run:
            raise click.ClickException(f"Environment variable {api_key_env} is not set")
        api_key = secret_val or _DEFAULT_LOCAL_API_KEY

    policy = POLICIES[version]
    try:
        if model_key is not None:
            catalog = models()
            if model_key not in catalog:
                raise click.BadParameter(f"Unknown model {model_key!r}", param_hint="--model")
            raw_model = catalog[model_key]
        elif model_config is not None:
            raw_model = load_model_config(model_config)
        else:
            assert tokenizer is not None
            if api_model is None:
                raise click.UsageError("--tokenizer requires --api-model")
            raw_model = build_ad_hoc_model(
                tokenizer=tokenizer,
                api_model=api_model,
                tokenizer_revision=tokenizer_revision,
                context_window=context_window,
                thinking_format=thinking_format,
                interleaved_thinking=interleaved_thinking,
                request_timeout=request_timeout,
                concurrency=concurrency,
            )

        if request_timeout is not None and raw_model.evaluation_request_timeout != request_timeout:
            raw_model = replace(raw_model, evaluation_request_timeout=request_timeout)
        if concurrency is not None and raw_model.evaluation_num_concurrent != concurrency:
            raw_model = replace(raw_model, evaluation_num_concurrent=concurrency)

        prepared_model = prepare_local_model(raw_model)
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
        selected_names = _parse_csv(evaluations_csv) or None
        excluded_names = _parse_csv(exclude_csv)
        plan = plan_local_run(
            policy,
            prepared_model,
            resolved_endpoint,
            output_dir=resolved_output,
            cache_dir=resolved_cache,
            evaluations=selected_names,
            exclude=excluded_names,
            limit=limit,
            seed=seed,
            task_machine_backend=Backend(task_machine_backend),
            judge_override=judge_override,
            tokenize_mode=PromptTokenizeMode(tokenize_mode),
        )
    except ValueError as error:
        raise click.ClickException(str(error)) from error

    _print_plan(plan)
    if dry_run:
        return
    try:
        rows = execute_local_run(plan, max_attempts=max_attempts, corpus_workers=corpus_workers)
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    click.echo()
    click.echo(format_scores_table(rows))
    click.echo(f"\nWrote summary to {resolved_output / _SUMMARY_FILENAME}")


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
    rows = score_output_root(output_dir.resolve(), policy)
    click.echo(format_scores_table(rows))


if __name__ == "__main__":
    cli()
