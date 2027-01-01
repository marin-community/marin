# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Eval policy Click command group, mounted as ``policy`` under :mod:`experiments.evaluation.cli`."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import click
from evalrecords.policy_release import PolicyRelease, RecordOrigin, record_sha256, release_tag, release_violations
from evalrecords.policy_runs import PolicyRunId, Verdict
from evalrecords.records import EvalRunRecord, EvaluationSelection
from evalrecords.rollout_results import score_curated_record
from fray.types import JobTags
from iris.cli.connect import open_iris_client
from iris.cli.tracking import tracking_options
from iris.rpc.proto_display import PRIORITY_BAND_NAMES, priority_band_name, priority_band_value
from marin.evaluation.model_config import ModelConfig, load_model_config, prompt_format
from marin.evaluation.runner import EvaluationBatch
from marin.execution.step_status import StatusFile
from marin.rollouts.evaluation import CHAT_OPERATIONS, served_chat_template_kwargs
from rigging.config_discovery import find_project_root
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.step_status import STATUS_SUCCESS
from rigging.filesystem.storage_path import prefix_join
from rigging.provenance import git_output

from experiments.evaluation.cli_options import secret_ref_option
from experiments.evaluation.curated import selection_dataset
from experiments.evaluation.launch import EVALUATION_CONTROLLER_CLUSTER, launch_group
from experiments.evaluation.models import models
from experiments.evaluation.policy.docs import (
    DEFAULT_DOCS_RELPATH,
    DEFAULT_REF,
    check_docs,
    format_doc_issues,
    read_docs_snapshot,
    write_docs,
)
from experiments.evaluation.policy.identity import (
    CheckoutState,
    FoundRun,
    PlannedEvaluation,
    TargetModel,
    current_checkout,
)
from experiments.evaluation.policy.plan import (
    BlockedInvalid,
    ModelLaunchPlan,
    SkipCarried,
    SkipCompliant,
    SkipRunning,
    SubmitRun,
    carried_runs,
    discover_runs,
    evaluation_context_window,
    plan_evaluations,
    plan_launch,
    prepare_model,
    record_model,
    select_evaluations,
)
from experiments.evaluation.policy.release import (
    is_ancestor,
    pending_release_from_tag,
    publish,
    read_release,
    release_candidate,
    tagged_commit,
)
from experiments.evaluation.policy.schema import Policy, validate_policy
from experiments.evaluation.policy.verify import (
    RunCheck,
    check_record,
    find_record,
    latest_attempts_by_checkout,
    newest_compliant,
    partial_coverage_warnings,
)
from experiments.evaluation.policy.versions import POLICIES

_SHOW_COLUMNS = ("evaluation", "context", "output", "seed", "runs as", "think", "trials", "cap", "judge", "metric")


@dataclass(frozen=True)
class _ShowRow:
    evaluation: str
    context: str
    output: str
    seed: str
    runs_as: str
    think: str
    trials: str
    cap: str
    judge: str
    metric: str


def _thinking_label(kwargs: Mapping[str, object]) -> str:
    if "enable_thinking" in kwargs:
        return "on" if kwargs["enable_thinking"] else "off"
    return ",".join(f"{key}={value}" for key, value in kwargs.items()) or "default"


def _display_context(model: ModelConfig, evaluation: EvaluationSelection) -> str:
    window = evaluation_context_window(model, evaluation)
    return str(window) if window is not None else "native"


def _show_row(model: ModelConfig, evaluation: EvaluationSelection) -> _ShowRow:
    config = selection_dataset(evaluation, prompt_format(model))
    protocol = config.protocol
    sampling = protocol.sampling
    generation = model.generation
    judge = evaluation.run.judge
    seed = evaluation.run.seed if evaluation.run.seed is not None else protocol.trials.seed
    return _ShowRow(
        evaluation=evaluation.name,
        context=_display_context(model, evaluation),
        output=str(evaluation.run.max_tokens or "-"),
        seed="unseeded" if seed is None else str(seed),
        runs_as=f"{evaluation.benchmark}/{config.protocol_name} {protocol.operation.value}"
        + (f" {config.agent.harness.kind}" if config.agent is not None else ""),
        think=(
            _thinking_label(
                served_chat_template_kwargs(
                    sampling.chat_template_kwargs,
                    generation.chat_template_kwargs,
                    generation.thinking_off_template_kwargs,
                )
            )
            if sampling is not None and protocol.operation in CHAT_OPERATIONS
            else "-"
        ),
        trials=str(protocol.trials.count),
        cap=str(sampling.max_tokens) if sampling is not None and sampling.max_tokens is not None else "-",
        judge=f"{judge.deployment}:{judge.default_model}" if judge is not None else "-",
        metric=protocol.primary_metric,
    )


def _print_table(columns: tuple[str, ...], rows: tuple[tuple[str, ...], ...]) -> None:
    cells = [columns, *rows]
    widths = [max(len(row[index]) for row in cells) for index in range(len(columns))]
    for row in cells:
        click.echo("  ".join(value.ljust(width) for value, width in zip(row, widths, strict=True)).rstrip())


def _run_summary(check: RunCheck) -> str:
    record = check.record
    parts = [check.verdict.value + (" ⚠" if check.warnings else "")]
    for task in record.evaluation.tasks:
        if task.benchmark is not None and (
            (score := record.metrics.get(task.name, {}).get(task.benchmark.primary_metric)) is not None
        ):
            parts.append(f"{task.benchmark.primary_metric}={score:.3f}")
    if record.coverage:
        scored = sum(coverage.n_scored for coverage in record.coverage.values())
        total = sum(coverage.n_benchmark or 0 for coverage in record.coverage.values())
        parts.append(f"{scored}/{total}")
    parts.append(f"@{record.provenance.git_sha[:7]}")
    if notes := (*check.problems, *check.warnings):
        more = f" (+{len(notes) - 1})" if len(notes) > 1 else ""
        parts.append(f"[{notes[0]}{more}]")
    return " ".join(parts)


def _parse_evaluation_names(
    _context: click.Context, _parameter: click.Parameter, value: str | None
) -> frozenset[str] | None:
    if value is None:
        return None
    names = frozenset(name.strip() for name in value.split(",") if name.strip())
    if not names:
        raise click.BadParameter("name at least one evaluation")
    return names


def _target_options(command: Callable) -> Callable:
    options = (
        click.option(
            "--model",
            "model_names",
            multiple=True,
            help="Model catalog key (baseline or other catalog model). Repeatable.",
        ),
        click.option("--baselines", "all_baselines", is_flag=True, help="Every baseline of the policy."),
        click.option(
            "--model-config",
            type=click.Path(exists=True, dir_okay=False, path_type=Path),
            default=None,
            help="Model YAML, such as a training checkpoint, to run as a supplied model.",
        ),
    )
    for option in reversed(options):
        command = option(command)
    return command


def _select_targets(
    policy: Policy,
    model_names: tuple[str, ...],
    all_baselines: bool,
    model_config: Path | None,
) -> tuple[TargetModel, ...]:
    """Resolve target models from CLI options, defaulting to all baselines when none are named."""
    chosen = bool(model_names) + all_baselines + (model_config is not None)
    if chosen > 1:
        raise click.UsageError("name only one of --model, --baselines, and --model-config")
    catalog = models()
    try:
        if model_config is not None:
            model = load_model_config(model_config)
            if model.name in catalog:
                raise click.UsageError(f"{model.name} names a catalog model; give the supplied model its own name")
            return (TargetModel(model=model, baseline=False),)
        if unknown := [name for name in model_names if name not in catalog]:
            raise click.BadParameter(f"not in the model catalog: {unknown}", param_hint="--model")
        names = tuple(dict.fromkeys(model_names)) if model_names else policy.baselines
        return tuple(TargetModel(model=catalog[name], baseline=name in policy.baselines) for name in names)
    except ValueError as error:
        raise click.ClickException(str(error)) from error


def _require_targets(
    policy: Policy,
    model_names: tuple[str, ...],
    all_baselines: bool,
    model_config: Path | None,
) -> tuple[TargetModel, ...]:
    """Resolve target models, requiring at least one explicit selector."""
    if not (model_names or all_baselines or model_config is not None):
        raise click.UsageError("name --model, --baselines, or --model-config")
    return _select_targets(policy, model_names, all_baselines, model_config)


def _prepare_targets(targets: tuple[TargetModel, ...]) -> tuple[TargetModel, ...]:
    try:
        return tuple(replace(target, model=prepare_model(target.model)) for target in targets)
    except ValueError as error:
        raise click.ClickException(str(error)) from error


def _load_policy(version: str) -> Policy:
    policy = POLICIES[version]
    try:
        validate_policy(policy)
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    return policy


def _print_launch_plan(policy: Policy, plan: ModelLaunchPlan, checkout: CheckoutState) -> None:
    model = plan.model
    served = model.serve.max_model_len or "native"
    click.echo(f"policy {policy.version} @ {checkout.label}  model {model.name}")
    click.echo(f"  {model.location}@{model.revision}  max_model_len={served}")
    for name, reason in sorted(plan.excluded.items()):
        click.echo(f"  excluded {name}: {reason}")
    for name, decision in sorted(plan.decisions.items()):
        match decision:
            case SkipCarried(run=run):
                click.echo(f"  carried {name}: {run.run_id} from {run.carried_from}")
            case SkipCompliant(run=run):
                click.echo(f"  skip {name}: compliant run {run.run_id}")
            case SkipRunning(run=run):
                click.echo(f"  running {name}: {run.run_id}")
            case BlockedInvalid(run=run):
                click.echo(f"  invalid {name}: {run.run_id}; run it again with --rerun")
            case SubmitRun():
                pass
    if not plan.batches:
        click.echo("  nothing to submit")
    for index, batch in enumerate(plan.batches, start=1):
        location = batch.accelerator.target_cluster or batch.accelerator.region
        click.echo(
            f"server {index}: {batch.accelerator.label} on {location}  "
            f"max_model_len={batch.model.serve.max_model_len}  "
            f"max_concurrent={batch.max_concurrent}  "
            f"priority={priority_band_name(batch.priority_band)}"
        )
        for evaluation in batch.evaluations:
            reference = evaluation.identity.eval_ref
            assert reference.curated is not None
            settings = reference.curated.settings
            agent = reference.curated.agent
            budget = (
                f"  agent={agent.harness} input={agent.max_input_tokens} reply={agent.max_output_tokens}"
                if agent
                else ""
            )
            click.echo(
                f"  {reference.name:<20} limit={settings.source_limit}  max_tokens={settings.max_tokens}  "
                f"seed={settings.seed}{budget}  run={evaluation.identity.run_id}"
            )


def _check_submission_checkout(checkout: CheckoutState, limit: int | None) -> None:
    if limit is None and checkout.dirty:
        raise click.ClickException("commit or remove uncommitted changes before launching a full run")


def _submit_batches(batches: list[EvaluationBatch]) -> None:
    with open_iris_client(cluster_name=EVALUATION_CONTROLLER_CLUSTER, workspace=find_project_root()) as client:
        for batch in batches:
            group = launch_group(batch, client)
            click.echo(f"submitted {group.group_id}  job {group.job.job_id}  records {group.records_prefix}")


def _status_cell(runs: tuple[FoundRun, ...], planned: PlannedEvaluation, policy: Policy, checkout: CheckoutState) -> str:
    if (hit := newest_compliant(runs, planned, policy)) is not None:
        run, check = hit
        where = "this commit" if run.parsed.checkout == checkout.label else f"commit {run.parsed.commit[:7]}"
        return f"{_run_summary(check)} ({where})"
    if not runs:
        return "not run"
    latest_per_checkout = latest_attempts_by_checkout(runs, include_dirty=True)
    if (here := latest_per_checkout.get(checkout.label)) is not None and here.record is None:
        state = "running" if here.step_running else "interrupted"
        return f"{state} @{here.parsed.commit[:7]}"
    finished = [run for run in latest_per_checkout.values() if run.record is not None]
    if finished:
        newest = max(
            finished, key=lambda run: (run.record.created_at if run.record is not None else "", run.parsed.attempt)
        )
        assert newest.record is not None
        return _run_summary(check_record(newest.record, planned, policy, step_succeeded=newest.step_succeeded))
    newest_active = max(latest_per_checkout.values(), key=lambda run: (run.parsed.checkout, run.parsed.attempt))
    state = "running" if newest_active.step_running else "interrupted"
    return f"{state} @{newest_active.parsed.commit[:7]}"


def _verify_record(policy: Policy, record: EvalRunRecord, records_prefix: str, checkout: CheckoutState) -> RunCheck:
    parsed = PolicyRunId.parse(record.run_id)
    if checkout.dirty or checkout.commit != record.provenance.git_sha or parsed.commit != checkout.short_commit:
        raise ValueError(f"check from a clean checkout of its commit: git checkout {record.provenance.git_sha}")
    assert record.evaluation.curated is not None
    target = record_model(policy, record)
    selected = select_evaluations(policy, target.model, baseline=target.baseline, names={record.evaluation.name})
    if record.evaluation.name in selected.excluded:
        raise ValueError(f"{policy.version} excludes it: {selected.excluded[record.evaluation.name]}")
    (planned,) = plan_evaluations(
        policy,
        selected,
        limit=record.evaluation.curated.settings.source_limit,
        records_prefix=records_prefix,
    )
    return check_record(
        record,
        planned,
        policy,
        step_succeeded=(
            StatusFile(prefix_join(records_prefix, record.run_id), "policy-verify").status == STATUS_SUCCESS
        ),
    )


def _verify_released_record(release_manifest: PolicyRelease, record: EvalRunRecord, records_prefix: str) -> RunCheck:
    step_status = StatusFile(prefix_join(records_prefix, record.run_id), "policy-verify").status
    scored = score_curated_record(record).model_copy(update={"step_status": step_status})
    origin = RecordOrigin(records_prefix=records_prefix, record_sha256=record_sha256(records_prefix, record.run_id))
    problems = release_violations(scored, release_manifest, origin=origin, require_archive_window=True)
    verdict = Verdict.INVALID if problems else Verdict.VALID
    return RunCheck(record=scored, verdict=verdict, problems=problems, warnings=partial_coverage_warnings(scored))


@click.group()
def cli() -> None:
    """Show, launch, inspect, verify, and release eval policies."""


@cli.command()
@click.option("--policy", "version", required=True, type=click.Choice(sorted(POLICIES)), help="Policy version.")
@_target_options
def show(version: str, model_names: tuple[str, ...], all_baselines: bool, model_config: Path | None) -> None:
    """Print each model's evaluations with resolved settings and exclusions."""
    policy = _load_policy(version)
    configure_coreweave_s3()
    targets = _prepare_targets(_select_targets(policy, model_names, all_baselines, model_config))
    for target in targets:
        try:
            selected = select_evaluations(policy, target.model, baseline=target.baseline)
        except ValueError as error:
            raise click.ClickException(str(error)) from error
        served = target.model.serve.max_model_len or "native"
        click.echo(
            f"\n{policy.version}  model {target.model.name} ({target.model.location}@{target.model.revision})  "
            f"max_model_len={served}"
        )
        rows = tuple(tuple(vars(_show_row(target.model, evaluation)).values()) for evaluation in selected.evaluations)
        _print_table(_SHOW_COLUMNS, rows)
        for evaluation_name, reason in sorted(selected.excluded.items()):
            click.echo(f"excluded: {evaluation_name} ({reason})")


@cli.command()
@click.option("--policy", "version", required=True, type=click.Choice(sorted(POLICIES)), help="Policy version.")
@_target_options
@click.option(
    "--priority",
    required=True,
    type=click.Choice(PRIORITY_BAND_NAMES, case_sensitive=False),
    help="Iris priority band for the orchestrator and serve jobs.",
)
@click.option(
    "--evaluations",
    default=None,
    callback=_parse_evaluation_names,
    help="Comma-separated evaluation names; default all.",
)
@click.option("--limit", type=click.IntRange(min=1), default=None, help="Cap items per task for a smoke run.")
@click.option("--federated-cluster", default=None, help="GPU cluster to serve on; defaults to the fleet profile.")
@click.option("--dry-run", is_flag=True, help="Resolve and print each server's launch without submitting.")
@click.option(
    "--rerun",
    "rerun",
    multiple=True,
    help="Run ID of an invalid or flagged run to rerun as a new attempt. Repeatable.",
)
@secret_ref_option
@tracking_options
def launch(
    version: str,
    model_names: tuple[str, ...],
    all_baselines: bool,
    model_config: Path | None,
    priority: str,
    evaluations: frozenset[str] | None,
    limit: int | None,
    federated_cluster: str | None,
    dry_run: bool,
    rerun: tuple[str, ...],
    secret_refs: tuple[str, ...],
    tracking_category: str | None,
    tracking_gh_issue: str | None,
) -> None:
    """Submit policy evaluations for each chosen model without waiting for results."""
    policy = _load_policy(version)
    configure_coreweave_s3()
    targets = _prepare_targets(_require_targets(policy, model_names, all_baselines, model_config))
    root = find_project_root()
    checkout = current_checkout(root)
    if (released := tagged_commit(policy.version, root)) is not None and checkout.commit != released:
        raise click.ClickException(
            f"{version} is released at {released}; launch it from its tag: git checkout {release_tag(version)}"
        )
    try:
        base_release = read_release(policy.base, root) if policy.base is not None else None
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    plans: list[ModelLaunchPlan] = []
    for target in targets:
        try:
            plans.append(
                plan_launch(
                    policy,
                    target.model,
                    baseline=target.baseline,
                    checkout=checkout,
                    evaluations=evaluations,
                    rerun=frozenset(rerun),
                    base_release=base_release,
                    released_commit=released,
                    limit=limit,
                    priority_band=priority_band_value(priority),
                    federated_cluster=federated_cluster,
                    secret_refs=secret_refs,
                    tags=JobTags(category=tracking_category, gh_issue=tracking_gh_issue),
                )
            )
        except ValueError as error:
            raise click.ClickException(f"{target.model.name}: {error}") from error
    if unknown := set(rerun) - {run_id for plan in plans for run_id in plan.reruns}:
        raise click.UsageError(f"--rerun names runs this launch does not replace: {sorted(unknown)}")
    batches = [batch for plan in plans for batch in plan.batches]
    if not dry_run and batches:
        _check_submission_checkout(checkout, limit)
    for plan in plans:
        _print_launch_plan(policy, plan, checkout)
    if dry_run or not batches:
        return
    _submit_batches(batches)


@cli.command()
@click.option("--policy", "version", required=True, type=click.Choice(sorted(POLICIES)), help="Policy version.")
@_target_options
@click.option(
    "--limit",
    type=click.IntRange(min=1),
    default=None,
    help="Item limit of smoke runs; defaults to the policy's smoke_limit.",
)
def status(
    version: str, model_names: tuple[str, ...], all_baselines: bool, model_config: Path | None, limit: int | None
) -> None:
    """Print each evaluation's full and smoke run status."""
    policy = _load_policy(version)
    smoke_limit = limit if limit is not None else policy.smoke_limit
    configure_coreweave_s3()
    targets = _prepare_targets(_select_targets(policy, model_names, all_baselines, model_config))
    root = find_project_root()
    checkout = current_checkout(root)
    try:
        base_release = read_release(policy.base, root) if policy.base is not None else None
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    for target in targets:
        try:
            selected = select_evaluations(policy, target.model, baseline=target.baseline)
            full = plan_evaluations(policy, selected, limit=None)
            carried = carried_runs(policy, target.model.name, full, baseline=target.baseline, base_release=base_release)
            smoke = {item.name: item for item in plan_evaluations(policy, selected, limit=smoke_limit)}
        except ValueError as error:
            raise click.ClickException(f"{target.model.name}: {error}") from error
        all_planned = (*full, *smoke.values())
        runs_by_base = (
            discover_runs(all_planned[0].records_prefix, [item.base for item in all_planned]) if all_planned else {}
        )
        rows = tuple(
            (
                item.name,
                (
                    f"carried {carried[item.name].run_id} from {carried[item.name].carried_from}"
                    if item.name in carried
                    else _status_cell(runs_by_base[item.base], item, policy, checkout)
                ),
                _status_cell(runs_by_base[smoke[item.name].base], smoke[item.name], policy, checkout),
            )
            for item in full
        )
        click.echo(f"\n{policy.version}  model {target.model.name}")
        _print_table(("evaluation", "full run", f"smoke run (limit {smoke_limit})"), rows)
        for name, reason in sorted(selected.excluded.items()):
            click.echo(f"excluded: {name} ({reason})")


@cli.command()
@click.option("--policy", "version", required=True, type=click.Choice(sorted(POLICIES)), help="Policy version.")
@click.argument("run_ids", nargs=-1, required=True)
def verify(version: str, run_ids: tuple[str, ...]) -> None:
    """Verify runs against the policy, using the frozen release manifest when released."""
    policy = _load_policy(version)
    configure_coreweave_s3()
    root = find_project_root()
    is_released = tagged_commit(policy.version, root) is not None
    try:
        release_manifest = read_release(policy.version, root) if is_released else None
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    checkout = None if is_released else current_checkout(root)
    invalid = False
    for run_id in run_ids:
        try:
            record, records_prefix = find_record(run_id)
        except FileNotFoundError as error:
            raise click.ClickException(str(error)) from error
        if record.evaluation.curated is None:
            raise click.ClickException(f"{run_id}: {record.evaluation.name} is not a curated evaluation")
        try:
            if release_manifest is not None:
                check = _verify_released_record(release_manifest, record, records_prefix)
            else:
                assert checkout is not None
                check = _verify_record(policy, record, records_prefix, checkout)
        except ValueError as error:
            raise click.ClickException(f"{run_id}: {error}") from error
        click.echo(f"{run_id}  {_run_summary(check)}")
        for problem in check.problems:
            click.echo(f"  {problem}")
        for warning in check.warnings:
            click.echo(f"  warning: {warning}")
        invalid |= check.verdict is not Verdict.VALID
    if invalid:
        raise SystemExit(1)


@cli.command()
@click.option("--policy", "version", required=True, type=click.Choice(sorted(POLICIES)), help="Policy version.")
@click.option("--dry-run", is_flag=True, help="Print what the release would pin without tagging or writing.")
@click.option(
    "--runs-from",
    "outside_history",
    multiple=True,
    help="Commit on origin outside origin/main history whose runs may be pinned. Repeatable.",
)
def release(version: str, dry_run: bool, outside_history: tuple[str, ...]) -> None:
    """Pin one compliant full run per baseline and evaluation, push the tag, and write the manifest."""
    policy = _load_policy(version)
    configure_coreweave_s3()
    root = find_project_root()
    try:
        pending = pending_release_from_tag(version, root)
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    if pending is not None:
        pending_release, pending_digest = pending
        click.echo(
            f"finishing interrupted release {version} from origin tag {release_tag(version)} "
            f"at {pending_release.commit[:12]} (sha256 {pending_digest[:12]})"
        )
        _print_table(
            ("baseline", "evaluation", "run", "commit", "carried from"),
            tuple(
                (run.model, run.evaluation, run.run_id, run.commit[:12], run.carried_from or "-")
                for run in pending_release.runs
            ),
        )
        if dry_run:
            return
        click.confirm(f"Write the tagged manifest for {version} at {pending_release.commit[:12]}?", abort=True)
        try:
            digest = publish(pending_release, root)
        except ValueError as error:
            raise click.ClickException(str(error)) from error
        click.echo(f"released {version} at {pending_release.commit}: manifest sha256 {digest}")
        return
    checkout = current_checkout(root)
    if checkout.dirty:
        raise click.ClickException("release from a clean checkout without uncommitted changes")
    git_output(["fetch", "-q", "origin", "main"], root)
    if not is_ancestor("HEAD", "origin/main", root):
        raise click.ClickException("release from a commit on origin/main")
    commits: list[str] = []
    for ref in outside_history:
        try:
            commit = git_output(["rev-parse", "--verify", f"{ref}^{{commit}}"], root)
        except RuntimeError as error:
            raise click.ClickException(f"--runs-from {ref}: not a valid commit") from error
        if not git_output(["branch", "-r", "--list", "origin/*", "--contains", commit], root):
            raise click.ClickException(f"--runs-from {commit[:12]} is on no branch of origin; push it first")
        commits.append(commit)
    try:
        candidate = release_candidate(policy, root, outside_history=tuple(commits))
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    head = candidate.release.commit
    _print_table(
        ("baseline", "evaluation", "run", "commit", "carried from"),
        tuple(
            (run.model, run.evaluation, run.run_id, run.commit[:12], run.carried_from or "-")
            for run in candidate.release.runs
        ),
    )
    for commit, log in candidate.changes.items():
        click.echo(f"\nevaluation code changed between {commit[:12]} and {head[:12]}:\n{log or '  none'}")
    for warning in candidate.warnings:
        click.echo(f"warning: {warning}")
    try:
        doc_issues = format_doc_issues(
            check_docs(
                root / DEFAULT_DOCS_RELPATH,
                policy=policy,
                root=root,
                ref=release_tag(version),
                require_all_baselines=True,
                require_all_benchmarks=True,
                require_policy_doc=True,
            ),
            root,
        )
    except (FileNotFoundError, KeyError, ValueError) as error:
        raise click.ClickException(f"docs check failed: {error}") from error
    for issue in doc_issues:
        click.echo(f"docs: {issue}")
    if candidate.missing:
        raise click.ClickException("no release; missing runs:\n" + "\n".join(candidate.missing))
    if doc_issues and not dry_run:
        raise click.ClickException(
            f"no release; docs under {DEFAULT_DOCS_RELPATH} are out of sync for {version}. "
            f"Refresh and merge a docs PR with: uv run python -m experiments.evaluation.cli policy docs "
            f"--policy {version} --write --update-anchors --ref {release_tag(version)}"
        )
    if dry_run:
        return
    click.confirm(f"Push tag {release_tag(version)} at {head[:12]} and write the release manifest?", abort=True)
    try:
        digest = publish(candidate.release, root)
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"released {version} at {head}: manifest sha256 {digest}")


@cli.command()
@click.option(
    "--policy",
    "version",
    default=None,
    type=click.Choice(sorted(POLICIES)),
    help="Policy version to freeze or check against (defaults to the snapshot recorded in docs/evaluations/index.md).",
)
@click.option(
    "--docs-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Documentation root (default: docs/evaluations).",
)
@click.option(
    "--ref",
    default=None,
    help="Git ref for generated GitHub permalinks (defaults to the recorded snapshot ref or eval-policy-<version>).",
)
@click.option(
    "--draft",
    is_flag=True,
    help="Unfreeze docs back to an unreleased main-branch draft snapshot.",
)
@click.option("--write", "do_write", is_flag=True, help="Update generated blocks in place instead of checking.")
@click.option(
    "--update-anchors",
    is_flag=True,
    help="Refresh recorded SHA-256 digests in code_anchors frontmatter after verifying prose.",
)
@click.option(
    "--require-all-baselines",
    is_flag=True,
    help="Fail check if any baseline of --policy lacks a model doc.",
)
@click.option(
    "--require-all-benchmarks",
    is_flag=True,
    help="Fail check if any benchmark of --policy lacks a benchmark family doc.",
)
@click.option(
    "--require-policy-doc",
    is_flag=True,
    help="Fail check if policies/<version>.md or its generated policy blocks are missing.",
)
def docs(
    version: str | None,
    docs_dir: Path | None,
    ref: str | None,
    draft: bool,
    do_write: bool,
    update_anchors: bool,
    require_all_baselines: bool,
    require_all_benchmarks: bool,
    require_policy_doc: bool,
) -> None:
    """Render or verify code-backed evaluation policy documentation under docs/evaluations/."""
    root = find_project_root()
    if root is None:
        raise click.ClickException("not inside a Marin repository checkout")
    if draft and version is not None:
        raise click.UsageError("--draft cannot be combined with --policy")
    target_dir = docs_dir.resolve() if docs_dir is not None else root / DEFAULT_DOCS_RELPATH
    try:
        recorded_policy, recorded_ref = read_docs_snapshot(target_dir)
    except (KeyError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    if draft:
        policy = None
        effective_ref = ref if ref is not None else DEFAULT_REF
    else:
        policy = _load_policy(version) if version is not None else recorded_policy
        effective_ref = ref if ref is not None else (release_tag(version) if version is not None else recorded_ref)
    if update_anchors and not do_write:
        raise click.UsageError("--update-anchors requires --write")
    if do_write:
        if version is None and not draft and recorded_ref != DEFAULT_REF:
            raise click.ClickException(
                f"docs are frozen to {recorded_ref!r}; pass --policy <version> to freeze a release or "
                "--draft to refresh as an unreleased main draft"
            )
        try:
            changed = write_docs(target_dir, policy=policy, root=root, ref=effective_ref, update_anchors=update_anchors)
        except (FileNotFoundError, KeyError, ValueError) as error:
            raise click.ClickException(str(error)) from error
        for path in changed:
            display = path.relative_to(root) if path.is_relative_to(root) else path
            click.echo(f"updated {display}")
        if not changed:
            click.echo("docs already up to date")
        return

    try:
        results = check_docs(
            target_dir,
            policy=policy,
            root=root,
            ref=effective_ref,
            require_all_baselines=require_all_baselines,
            require_all_benchmarks=require_all_benchmarks,
            require_policy_doc=require_policy_doc,
        )
    except (FileNotFoundError, KeyError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    issues = format_doc_issues(results, root)
    for line in issues:
        click.echo(line)
    if issues:
        raise SystemExit(1)
    click.echo(f"checked {len(results)} doc files: ok")
