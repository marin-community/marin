# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Plan policy evaluations, discover existing runs, and construct launch batches."""

import os
import socket
from collections.abc import Collection, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import draccus
from evalrecords.policy_release import PolicyRelease, ReleasedRun
from evalrecords.policy_runs import (
    PolicyRunId,
    Verdict,
    effective_context_window,
    infra_error_limit_exceeded,
    reply_token_budget,
    run_base,
)
from evalrecords.records import (
    CW_RECORDS_PREFIX,
    DEFAULT_RECORDS_PREFIX,
    EvalRunRecord,
    EvaluationSelection,
    RunStatus,
    list_run_dirs,
    read_record,
    record_path,
)
from evalrecords.rollout_results import score_curated_record
from fray.types import JobTags
from iris.rpc import job_pb2
from marin.evaluation.hardware import default_platform
from marin.evaluation.model_config import ModelConfig, prompt_format
from marin.evaluation.runner import EvaluationBatch, LaunchProvenance
from marin.evaluation.serving_config import checkpoint_digest, inference_build_spec, resolved_serve_config
from marin.execution.step_status import StatusFile
from rigging.filesystem.step_status import STATUS_RUNNING, STATUS_SUCCESS
from rigging.filesystem.storage_path import prefix_join
from taskcompendium.evaluation.spec import OutputFit

from experiments.evaluation.curated import (
    CURATED_EVAL_RUNTIME,
    agent_ref_for,
    pinned_model,
    record_ref_for,
    resolve_selection,
    selection_dataset,
    settings_for,
)
from experiments.evaluation.fleet import MARIN_EVAL_HARDWARE
from experiments.evaluation.launch import (
    EVALUATION_CONTROLLER_CLUSTER,
    LaunchSpec,
    model_ref_for,
    prepare_evaluation_batch,
)
from experiments.evaluation.policy.identity import (
    CheckoutState,
    FoundRun,
    PlannedEvaluation,
    TargetModel,
    compute_inputs_digest,
)
from experiments.evaluation.policy.schema import Policy
from experiments.evaluation.policy.verify import RunCheck, check_record, newest_compliant

_MAX_DISCOVERY_WORKERS = 16


@dataclass(frozen=True)
class SelectedEvaluations:
    """Evaluations a model runs under a policy and those excluded with reasons."""

    model: ModelConfig
    evaluations: tuple[EvaluationSelection, ...]
    excluded: Mapping[str, str]


@dataclass(frozen=True)
class SkipCompliant:
    """Evaluation already has a compliant run of the same inputs."""

    run: FoundRun
    check: RunCheck


@dataclass(frozen=True)
class SkipCarried:
    """Evaluation keeps an unchanged run carried from the policy's base release."""

    run: ReleasedRun


@dataclass(frozen=True)
class SkipRunning:
    """Evaluation already has an active in-flight attempt at this checkout."""

    run: FoundRun


@dataclass(frozen=True)
class BlockedInvalid:
    """Evaluation finished at this checkout without complying; requires --rerun."""

    run: FoundRun
    check: RunCheck


@dataclass(frozen=True)
class SubmitRun:
    """Evaluation should be submitted at this checkout as ``attempt``."""

    attempt: int
    replaces: str | None = None


type LaunchDecision = SkipCompliant | SkipCarried | SkipRunning | BlockedInvalid | SubmitRun


@dataclass(frozen=True)
class ModelLaunchPlan:
    """Resolved launch plan for one model: batches to submit and per-evaluation decisions."""

    model: ModelConfig
    excluded: Mapping[str, str]
    decisions: Mapping[str, LaunchDecision]
    batches: tuple[EvaluationBatch, ...]

    @property
    def reruns(self) -> frozenset[str]:
        return frozenset(
            decision.replaces
            for decision in self.decisions.values()
            if isinstance(decision, SubmitRun) and decision.replaces is not None
        )


def prepare_model(model: ModelConfig) -> ModelConfig:
    """Pin Hub revisions and resolve checkpoint-derived serving overrides once."""
    pinned = pinned_model(model)
    return replace(pinned, serve=resolved_serve_config(pinned))


def evaluation_context_window(model: ModelConfig, evaluation: EvaluationSelection) -> int | None:
    """Return the effective context window for ``model`` running ``evaluation``."""
    variant = selection_dataset(evaluation, prompt_format(model))
    return effective_context_window(
        model.serve.max_model_len,
        protocol_window=variant.protocol.context_window,
        agent_max_input_tokens=variant.agent.max_input_tokens if variant.agent is not None else None,
    )


def _incompatibility(model: ModelConfig, evaluation: EvaluationSelection) -> str | None:
    variant = selection_dataset(evaluation, prompt_format(model))
    served_window = model.serve.max_model_len
    protocol_window = variant.protocol.context_window
    if protocol_window is not None and served_window is not None and protocol_window > served_window:
        return f"served at {served_window}, below benchmark window {protocol_window}"
    effective_window = effective_context_window(
        served_window,
        protocol_window=protocol_window,
        agent_max_input_tokens=variant.agent.max_input_tokens if variant.agent is not None else None,
    )
    context_policy = variant.protocol.context_policy
    if (
        context_policy is not None
        and context_policy.output_fit is OutputFit.REQUIRE
        and served_window is not None
        and effective_window is not None
    ):
        sampling = variant.protocol.sampling
        protocol_cap = sampling.max_tokens if sampling is not None else None
        if context_policy.output_budget is not None:
            run_cap = reply_token_budget(
                served_window,
                settings_max_tokens=evaluation.run.max_tokens,
                model_max_gen_tokens=model.generation.max_gen_toks,
            )
            cap = min(run_cap, protocol_cap) if protocol_cap is not None else run_cap
            min_required = context_policy.output_budget.multiplier * context_policy.output_budget.minimum
            if min_required > cap:
                return f"output limit {min_required} exceeds reply cap {cap}"
            if min_required + context_policy.context_reserve >= effective_window:
                return f"output limit {min_required} does not fit in context {effective_window}"
        else:
            # Omit reply_token_budget's (served_window - 1) clamp so unset/full-window caps on
            # context_reserve=0 REQUIRE benchmarks (e.g. genomeqa) fail at plan time instead of
            # leaving 1 token for the prompt.
            caps = [b for b in (evaluation.run.max_tokens, model.generation.max_gen_toks, protocol_cap) if b is not None]
            requested = min(caps, default=served_window)
            if requested + context_policy.context_reserve >= effective_window:
                return f"output limit {requested} does not fit in context {effective_window}"
    return None


def select_evaluations(
    policy: Policy,
    model: ModelConfig,
    *,
    baseline: bool,
    names: Collection[str] | None = None,
) -> SelectedEvaluations:
    """Filter policy evaluations for one model, enforcing exclusions and benchmark compatibility."""
    if names is not None and (unknown := set(names) - {evaluation.name for evaluation in policy.evaluations}):
        raise ValueError(f"{policy.version} has no evaluations {sorted(unknown)}")
    chosen: list[EvaluationSelection] = []
    excluded: dict[str, str] = {}
    for evaluation in policy.evaluations:
        if names is not None and evaluation.name not in names:
            continue
        if baseline and (reason := policy.exclusions.get((model.name, evaluation.name))) is not None:
            excluded[evaluation.name] = reason
            continue
        if (reason := _incompatibility(model, evaluation)) is not None:
            if baseline:
                raise ValueError(f"{model.name} on {evaluation.name}: {reason}; exclude it")
            excluded[evaluation.name] = reason
            continue
        chosen.append(evaluation)
    return SelectedEvaluations(model=model, evaluations=tuple(chosen), excluded=excluded)


def plan_evaluations(
    policy: Policy,
    selected: SelectedEvaluations,
    *,
    limit: int | None = None,
    records_prefix: str | None = None,
) -> tuple[PlannedEvaluation, ...]:
    """Resolve each selected evaluation into its canonical identity and inputs digest in one pass."""
    if not selected.evaluations:
        return ()
    model = selected.model
    platform = default_platform(model)
    accelerator = MARIN_EVAL_HARDWARE.select(model, platform, None)
    if records_prefix:
        prefix = records_prefix if "://" in records_prefix else os.path.abspath(records_prefix)
    else:
        prefix = CW_RECORDS_PREFIX if accelerator.target_cluster else DEFAULT_RECORDS_PREFIX
    model_ref = model_ref_for(model)
    build_spec = inference_build_spec(model.serve, platform)
    checkpoint_hash = checkpoint_digest(model.location) if "://" in model.location else None
    model_format = prompt_format(model)
    planned: list[PlannedEvaluation] = []
    for evaluation in selected.evaluations:
        variant = selection_dataset(evaluation, model_format)
        protocol = resolve_selection(evaluation, model_format)
        settings = settings_for(evaluation, protocol, model, limit, None, None, None, None)
        eval_ref = record_ref_for(evaluation, protocol, settings, agent_ref_for(protocol, model, settings))
        digest = compute_inputs_digest(
            model_ref=model_ref,
            eval_ref=eval_ref,
            eval_runtime=CURATED_EVAL_RUNTIME,
            inference_build=build_spec,
            accelerator=accelerator.label,
            checkpoint_digest=checkpoint_hash,
        )
        planned.append(
            PlannedEvaluation(
                selection=evaluation,
                model=model,
                model_ref=model_ref,
                eval_ref=eval_ref,
                eval_runtime=CURATED_EVAL_RUNTIME,
                records_prefix=prefix,
                inputs_digest=digest,
                base=run_base(policy.version, model.name, evaluation.name, digest),
                protocol_context_window=variant.protocol.context_window,
            )
        )
    return tuple(planned)


def _carried_run_meets_infra_cap(run: ReleasedRun, max_infra: float) -> bool:
    try:
        scored = score_curated_record(read_record(record_path(run.records_prefix, run.run_id)))
    except FileNotFoundError:
        return False
    return bool(scored.coverage) and not any(
        infra_error_limit_exceeded(coverage, max_infra) for coverage in scored.coverage.values()
    )


def carried_runs(
    policy: Policy,
    model_name: str,
    planned: Collection[PlannedEvaluation],
    *,
    baseline: bool,
    base_release: PolicyRelease | None,
) -> dict[str, ReleasedRun]:
    """Return base-release runs whose inputs digest matches ``planned`` and meets ``policy``'s infra-error cap."""
    if policy.base is None or not baseline or base_release is None or not planned:
        return {}
    by_eval = {run.evaluation: run for run in base_release.runs if run.model == model_name}
    carried: dict[str, ReleasedRun] = {}
    for item in planned:
        run = by_eval.get(item.name)
        if run is None or run.inputs_digest != item.inputs_digest:
            continue
        is_agent = item.eval_ref.curated is not None and item.eval_ref.curated.agent is not None
        policy_cap = policy.thresholds.max_infra_failure_fraction(agent=is_agent)
        base_cap = (
            base_release.max_agent_infra_failure_fraction if is_agent else base_release.max_chat_infra_failure_fraction
        )
        if policy_cap < base_cap and not _carried_run_meets_infra_cap(run, policy_cap):
            continue
        carried[item.name] = run.model_copy(update={"carried_from": run.carried_from or policy.base})
    return carried


def discover_runs(records_prefix: str, bases: Collection[str]) -> dict[str, tuple[FoundRun, ...]]:
    """Discover policy runs for ``bases``, returning ``{base: tuple[FoundRun, ...]}`` sorted by checkout and attempt."""
    base_set = set(bases)
    if not base_set:
        return {}
    matching = [
        parsed
        for run_id in list_run_dirs(records_prefix)
        if (parsed := PolicyRunId.try_parse(run_id)) is not None and parsed.base in base_set
    ]

    def _load(parsed: PolicyRunId) -> FoundRun:
        run_id = parsed.format()
        try:
            record = read_record(record_path(records_prefix, run_id))
        except FileNotFoundError:
            record = None
        step = StatusFile(prefix_join(records_prefix, run_id), "policy-discover")
        step_status = step.status
        return FoundRun(
            parsed=parsed,
            record=record,
            step_succeeded=(step_status == STATUS_SUCCESS),
            step_running=(step_status == STATUS_RUNNING and step.active_lock_holder() is not None),
        )

    by_base: dict[str, list[FoundRun]] = {base: [] for base in base_set}
    if matching:
        workers = min(_MAX_DISCOVERY_WORKERS, len(matching))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for found in pool.map(_load, matching):
                by_base[found.parsed.base].append(found)
    return {
        base: tuple(sorted(runs, key=lambda run: (run.parsed.checkout, run.parsed.attempt)))
        for base, runs in by_base.items()
    }


def decide(
    runs: tuple[FoundRun, ...],
    planned: PlannedEvaluation,
    policy: Policy,
    checkout: CheckoutState,
    rerun: Collection[str],
    *,
    required_commit: str | None = None,
) -> LaunchDecision:
    """Decide whether to skip, block, resume, or start a new attempt for one evaluation."""
    here = sorted(
        (run for run in runs if run.parsed.checkout == checkout.label),
        key=lambda run: run.parsed.attempt,
    )
    if named := [run for run in runs if run.run_id in rerun]:
        if len(named) > 1:
            raise ValueError(f"--rerun matched multiple runs for {planned.name}: {[run.run_id for run in named]}")
        target = named[0]
        if target.record is None:
            raise ValueError(f"{target.run_id} has not finished")
        check = check_record(target.record, planned, policy, step_succeeded=target.step_succeeded)
        if check.verdict is Verdict.VALID and not check.warnings:
            raise ValueError(f"{target.run_id} is valid; only an invalid or flagged run can be rerun")
        return SubmitRun(attempt=here[-1].parsed.attempt + 1 if here else 1, replaces=target.run_id)
    compliant_pool = (
        tuple(
            run
            for run in runs
            if run.parsed.commit == required_commit[:12]
            and (run.record is None or run.record.provenance.git_sha == required_commit)
        )
        if required_commit is not None
        else runs
    )
    if (hit := newest_compliant(compliant_pool, planned, policy)) is not None:
        return SkipCompliant(run=hit[0], check=hit[1])
    if not here:
        return SubmitRun(attempt=1)
    newest = here[-1]
    if newest.step_running:
        return SkipRunning(run=newest)
    if newest.record is not None and newest.record.status is RunStatus.SUCCEEDED:
        check = check_record(newest.record, planned, policy, step_succeeded=newest.step_succeeded)
        return BlockedInvalid(run=newest, check=check)
    return SubmitRun(attempt=newest.parsed.attempt)


@dataclass(frozen=True)
class ServerGroup:
    """Evaluations sharing one inference server and whether they run agent episodes."""

    evaluations: tuple[EvaluationSelection, ...]
    agent: bool


def _split_by_judge_key(evaluations: Collection[EvaluationSelection]) -> tuple[tuple[EvaluationSelection, ...], ...]:
    keyed: dict[tuple[str, ...], list[EvaluationSelection]] = {}
    for evaluation in evaluations:
        if evaluation.run.judge_api_key:
            keyed.setdefault(evaluation.run.judge_api_key, []).append(evaluation)
    parts = list(keyed.values()) or [[]]
    first_group_names = {evaluation.name for evaluation in parts[0]}
    parts[0] = [
        evaluation
        for evaluation in evaluations
        if not evaluation.run.judge_api_key or evaluation.name in first_group_names
    ]
    return tuple(tuple(part) for part in parts if part)


def server_groups(
    evaluations: Collection[EvaluationSelection],
    *,
    agent_evaluations: Collection[str] = (),
    dedicated_evaluations: Collection[str] = (),
) -> tuple[ServerGroup, ...]:
    """Split evaluations across servers by dedicated isolation, agent vs. non-agent workload, and judge API keys."""
    agent_names = set(agent_evaluations)
    dedicated_names = set(dedicated_evaluations)
    dedicated = [evaluation for evaluation in evaluations if evaluation.name in dedicated_names]
    shared = [evaluation for evaluation in evaluations if evaluation.name not in dedicated_names]
    non_agent = [evaluation for evaluation in shared if evaluation.name not in agent_names]
    agent = [evaluation for evaluation in shared if evaluation.name in agent_names]
    return (
        *(ServerGroup(group, agent=False) for group in _split_by_judge_key(non_agent)),
        *(ServerGroup(group, agent=True) for group in _split_by_judge_key(agent)),
        *(ServerGroup((evaluation,), agent=evaluation.name in agent_names) for evaluation in dedicated),
    )


def plan_launch(
    policy: Policy,
    model: ModelConfig,
    *,
    baseline: bool,
    checkout: CheckoutState,
    evaluations: Collection[str] | None = None,
    rerun: Collection[str] = (),
    base_release: PolicyRelease | None = None,
    released_commit: str | None = None,
    limit: int | None = None,
    priority_band: int = job_pb2.PRIORITY_BAND_BATCH,
    federated_cluster: str | None = None,
    records_prefix: str | None = None,
    secret_refs: tuple[str, ...] = (),
    tags: JobTags = JobTags(),
) -> ModelLaunchPlan:
    """Resolve evaluations, inspect existing runs, and build launch batches once."""
    selected = select_evaluations(policy, model, baseline=baseline, names=evaluations)
    planned = plan_evaluations(policy, selected, limit=limit, records_prefix=records_prefix)
    carried = carried_runs(policy, model.name, planned, baseline=baseline, base_release=base_release)
    remaining = tuple(item for item in planned if item.name not in carried)
    runs_by_base = discover_runs(remaining[0].records_prefix, [item.base for item in remaining]) if remaining else {}
    required_commit = released_commit if released_commit is not None and not baseline else None
    decisions: dict[str, LaunchDecision] = {}
    for item in planned:
        if item.name in carried:
            decisions[item.name] = SkipCarried(run=carried[item.name])
        else:
            decisions[item.name] = decide(
                runs_by_base[item.base], item, policy, checkout, rerun, required_commit=required_commit
            )
    to_submit = {
        item.name: (
            item.selection,
            PolicyRunId.make(
                version=policy.version,
                model=model.name,
                evaluation=item.name,
                inputs_digest=item.inputs_digest,
                commit=checkout.commit,
                dirty_tree=checkout.dirty_tree,
                attempt=decision.attempt,
            ).format(),
        )
        for item in planned
        if isinstance((decision := decisions[item.name]), SubmitRun)
    }
    batches: list[EvaluationBatch] = []
    if to_submit:
        platform = default_platform(model)
        provenance = LaunchProvenance(
            git_sha=checkout.commit,
            git_dirty=checkout.dirty,
            launch_host=socket.gethostname(),
        )
        agent_evals = {
            item.name
            for item in planned
            if item.eval_ref.curated is not None and item.eval_ref.curated.agent is not None
        }
        max_infra_by_eval = {
            item.name: policy.thresholds.max_infra_failure_fraction(agent=item.name in agent_evals) for item in planned
        }
        for group in server_groups(
            [selection for selection, _ in to_submit.values()],
            agent_evaluations=agent_evals,
            dedicated_evaluations=policy.dedicated_server_evaluations,
        ):
            spec = LaunchSpec(
                model=model,
                evals=group.evaluations,
                platform=platform,
                accelerator=None,
                limit=limit,
                records_prefix=records_prefix,
                submission_cluster=EVALUATION_CONTROLLER_CLUSTER,
                federated_cluster=federated_cluster,
                priority_band=priority_band,
                default_seed=None,
                max_concurrent=policy.agent_evaluations_per_server if group.agent else policy.evaluations_per_server,
                version=policy.version,
                run_ids={selection.name: to_submit[selection.name][1] for selection in group.evaluations},
                provenance=provenance,
                description=f"{policy.version} {'smoke' if limit is not None else 'full'} run of {model.name}",
                tags=tags,
                secret_refs=secret_refs,
                max_infra_failure_fractions={
                    selection.name: max_infra_by_eval[selection.name] for selection in group.evaluations
                },
            )
            batches.append(prepare_evaluation_batch(spec))
    return ModelLaunchPlan(
        model=model,
        excluded=selected.excluded,
        decisions=decisions,
        batches=tuple(batches),
    )


def record_model(policy: Policy, record: EvalRunRecord) -> TargetModel:
    """Resolve the prepared model and baseline flag for a recorded run."""
    if record.model.name in policy.baselines:
        baseline = policy.baseline(record.model.name)
        if baseline.location != record.model.location:
            raise ValueError(
                f"{record.run_id} ran {record.model.location} as {record.model.name}, "
                f"which {policy.version} declares at {baseline.location}"
            )
        return TargetModel(model=prepare_model(baseline), baseline=True)
    config = record.model.source_config or record.model.config
    if config is None:
        raise ValueError(f"{record.run_id}: record contains no model config")
    decoded = draccus.decode(ModelConfig, config.model_dump(mode="json"))
    return TargetModel(model=prepare_model(decoded), baseline=False)
