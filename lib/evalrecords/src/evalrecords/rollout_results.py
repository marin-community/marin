# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read logical evaluation trials, coverage and benchmark scores from a single archive snapshot."""

import json
import math
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from finestore.eval import ARCHIVE_SAMPLES_TABLE
from finestore.reader import ReadView
from taskcompendium.evaluation.selection import SELECTIONS_TABLE, SelectionStatus
from taskcompendium.evaluation.spec import EVALUATION_SCHEMA_VERSION, EvaluationProtocol, SummaryKind, TrialAggregation
from taskcompendium.identity import canonical_sha256

from evalrecords.policy_runs import infra_error_limit_exceeded
from evalrecords.records import (
    BenchmarkMetadataRef,
    BenchmarkMetricRef,
    EvalRunRecord,
    EvalTaskRef,
    MetricKind,
    PromptFormat,
    ResolvedEvaluationSelection,
    TaskCoverage,
)
from evalrecords.rollout_attempts import ATTEMPTS_TABLE, RUN_OBJECT

SCORED_OUTCOMES = frozenset({"graded", "submission_failure"})
# Bump only when earlier scores stop being comparable; it enters every benchmark's identity.
SUMMARY_REVISION = "2026.11.08.1"
# Bump when a stored root's summary changes but stays comparable; Evaldash then rescores every known root.
SCORE_REVISION = "2026.12.14.1"
# rolloutengine's stop reasons for rollouts that hit a token limit or turn-time limit.
LENGTH_STOP_REASON = "length"
TIMEOUT_STOP_REASON = "total_turn_timeout"
TOOL_TIME_STOP_REASON = "total_tool_time"
TIMEOUT_STOP_REASONS = frozenset({TIMEOUT_STOP_REASON, TOOL_TIME_STOP_REASON})


def upgraded_protocol(payload: Any) -> Any:
    """Upgrade a stored schema-3 protocol descriptor to schema 4 before validation.

    Curated runs recorded before the measured population wrote a hand-written
    ``expected_population`` into their protocol descriptors. It is not a
    measurement, and schema 4 has no such field, so the upgrade drops it and
    rebases the version. Published corpora do not go through this upgrade;
    they are re-published under schema 4.
    """
    if isinstance(payload, dict):
        payload = dict(payload)
        if payload.get("schema_version") == 3:
            payload.pop("expected_population", None)
            payload["schema_version"] = EVALUATION_SCHEMA_VERSION
    return payload


def terminal_attempts(reader: ReadView, *, columns: Sequence[str] | None = None) -> dict[tuple[str, str, int], dict]:
    """Choose the latest finished attempt for each logical trial, including failed grades."""
    latest = {}
    for row in reader.iter_rows(ATTEMPTS_TABLE, columns=columns):
        if row["phase"] != "finished":
            continue
        key = (row["dataset"], row["source_row"], row["trial"])
        if key not in latest or row["retry"] > latest[key]["retry"]:
            latest[key] = row
    return latest


def logical_samples(
    reader: ReadView, *, task: str | None = None, columns: Sequence[str] | None = None
) -> Iterator[dict]:
    """Yield the sample from the latest finished attempt of each logical trial."""
    trials = {
        (f"{row['dataset']}/{row['trial']}/{row['retry']}", row["task_id"])
        for row in terminal_attempts(
            reader, columns=("dataset", "source_row", "task_id", "trial", "retry", "phase")
        ).values()
    }
    where = [("task", "==", task)] if task is not None else None
    for row in reader.iter_rows(ARCHIVE_SAMPLES_TABLE, columns=columns, where=where):
        if (row["trial_id"], row["doc_id"]) in trials:
            yield row


def evaluation_coverage(reader: ReadView) -> dict[str, TaskCoverage]:
    """Count declared, selected and scored trials without enlarging denominators on retry."""
    payload = reader.read_blob(RUN_OBJECT)
    assert payload is not None
    run = json.loads(payload)
    attempts = terminal_attempts(reader)
    samples = {(row["trial_id"], row["doc_id"]): row for row in logical_samples(reader)}
    selected = defaultdict(set)
    decided = defaultdict(set)
    for row in reader.iter_rows(SELECTIONS_TABLE):
        if row["status"] == SelectionStatus.SELECTED:
            selected[row["dataset"]].add(row["source_row"])
        if row["status"] != SelectionStatus.UNINSPECTED:
            decided[row["dataset"]].add(row["source_row"])
    groups = defaultdict(list)
    for entry in run["datasets"]:
        protocol = EvaluationProtocol.model_validate(upgraded_protocol(entry["protocol"]))
        groups[protocol.benchmark].append((entry, protocol))
    coverage = {}
    for name, entries in groups.items():
        datasets = {entry["dataset"] for entry, _ in entries}
        rows = [row for row in attempts.values() if row["dataset"] in datasets]
        primary = next(metric for metric in entries[0][1].metrics if metric.name == entries[0][1].primary_metric)
        errors = defaultdict(int)
        scored, correct = 0, 0
        for attempt in rows:
            if attempt["outcome"] not in SCORED_OUTCOMES:
                errors[attempt["outcome"] or "unfinished"] += 1
                continue
            sample = samples[(f"{attempt['dataset']}/{attempt['trial']}/{attempt['retry']}", attempt["task_id"])]
            observed = dict(sample["metrics"] or {})
            value = observed.get(primary.name, (sample["grading"] or {}).get("score"))
            if value is None:
                errors["ungraded"] += 1
                continue
            scored += 1
            correct += value == 1
        attempted = sum(len(selected[entry["dataset"]]) * protocol.trials.count for entry, protocol in entries)
        errors["unfinished"] += max(0, attempted - len(rows))
        undecided = sum(max(0, entry["manifest"]["rows"] - len(decided[entry["dataset"]])) for entry, _ in entries)
        coverage[name] = TaskCoverage(
            n_benchmark=sum(entry["manifest"]["rows"] * protocol.trials.count for entry, protocol in entries),
            n_attempted=attempted,
            n_scored=scored,
            n_correct=correct if primary.kind == "binary" else None,
            n_undecided=undecided,
            errors={name: count for name, count in errors.items() if count},
        )
    return coverage


def _reduce(values: list[tuple[str, float, float]], kind: SummaryKind) -> tuple[float, float | None]:
    total_weight = sum(weight for _, _, weight in values)
    mean = sum(value * weight for _, value, weight in values) / total_weight
    by_source = defaultdict(float)
    for source, value, weight in values:
        by_source[source] += weight * (value - mean)
    count = len(by_source)
    stderr = (
        math.sqrt(count / (count - 1) * sum(value**2 for value in by_source.values())) / total_weight
        if count > 1
        else None
    )
    if kind is SummaryKind.PERPLEXITY:
        value = math.exp(-mean)
        return value, None if stderr is None else value * stderr
    return mean, stderr


def _best_trials(observations: list[tuple[str, float, float]], trials: int) -> list[tuple[str, float, float]]:
    """One observation per item whose trials all scored, at its best trial's value."""
    items: dict[str, tuple[float, float, int]] = {}
    for source, value, weight in observations:
        best, first_weight, scored = items.get(source, (value, weight, 0))
        items[source] = (max(best, value), first_weight, scored + 1)
    return [(source, value, weight) for source, (value, weight, scored) in items.items() if scored == trials]


def metric_trial_reduction(protocol: EvaluationProtocol, name: str) -> tuple[SummaryKind, int | None]:
    """Return the metric summary and the required trial count when selecting the best trial per row."""
    metric = next(metric for metric in protocol.metrics if metric.name == name)
    summary = protocol.summary
    if summary is SummaryKind.PERPLEXITY and not any(
        item.name == name and item.scoring == "log_likelihood" for item in protocol.likelihood_metrics
    ):
        summary = SummaryKind.MEAN
    return summary, protocol.trials.count if metric.trial_aggregation is TrialAggregation.MAX else None


def summarize_trials(
    observations: list[tuple[str, float, float]], summary: SummaryKind, best_of: int | None
) -> tuple[float, float | None] | None:
    """Apply the metric's trial and summary rules to the available observations."""
    if best_of is not None:
        observations = _best_trials(observations, best_of)
    return _reduce(observations, summary) if observations else None


def _stop_reason_summary(prefix: str, stop_reasons: list[str | None]) -> dict[str, float]:
    """Count scored attempts that stopped at a token or turn-time limit when every attempt recorded a stop reason."""
    if not stop_reasons or None in stop_reasons:
        return {}
    total = len(stop_reasons)
    length_count = stop_reasons.count(LENGTH_STOP_REASON)
    timeout_count = sum(reason in TIMEOUT_STOP_REASONS for reason in stop_reasons)
    return {
        f"{prefix}length_stop_count": length_count,
        f"{prefix}length_stop_fraction": length_count / total,
        f"{prefix}timeout_stop_count": timeout_count,
        f"{prefix}timeout_stop_fraction": timeout_count / total,
    }


def _benchmark_summary(
    protocol: EvaluationProtocol,
    datasets: list[str],
    attempts: dict[tuple[str, str, int], dict],
    samples: dict[tuple[str, str], dict],
    results_path: str,
    primary_trials: dict[tuple[str, str, int], tuple[float, float]] | None,
) -> dict[str, float]:
    """Reduce one benchmark's declared metrics, with standard errors, per-group scores, and stop-reason summaries."""
    log_likelihoods = {metric.name for metric in protocol.likelihood_metrics if metric.scoring == "log_likelihood"}
    if protocol.summary is SummaryKind.PERPLEXITY and not log_likelihoods:
        raise ValueError(f"Perplexity summary requires declared log-likelihood metrics for {protocol.benchmark}")
    reductions = {metric.name: metric_trial_reduction(protocol, metric.name) for metric in protocol.metrics}
    values = defaultdict(list)
    group_values = defaultdict(lambda: defaultdict(list))
    stop_reasons: list[str | None] = []
    group_stop_reasons: defaultdict[str, list[str | None]] = defaultdict(list)
    for key, attempt in attempts.items():
        if attempt["dataset"] not in datasets or attempt["outcome"] not in SCORED_OUTCOMES:
            continue
        sample = samples[(f"{attempt['dataset']}/{attempt['trial']}/{attempt['retry']}", attempt["task_id"])]
        observed = dict(sample["metrics"] or {})
        if protocol.primary_metric not in observed:
            score = (sample["grading"] or {}).get("score")
            if score is None:
                continue
            observed[protocol.primary_metric] = score
        weights = {}
        if protocol.summary is SummaryKind.WEIGHTED_MEAN:
            grade = json.loads(sample["grading"]["detail"])
            weights = grade["detail"].get("metric_weights", {})
        sample_groups = json.loads(sample["doc"] or "{}").get("groups", {})
        # Result roots written before attempts recorded stop reasons have no such column.
        stop_reason = attempt.get("stop_reason")
        stop_reasons.append(stop_reason)
        for group, label in sample_groups.items():
            group_stop_reasons[f"{group}={label}"].append(stop_reason)
        for metric in protocol.metrics:
            if metric.name not in observed:
                continue
            value = observed[metric.name]
            if not math.isfinite(value):
                raise ValueError(f"Non-finite metric {metric.name} in {results_path}")
            weight = weights.get(metric.name, 1) if protocol.summary is SummaryKind.WEIGHTED_MEAN else 1
            if weight <= 0:
                raise ValueError(f"Non-positive metric weight for {metric.name}")
            if primary_trials is not None and metric.name == protocol.primary_metric:
                primary_trials[key] = (value, weight)
            datum = (attempt["dataset"] + ":" + attempt["source_row"], value, weight)
            values[metric.name].append(datum)
            for group, label in sample_groups.items():
                group_values[f"{group}={label}"][metric.name].append(datum)
    summary = {}
    for metric, observations in values.items():
        reduced = summarize_trials(observations, *reductions[metric])
        if reduced is None:
            continue
        summary[metric], stderr = reduced
        if stderr is not None:
            summary[metric + "_stderr"] = stderr
    if protocol.summary is SummaryKind.CLASSIFICATION and summary:
        attempted = summary.get("accuracy", 0) + summary.get("incorrect", 0)
        accuracy = summary.get("accuracy", 0)
        summary["accuracy_given_attempted"] = accuracy / attempted if attempted else 0
        summary["f1"] = 2 * accuracy / (1 + attempted)
    for group, group_metrics in group_values.items():
        for metric, observations in group_metrics.items():
            if (reduced := summarize_trials(observations, *reductions[metric])) is not None:
                summary[f"{group}/{metric}"] = reduced[0]
    summary.update(_stop_reason_summary("", stop_reasons))
    for group, reasons in group_stop_reasons.items():
        summary.update(_stop_reason_summary(f"{group}/", reasons))
    return summary


def _task_ref(name: str, protocol: EvaluationProtocol, manifests: list[dict], coverage: TaskCoverage) -> EvalTaskRef:
    """Describe one benchmark's metrics, population and corpus identity for comparison."""
    primary = next(metric for metric in protocol.metrics if metric.name == protocol.primary_metric)
    # Physical manifests include regional paths and conversion timing. The curation
    # identity binds source, compiler, grader and protocol independently of placement.
    identities = [manifest.get("curation_identity") for manifest in manifests]
    known = sorted(identity for identity in identities if identity is not None)
    return EvalTaskRef(
        name=name,
        num_fewshot=protocol.num_fewshot,
        benchmark=BenchmarkMetadataRef(
            schema_version=1,
            task=name,
            primary_metric=protocol.primary_metric,
            metric_kind=MetricKind(primary.kind),
            metrics=tuple(
                BenchmarkMetricRef(
                    name=metric.name,
                    source_name=metric.name,
                    kind=MetricKind(metric.kind),
                    higher_is_better=metric.higher_is_better,
                )
                for metric in protocol.metrics
            ),
            n_benchmark=coverage.n_benchmark,
            n_attempted=coverage.n_attempted,
            requires_judge=protocol.requires_judge,
            identity=(
                canonical_sha256({"corpora": known, "summary_revision": SUMMARY_REVISION})
                if len(known) == len(identities)
                else None
            ),
            source={
                "dataset": ",".join(manifest["source_dataset"] for manifest in manifests),
                "revision": ",".join(manifest["source_revision"] for manifest in manifests),
                "split": "eval",
            },
        ),
    )


def _published_selection(
    selection: ResolvedEvaluationSelection | None,
    protocols: dict[str, EvaluationProtocol],
    manifests: dict[str, dict],
    groups: dict[str, list[str]],
) -> ResolvedEvaluationSelection | None:
    """Check a recorded selection against its single published benchmark, or recover it from the corpus."""
    if selection is not None and len(groups) != 1:
        raise ValueError("A benchmark selection requires exactly one declared benchmark")
    if len(groups) != 1:
        return selection
    benchmark, datasets = next(iter(groups.items()))
    protocol = protocols[datasets[0]]
    presets = {manifests[dataset].get("protocol_name") for dataset in datasets}
    if len(presets) != 1 or None in presets:
        return selection
    form = {"chat_generation": PromptFormat.CHAT, "text_generation": PromptFormat.COMPLETION}.get(protocol.operation)
    published = ResolvedEvaluationSelection(
        benchmark=benchmark, protocol=next(iter(presets)), num_fewshot=protocol.num_fewshot, prompt_format=form
    )
    if selection is not None and (
        (selection.benchmark, selection.protocol, selection.num_fewshot, selection.prompt_format)
        != (published.benchmark, published.protocol, published.num_fewshot, published.prompt_format)
        or selection.trials not in (None, protocol.trials.count)
    ):
        raise ValueError("Recorded evaluation selection differs from the published corpus protocol")
    return selection or published


@dataclass(frozen=True)
class BenchmarkScores:
    """One benchmark's summary protocol, dataset snapshots, reduced metrics and trial coverage in an archive."""

    protocol: EvaluationProtocol
    datasets: tuple[str, ...]
    metrics: dict[str, float]
    coverage: TaskCoverage
    primary_trials: dict[tuple[str, str, int], tuple[float, float]] | None = None


def benchmark_scores(reader: ReadView, *, include_trials: bool = False) -> dict[str, BenchmarkScores]:
    """Reduce each benchmark's declared metrics over the latest finished attempt per logical trial.

    Each metric is reduced with its protocol's summary kind. The archive must hold a run descriptor.
    """
    payload = reader.read_blob(RUN_OBJECT)
    assert payload is not None
    protocols = {
        entry["dataset"]: EvaluationProtocol.model_validate(upgraded_protocol(entry["protocol"]))
        for entry in json.loads(payload)["datasets"]
    }
    attempts = terminal_attempts(reader)
    samples = {(row["trial_id"], row["doc_id"]): row for row in logical_samples(reader)}
    coverage = evaluation_coverage(reader)
    groups = defaultdict(list)
    for dataset, protocol in protocols.items():
        groups[protocol.benchmark].append(dataset)
    scores = {}
    for name, datasets in groups.items():
        protocol = protocols[datasets[0]]
        for dataset in datasets[1:]:
            other = protocols[dataset]
            if other.model_dump() != protocol.model_dump():
                raise ValueError(f"Inconsistent summary protocols for benchmark {name}")
        primary_trials = {} if include_trials else None
        scores[name] = BenchmarkScores(
            protocol,
            tuple(datasets),
            _benchmark_summary(protocol, datasets, attempts, samples, reader.root, primary_trials),
            coverage[name],
            primary_trials,
        )
    return scores


def partial_scores_acceptable(reader: ReadView, max_infra_failure_fraction: float) -> bool:
    """Return whether every benchmark in ``reader`` has a primary metric and infra errors within budget."""
    if max_infra_failure_fraction <= 0.0:
        return False
    payload = reader.read_blob(RUN_OBJECT)
    if payload is None:
        return False
    run = json.loads(payload)
    groups: dict[str, list[tuple[dict, EvaluationProtocol]]] = defaultdict(list)
    for entry in run["datasets"]:
        protocol = EvaluationProtocol.model_validate(upgraded_protocol(entry["protocol"]))
        groups[protocol.benchmark].append((entry, protocol))
    if not groups:
        return False

    latest = terminal_attempts(
        reader, columns=("dataset", "source_row", "task_id", "trial", "retry", "phase", "outcome")
    )
    selected: dict[str, set[str]] = defaultdict(set)
    for row in reader.iter_rows(SELECTIONS_TABLE, columns=("dataset", "source_row", "status")):
        if row["status"] == SelectionStatus.SELECTED:
            selected[row["dataset"]].add(row["source_row"])
    sample_metrics = {
        (row["trial_id"], row["doc_id"]): (dict(row["metrics"] or {}), (row["grading"] or {}).get("score"))
        for row in logical_samples(reader, columns=("trial_id", "doc_id", "metrics", "grading"))
    }

    for entries in groups.values():
        protocol = entries[0][1]
        datasets = {entry["dataset"] for entry, _ in entries}
        rows = [row for row in latest.values() if row["dataset"] in datasets]
        attempted = sum(
            len(selected[entry["dataset"]]) * entry_protocol.trials.count for entry, entry_protocol in entries
        )
        if attempted <= 0 or len(rows) < attempted:
            return False
        primary_metric = next(metric for metric in protocol.metrics if metric.name == protocol.primary_metric)
        infra_errors = 0
        scored_trials_per_item: dict[tuple[str, str], int] = defaultdict(int)
        scored_total = 0
        for attempt in rows:
            outcome = attempt["outcome"]
            if outcome not in SCORED_OUTCOMES:
                infra_errors += outcome == "infra_error"
                continue
            sample_key = (f"{attempt['dataset']}/{attempt['trial']}/{attempt['retry']}", attempt["task_id"])
            if sample_key not in sample_metrics:
                continue
            observed, grade_score = sample_metrics[sample_key]
            value = observed.get(primary_metric.name, grade_score)
            if value is None or not math.isfinite(value):
                continue
            scored_total += 1
            scored_trials_per_item[(attempt["dataset"], attempt["source_row"])] += 1
        has_primary = (
            any(count == protocol.trials.count for count in scored_trials_per_item.values())
            if primary_metric.trial_aggregation is TrialAggregation.MAX
            else scored_total > 0
        )
        if not has_primary:
            return False
        coverage = TaskCoverage(
            n_benchmark=attempted,
            n_attempted=attempted,
            n_scored=scored_total,
            errors={"infra_error": infra_errors} if infra_errors else {},
        )
        if infra_error_limit_exceeded(coverage, max_infra_failure_fraction):
            return False
    return True


def _archive_context_window(run: dict[str, Any]) -> int | None:
    raw_window = run.get("config", {}).get("model", {}).get("context_window")
    return raw_window if isinstance(raw_window, int) and not isinstance(raw_window, bool) and raw_window > 0 else None


def score_curated_record(record: EvalRunRecord) -> EvalRunRecord:
    """Derive benchmark scores from one FineStore snapshot, leaving the producer record unchanged.

    Reduces each benchmark's declared metrics with its protocol's summary kind over the latest
    finished attempt per logical trial. Non-curated records are returned unchanged.
    """
    if record.evaluation.curated is None:
        return record
    reader = ReadView(record.results_path)
    payload = reader.read_blob(RUN_OBJECT)
    if payload is None:
        return record
    run = json.loads(payload)
    manifests = {entry["dataset"]: entry["manifest"] for entry in run["datasets"]}
    scores = benchmark_scores(reader)
    metrics = {name: score.metrics for name, score in scores.items()}
    tasks = [
        _task_ref(name, score.protocol, [manifests[dataset] for dataset in score.datasets], score.coverage)
        for name, score in scores.items()
    ]
    selection = _published_selection(
        record.evaluation.curated.selection,
        {dataset: score.protocol for score in scores.values() for dataset in score.datasets},
        manifests,
        {name: list(score.datasets) for name, score in scores.items()},
    )
    return record.model_copy(
        update={
            "metrics": metrics,
            "canonical_metrics": metrics,
            "coverage": {name: score.coverage for name, score in scores.items()},
            "evaluation": record.evaluation.model_copy(
                update={
                    "tasks": tuple(tasks),
                    "curated": record.evaluation.curated.model_copy(
                        update={
                            "selection": selection,
                            "archive_context_window": _archive_context_window(run),
                        }
                    ),
                }
            ),
        }
    )
