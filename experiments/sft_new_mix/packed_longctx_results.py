# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read aggregate evaluation results for the Packed replay comparison in-region."""

import json
from collections import defaultdict

import click
from evalrecords.policy_runs import PolicyRunId
from evalrecords.records import CW_RECORDS_PREFIX, EvalRunRecord, RunStatus, read_record
from evalrecords.rollout_results import SCORED_OUTCOMES, benchmark_scores, score_curated_record, terminal_attempts
from finestore.eval import ARCHIVE_SAMPLES_TABLE
from finestore.store import DataStore
from rigging.filesystem.storage_path import StoragePath, prefix_join
from taskcompendium.evaluation.spec import SummaryKind, TrialAggregation

from experiments.sft_new_mix.packed_longctx_evals import EVAL_COMMIT, GROUPS, MODEL_NAMES

MODELS = {
    "packed": "snowball-67b-a2b-packed-sft-262k-2026-12-17",
    "pooled-nmax": "sftscale134-pooled-nmax",
    **MODEL_NAMES,
}
MODEL_LABELS = {"packed": "Packed", "pooled-nmax": "Pooled nmax", "longctx": "Long-context swap", "eot": "10/05 EOT"}
TRIVIAQA_POLICY = "marin-2026-11-20-trial"
TRIVIAQA_MODELS = frozenset(MODELS[label] for label in ("packed", "longctx", "eot"))
TRIVIAQA_VERDICT_ERROR = "Cannot read reward file: /app/verdict.json"
ATTEMPT_COLUMNS = ("dataset", "source_row", "task_id", "trial", "retry", "phase", "stop_reason", "prompt_tokens")
MRCR_BOUNDS = (16_384, 32_768, 65_536)
MRCR_BUCKETS = ("0-16k", "16k-32k", "32k-64k", "64k-131k")
LONG_COT = (
    "imo-proofbench",
    "gpqa-diamond",
    "aime24",
    "ifbench",
    "frontierscience-olympiad",
    "imo-answerbench",
    "physics-verified",
    "math500",
    "olympiadbench",
    "frontierscience-research",
    "supergpqa-2500",
)


def find_records(
    model: str, policy: str, *, include_failed_triviaqa: bool = False
) -> dict[str, tuple[str, EvalRunRecord]]:
    """Select records for this model, preferring successful attempts."""
    prefix = f"policy-{policy}-{model}-"
    include_failed_triviaqa = include_failed_triviaqa and policy == TRIVIAQA_POLICY and model in TRIVIAQA_MODELS
    records = {}
    for path in StoragePath(prefix_join(CW_RECORDS_PREFIX, f"{prefix}*/record.json")).glob():
        run_id = StoragePath(path).parent.name
        parsed = PolicyRunId.try_parse(run_id)
        if parsed is None or parsed.commit != EVAL_COMMIT[:12]:
            continue
        record = read_record(str(path))
        name = record.evaluation.name
        succeeded = record.status == RunStatus.SUCCEEDED
        eligible_failure = include_failed_triviaqa and name == "triviaqa" and record.status == RunStatus.FAILED
        if record.model.name != model or not (succeeded or eligible_failure):
            continue
        rank = (succeeded, parsed.attempt, record.created_at)
        previous = records.get(name)
        if previous is None or rank > previous[0]:
            records[name] = rank, str(path), record
    return {name: (path, record) for name, (_, path, record) in records.items()}


def measure_fail_closed_triviaqa(record: EvalRunRecord) -> dict[str, object] | None:
    """Seal trial-policy TriviaQA per #10197 when only capped completions lack a verdict."""
    parsed = PolicyRunId.try_parse(record.run_id)
    model = record.model.name
    if (
        parsed is None
        or parsed.commit != EVAL_COMMIT[:12]
        or model not in TRIVIAQA_MODELS
        or not parsed.base.startswith(f"policy-{TRIVIAQA_POLICY}-{model}-triviaqa-")
        or record.evaluation.name != "triviaqa"
        or record.status != RunStatus.FAILED
    ):
        return None

    view = DataStore(record.results_path).read_view()
    attempts = terminal_attempts(view, columns=(*ATTEMPT_COLUMNS, "outcome", "error"))
    ungraded = [row for row in attempts.values() if row["outcome"] not in SCORED_OUTCOMES]
    if not ungraded or any(
        row["outcome"] != "infra_error"
        or row["stop_reason"] != "length"
        or TRIVIAQA_VERDICT_ERROR not in (row["error"] or "")
        for row in ungraded
    ):
        return None

    summary = benchmark_scores(view)["triviaqa"]
    coverage = summary.coverage
    metric_name = summary.protocol.primary_metric
    metric = next(metric for metric in summary.protocol.metrics if metric.name == metric_name)
    total = len(attempts)
    zeroed = len(ungraded)
    if (
        coverage.n_attempted != total
        or coverage.n_scored + zeroed != total
        or coverage.errors != {"infra_error": zeroed}
        or coverage.n_scored * 10 < total * 9
        or coverage.n_correct is None
        or summary.protocol.summary != SummaryKind.MEAN
        or metric.trial_aggregation == TrialAggregation.MAX
        or metric_name != "exact_match,strict_answer"
    ):
        return None

    score = coverage.n_correct / total
    adjusted_coverage = coverage.model_copy(update={"n_scored": total, "errors": {}})
    return {
        "run_id": record.run_id,
        "metrics": {"triviaqa": {metric_name: score}},
        "primary_metrics": {"triviaqa": {"metric": metric_name, "value": score}},
        "coverage": {"triviaqa": adjusted_coverage.model_dump(mode="json")},
        "terminal_trials": total,
        "reported_stop_reasons": sum(row["stop_reason"] is not None for row in attempts.values()),
        "length_stops": sum(row["stop_reason"] == "length" for row in attempts.values()),
        "fail_closed": {
            "rule": "#10197",
            "archive_status": record.status.value,
            "graded_trials": coverage.n_scored,
            "zero_scored_trials": zeroed,
            "applied_score": 0,
            "reason": "Length-stopped completion with missing grader verdict",
        },
    }


def measure(record: EvalRunRecord) -> dict[str, object]:
    """Aggregate length stops and, for MRCR, per-bucket accuracy."""
    record = score_curated_record(record)
    view = DataStore(record.results_path).read_view()
    attempts = terminal_attempts(view, columns=ATTEMPT_COLUMNS)
    metrics = record.canonical_metrics or record.metrics
    result: dict[str, object] = {
        "run_id": record.run_id,
        "metrics": metrics,
        "primary_metrics": {
            task.name: {
                "metric": task.benchmark.primary_metric,
                "value": metrics.get(task.name, {}).get(task.benchmark.primary_metric),
            }
            for task in record.evaluation.tasks
            if task.benchmark is not None
        },
        "coverage": {name: coverage.model_dump(mode="json") for name, coverage in record.coverage.items()},
        "terminal_trials": len(attempts),
        "reported_stop_reasons": sum(row["stop_reason"] is not None for row in attempts.values()),
        "length_stops": sum(row["stop_reason"] == "length" for row in attempts.values()),
    }
    if not record.evaluation.name.startswith("mrcr"):
        return result

    trial_map = {(row["task_id"], f"{row['dataset']}/{row['trial']}/{row['retry']}"): row for row in attempts.values()}
    buckets: dict[str, list[float]] = defaultdict(list)
    for row in view.iter_rows(ARCHIVE_SAMPLES_TABLE, columns=("doc_id", "trial_id", "grading", "metrics")):
        attempt = trial_map.get((row["doc_id"], row["trial_id"]))
        if attempt is None or attempt["prompt_tokens"] is None:
            continue
        grade = (row["grading"] or {}).get("score")
        if grade is None:
            metrics = dict(row.get("metrics") or ())
            grade = next(iter(metrics.values()), None)
        if grade is not None:
            index = sum(attempt["prompt_tokens"] >= boundary for boundary in MRCR_BOUNDS)
            buckets[MRCR_BUCKETS[index]].append(float(grade))
    result["mrcr_prompt_buckets"] = {
        label: {
            "scored": len(buckets[label]),
            "score": sum(buckets[label]) / len(buckets[label]) if buckets[label] else None,
        }
        for label in MRCR_BUCKETS
    }
    return result


def result_cell(record: dict, packed: dict | None = None) -> str:
    if not record:
        return "—"
    details = []
    baseline = packed["primary_metrics"] if packed else {}
    for task, score in record["primary_metrics"].items():
        if score["value"] is None:
            continue
        metric = f"{score['metric']} {score['value']:.4f}"
        reference = baseline.get(task, {})
        if reference.get("metric") == score["metric"] and reference["value"] is not None:
            metric += f" (Δ {score['value'] - reference['value']:+.4f})"
        details.append(metric)
    denominator = record["reported_stop_reasons"]
    if denominator:
        stops = record["length_stops"]
        details.append(f"{stops}/{denominator} length stops ({stops / denominator:.1%})")
    if treatment := record.get("fail_closed"):
        details.append(
            f"{treatment['graded_trials']:,}/{record['terminal_trials']:,} graded, "
            f"{treatment['zero_scored_trials']} missing verdict(s) scored zero per {treatment['rule']}"
        )
    trace = record.get("trace_loops")
    if trace and trace["inspected_traces"]:
        loops, inspected = trace["loop_traces"], trace["inspected_traces"]
        details.append(f"{loops}/{inspected} loop flags ({loops / inspected:.1%})")
        if trace["inspected_length_traces"]:
            details.append(
                f"{trace['loop_length_traces']}/{trace['inspected_length_traces']} length-stopped traces looped"
            )
    return ", ".join(details) or "—"


def comparison_markdown(data: dict, models: list[str]) -> str:
    """Render MRCR and long reasoning first, with denominators for the stop rates."""
    header = "| Evaluation | " + " | ".join(MODEL_LABELS[model] for model in models) + " |"
    divider = "|" + " --- |" * (len(models) + 1)
    lines = [
        "# Packed Snowball replay comparison",
        "",
        "The swap preserves Packed's realized 2,231,631,872 replay positions and all three SFT allocations.",
        "",
        "## MRCR accuracy by prompt length",
        "",
        header,
        divider,
    ]
    if "eot" in models:
        lines[4:4] = ["The 10/05 EOT arm preserves Packed's original replay and all realized allocations.", ""]

    def record_cells(by_model: list[dict]) -> list[str]:
        packed = by_model[models.index("packed")]
        return [
            result_cell(record, packed if model != "packed" else None)
            for model, record in zip(models, by_model, strict=True)
        ]

    for policy in GROUPS:
        for name in ("mrcr", "mrcr-32k", "mrcr-65k"):
            by_model = [data.get(policy, {}).get(model, {}).get(name, {}) for model in models]
            if not any(by_model):
                continue
            cells = record_cells(by_model)
            lines.append(f"| {policy} / {name} / overall | {' | '.join(cells)} |")
            for bucket in MRCR_BUCKETS:
                cells = []
                for record in by_model:
                    metric = record.get("mrcr_prompt_buckets", {}).get(bucket, {})
                    score = metric.get("score")
                    cells.append(f"{score:.2%} (n={metric['scored']})" if score is not None else "—")
                lines.append(f"| {policy} / {name} / {bucket} | {' | '.join(cells)} |")

    lines.extend(("", "## Long-chain-of-thought results", "", header, divider))
    for policy in GROUPS:
        for name in LONG_COT:
            by_model = [data.get(policy, {}).get(model, {}).get(name, {}) for model in models]
            if not any(by_model):
                continue
            cells = record_cells(by_model)
            lines.append(f"| {policy} / {name} | {' | '.join(cells)} |")
    lines.extend(("", "## Other policy evaluations", "", header, divider))
    for policy, groups in GROUPS.items():
        expected = {name for group in groups for name in group.split(",")}
        for name in sorted(expected - set(LONG_COT)):
            if name.startswith("mrcr"):
                continue
            by_model = [data.get(policy, {}).get(model, {}).get(name, {}) for model in models]
            lines.append(f"| {policy} / {name} | {' | '.join(record_cells(by_model))} |")
    lines.extend(("", "Dashes mark unavailable results. Δ is the difference from Packed under the same policy."))
    if any(
        "fail_closed" in record for policy in data.values() for records in policy.values() for record in records.values()
    ):
        lines.append(
            "Under #10197, trial-policy TriviaQA scores eligible length-stopped trials with missing grader verdicts "
            "as zero. The denominator includes those trials. Sealing requires at least 90% grader coverage."
        )
    if any(
        "trace_loops" in record for policy in data.values() for records in policy.values() for record in records.values()
    ):
        lines.append(
            "A loop flag means at least 90% of five-word shingles occur at least three times in a "
            "256-, 1,024-, 4,096-, or 8,192-word tail of the reasoning or answer. The denominator includes "
            "terminal trials with usable archived text. The JSON receipt includes trace coverage."
        )
    return "\n".join(lines) + "\n"


@click.command()
@click.option("--output", required=True)
@click.option("--markdown", help="Write a Markdown comparison beside the full metrics receipt.")
@click.option("--require-longctx", is_flag=True, help="Require all 48 reportable long-context swap evaluations.")
@click.option("--require-eot", is_flag=True, help="Include the EOT arm and check that it has all 48 evaluations.")
def main(output: str, markdown: str | None, require_longctx: bool, require_eot: bool) -> None:
    """Write an aggregate comparison receipt for all available policy results."""
    data = {}
    models = {label: name for label, name in MODELS.items() if label != "eot" or require_eot}
    for policy, groups in GROUPS.items():
        expected = {name for group in groups for name in group.split(",")}
        for label, model in models.items():
            records = find_records(model, policy, include_failed_triviaqa=True)
            for name in sorted(expected & records.keys()):
                path, record = records[name]
                summary = (
                    measure(record) if record.status == RunStatus.SUCCEEDED else measure_fail_closed_triviaqa(record)
                )
                if summary is None:
                    continue
                data.setdefault(policy, {}).setdefault(label, {})[name] = {"record_path": path, **summary}
                if "mrcr_prompt_buckets" in summary or "fail_closed" in summary:
                    identity = {"policy": policy, "model": label, "eval": name}
                    kind = "fail_closed" if "fail_closed" in summary else "mrcr"
                    click.echo(f"packed_longctx_{kind} " + json.dumps({**identity, **summary}))
            reported = len(data.get(policy, {}).get(label, {}))
            click.echo(f"{policy} {label}: {reported}/{len(expected)} recorded")
    required = [name for name, enabled in (("longctx", require_longctx), ("eot", require_eot)) if enabled]
    incomplete = [
        f"{policy}/{name}"
        for name in required
        for policy, groups in GROUPS.items()
        if len(data.get(policy, {}).get(name, {})) != sum(len(group.split(",")) for group in groups)
    ]
    if incomplete:
        raise click.ClickException(f"Missing evaluations for {', '.join(incomplete)}.")
    if markdown is not None:
        StoragePath(markdown).write_text(comparison_markdown(data, list(models)))
    StoragePath(output).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
