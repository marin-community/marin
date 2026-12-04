# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic local fixtures for the eval dashboard.

Writes a small, self-contained set of ``record.json`` files and their per-sample parquet exports
under a target directory, in the exact on-disk layout the ingestor and sample reader expect. Point
the app at it with ``EVALDASH_STORE=local RECORDS_PREFIXES=<dir>`` to develop against realistic data
with no database or cluster.

The dataset is intentionally varied: several models across version cohorts, all three sample kinds
(multiple-choice, generation, agentic), and success/eval-failure/infra-failure/ungraded cases, so the
dashboard's views all have something to render. It is deterministic (fixed timestamps and values) so
regenerating it produces byte-stable records.

Run: ``python -m evaldash.fixtures <dest>`` from ``infra/marina/apps``.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta

from evalrecords.metric_selection import base_metric, declared_metric
from evalrecords.records import (
    RECORD_FILE,
    BenchmarkMetadataRef,
    BenchmarkMetricRef,
    CuratedRef,
    CuratedSettings,
    EvalRef,
    EvalRunRecord,
    EvalTaskRef,
    HarborRef,
    HardwareRef,
    MetricKind,
    ModelRef,
    Provenance,
    ResolvedEvaluationSelection,
    RunStatus,
    RunTiming,
    ServingParams,
    TaskCoverage,
    write_record,
)
from evalrecords.rollout_attempts import ATTEMPTS_TABLE, RUN_OBJECT, Attempt, AttemptPhase
from finestore.eval import (
    SAMPLES_PREFIX,
    SAMPLES_SUFFIX,
    Choice,
    EvalSample,
    EvaluationStore,
    Grading,
    Message,
    SampleKind,
    sample_to_archive_row,
    write_sample_parquet,
)
from finestore.schema import arrow_schema
from finestore.store import DataStore
from fsspec.core import url_to_fs
from rigging.filesystem.storage_path import prefix_join
from taskcompendium.evaluation.selection import SELECTIONS_TABLE, Selection
from taskcompendium.evaluation.spec import EvaluationProtocol, LikelihoodMetric, Metric, Sampling, TrialPolicy
from taskcompendium.grading_result import Outcome

# The one model with a run in every suite, so a view that compares models has a complete series.
REFERENCE_MODEL = "snowball"

USER = "dev@marin"
GIT_SHA = "0f1e2d3c4b5a69788796a5b4c3d2e1f00a1b2c3d"


def _hardware() -> HardwareRef:
    return HardwareRef(platform="tpu", accelerator="v6e-8", region_or_cluster="us-central2")


def _provenance() -> Provenance:
    return Provenance(git_sha=GIT_SHA, eval_runtime="evalchemy==0.1.0", launch_host="dev-host")


# A representative vLLM serving profile shared by the lm-eval runs; agentic and legacy runs override it
# (a longer generation budget, or None to model a run whose launcher never recorded serving params).
_DEFAULT_SERVING = ServingParams(
    tensor_parallel_size=8,
    max_model_len=4096,
    max_gen_tokens=2048,
    extra={"temperature": "0.0", "top_p": "1.0"},
)


# Match the launcher registry so local fixtures exercise variant selection.
_EVAL_FAMILIES = {"gsm8k": "gsm8k", "gsm8k-0shot": "gsm8k"}


def _lm_eval_ref(eval_name: str, num_fewshot: int) -> EvalRef:
    source_metric = base_metric(_HEADLINE[eval_name][0])
    primary_metric = {
        "acc": "accuracy",
        "acc_norm": "normalized_accuracy",
        "exact_match": "accuracy",
        "pass@1": "pass_at_1",
    }.get(source_metric, source_metric)
    benchmark = BenchmarkMetadataRef(
        schema_version=1,
        task=eval_name,
        primary_metric=primary_metric,
        metric_kind=MetricKind.BINARY,
        metrics=(
            BenchmarkMetricRef(
                name=primary_metric,
                source_name=source_metric,
                kind=MetricKind.BINARY,
                higher_is_better=True,
            ),
        ),
        n_benchmark=_FIXTURE_ITEMS,
        n_attempted=_FIXTURE_ITEMS,
    )
    return EvalRef(
        name=eval_name,
        mechanism="evalchemy",
        family=_EVAL_FAMILIES.get(eval_name),
        tasks=(
            EvalTaskRef(
                name=eval_name,
                num_fewshot=num_fewshot,
                benchmark=benchmark,
            ),
        ),
    )


def _legacy_lm_eval_ref(eval_name: str, num_fewshot: int) -> EvalRef:
    """An lm-eval record from a launcher that predates benchmark metadata.

    No declared benchmark and no canonical metrics, so the reader takes the legacy path and reads the
    harness's own metric spelling. Every stored aime24 record has this shape.
    """
    return EvalRef(
        name=eval_name,
        mechanism="evalchemy",
        family=_EVAL_FAMILIES.get(eval_name),
        tasks=(EvalTaskRef(name=eval_name, num_fewshot=num_fewshot),),
    )


def _harbor_ref(dataset: str) -> EvalRef:
    benchmark = BenchmarkMetadataRef(
        schema_version=1,
        task=dataset,
        primary_metric="reward",
        metric_kind=MetricKind.CONTINUOUS,
        metrics=(
            BenchmarkMetricRef(
                name="reward",
                source_name="reward",
                kind=MetricKind.CONTINUOUS,
                higher_is_better=True,
            ),
        ),
        n_benchmark=None,
        n_attempted=None,
    )
    return EvalRef(
        name=dataset,
        mechanism="harbor",
        tasks=(
            EvalTaskRef(
                name=dataset,
                num_fewshot=None,
                benchmark=benchmark,
            ),
        ),
        harbor=HarborRef(dataset=dataset, version="1.0", agent=dataset, env="daytona"),
    )


def _record(
    *,
    run_id: str,
    group_id: str,
    model: str,
    version: str | None,
    created_at: str,
    evaluation: EvalRef,
    status: RunStatus,
    results_path: str,
    metrics: dict[str, dict[str, float]],
    description: str | None,
    coverage: dict[str, TaskCoverage] | None = None,
    canonical_metrics: dict[str, dict[str, float]] | None = None,
    error: str | None = None,
    log_tails: dict[str, tuple[str, ...]] | None = None,
    runtime_minutes: float = 8.0,
    serving: ServingParams | None = _DEFAULT_SERVING,
) -> EvalRunRecord:
    # created_at is the terminal write time, so the run's window ends there and starts runtime_minutes
    # earlier -- enough to give the dashboard a real duration to show.
    finished = datetime.fromisoformat(created_at)
    started = finished - timedelta(minutes=runtime_minutes)
    benchmark = evaluation.tasks[0].benchmark if len(evaluation.tasks) == 1 else None
    if canonical_metrics is None and benchmark is not None:
        canonical_metrics = {}
        for task_key, task_metrics in metrics.items():
            primary = next(metric for metric in benchmark.metrics if metric.name == benchmark.primary_metric)
            picked = declared_metric(task_metrics, primary.source_name)
            value = picked[1] if picked is not None else task_metrics.get("mean_reward")
            if value is not None:
                canonical_metrics[task_key] = {benchmark.primary_metric: value}
                stderr = declared_metric(task_metrics, f"{primary.source_name}_stderr")
                if stderr is not None:
                    canonical_metrics[task_key][f"{benchmark.primary_metric}_stderr"] = stderr[1]
    if coverage is None and benchmark is not None and canonical_metrics:
        coverage = {
            task_key: TaskCoverage(
                n_benchmark=benchmark.n_benchmark,
                n_attempted=benchmark.n_attempted,
                n_scored=_FIXTURE_ITEMS,
                n_correct=(
                    round(task_metrics[benchmark.primary_metric] * _FIXTURE_ITEMS)
                    if benchmark.metric_kind is MetricKind.BINARY
                    else None
                ),
            )
            for task_key, task_metrics in canonical_metrics.items()
        }
    return EvalRunRecord(
        run_id=run_id,
        group_id=group_id,
        created_at=created_at,
        user=USER,
        version=version,
        description=description,
        model=ModelRef(name=model, location=f"gs://marin-models/{model}", backend="vllm"),
        eval=evaluation,
        hardware=_hardware(),
        status=status,
        error=error,
        results_path=results_path,
        metrics=metrics,
        canonical_metrics=canonical_metrics or {},
        coverage=coverage or {},
        jobs={"serve": f"jobs/{group_id}/serve", "eval": f"jobs/{run_id}/eval"},
        log_tails=log_tails or {},
        provenance=_provenance(),
        timing=RunTiming(started_at=started.isoformat(), finished_at=finished.isoformat()),
        serving=serving,
    )


# --------------------------------------------------------------------------------------------------
# Sample builders
# --------------------------------------------------------------------------------------------------

_MCQ_CHOICES = ("A", "B", "C", "D")


def _mcq_sample(task: str, doc_id: str, *, model_choice: int, target_choice: int, ungraded: bool = False) -> EvalSample:
    """A loglikelihood multiple-choice sample; ``ungraded`` leaves it unscored (correct is None)."""
    logls = [-3.1, -2.2, -1.4, -0.9]
    # Put the model's argmax at model_choice by making that the highest loglikelihood.
    logls[model_choice] = -0.4
    choices = [
        Choice(label=label, text=f"Option {label} for {task} {doc_id}", loglikelihood=ll, is_greedy=(i == model_choice))
        for i, (label, ll) in enumerate(zip(_MCQ_CHOICES, logls, strict=True))
    ]
    if ungraded:
        return EvalSample(
            task=task,
            doc_id=doc_id,
            kind=SampleKind.MULTIPLE_CHOICE,
            prompt_text=f"[{task}] Which option is correct for question {doc_id}?",
            choices=choices,
            model_choice=model_choice,
            target_choice=target_choice,
            grading=Grading(method="lm-eval:acc", metric=None, score=None, passed=None),
            metrics={},
            correct=None,
            doc=json.dumps({"question": f"q{doc_id}", "answer": _MCQ_CHOICES[target_choice]}),
        )
    correct = model_choice == target_choice
    score = 1.0 if correct else 0.0
    return EvalSample(
        task=task,
        doc_id=doc_id,
        kind=SampleKind.MULTIPLE_CHOICE,
        prompt_text=f"[{task}] Which option is correct for question {doc_id}?",
        choices=choices,
        model_choice=model_choice,
        target_choice=target_choice,
        grading=Grading(method="lm-eval:acc", metric="acc,none", filter=None, score=score, passed=correct),
        metrics={"acc,none": score},
        correct=correct,
        doc=json.dumps({"question": f"q{doc_id}", "answer": _MCQ_CHOICES[target_choice]}),
    )


def _attempt_evidence(index: int, score: float) -> dict:
    """A curated attempt's evidence blob: the exchange, with reasoning and usage on the model's turn."""
    answer = f"The answer is {42 if score else 0}."
    return {
        "conversations": [
            {
                "attempt_id": f"fixture-{index}",
                "rollout_id": f"fixture-{index}",
                "conversation_index": 0,
                "messages": [
                    {
                        "message": {"role": "user", "content": f"Solve problem {index}. Give the final answer."},
                        "generation": None,
                    },
                    {
                        "message": {
                            "role": "assistant",
                            "content": answer,
                            "reasoning_content": f"Problem {index} asks for a sum; adding the terms.",
                        },
                        "generation": {
                            "prompt_token_ids": [],
                            "response_token_ids": [],
                            "request_options_json": "{}",
                            "stop_reason": "stop",
                            "usage": {"prompt_tokens": 16, "completion_tokens": 8},
                        },
                    },
                ],
            }
        ]
    }


def _generation_sample(task: str, doc_id: str, *, extracted: str, target: str) -> EvalSample:
    correct = extracted.strip() == target.strip()
    score = 1.0 if correct else 0.0
    metric = _HEADLINE[task][0]
    return EvalSample(
        task=task,
        doc_id=doc_id,
        kind=SampleKind.GENERATION,
        prompt_messages=[
            Message(role="user", content=f"[{task}] Solve problem {doc_id}. Show your work and give the final answer."),
        ],
        output=f"Let me work through problem {doc_id}.\n\nThe answer is {extracted}.",
        extracted=extracted,
        target_text=target,
        grading=Grading(
            method=f"lm-eval:{metric.split(',', 1)[0]}",
            metric=metric,
            filter=metric.split(",", 1)[1] if "," in metric else None,
            score=score,
            passed=correct,
        ),
        metrics={metric: score},
        correct=correct,
        doc=json.dumps({"problem": f"problem {doc_id}", "answer": target}),
    )


def _write_trajectory(fs, results_path: str, task: str, doc_id: str, *, reward: float, errored: bool) -> str:
    """Write an ATIF trajectory JSON sibling and return its URI (under results_path)."""
    steps = [
        {
            "step_id": 0,
            "timestamp": "2026-07-20T12:00:00Z",
            "source": "user",
            "message": f"[{task}] Task {doc_id}: compute the requested value in the sandbox.",
        },
        {
            "step_id": 1,
            "source": "agent",
            "timestamp": "2026-07-20T12:00:42Z",
            "model_name": "snowball",
            "reasoning_content": "The task needs one multiplication; record the result before checking it.",
            "message": "I'll compute it step by step and run the check.",
            "tool_calls": [
                {"tool_call_id": "c1", "function_name": "python", "arguments": {"code": "print(6*7)"}},
                {
                    "tool_call_id": "c1b",
                    "function_name": "edit_file",
                    "arguments": {"path": "answer.txt", "old_str": "TODO", "new_str": "42"},
                },
            ],
            "observation": {
                "results": [
                    {"source_call_id": "c1", "content": "42\n"},
                    {"source_call_id": "c1b", "content": "edited answer.txt"},
                ]
            },
            "metrics": {"prompt_tokens": 120.0, "completion_tokens": 44.0},
        },
        {
            "step_id": 2,
            "source": "agent",
            "model_name": "snowball",
            "message": "The final answer is 42." if not errored else "",
            "observation": {
                "results": [{"source_call_id": "c2", "content": "sandbox error: tool crashed" if errored else "ok"}]
            },
            "metrics": {"prompt_tokens": 60.0, "completion_tokens": 12.0},
        },
    ]
    trajectory = {
        "schema_version": "1.0",
        "session_id": f"{task}-{doc_id}",
        "agent": {"name": task, "version": "1.0", "model_name": "snowball"},
        "steps": steps,
        "final_metrics": {"reward": reward},
    }
    uri = f"{results_path}/trajectories/{task}_{doc_id}.json"
    fs.makedirs(f"{results_path}/trajectories", exist_ok=True)
    with fs.open(uri, "w") as handle:
        handle.write(json.dumps(trajectory, indent=2))
    return uri


def _agentic_sample(
    fs, results_path: str, task: str, doc_id: str, *, reward: float, error: str | None = None
) -> EvalSample:
    solved = error is None and reward >= 0.99
    uri = _write_trajectory(fs, results_path, task, doc_id, reward=reward, errored=error is not None)
    return EvalSample(
        task=task,
        doc_id=doc_id,
        kind=SampleKind.AGENTIC,
        trajectory_uri=uri,
        target_text="42",
        grading=Grading(
            method="harbor:verifier",
            metric="reward",
            score=reward,
            passed=solved,
            detail=json.dumps({"reward": reward, "error": error}),
        ),
        metrics={"reward": reward},
        correct=solved,
        doc=json.dumps({"task_id": doc_id, "dataset": task}),
    )


def _write_samples(fs, results_path: str, task: str, samples: list[EvalSample]) -> None:
    fs.makedirs(results_path, exist_ok=True)
    dest = f"{results_path}/{SAMPLES_PREFIX}{task}_20260720{SAMPLES_SUFFIX}"
    write_sample_parquet(fs, dest, samples)


def _write_harbor_trials(fs, results_path: str, samples: list[EvalSample]) -> None:
    """Archive agentic samples as Harbor trials, each with the verifier output of its selected attempt."""
    with EvaluationStore.open(results_path, writer_id="harbor") as store:
        for sample in samples:
            trial_id = f"{sample.task}-{sample.doc_id}__fixture"
            store.add_sample(sample, trial_id=trial_id)
            trial_dir = f"{results_path}/harbor_jobs/harbor_{sample.task}_fixture/{trial_id}"
            verifier_dir = f"{trial_dir}/attempts/000/verifier"
            fs.makedirs(verifier_dir, exist_ok=True)
            with fs.open(f"{trial_dir}/result.json", "w") as handle:
                handle.write(json.dumps({"trial_relpath": f"{trial_id}/attempts/000"}))
            outcome = "PASSED" if sample.correct else "FAILED"
            with fs.open(f"{verifier_dir}/test-stdout.txt", "w") as handle:
                handle.write(
                    "tests/test_outputs.py::test_answer_file_exists PASSED\n"
                    f"tests/test_outputs.py::test_answer_matches {outcome}\n"
                    f"reward: {sample.metrics['reward']}\n"
                )
        store.seal()


def _write_broken_record(fs, dest: str) -> str:
    """Write one record.json missing ``launch_host`` and return its path."""
    run_id = "20260722-000000-legacy-mmlu-broken"
    path = f"{dest}/{run_id}/{RECORD_FILE}"
    fs.makedirs(f"{dest}/{run_id}", exist_ok=True)
    broken = {
        "run_id": run_id,
        "group_id": run_id,
        "created_at": "2026-07-22T00:00:00+00:00",
        "user": USER,
        "model": {"name": "legacy", "location": "gs://marin-models/legacy", "backend": "vllm"},
        "eval": {"name": "mmlu", "mechanism": "evalchemy", "tasks": [{"name": "mmlu", "num_fewshot": 5}]},
        "hardware": {"platform": "tpu", "accelerator": "v6e-8", "region_or_cluster": "us-central2"},
        "status": "succeeded",
        "error": None,
        "results_path": f"{dest}/{run_id}/results",
        "metrics": {"mmlu": {"acc,none": 0.5}},
        "jobs": {},
        "log_tails": {},
        "provenance": {"git_sha": "deadbeef", "evalchemy_image": "evalchemy:old"},
    }
    with fs.open(path, "w") as handle:
        handle.write(json.dumps(broken, indent=2))
    return path


# --------------------------------------------------------------------------------------------------
# Dataset assembly
# --------------------------------------------------------------------------------------------------

# (metric key, value, stderr) headline for each lm-eval task the fixtures use.
_HEADLINE = {
    "mmlu": ("acc,none", "acc_stderr,none"),
    "arc-challenge": ("acc_norm,none", "acc_norm_stderr,none"),
    "gsm8k": ("exact_match,flexible-extract", "exact_match_stderr,flexible-extract"),
    "gsm8k-0shot": ("exact_match,flexible-extract", "exact_match_stderr,flexible-extract"),
    "gsm8k-5shot": ("exact_match,flexible-extract", "exact_match_stderr,flexible-extract"),
    "humaneval": ("pass@1", "pass@1_stderr"),
    "math500": ("accuracy", None),
    "aime24": ("accuracy_avg", "accuracy_std_err"),
}


# Graded documents behind every fixture lm-eval score, as lm-eval records it beside the metrics. A
# round thousand so each three-decimal fixture score is an exact document count, and the statistics
# engine takes its binomial path rather than falling back to recorded dispersion.
_FIXTURE_ITEMS = 1000


def _lm_metrics(task: str, value: float, stderr: float | None) -> dict[str, dict[str, float]]:
    metric, stderr_key = _HEADLINE[task]
    inner = {metric: value, "sample_len": float(_FIXTURE_ITEMS)}
    if stderr_key is not None and stderr is not None:
        inner[stderr_key] = stderr
    return {task: inner}


# Evalchemy's aime24 task samples every problem ``num_repeat`` times and reports the mean over repeats
# as ``accuracy_avg`` with its standard error across repeats as ``accuracy_std_err``, not under
# lm-eval's ``<metric>_stderr``.
def _repeat_metrics(
    task: str, solved_avg: float, num_total: int, num_repeat: int, std_err: float
) -> dict[str, dict[str, float]]:
    metric, stderr_key = _HEADLINE[task]
    assert stderr_key is not None
    return {
        task: {
            "num_total": float(num_total),
            "solved_avg": solved_avg,
            metric: solved_avg / num_total,
            stderr_key: std_err,
            "num_repeat": float(num_repeat),
        }
    }


def build_fixtures(dest: str) -> list[str]:
    """Write the full fixture dataset under ``dest``; return the record paths written."""
    fs, _root = url_to_fs(dest)
    written: list[str] = []

    def emit(record: EvalRunRecord) -> None:
        written.append(write_record(record, dest))

    def results_of(run_id: str) -> str:
        return f"{dest}/{run_id}/results"

    # --- snowball 2026.07.20: a full clean launch across all suites (the reference model) ---
    grp = "snowball-2026.07.20"
    desc = "Nightly baseline sweep"
    r = f"{grp}-mmlu"
    emit(
        _record(
            run_id=r,
            group_id=grp,
            model=REFERENCE_MODEL,
            version="2026.07.20",
            created_at="2026-07-20T02:00:00+00:00",
            evaluation=_lm_eval_ref("mmlu", 5),
            status=RunStatus.SUCCEEDED,
            results_path=results_of(r),
            metrics=_lm_metrics("mmlu", 0.741, 0.011),
            description=desc,
        )
    )
    _write_samples(
        fs,
        results_of(r),
        "mmlu",
        [
            _mcq_sample("mmlu", "0", model_choice=2, target_choice=2),
            _mcq_sample("mmlu", "1", model_choice=0, target_choice=1),
            _mcq_sample("mmlu", "2", model_choice=3, target_choice=3),
            _mcq_sample("mmlu", "3", model_choice=1, target_choice=1),
            _mcq_sample("mmlu", "4", model_choice=0, target_choice=2, ungraded=True),
        ],
    )
    r = f"{grp}-arc-challenge"
    emit(
        _record(
            run_id=r,
            group_id=grp,
            model=REFERENCE_MODEL,
            version="2026.07.20",
            created_at="2026-07-20T02:05:00+00:00",
            evaluation=_lm_eval_ref("arc-challenge", 25),
            status=RunStatus.SUCCEEDED,
            results_path=results_of(r),
            metrics=_lm_metrics("arc-challenge", 0.632, 0.014),
            description=desc,
        )
    )
    _write_samples(
        fs,
        results_of(r),
        "arc-challenge",
        [_mcq_sample("arc-challenge", str(i), model_choice=i % 4, target_choice=(i * 3) % 4) for i in range(6)],
    )
    r = f"{grp}-gsm8k-0shot"
    emit(
        _record(
            run_id=r,
            group_id=grp,
            model=REFERENCE_MODEL,
            version="2026.07.20",
            created_at="2026-07-20T02:10:00+00:00",
            evaluation=_lm_eval_ref("gsm8k-0shot", 0),
            status=RunStatus.SUCCEEDED,
            results_path=results_of(r),
            metrics=_lm_metrics("gsm8k-0shot", 0.564, 0.019),
            description=desc,
        )
    )
    _write_samples(
        fs,
        results_of(r),
        "gsm8k-0shot",
        [
            _generation_sample("gsm8k-0shot", "0", extracted="42", target="42"),
            _generation_sample("gsm8k-0shot", "1", extracted="17", target="18"),
            _generation_sample("gsm8k-0shot", "2", extracted="120", target="120"),
        ],
    )
    r = f"{grp}-gsm8k"
    emit(
        _record(
            run_id=r,
            group_id=grp,
            model=REFERENCE_MODEL,
            version="2026.07.20",
            created_at="2026-07-20T02:12:00+00:00",
            evaluation=_lm_eval_ref("gsm8k", 8),
            status=RunStatus.SUCCEEDED,
            results_path=results_of(r),
            metrics=_lm_metrics("gsm8k", 0.612, 0.017),
            description=desc,
        )
    )
    _write_samples(
        fs,
        results_of(r),
        "gsm8k",
        [
            _generation_sample("gsm8k", "0", extracted="42", target="42"),
            _generation_sample("gsm8k", "1", extracted="18", target="18"),
            _generation_sample("gsm8k", "2", extracted="96", target="120"),
        ],
    )
    r = f"{grp}-humaneval"
    emit(
        _record(
            run_id=r,
            group_id=grp,
            model=REFERENCE_MODEL,
            version="2026.07.20",
            created_at="2026-07-20T02:15:00+00:00",
            evaluation=_lm_eval_ref("humaneval", 0),
            status=RunStatus.SUCCEEDED,
            results_path=results_of(r),
            metrics=_lm_metrics("humaneval", 0.318, 0.015),
            coverage={
                "humaneval": TaskCoverage(
                    n_benchmark=_FIXTURE_ITEMS,
                    n_attempted=_FIXTURE_ITEMS,
                    n_scored=_FIXTURE_ITEMS,
                    n_correct=318,
                    n_unanswered=12,
                )
            },
            description=desc,
        )
    )
    _write_samples(
        fs,
        results_of(r),
        "humaneval",
        [
            _generation_sample("humaneval", "0", extracted="return a + b", target="return a + b"),
            _generation_sample("humaneval", "1", extracted="", target="return len(s)"),
        ],
    )
    r = f"{grp}-aime"
    emit(
        _record(
            run_id=r,
            group_id=grp,
            model=REFERENCE_MODEL,
            version="2026.07.20",
            created_at="2026-07-20T02:20:00+00:00",
            evaluation=_harbor_ref("aime"),
            status=RunStatus.SUCCEEDED,
            results_path=results_of(r),
            # An agentic run that lost one of its ten trials to a timeout: the aggregate is over the
            # nine trials a verifier graded, and the coverage carries what happened to the tenth.
            metrics={"aime": {"mean_reward": 3 / 9, "solved": 3.0, "total": 9.0}},
            canonical_metrics={"aime": {"reward": 3 / 9, "reward_stderr": 1 / 6}},
            coverage={"aime": TaskCoverage(n_benchmark=10, n_attempted=10, n_scored=9, errors={"AgentTimeoutError": 1})},
            description=desc,
            runtime_minutes=42.0,  # agentic sandbox rollouts run far longer than the lm-eval tasks
            serving=ServingParams(
                tensor_parallel_size=8,
                max_model_len=32768,
                max_gen_tokens=8192,
                extra={"temperature": "0.7", "top_p": "0.95", "agent": "terminus-2"},
            ),
        )
    )
    _write_harbor_trials(
        fs,
        results_of(r),
        [
            _agentic_sample(fs, results_of(r), "aime", "1", reward=1.0),
            _agentic_sample(fs, results_of(r), "aime", "2", reward=0.0),
            _agentic_sample(fs, results_of(r), "aime", "3", reward=0.0, error="sandbox timed out"),
        ],
    )

    r = f"{grp}-aime24"
    emit(
        _record(
            run_id=r,
            group_id=grp,
            model=REFERENCE_MODEL,
            version="2026.07.20",
            created_at="2026-07-20T02:25:00+00:00",
            evaluation=_legacy_lm_eval_ref("aime24", 0),
            status=RunStatus.SUCCEEDED,
            results_path=results_of(r),
            metrics=_repeat_metrics("aime24", solved_avg=12.6, num_total=30, num_repeat=10, std_err=0.021),
            description=desc,
            runtime_minutes=25.0,
        )
    )
    _write_samples(
        fs,
        results_of(r),
        "aime24",
        [
            _generation_sample("aime24", "0", extracted="204", target="204"),
            _generation_sample("aime24", "1", extracted="25", target="113"),
        ],
    )

    # --- tootsie-8b 2026.07.20: mixed outcomes (an eval failure and an infra failure) ---
    grp = "tootsie-8b-2026.07.20"
    desc = "Tootsie 8B checkpoint eval"
    r = f"{grp}-mmlu"
    emit(
        _record(
            run_id=r,
            group_id=grp,
            model="tootsie-8b",
            version="2026.07.20",
            created_at="2026-07-20T04:00:00+00:00",
            evaluation=_lm_eval_ref("mmlu", 5),
            status=RunStatus.SUCCEEDED,
            results_path=results_of(r),
            metrics=_lm_metrics("mmlu", 0.688, 0.012),
            description=desc,
        )
    )
    _write_samples(
        fs,
        results_of(r),
        "mmlu",
        [_mcq_sample("mmlu", str(i), model_choice=i % 4, target_choice=(i + 1) % 4) for i in range(6)],
    )
    r = f"{grp}-gsm8k-0shot"
    emit(
        _record(
            run_id=r,
            group_id=grp,
            model="tootsie-8b",
            version="2026.07.20",
            created_at="2026-07-20T04:10:00+00:00",
            evaluation=_lm_eval_ref("gsm8k-0shot", 0),
            status=RunStatus.SUCCEEDED,
            results_path=results_of(r),
            metrics=_lm_metrics("gsm8k-0shot", 0.491, 0.021),
            description=desc,
        )
    )
    _write_samples(
        fs,
        results_of(r),
        "gsm8k-0shot",
        [
            _generation_sample("gsm8k-0shot", str(i), extracted=str(i), target=str(i if i % 2 else i + 1))
            for i in range(4)
        ],
    )
    r = f"{grp}-gsm8k"
    emit(
        _record(
            run_id=r,
            group_id=grp,
            model="tootsie-8b",
            version="2026.07.20",
            created_at="2026-07-20T04:12:00+00:00",
            evaluation=_lm_eval_ref("gsm8k", 8),
            status=RunStatus.SUCCEEDED,
            results_path=results_of(r),
            metrics=_lm_metrics("gsm8k", 0.523, 0.020),
            description=desc,
        )
    )
    _write_samples(
        fs,
        results_of(r),
        "gsm8k",
        [_generation_sample("gsm8k", str(i), extracted=str(i + 1), target=str(i + 1 if i % 2 else i)) for i in range(4)],
    )
    r = f"{grp}-humaneval"
    emit(
        _record(
            run_id=r,
            group_id=grp,
            model="tootsie-8b",
            version="2026.07.20",
            created_at="2026-07-20T04:15:00+00:00",
            evaluation=_lm_eval_ref("humaneval", 0),
            status=RunStatus.SUCCEEDED,
            results_path=results_of(r),
            # A complete run that scored zero because nothing it produced could be extracted -- the
            # score is real and the panel marks it, since a broken grader looks exactly like this.
            metrics=_lm_metrics("humaneval", 0.0, 0.0),
            coverage={
                "humaneval": TaskCoverage(
                    n_benchmark=_FIXTURE_ITEMS,
                    n_attempted=_FIXTURE_ITEMS,
                    n_scored=_FIXTURE_ITEMS,
                    n_correct=0,
                    n_unanswered=_FIXTURE_ITEMS,
                )
            },
            description=desc,
        )
    )
    _write_samples(
        fs,
        results_of(r),
        "humaneval",
        [_generation_sample("humaneval", str(i), extracted="", target=str(i)) for i in range(3)],
    )
    r = f"{grp}-math500"
    emit(
        _record(
            run_id=r,
            group_id=grp,
            model="tootsie-8b",
            version="2026.07.20",
            created_at="2026-07-20T04:20:00+00:00",
            evaluation=_lm_eval_ref("math500", 0),
            status=RunStatus.FAILED,
            results_path=results_of(r),
            metrics={},
            description=desc,
            error="grader raised: unparived latex in 3 of 500 problems",
            log_tails={"eval": ("Traceback (most recent call last):", "ValueError: could not parse boxed answer")},
            runtime_minutes=3.5,  # failed partway through grading
        )
    )
    r = f"{grp}-aime24"
    emit(
        _record(
            run_id=r,
            group_id=grp,
            model="tootsie-8b",
            version="2026.07.20",
            created_at="2026-07-20T04:25:00+00:00",
            evaluation=_legacy_lm_eval_ref("aime24", 0),
            status=RunStatus.SUCCEEDED,
            results_path=results_of(r),
            metrics=_repeat_metrics("aime24", solved_avg=4.9, num_total=30, num_repeat=10, std_err=0.0173),
            description=desc,
            runtime_minutes=25.0,
        )
    )
    _write_samples(
        fs,
        results_of(r),
        "aime24",
        [
            _generation_sample("aime24", "0", extracted="204", target="204"),
            _generation_sample("aime24", "1", extracted="", target="113"),
        ],
    )
    r = f"{grp}-aime"
    emit(
        _record(
            run_id=r,
            group_id=grp,
            model="tootsie-8b",
            version="2026.07.20",
            created_at="2026-07-20T04:30:00+00:00",
            evaluation=_harbor_ref("aime"),
            status=RunStatus.INFRA_FAILED,
            results_path=results_of(r),
            metrics={},
            description=desc,
            error="serving endpoint never became healthy (timeout after 1800s)",
            log_tails={"serve": ("vllm: waiting for model weights", "readiness probe failed")},
            runtime_minutes=30.0,  # matches the 1800s serving-readiness timeout above
        )
    )

    # --- qwen3-8b: two version cohorts; the matrix should show only the newer (2026.07.21) ---
    for version, created, mmlu_acc in (
        ("2026.07.19", "2026-07-19T09:00:00+00:00", 0.702),
        ("2026.07.21", "2026-07-21T09:00:00+00:00", 0.719),
    ):
        grp = f"qwen3-8b-{version}"
        r = f"{grp}-mmlu"
        emit(
            _record(
                run_id=r,
                group_id=grp,
                model="qwen3-8b",
                version=version,
                created_at=created,
                evaluation=_lm_eval_ref("mmlu", 5),
                status=RunStatus.SUCCEEDED,
                results_path=results_of(r),
                metrics=_lm_metrics("mmlu", mmlu_acc, 0.011),
                description="Qwen3 8B reference",
            )
        )
        _write_samples(
            fs,
            results_of(r),
            "mmlu",
            [
                _mcq_sample(
                    "mmlu", str(i), model_choice=(i * 2) % 4, target_choice=(i * 2) % 4 if i % 3 else (i + 1) % 4
                )
                for i in range(6)
            ],
        )
        r = f"{grp}-arc-challenge"
        emit(
            _record(
                run_id=r,
                group_id=grp,
                model="qwen3-8b",
                version=version,
                created_at=created,
                evaluation=_lm_eval_ref("arc-challenge", 25),
                status=RunStatus.SUCCEEDED,
                results_path=results_of(r),
                metrics=_lm_metrics("arc-challenge", 0.58 + (version == "2026.07.21") * 0.02, 0.015),
                description="Qwen3 8B reference",
            )
        )
        _write_samples(
            fs,
            results_of(r),
            "arc-challenge",
            [_mcq_sample("arc-challenge", str(i), model_choice=i % 4, target_choice=(i + 2) % 4) for i in range(5)],
        )

    # --- aime across three models: the score order (llama, snowball, qwen) is not the lower-bound order
    # (qwen, llama, snowball). qwen graded all 100 of its trials, so its interval is narrow; the other
    # two graded 9 of 10, so theirs widen for the lost trial. The panel sorts on the score and Compare
    # ranks on the interval, and this column is where the two rules visibly disagree. ---
    grp = "qwen3-8b-2026.07.21"
    r = f"{grp}-aime"
    emit(
        _record(
            run_id=r,
            group_id=grp,
            model="qwen3-8b",
            version="2026.07.21",
            created_at="2026-07-21T09:30:00+00:00",
            evaluation=_harbor_ref("aime"),
            status=RunStatus.SUCCEEDED,
            results_path=results_of(r),
            metrics={"aime": {"mean_reward": 0.3, "solved": 30.0, "total": 100.0}},
            canonical_metrics={"aime": {"reward": 0.3, "reward_stderr": 0.0458}},
            coverage={"aime": TaskCoverage(n_benchmark=100, n_attempted=100, n_scored=100, n_correct=30)},
            description="Qwen3 8B reference",
            runtime_minutes=95.0,
        )
    )
    _write_samples(
        fs,
        results_of(r),
        "aime",
        [
            _agentic_sample(fs, results_of(r), "aime", "1", reward=1.0),
            _agentic_sample(fs, results_of(r), "aime", "2", reward=0.0),
            _agentic_sample(fs, results_of(r), "aime", "3", reward=0.0),
        ],
    )

    # --- llama3-8b: an unlabelled launch (version None), partial coverage ---
    grp = "llama3-8b-run"
    r = f"{grp}-mmlu"
    emit(
        _record(
            run_id=r,
            group_id=grp,
            model="llama3-8b",
            version=None,
            created_at="2026-07-18T12:00:00+00:00",
            evaluation=_lm_eval_ref("mmlu", 5),
            status=RunStatus.SUCCEEDED,
            results_path=results_of(r),
            metrics=_lm_metrics("mmlu", 0.653, 0.012),
            description=None,
            serving=None,  # a run whose launcher predates serving-param capture
        )
    )
    _write_samples(
        fs,
        results_of(r),
        "mmlu",
        [
            _mcq_sample("mmlu", str(i), model_choice=i % 4, target_choice=i % 4 if i % 2 else (i + 1) % 4)
            for i in range(5)
        ],
    )

    r = f"{grp}-aime"
    emit(
        _record(
            run_id=r,
            group_id=grp,
            model="llama3-8b",
            version=None,
            created_at="2026-07-18T12:40:00+00:00",
            evaluation=_harbor_ref("aime"),
            status=RunStatus.SUCCEEDED,
            results_path=results_of(r),
            metrics={"aime": {"mean_reward": 4 / 9, "solved": 4.0, "total": 9.0}},
            canonical_metrics={"aime": {"reward": 4 / 9, "reward_stderr": 0.1657}},
            coverage={"aime": TaskCoverage(n_benchmark=10, n_attempted=10, n_scored=9, errors={"AgentTimeoutError": 1})},
            description=None,
            runtime_minutes=40.0,
            serving=None,
        )
    )
    _write_samples(
        fs,
        results_of(r),
        "aime",
        [
            _agentic_sample(fs, results_of(r), "aime", "1", reward=1.0),
            _agentic_sample(fs, results_of(r), "aime", "2", reward=1.0),
            _agentic_sample(fs, results_of(r), "aime", "3", reward=0.0, error="sandbox timed out"),
        ],
    )

    # One malformed record so the Debug view has a parse failure to surface (not counted in written).
    _write_broken_record(fs, dest)

    return written


def build_native_fixtures(dest: str) -> list[str]:
    """Write native raw runs for browser checks of historical comparisons and retry-safe samples."""
    written = []
    for name, shots, metric in (
        ("mmlu", 5, "acc,none"),
        ("humaneval", 0, "accuracy"),
        ("gsm8k-0shot", 0, "exact_match,flexible-extract"),
        ("gsm8k-5shot", 5, "exact_match,flexible-extract"),
    ):
        run_id = f"native-fixture-{name}"
        root = prefix_join(dest, f"{run_id}/results")
        dataset = f"fixture-{name}"
        likelihood = name == "mmlu"
        protocol = EvaluationProtocol(
            benchmark="gsm8k" if name.startswith("gsm8k-") else name,
            version="fixture-v1",
            operation="choice_likelihood" if likelihood else "text_generation",
            sampling=(
                None
                if likelihood
                else Sampling(temperature=0, top_p=None, top_k=None, max_tokens=64, stop=(), chat_template_kwargs={})
            ),
            trials=TrialPolicy(count=1, seed=0),
            metrics=(Metric(name=metric, kind="binary", higher_is_better=True),),
            primary_metric=metric,
            num_fewshot=shots,
            summary="mean",
            likelihood_metrics=(LikelihoodMetric(name=metric, normalization="raw"),) if likelihood else (),
        )
        with DataStore.open(root) as store:
            EvaluationStore(store)
            store.table(
                ATTEMPTS_TABLE,
                schema=arrow_schema(Attempt),
                primary_key=("dataset", "source_row", "trial", "retry", "phase"),
                schema_version=1,
            )
            store.table(
                SELECTIONS_TABLE, schema=arrow_schema(Selection), primary_key=("dataset", "source_row"), schema_version=1
            )
            with store.transaction() as transaction:
                transaction.write_object(
                    RUN_OBJECT,
                    json.dumps(
                        {
                            "datasets": [
                                {
                                    "dataset": dataset,
                                    "protocol": protocol.model_dump(mode="json"),
                                    "manifest": {"rows": 3, "source_dataset": "local-fixture", "source_revision": "v1"},
                                }
                            ],
                            "driver_revision": "fixture",
                        }
                    ).encode(),
                )
                for index, score in enumerate((1.0, 0.0, 1.0)):
                    source_row = f"rows:{index}"
                    transaction.table(SELECTIONS_TABLE).add(
                        Selection(
                            dataset=dataset,
                            source_row=source_row,
                            source_ordinal=index,
                            status="selected",
                            reason=None,
                            rank=index,
                            context_window=1024,
                            max_tokens=64,
                            prompt_tokens=16,
                            reference_tokens=None,
                        ).model_dump(mode="json")
                    )
                    result_blob = None
                    if not likelihood:
                        result_blob = f"evaluation/attempts/{dataset}-{index}.json"
                        # The last attempt recorded no conversation, as a continuation-likelihood attempt does.
                        evidence = _attempt_evidence(index, score) if index < 2 else {"scores": []}
                        transaction.write_object(result_blob, json.dumps(evidence).encode())
                    attempt = Attempt(
                        dataset=dataset,
                        task_id=str(index),
                        source_row=source_row,
                        trial=0,
                        retry=1 if index == 0 else 0,
                        phase="finished",
                        seed=0,
                        outcome="graded",
                        error=None,
                        result_blob=result_blob,
                        prompt_tokens=16,
                        completion_tokens=8,
                    )
                    if index == 0:
                        transaction.table(ATTEMPTS_TABLE).add(
                            attempt.model_copy(
                                update={
                                    "retry": 0,
                                    "outcome": Outcome.INFRA_ERROR,
                                    "error": "fixture transport interruption",
                                }
                            ).model_dump(mode="json")
                        )
                        transaction.table(ATTEMPTS_TABLE).add(
                            attempt.model_copy(
                                update={
                                    "retry": 2,
                                    "phase": AttemptPhase.STARTED,
                                    "outcome": None,
                                }
                            ).model_dump(mode="json")
                        )
                    transaction.table(ATTEMPTS_TABLE).add(attempt.model_dump(mode="json"))
                    sample = (
                        _mcq_sample(name, str(index), model_choice=0, target_choice=0 if score else 1)
                        if likelihood
                        else _generation_sample(name, str(index), extracted="42" if score else "0", target="42")
                    )
                    sample = sample.model_copy(
                        update={
                            "metrics": {metric: score},
                            "grading": Grading(method="fixture", metric=metric, score=score, passed=bool(score)),
                        }
                    )
                    transaction.table("samples").add(
                        sample_to_archive_row(sample, trial_id=f"{dataset}/0/{attempt.retry}")
                    )
        record = _record(
            run_id=run_id,
            group_id="native-fixture",
            model="native-qwen3-8b",
            version="native-fixture",
            created_at="2026-11-05T23:00:00+00:00",
            evaluation=EvalRef(
                name=name,
                mechanism="curated",
                curated=CuratedRef(
                    datasets=(dataset,),
                    settings=CuratedSettings(),
                    selection=(
                        ResolvedEvaluationSelection(
                            benchmark="gsm8k", protocol="harness", num_fewshot=shots, prompt_format="completion"
                        )
                        if name.startswith("gsm8k-")
                        else None
                    ),
                ),
            ),
            status=RunStatus.SUCCEEDED,
            results_path=root,
            metrics={},
            description="Native raw observations with failed and unfinished retries",
        )
        record = record.model_copy(
            update={"provenance": record.provenance.model_copy(update={"eval_runtime": "fixture-native"})}
        )
        written.append(write_record(record, dest))
    return written


def main() -> None:
    dest = sys.argv[1] if len(sys.argv) > 1 else "/tmp/evaldash-fixtures"
    written = [*build_fixtures(dest), *build_native_fixtures(dest)]
    print(f"wrote {len(written)} records under {dest}")


if __name__ == "__main__":
    main()
