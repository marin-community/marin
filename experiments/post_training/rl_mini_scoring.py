# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score retained RL checkpoints at the rate the mini completes."""

import hashlib
import json
import logging
import math
import multiprocessing
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from contextvars import copy_context
from dataclasses import replace
from statistics import mean
from threading import Event, Thread
from time import monotonic

import wandb
from connectrpc.errors import ConnectError
from evalrecords.records import CheckpointSamplingDefaults, RLAttemptRef, RunStatus, read_record, record_path
from evalrecords.rollout_attempts import RUN_OBJECT
from evalrecords.rollout_results import benchmark_scores, metric_trial_reduction, summarize_trials, terminal_attempts
from finestore.reader import ReadView
from finestore.rl.run_records import AttemptRecord, LaunchState
from iris.client.client import iris_ctx
from marin.execution.lazy import ArtifactStep, run
from marin.rl.skyrl import ArtifactHfModel, run_skyrl_cpu, skyrl_cpu_command
from marin.rl.skyrl_records import attempt_owned_by, read_stored_skyrl_attempt
from rigging.filesystem.step_status import STATUS_SUCCESS, read_step_status
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from taskcompendium.evaluation.spec import SummaryKind
from taskcompendium.grading_result import Outcome, judge_provider_unavailable

from experiments.evaluation.pipeline import EVALUATION_SUBMISSION_FILE, EvaluationResult
from experiments.post_training.rl_mini import (
    CHECKPOINT_MINI_TIMEOUT_SECONDS,
    MINI_LITE_EVALUATIONS,
    MINI_VERSION,
    mini_evaluations,
    mini_steps,
)
from experiments.post_training.skyrl_evaluation import read_checkpoint_sampling_defaults
from vendor.skyrl.marinskyrl.checkpoint_paths import checkpoint_scores_path, read_latest_checkpoint_step

_POLL_SECONDS = 60
_WANDB_TIMEOUT = 45
_MINI_STEP = "mini_lite/step"
_MINI_PREFIX = "eval/mini_lite/"
_MIN_TRIAL_COVERAGE = 0.8
logger = logging.getLogger(__name__)


def _excused_outages(reader: ReadView) -> int:
    blobs = [
        attempt["result_blob"]
        for attempt in terminal_attempts(reader).values()
        if attempt["outcome"] == Outcome.INFRA_ERROR and attempt["result_blob"]
    ]
    excused = 0
    for blob in reader.read_blobs(blobs).values():
        raw = json.loads(blob)
        failure, grade = raw.get("failure") or {}, raw.get("grade") or {}
        operation = failure.get("operation")
        if (
            operation == "start"
            or (
                operation == "model"
                and failure.get("exception_type") in {"APIConnectionError", "RateLimitError", "InternalServerError"}
            )
            or (
                operation in (None, "grade")
                and not grade.get("failure")
                and judge_provider_unavailable(grade.get("detail"))
            )
        ):
            excused += 1
    return excused


def mini_lite_scores(results: Sequence[EvaluationResult], export_path: str | None) -> dict:
    """Read mini-lite primary metrics and their scoring provenance."""
    generation = read_checkpoint_sampling_defaults(export_path) if export_path else None
    defaults = (generation or CheckpointSamplingDefaults()).model_dump()
    scores, eligible, settings, reductions = {}, {}, {}, {}
    for result in results:
        for run_id in result.run_ids:
            path = record_path(result.records_prefix, run_id)
            try:
                record = read_record(path)
            except FileNotFoundError:
                if name := result.eval_names.get(run_id):
                    scores[name] = dict(run_id=run_id, record_path=path)
                continue
            name = record.evaluation.name
            benchmark_score = scores[name] = dict(run_id=run_id, record_path=path)
            curated = record.evaluation.curated
            if curated is None:
                raise ValueError(f"Mini evaluation {run_id} has no curated record")
            if lite := name in MINI_LITE_EVALUATIONS:
                judge = curated.settings.judge
                settings[name] = (
                    record.provenance.git_sha,
                    record.evaluation.source_digest,
                    judge.model_dump(mode="json") if judge else None,
                )
            reader = ReadView(record.results_path)
            if record.status is not RunStatus.SUCCEEDED and reader.read_blob(RUN_OBJECT) is None:
                continue
            (benchmark,) = benchmark_scores(reader, include_trials=lite).values()
            metric = benchmark.protocol.primary_metric
            value = benchmark.metrics.get(metric)
            if value is None or not math.isfinite(value):
                continue
            scored, attempted = benchmark.coverage.n_scored, benchmark.coverage.n_attempted
            expected = len(curated.settings.source_rows) * benchmark.protocol.trials.count
            counts = benchmark.coverage.model_dump(include={"n_scored", "n_attempted"})
            infra_errors = benchmark.coverage.errors.get(Outcome.INFRA_ERROR, 0)
            excused = _excused_outages(reader) if infra_errors else 0
            benchmark_score.update(
                metric=metric,
                value=value,
                n_expected=expected,
                n_infra_errors=infra_errors,
                n_excused_outages=excused,
                length_stop_fraction=benchmark.metrics.get("length_stop_fraction"),
                **counts,
            )
            if lite:
                assert benchmark.primary_trials is not None
                reductions[name] = benchmark_score["trial_reduction"] = metric_trial_reduction(
                    benchmark.protocol, metric
                )
                benchmark_score["trial_scores"] = {
                    json.dumps(key): observation for key, observation in benchmark.primary_trials.items()
                }
                if (
                    attempted == expected > 0
                    and scored >= _MIN_TRIAL_COVERAGE * expected
                    and scored + excused == expected
                ):
                    eligible[name] = value
    pooled = mean(eligible.values()) if len(eligible) == len(MINI_LITE_EVALUATIONS) else None
    identity = (settings, defaults, reductions)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() if settings else None
    return dict(
        scores=scores,
        pooled_score=pooled,
        settings_key=key,
        sampling_defaults=defaults,
        min_trial_coverage=_MIN_TRIAL_COVERAGE,
        status="complete" if pooled is not None else "incomplete",
    )


@contextmanager
def score_checkpoints_during_run(outputs: Sequence[str], serving_key: str, coordinator: str) -> Iterator[None]:
    """Run the scoring threads next to the coordinator's training graph."""
    finished = Event()
    cancelled = Event()
    threads = []
    client = iris_ctx().client
    try:
        for output in outputs:
            thread = Thread(
                target=copy_context().run,
                args=(watch_checkpoints, output, serving_key, coordinator, finished, cancelled),
            )
            thread.start()
            threads.append(thread)
        yield
        finished.set()
        deadline = monotonic() + CHECKPOINT_MINI_TIMEOUT_SECONDS
        for thread in threads:
            thread.join(max(0, deadline - monotonic()))
    finally:
        cancelled.set()
        finished.set()
        while active := [thread for thread in threads if thread.is_alive()]:
            try:
                client.cancel_jobs_with_prefix(f"{coordinator}/")
            except (ConnectError, OSError):
                logger.exception("Could not cancel checkpoint scoring jobs for %s", coordinator)
            for thread in active:
                thread.join(1)
        for output in outputs:
            _prune_after_scoring(output, coordinator)


def _read_json(path: StoragePath) -> dict:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def _read_scores(root: StoragePath) -> list[dict]:
    return [_read_json(path) for path in (root / "*" / "[0-9]*.json").glob()]


def _best_score(scores: list[dict], settings_key: str | None) -> dict | None:
    scored = [
        row
        for row in scores
        if row.get("settings_key")
        and row.get("pooled_score") is not None
        and all(row.get("scores", {}).get(name, {}).get("trial_scores") for name in MINI_LITE_EVALUATIONS)
    ]
    if not any(row["settings_key"] == settings_key for row in scored):
        settings_key = max(scored, key=lambda row: row["step"], default={}).get("settings_key")
    candidates = [row for row in scored if row["settings_key"] == settings_key]
    if not candidates:
        return None
    common = {
        name: sorted(set.intersection(*(set(row["scores"][name]["trial_scores"]) for row in candidates)))
        for name in MINI_LITE_EVALUATIONS
    }
    if not all(common.values()):
        return None

    def matched_score(candidate: dict) -> float | None:
        metrics = []
        for name, keys in common.items():
            benchmark = candidate["scores"][name]
            summary, best_of = benchmark.get("trial_reduction", (SummaryKind.MEAN, None))
            trials = benchmark["trial_scores"]
            observations = [(key if best_of is None else ":".join(json.loads(key)[:2]), *trials[key]) for key in keys]
            reduced = summarize_trials(observations, SummaryKind(summary), best_of)
            if reduced is None:
                return None
            metrics.append(reduced[0])
        return mean(metrics)

    ranked = []
    for row in candidates:
        if (score := matched_score(row)) is None:
            return None
        ranked.append((score, row))
    score, best = max(ranked, key=lambda pair: (pair[0], -pair[1]["step"]))
    choice = {name: best[name] for name in ("step", "attempt_id", "export_path", "settings_key")}
    return dict(choice, pooled_score=score, common_trials={name: len(keys) for name, keys in common.items()})


def _write_best(root: StoragePath, scores: list[dict], settings_key: str | None = None) -> None:
    path = root / "best.json"
    if best := _best_score(scores, settings_key or _read_json(path).get("settings_key")):
        best["score_path"] = str(root / best["attempt_id"] / f"{best['step']}.json")
        path.write_text(json.dumps(best))


def _record_step(root: StoragePath, candidate: dict) -> None:
    path = root / candidate["attempt_id"] / f"{candidate['step']}.json"
    if candidate.get("pooled_score") is not None or _read_json(path).get("pooled_score") is None:
        path.parent.mkdirs()
        path.write_text(json.dumps(candidate))


def _run_native(attempt: AttemptRecord, module: str, *args: str, config_flag: str = "--launch-config") -> str:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8") as training:
        json.dump(attempt.native.config, training)
        training.flush()
        command = skyrl_cpu_command("python", "-m", f"cloud.iris.{module}", *args, config_flag, training.name)
        result = run_skyrl_cpu(command, stream_stderr=True)
        result.check_returncode()
        return result.stdout.strip()


def _prune_after_scoring(output: str, coordinator: str) -> None:
    try:
        attempt = read_stored_skyrl_attempt(output)
        if attempt_owned_by(attempt, coordinator) and attempt.result and attempt.result.state is LaunchState.SUCCEEDED:
            _run_native(attempt, "launch", "iris", "retain-checkpoints", config_flag="--config")
    except Exception:
        logger.exception("Could not reconcile scored checkpoints in %s", output)


def record_mini_receipt(
    root: StoragePath,
    receipt: dict,
    evaluations: Sequence[ArtifactStep[EvaluationResult]],
    started: float,
    *,
    final_error: str | None = None,
) -> None:
    """Write the available results of a checkpoint or final Mini round."""
    results = []
    error = None
    for evaluation in evaluations:
        path = evaluation.path()
        if read_step_status(path) == STATUS_SUCCESS:
            results.append(EvaluationResult.raw_load(path))
        else:
            error = final_error
            with suppress(FileNotFoundError):
                submitted = (StoragePath(path) / EVALUATION_SUBMISSION_FILE).read_text()
                results.append(EvaluationResult.model_validate_json(submitted))
    score = mini_lite_scores(results, receipt["export_path"])
    if error is not None:
        score.update(status="incomplete", error=error)
    _record_step(root, dict(receipt, seconds=monotonic() - started, **score))


def _score_checkpoint(
    attempt: AttemptRecord, score_dir: StoragePath, serving_key: str, step: int, cancelled: Event
) -> None:
    config = attempt.native.config
    root = score_dir.parent
    evaluations = []
    receipt: dict = dict(attempt_id=attempt.attempt_id, step=step, export_path=None)
    started = monotonic()
    _record_step(root, dict(receipt, seconds=0, status="incomplete", scores={}, pooled_score=None))
    try:
        export_path = _run_native(
            attempt, "export_hf_checkpoint", "--checkpoint-step", str(step), "--export_path", str(score_dir / "exports")
        )
        receipt["export_path"] = export_path
        policy = ArtifactStep.adopt(
            f"{root.name}/{attempt.attempt_id}/{step}", MINI_VERSION, export_path, read_only=True
        )
        model = config["inputs"]["model"]
        source = ArtifactHfModel(
            policy,
            tokenizer_uri=model.get("tokenizer_uri"),
            tokenizer_revision=model.get("tokenizer_revision"),
            relative_path="",
        )
        reference = RLAttemptRef(run_id=attempt.run_id, attempt_id=attempt.attempt_id, step=step)
        steps = mini_steps(
            source, serving_key, "checkpoint", federated_cluster=config["iris"]["cluster"], rl_attempt=reference
        )
        evaluations = [replace(step, output_path_prefix=str(score_dir)) for step in steps]
        if not cancelled.is_set():
            run(*evaluations, max_concurrent=len(evaluations))
    except Exception as error:
        receipt["error"] = type(error).__name__
        raise
    finally:
        record_mini_receipt(root, receipt, evaluations, started)


def _mini_lite_metrics(receipt: dict) -> dict[str, float | int | str]:
    scores = receipt["scores"]
    metrics = {_MINI_STEP: receipt["step"], f"{_MINI_PREFIX}status": receipt["status"]}
    for name, score in scores.items():
        if "value" in score:
            metrics[f"{_MINI_PREFIX}{name}/{score['metric']}"] = score["value"]
    for field in ("n_scored", "n_attempted", "n_expected", "n_infra_errors", "n_excused_outages"):
        metrics[f"{_MINI_PREFIX}{field}"] = sum(score.get(field, 0) for score in scores.values())
    if receipt["pooled_score"] is not None:
        metrics[f"{_MINI_PREFIX}avg_score"] = receipt["pooled_score"]
        chat, agent = mini_evaluations("lite")
        for group, selections in (("chat", chat), ("agent", agent)):
            metrics[f"{_MINI_PREFIX}{group}_average"] = mean(scores[item.name]["value"] for item in selections)
    return metrics


def _log_mini_lite(entity: str, project: str, attempt_id: str, metrics: dict[str, float | int | str]) -> None:
    settings = wandb.Settings(
        api_key=require_secret("WANDB_API_KEY"),
        mode="shared",
        x_primary=False,
        x_update_finish_state=False,
        x_label=f"mini-lite-{metrics[_MINI_STEP]}",
        x_disable_stats=True,
        console="off",
    )
    with wandb.init(entity=entity, project=project, id=attempt_id, resume="must", settings=settings) as run:
        run.define_metric(f"{_MINI_PREFIX}*", step_metric=_MINI_STEP)
        run.log(metrics)


def _publish_mini_metrics(attempt: AttemptRecord, receipt: dict) -> None:
    config = attempt.native.config
    trainer = config["skyrl"]["trainer"]
    if "wandb" not in trainer.get("logger", ()):
        return
    project = attempt.index.wandb_project if attempt.index else trainer["project_name"]
    # Bound W&B startup and shutdown so an outage cannot block the checkpoint watcher.
    entity = config["iris"]["wandb_entity"]
    writer = multiprocessing.get_context("spawn").Process(
        target=_log_mini_lite, args=(entity, project, attempt.attempt_id, _mini_lite_metrics(receipt))
    )
    writer.start()
    writer.join(_WANDB_TIMEOUT)
    if writer.is_alive():
        writer.kill()
        writer.join()
    if writer.exitcode:
        logger.warning("W&B upload failed for %s at step %s", attempt.attempt_id, receipt["step"])


def watch_checkpoints(output: str, serving_key: str, coordinator: str, finished: Event, cancelled: Event) -> None:
    """Score new committed checkpoints while training runs."""
    root = checkpoint_scores_path(output)
    attempt_id = None
    latest_attempted = 0
    while not cancelled.is_set():
        try:
            attempt = read_stored_skyrl_attempt(output)
            if finished.is_set():
                return
            if attempt_owned_by(attempt, coordinator):
                config = attempt.native.config
                outcome = attempt.result
                if outcome is not None and outcome.state.is_terminal:
                    return
                score_dir = root / attempt.attempt_id
                if attempt_id != attempt.attempt_id:
                    scores = _read_scores(root)
                    _write_best(root, scores)
                    latest_attempted = max(
                        (row["step"] for row in scores if row.get("attempt_id") == attempt.attempt_id), default=0
                    )
                    attempt_id = attempt.attempt_id
                step = 0
                with suppress(FileNotFoundError):
                    step = read_latest_checkpoint_step(config["artifacts"]["checkpoint_root"])
                if step != config["skyrl"]["trainer"].get("max_steps") and step > max(
                    latest_attempted, attempt.resumed_step or 0
                ):
                    latest_attempted = step
                    try:
                        _score_checkpoint(attempt, score_dir, serving_key, step, cancelled)
                    except Exception:
                        if cancelled.is_set():
                            return
                        logger.exception("Checkpoint evaluation failed at step %s", step)
                    finally:
                        score = _read_json(score_dir / f"{step}.json")
                        if score.get("pooled_score") is not None:
                            _write_best(root, _read_scores(root), score["settings_key"])
                        if score.get("seconds"):
                            _publish_mini_metrics(attempt, score)
                    continue
        except Exception:
            logger.exception("Checkpoint scoring could not read or write %s", output)
        if finished.wait(_POLL_SECONDS):
            return
