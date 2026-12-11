# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score retained RL checkpoints at the rate the mini completes."""

import json
import logging
import math
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from contextvars import copy_context
from dataclasses import replace
from statistics import mean
from threading import Event, Thread
from time import monotonic

from evalrecords.records import RLAttemptRef, RunStatus, read_record, record_path
from evalrecords.rollout_results import benchmark_scores
from finestore.reader import ReadView
from finestore.rl.run_records import AttemptRecord, LaunchState
from iris.client.client import IrisContext, get_iris_ctx, iris_ctx_scope
from marin.execution.lazy import ArtifactStep, run
from marin.rl.skyrl import ArtifactHfModel, run_skyrl_cpu, skyrl_cpu_command
from marin.rl.skyrl_records import attempt_owned_by, read_stored_skyrl_attempt
from rigging.filesystem.storage_path import StoragePath

from experiments.evaluation.pipeline import EvaluationResult
from experiments.post_training.rl_mini import MINI_LITE_EVALUATIONS, MINI_VERSION, mini_steps
from vendor.skyrl.marinskyrl.checkpoint_paths import read_latest_checkpoint_step

_POLL_SECONDS = 60
_DRAIN_SECONDS = 3 * 60 * 60
logger = logging.getLogger(__name__)


def mini_lite_scores(results: Sequence[EvaluationResult]) -> tuple[dict[str, dict], float | None]:
    """Read primary metrics and average the complete mini-lite evaluations."""
    scores, complete = {}, {}
    for result in results:
        for run_id in result.run_ids:
            record = read_record(record_path(result.records_prefix, run_id))
            if record.status is not RunStatus.SUCCEEDED:
                continue
            curated = record.evaluation.curated
            if curated is None:
                raise ValueError(f"Mini evaluation {run_id} has no curated record")
            name = record.evaluation.name
            (benchmark,) = benchmark_scores(ReadView(record.results_path)).values()
            metric = benchmark.protocol.primary_metric
            value = benchmark.metrics.get(metric)
            if value is None or not math.isfinite(value):
                continue
            if name in scores:
                raise ValueError(f"Duplicate mini evaluation {name}")
            scored, attempted = benchmark.coverage.n_scored, benchmark.coverage.n_attempted
            expected = len(curated.settings.source_rows) * benchmark.protocol.trials.count
            counts = benchmark.coverage.model_dump(include={"n_scored", "n_attempted"})
            scores[name] = dict(run_id=run_id, metric=metric, value=value, n_expected=expected, **counts)
            if scored == attempted == expected > 0:
                complete[name] = value
    pooled = (
        mean(complete[name] for name in MINI_LITE_EVALUATIONS) if complete.keys() >= set(MINI_LITE_EVALUATIONS) else None
    )
    return scores, pooled


@contextmanager
def score_checkpoints_during_run(outputs: Sequence[str], serving_key: str, coordinator: str) -> Iterator[None]:
    """Run the scoring threads next to the coordinator's training graph."""
    finished = Event()
    cancelled = Event()
    threads = []
    try:
        context = replace(get_iris_ctx() or IrisContext(None), cancel_waits=cancelled)
        with iris_ctx_scope(context):
            for output in outputs:
                thread = Thread(
                    target=copy_context().run,
                    args=(watch_checkpoints, output, serving_key, coordinator, finished, cancelled),
                )
                thread.start()
                threads.append(thread)
        yield
    except BaseException:
        cancelled.set()
        raise
    finally:
        finished.set()
        deadline = monotonic() + _DRAIN_SECONDS
        for thread in threads:
            thread.join(0 if cancelled.is_set() else max(0, deadline - monotonic()))
            if thread.is_alive():
                cancelled.set()
        for thread in threads:
            thread.join()


def _read_score(path: StoragePath) -> dict:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def _read_scores(root: StoragePath) -> list[dict]:
    return [_read_score(path) for path in (root / "*" / "[0-9]*.json").glob()]


def _write_best(root: StoragePath, scores: list[dict]) -> None:
    best = max(
        (row for row in scores if row.get("pooled_score") is not None),
        key=lambda row: (row["pooled_score"], -row["step"]),
        default=None,
    )
    if best is not None:
        choice = {name: best[name] for name in ("step", "attempt_id", "export_path", "pooled_score")}
        (root / "best.json").write_text(json.dumps(choice))


def _record_step(root: StoragePath, candidate: dict) -> None:
    path = root / candidate["attempt_id"] / f"{candidate['step']}.json"
    if candidate.get("pooled_score") is not None or _read_score(path).get("pooled_score") is None:
        path.parent.mkdirs()
        path.write_text(json.dumps(candidate))
    _write_best(root, _read_scores(root))


def _export_checkpoint(attempt: AttemptRecord, step: int, output: str, cancelled: Event) -> str:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8") as training:
        json.dump(attempt.native.config, training)
        training.flush()
        options = ("--launch-config", training.name, "--checkpoint-step", str(step), "--export_path", output)
        command = skyrl_cpu_command("python", "-m", "cloud.iris.export_hf_checkpoint", *options)
        result = run_skyrl_cpu(command, stream_stderr=True, cancelled=cancelled)
        result.check_returncode()
        return result.stdout.strip()


def _score_checkpoint(
    attempt: AttemptRecord, score_dir: StoragePath, serving_key: str, step: int, cancelled: Event
) -> dict:
    started = monotonic()
    config = attempt.native.config
    completed_policy = attempt.result.model if attempt.result else None
    if completed_policy is None:
        export_path = _export_checkpoint(attempt, step, str(score_dir / "exports"), cancelled)
        model = config["inputs"]["model"]
        tokenizer_uri, tokenizer_revision = model.get("tokenizer_uri"), model.get("tokenizer_revision")
    else:
        export_path = completed_policy.policy_export_uri
        tokenizer_uri, tokenizer_revision = completed_policy.tokenizer_uri, completed_policy.tokenizer_revision
    policy = ArtifactStep.adopt(
        f"checkpoint-scores/{attempt.attempt_id}/{step}", MINI_VERSION, export_path, read_only=True
    )
    source = ArtifactHfModel(
        policy, tokenizer_uri=tokenizer_uri, tokenizer_revision=tokenizer_revision, relative_path=""
    )
    reference = RLAttemptRef(run_id=attempt.run_id, attempt_id=attempt.attempt_id, step=step)
    steps = mini_steps(source, serving_key, "lite", federated_cluster=config["iris"]["cluster"], rl_attempt=reference)
    results = []
    for evaluation in steps:
        if cancelled.is_set():
            raise InterruptedError("Checkpoint scoring stopped")
        results.extend(run(replace(evaluation, output_path_prefix=str(score_dir))))
    scores, pooled = mini_lite_scores(results)
    return dict(export_path=export_path, pooled_score=pooled, scores=scores, seconds=monotonic() - started)


def watch_checkpoints(output: str, serving_key: str, coordinator: str, finished: Event, cancelled: Event) -> None:
    """Score new committed checkpoints and the terminal export for an owned attempt."""
    attempt_id = None
    latest_attempted = 0
    while not cancelled.is_set():
        training_finished = finished.is_set()
        try:
            attempt = read_stored_skyrl_attempt(output)
            if attempt_owned_by(attempt, coordinator):
                config = attempt.native.config
                outcome = attempt.result
                completed_policy = outcome.model if outcome and outcome.state is LaunchState.SUCCEEDED else None
                if outcome is not None and outcome.state.is_terminal and completed_policy is None:
                    return
                root = StoragePath(config["artifacts"]["export_root"]).parent / "checkpoint-scores"
                score_dir = root / attempt.attempt_id
                if attempt_id != attempt.attempt_id:
                    scores = _read_scores(root)
                    _write_best(root, scores)
                    latest_attempted = max(
                        (row["step"] for row in scores if row.get("attempt_id") == attempt.attempt_id), default=0
                    )
                    attempt_id = attempt.attempt_id
                step = completed_policy.global_step if completed_policy else 0
                if completed_policy is None and not finished.is_set():
                    with suppress(FileNotFoundError):
                        step = read_latest_checkpoint_step(config["artifacts"]["checkpoint_root"])
                    if step == config["skyrl"]["trainer"].get("max_steps"):
                        step = 0
                fresh = not finished.is_set() and step > max(latest_attempted, attempt.resumed_step or 0)
                if completed_policy is not None or fresh:
                    latest_attempted = step
                    candidate = {"step": step, "attempt_id": attempt_id}
                    try:
                        candidate.update(_score_checkpoint(attempt, score_dir, serving_key, step, cancelled))
                    except Exception as error:
                        if cancelled.is_set():
                            return
                        candidate["error"] = type(error).__name__
                        logger.exception("Checkpoint evaluation failed at step %s", step)
                    _record_step(root, candidate)
                    if completed_policy is not None:
                        return
                    continue
        except Exception:
            logger.exception("Checkpoint scoring could not read or write %s", output)
        if training_finished:
            return
        finished.wait(_POLL_SECONDS)
