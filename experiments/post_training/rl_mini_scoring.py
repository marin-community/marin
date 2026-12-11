# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score retained RL checkpoints at the rate the mini completes."""

import json
import logging
import math
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import asdict, dataclass, replace
from statistics import mean
from threading import Event, Thread
from time import monotonic

from evalrecords.records import RLAttemptRef, RunStatus, read_record, record_path
from evalrecords.rollout_results import benchmark_scores
from finestore.reader import ReadView
from finestore.rl.run_records import AttemptRecord, ExportedPolicy, LaunchState
from marin.execution.lazy import ArtifactStep, run
from marin.rl.skyrl import ArtifactHfModel, run_skyrl_cpu, skyrl_cpu_command
from marin.rl.skyrl_records import attempt_owned_by, read_stored_skyrl_attempt
from rigging.filesystem.storage_path import StoragePath

from experiments.evaluation.pipeline import EvaluationResult
from experiments.post_training.rl_mini import MINI_LITE_EVALUATIONS, MINI_VERSION, mini_steps
from vendor.skyrl.marinskyrl.checkpoint_paths import policy_export_path, read_latest_checkpoint_step
from vendor.skyrl.marinskyrl.model_files import MODEL_MANIFEST_FILENAME

_POLL_SECONDS = 60
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MiniEvaluationScore:
    run_id: str
    metric: str
    value: float
    n_scored: int
    n_attempted: int | None
    n_expected: int


def mini_lite_scores(results: Sequence[EvaluationResult]) -> tuple[dict[str, MiniEvaluationScore], float | None]:
    """Read primary metrics and average the complete mini-lite evaluations."""
    scores = {}
    for result in results:
        for run_id in result.run_ids:
            record = read_record(record_path(result.records_prefix, run_id))
            curated = record.evaluation.curated
            if curated is None:
                raise ValueError(f"Mini evaluation {run_id} has no curated record")
            if record.status is not RunStatus.SUCCEEDED:
                continue
            name = record.evaluation.name
            (benchmark,) = benchmark_scores(ReadView(record.results_path)).values()
            metric = benchmark.protocol.primary_metric
            value = benchmark.metrics.get(metric)
            if value is None or not math.isfinite(value):
                continue
            if name in scores:
                raise ValueError(f"Duplicate mini evaluation {name}")
            scores[name] = MiniEvaluationScore(
                run_id,
                metric,
                value,
                benchmark.coverage.n_scored,
                benchmark.coverage.n_attempted,
                len(curated.settings.source_rows) * benchmark.protocol.trials.count,
            )
    lite = [scores[name] for name in MINI_LITE_EVALUATIONS if name in scores]
    if len(lite) != len(MINI_LITE_EVALUATIONS) or any(
        score.n_expected <= 0 or score.n_scored != score.n_expected or score.n_attempted != score.n_expected
        for score in lite
    ):
        return scores, None
    return scores, mean(score.value for score in lite)


@contextmanager
def score_checkpoints_during_run(outputs: Sequence[str], serving_key: str, coordinator: str) -> Iterator[None]:
    """Run the scoring threads next to the coordinator's training graph."""
    finished = Event()
    threads = []
    try:
        for output in outputs:
            thread = Thread(
                target=copy_context().run,
                args=(watch_checkpoints, output, serving_key, coordinator, finished),
                daemon=True,
            )
            try:
                thread.start()
            except RuntimeError:
                logger.exception("Could not start checkpoint scoring for %s", output)
                continue
            threads.append(thread)
        yield
    except BaseException:
        finished.set()
        raise
    else:
        finished.set()
        for thread in threads:
            thread.join()


def _read_receipt(path: StoragePath) -> dict:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def _record_step(root: StoragePath, candidate: dict | None = None) -> list[dict]:
    if candidate is not None:
        path = root / candidate["attempt_id"] / f"{candidate['step']}.json"
        previous = _read_receipt(path)
        final_score = candidate["mini"] == "full" and candidate.get("pooled_score") is not None
        if previous.get("pooled_score") is None or (final_score and previous["mini"] == "lite"):
            path.parent.mkdirs()
            path.write_text(json.dumps(candidate))
    receipts = [_read_receipt(path) for path in (root / "*" / "[0-9]*.json").glob()]
    best = max(
        (row for row in receipts if row.get("pooled_score") is not None),
        key=lambda row: (row["pooled_score"], -row["step"]),
        default=None,
    )
    if best is not None:
        choice = {name: best[name] for name in ("step", "attempt_id", "export_path", "pooled_score")}
        (root / "best.json").write_text(json.dumps(choice))
    return receipts


def _export_checkpoint(attempt: AttemptRecord, step: int, output: str) -> None:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8") as training:
        json.dump(attempt.native.config, training)
        training.flush()
        command = skyrl_cpu_command(
            "python",
            "-m",
            "cloud.iris.export_hf_checkpoint",
            "--launch-config",
            training.name,
            "--checkpoint-step",
            str(step),
            "--export_path",
            output,
        )
        run_skyrl_cpu(command, stream_stderr=True).check_returncode()


def _score_checkpoint(
    attempt: AttemptRecord, state: StoragePath, serving_key: str, step: int, terminal: ExportedPolicy | None
) -> dict:
    started = monotonic()
    config = attempt.native.config
    size = "lite" if terminal is None else "full"
    if terminal is None:
        stock = policy_export_path(config["artifacts"]["export_root"], step)
        stock_manifest = StoragePath(stock) / MODEL_MANIFEST_FILENAME
        if not stock_manifest.exists():
            _export_checkpoint(attempt, step, str(state / "exports"))
        export_path = stock if stock_manifest.exists() else policy_export_path(str(state / "exports"), step)
        model = config["inputs"]["model"]
        tokenizer_uri, tokenizer_revision = model.get("tokenizer_uri"), model.get("tokenizer_revision")
    else:
        export_path = terminal.policy_export_uri
        tokenizer_uri, tokenizer_revision = terminal.tokenizer_uri, terminal.tokenizer_revision
    policy = ArtifactStep.adopt(
        f"checkpoint-scores/{attempt.attempt_id}/{step}", MINI_VERSION, export_path, read_only=True
    )
    source = ArtifactHfModel(
        policy, tokenizer_uri=tokenizer_uri, tokenizer_revision=tokenizer_revision, relative_path=""
    )
    reference = RLAttemptRef(run_id=attempt.run_id, attempt_id=attempt.attempt_id, step=step)
    steps = mini_steps(source, serving_key, size, federated_cluster=config["iris"]["cluster"], rl_attempt=reference)
    results = [result for step in steps for result in run(replace(step, output_path_prefix=str(state)))]
    scores, pooled = mini_lite_scores(results)
    return {
        "export_path": export_path,
        "pooled_score": pooled,
        "scores": {name: asdict(score) for name, score in scores.items()},
        "seconds": monotonic() - started,
    }


def watch_checkpoints(output: str, serving_key: str, coordinator: str, finished: Event) -> None:
    """Score new committed checkpoints and the terminal export for an owned attempt."""
    attempt_id = None
    latest_attempted = 0
    failures = 0
    while True:
        training_finished = finished.is_set()
        try:
            attempt = read_stored_skyrl_attempt(output)
            if attempt_owned_by(attempt, coordinator):
                config = attempt.native.config
                outcome = attempt.result
                terminal = outcome.model if outcome is not None and outcome.state is LaunchState.SUCCEEDED else None
                if outcome is not None and outcome.state.is_terminal and terminal is None:
                    return
                root = StoragePath(config["artifacts"]["export_root"]).parent / "checkpoint-scores"
                state = root / attempt.attempt_id
                if attempt_id != attempt.attempt_id:
                    receipts = _record_step(root)
                    latest_attempted = max(
                        (row["step"] for row in receipts if row.get("attempt_id") == attempt.attempt_id), default=0
                    )
                    attempt_id = attempt.attempt_id
                if terminal is not None:
                    step = terminal.global_step
                    prior = _read_receipt(state / f"{step}.json")
                    if prior.get("mini") == "full" and prior.get("pooled_score") is not None:
                        return
                elif not training_finished:
                    try:
                        step = read_latest_checkpoint_step(config["artifacts"]["checkpoint_root"])
                    except FileNotFoundError:
                        step = 0
                    if step == config["skyrl"]["trainer"].get("max_steps"):
                        step = 0
                else:
                    return
                if terminal is not None or step > max(latest_attempted, attempt.resumed_step or 0):
                    latest_attempted = step
                    candidate = {"step": step, "attempt_id": attempt_id, "mini": "full" if terminal else "lite"}
                    try:
                        candidate.update(_score_checkpoint(attempt, state, serving_key, step, terminal))
                    except Exception as error:
                        failures += 1
                        candidate["error"] = type(error).__name__
                        logger.exception("Checkpoint evaluation failed at step %s (%s scoring errors)", step, failures)
                    _record_step(root, candidate)
                    if terminal is not None:
                        return
                    continue
        except Exception:
            failures += 1
            logger.exception("Checkpoint scoring could not read or write %s (%s scoring errors)", output, failures)
        if training_finished:
            return
        finished.wait(_POLL_SECONDS)
