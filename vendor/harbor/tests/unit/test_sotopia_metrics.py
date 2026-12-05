# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import pytest
from finestore.rl.rollouts import (
    ROLLOUT_ATTEMPTS_TABLE,
    RolloutArtifact,
    RolloutAttempt,
    RolloutGrade,
    RolloutMetric,
    RolloutOutcome,
    iter_rollout_attempts,
    register_rollout_tables,
)
from finestore.store import DataStore
from harbor.metrics.sotopia import (
    EpisodeScore,
    correct_sotopia,
    length_controlled_scores,
)
from harbor.models.trial.config import AgentConfig, TaskConfig, TrialConfig
from harbor.models.trial.result import AgentInfo, TrialCompletion, TrialResult
from harbor.models.verifier.result import VerifierResult
from harbor_config.models.job.config import SotopiaCohort
from rltypes.grading import GraderSource, GradeVerdict, Outcome
from upath import UPath

RANGES = {
    "believability": (0, 10),
    "relationship": (-5, 5),
    "knowledge": (0, 10),
    "secret": (-10, 0),
    "social_rules": (-10, 0),
    "financial_and_material_benefits": (-5, 5),
    "goal": (0, 10),
}


def sotopia_archive(
    root: Path, length_offset: int, *, store_summary_blobs: bool = False
) -> float:
    scores = []
    with DataStore.open(str(root), writer_id="harbor") as store:
        register_rollout_tables(store)
        with store.unbounded_transaction() as transaction:
            for index in range(100):
                length = 100 + length_offset + index * (2 if length_offset else 1)
                score = 1 / (
                    1
                    + math.exp(
                        -(
                            0.5
                            + index % 5 * 0.03
                            + 0.8 * math.tanh((length - 200) / 150)
                        )
                    )
                )
                scores.append(score)
                task = f"task-{index}"
                trial = f"trial-{index}"
                metrics = {"sotopia_" + name: score for name in RANGES}
                summary = {
                    "evaluated_agent_index": 0,
                    "scores": [
                        {
                            name: minimum + score * (maximum - minimum)
                            for name, (minimum, maximum) in RANGES.items()
                        }
                    ],
                    "transcript": [
                        [
                            {"sender": "Environment", "receiver": "Alice"},
                            {"sender": "Environment", "receiver": "Bob"},
                        ],
                        [
                            {
                                "sender": "Alice",
                                "receiver": "Bob",
                                "message": "x" * length,
                            }
                        ],
                    ],
                }
                summary_bytes = json.dumps(summary).encode()
                artifacts: list[RolloutArtifact] = []
                if store_summary_blobs:
                    uri = transaction.write_object(
                        f"{trial}/agent/sotopia-summary.json",
                        summary_bytes,
                        metadata={"content_type": "application/json"},
                    )
                    artifacts.append(
                        RolloutArtifact(
                            path="agent/sotopia-summary.json",
                            uri=uri,
                            size_bytes=len(summary_bytes),
                        )
                    )
                else:
                    path = (
                        root
                        / "harbor_jobs"
                        / "job"
                        / trial
                        / "attempts"
                        / "0"
                        / "agent"
                        / "sotopia-summary.json"
                    )
                    path.parent.mkdir(parents=True)
                    path.write_bytes(summary_bytes)
                attempt = RolloutAttempt(
                    attempt_id="sotopia-hard",
                    rollout_id=trial,
                    phase="eval",
                    evaluation="sotopia-hard",
                    evaluation_step=-1,
                    group_id=f"sotopia-hard:{task}",
                    repetition_index=0,
                    retry_index=0,
                    task_id=task,
                    native_uid=trial,
                    harness="sotopia",
                    grades=[
                        RolloutGrade(
                            source=GraderSource.TASK_GRADING,
                            status=Outcome.GRADED,
                            score=score,
                            verdict=GradeVerdict.NOT_REPORTED,
                            method="harbor:verifier",
                            metric="reward",
                        )
                    ],
                    outcome=RolloutOutcome(status=Outcome.GRADED, reward=score),
                    artifacts=artifacts,
                    metrics=[
                        RolloutMetric(name=name, value=value)
                        for name, value in metrics.items()
                    ],
                )
                transaction.table(ROLLOUT_ATTEMPTS_TABLE).add(attempt.model_dump())
        store.seal()
    return sum(scores) / len(scores)


def candidate_trials(root):
    trials = []
    for attempt in iter_rollout_attempts(str(root)):
        directory = root / "harbor_jobs" / "job" / attempt.rollout_id
        config = TrialConfig(
            agent=AgentConfig(name="pi"),
            task=TaskConfig(path=Path("/tasks") / attempt.task_id),
            trial_name=attempt.rollout_id,
            job_id=uuid4(),
        )
        trials.append(
            TrialResult(
                task_name=attempt.task_id,
                trial_name=attempt.rollout_id,
                trial_uri=directory.as_uri(),
                trial_relpath=attempt.rollout_id,
                task_id=config.task.get_task_id(),
                task_checksum="fixture",
                config=config,
                agent_info=AgentInfo(name="sotopia", version="test"),
                verifier_result=VerifierResult(
                    rewards={m.name: m.value for m in attempt.metrics}
                ),
                finished_at=datetime.now(),
                completion=TrialCompletion(trajectory_present=False),
            )
        )
    return trials


def test_sotopia_correction_preserves_raw_scores_and_records_reproducible_inputs(
    tmp_path,
):
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    sotopia_archive(baseline, 0)
    raw = sotopia_archive(candidate, 200)
    trials = candidate_trials(candidate)
    trials_dir = UPath(candidate / "harbor_jobs" / "job")
    before = [trial.model_dump() for trial in trials]
    cohort = {
        "version": "test-v1",
        "models": [{"model": "baseline", "results_path": str(baseline)}],
    }
    result = correct_sotopia(
        trials,
        model="candidate",
        trials_dir=trials_dir,
        cohort=SotopiaCohort.model_validate(cohort),
    )
    adjusted = [
        row.length_controlled_overall
        for row in result.adjusted_episodes
        if row.model == "candidate"
    ]
    assert result.canonical_metrics["length_controlled_overall"] == pytest.approx(
        sum(adjusted) / 100
    )
    assert sum(adjusted) / 100 != pytest.approx(raw, abs=0.01)
    assert [trial.model_dump() for trial in trials] == before
    assert result.cohort == cohort
    assert len(result.source_episodes) == 200
    assert (
        correct_sotopia(
            trials,
            model="candidate",
            trials_dir=trials_dir,
            cohort=SotopiaCohort.model_validate(cohort),
        )
        == result
    )
    replacement = {
        **cohort,
        "models": [
            *cohort["models"],
            {"model": "candidate", "results_path": str(tmp_path / "superseded")},
        ],
    }
    replaced = correct_sotopia(
        trials,
        model="candidate",
        trials_dir=trials_dir,
        cohort=SotopiaCohort.model_validate(replacement),
    )
    assert replaced.source_episodes == result.source_episodes
    assert replaced.canonical_metrics == result.canonical_metrics
    relocated = tmp_path / "relocated-candidate"
    candidate.rename(relocated)
    trials_dir = UPath(relocated / "harbor_jobs" / "job")
    resumed = correct_sotopia(
        trials,
        model="candidate",
        trials_dir=trials_dir,
        cohort=SotopiaCohort.model_validate(cohort),
    )
    assert resumed == result
    next((baseline / "harbor_jobs").rglob("sotopia-summary.json")).unlink()
    with pytest.raises(ValueError, match="missing SOTOPIA summary"):
        correct_sotopia(
            trials,
            model="candidate",
            trials_dir=trials_dir,
            cohort=SotopiaCohort.model_validate(cohort),
        )


def test_length_control_removes_synthetic_verbosity_bonus() -> None:
    episodes = []
    for task_index in range(40):
        task = f"task-{task_index}"
        task_effect = (task_index % 5 - 2) * 0.08
        short_length = 80 + 3 * task_index
        long_length = 280 + 11 * task_index
        median = (short_length + long_length) / 2
        scale = 180
        for model, length in (("short", short_length), ("long", long_length)):
            length_bonus = 0.9 * math.tanh((length - median) / scale)
            score = 1 / (1 + math.exp(-(0.7 + task_effect + length_bonus)))
            episodes.append(EpisodeScore(model, task, score, length))

    fit = length_controlled_scores(episodes, regularization=(100.0,))
    by_model = {row.model: row for row in fit.scores}

    assert by_model["long"].raw_overall > by_model["short"].raw_overall + 0.15
    assert math.isclose(
        by_model["long"].length_controlled_overall,
        by_model["short"].length_controlled_overall,
        abs_tol=0.02,
    )


def test_sotopia_reads_summary_blobs_from_rollout_artifacts(tmp_path: Path) -> None:
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    sotopia_archive(baseline, 0, store_summary_blobs=True)
    assert not (baseline / "harbor_jobs").exists()
    sotopia_archive(candidate, 200)
    trials = candidate_trials(candidate)
    trials_dir = UPath(candidate / "harbor_jobs" / "job")
    cohort = {
        "version": "test-v1",
        "models": [{"model": "baseline", "results_path": str(baseline)}],
    }

    result = correct_sotopia(
        trials,
        model="candidate",
        trials_dir=trials_dir,
        cohort=SotopiaCohort.model_validate(cohort),
    )

    assert len(result.source_episodes) == 200
    assert "length_controlled_overall" in result.canonical_metrics
