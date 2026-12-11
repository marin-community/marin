# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind the shared mini to an exported RL policy."""

import argparse
import json
import logging
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import monotonic
from typing import Literal

from evalrecords.records import EvaluationSelection, RLAttemptRef, RunStatus, read_record, record_path
from evalrecords.rollout_results import benchmark_scores
from finestore.reader import ReadView
from marin.execution.fingerprint import fingerprint_hash
from marin.execution.lazy import ArtifactStep, artifact_identity, run
from marin.rl.skyrl import SkyRLModelSource, SkyRLPolicyModel, SkyRLRun
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.evaluation.curated import load_evaluations
from experiments.evaluation.launch import EVALUATION_CONTROLLER_CLUSTER
from experiments.evaluation.models import models
from experiments.evaluation.pipeline import EvaluationResult
from experiments.post_training.skyrl_evaluation import evaluate_model

MINI_VERSION = "2026.11.30"
MINI_CONFIG_DIR = Path(__file__).resolve().parents[1] / "evaluation/configs/mini_2026_11_30"
MINI_LITE_EVALUATIONS = (
    "gpqa-diamond",
    "supergpqa-2500",
    "ifbench",
    "longbench-v2",
    "genomeqa",
    "livecodebench-sample",
    "simpleqa-verified",
    "facts-grounding-v2",
    "multichallenge",
    "physics-verified",
    "tb2",
    "ot-tblite",
    "ds-1000",
    "swebench-multilingual",
    "swebench-pro-hard",
    "swebench-science",
)
# Single-host serving uses the mini's four chat lanes. Multi-host Mochi runs all selected lanes.
_SERVING = {
    "mochi": ("mochi-sft-step400407", None),
    "snowball": ("marin-snowball-67b-a2b-v0.1", 4),
}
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
    """Read the mini's primary metrics and pool complete rounds by graded trial count."""
    scores = {}
    for result in results:
        for run_id in result.run_ids:
            record = read_record(record_path(result.records_prefix, run_id))
            curated = record.evaluation.curated
            if record.status is not RunStatus.SUCCEEDED or curated is None:
                continue
            name = record.evaluation.name
            (benchmark,) = benchmark_scores(ReadView(record.results_path)).values()
            metric = benchmark.protocol.primary_metric
            value = benchmark.metrics.get(metric)
            if value is None or not math.isfinite(value):
                continue
            if name in scores:
                raise ValueError(f"Duplicate mini-lite evaluation {name}")
            scores[name] = MiniEvaluationScore(
                run_id,
                metric,
                value,
                benchmark.coverage.n_scored,
                benchmark.coverage.n_attempted,
                len(curated.settings.source_rows) * benchmark.protocol.trials.count,
            )
    if set(scores) != set(MINI_LITE_EVALUATIONS) or any(
        score.n_expected <= 0 or score.n_scored != score.n_expected or score.n_attempted != score.n_expected
        for score in scores.values()
    ):
        return scores, None
    return scores, sum(score.value * score.n_scored for score in scores.values()) / sum(
        score.n_scored for score in scores.values()
    )


def run_mini_lite(
    steps: Sequence[ArtifactStep[EvaluationResult]],
) -> tuple[dict[str, MiniEvaluationScore], float | None]:
    """Run chat and agent groups in sequence and keep the scores each one produced."""
    results = []
    for step in steps:
        try:
            results.extend(run(step))
        except Exception:
            logger.exception("Mini-lite group %s failed", step.name)
    return mini_lite_scores(results)


def mini_evaluations(
    size: Literal["full", "lite"],
) -> tuple[tuple[EvaluationSelection, ...], tuple[EvaluationSelection, ...]]:
    """Select chat and agent evaluations in their source document order."""
    chat = load_evaluations(MINI_CONFIG_DIR / "chat.yaml")
    agent = load_evaluations(MINI_CONFIG_DIR / "agent.yaml")
    if size == "full":
        return chat, agent
    missing = set(MINI_LITE_EVALUATIONS) - {entry.name for entry in (*chat, *agent)}
    if missing:
        raise ValueError(f"Unknown mini-lite evaluations: {', '.join(sorted(missing))}")
    return (
        tuple(entry for entry in chat if entry.name in MINI_LITE_EVALUATIONS),
        tuple(entry for entry in agent if entry.name in MINI_LITE_EVALUATIONS),
    )


def mini_steps(
    model: SkyRLModelSource,
    model_family: str,
    size: Literal["full", "lite"],
    *,
    rl_attempt: RLAttemptRef | None = None,
    federated_cluster: str | None = None,
) -> tuple[ArtifactStep[EvaluationResult], ...]:
    """Build chat and agent mini evaluations for one exported policy."""
    if model_family not in _SERVING:
        raise ValueError(f"No mini serving profile for {model_family}")
    model_name, chat_lanes = _SERVING[model_family]
    export_key = fingerprint_hash(artifact_identity(model.step))[:12]
    serving = replace(
        models()[model_name],
        name=f"{model_family}-rl-{export_key}",
        location="",
        revision=None,
        identity=None,
        tokenizer=None,
        tokenizer_revision=None,
    )
    chat, agent = mini_evaluations(size)
    steps = []
    for group, evaluations, lanes in ((f"{size}-chat", chat, chat_lanes or len(chat)), ("agent", agent, len(agent))):
        step = evaluate_model(
            model,
            serving,
            evaluations,
            version=MINI_VERSION,
            accelerator=None,
            submission_cluster=EVALUATION_CONTROLLER_CLUSTER,
            federated_cluster=federated_cluster,
            max_concurrent=lanes,
            rl_attempt=rl_attempt,
        )
        steps.append(replace(step, name=f"evals/{serving.name}/mini-{group}-{step.fingerprint()[:12]}"))
    return tuple(steps)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a completed RL artifact with the mini from an Iris task.")
    parser.add_argument("run_output", help="RL artifact directory containing its result record")
    parser.add_argument("--model-family", required=True, choices=_SERVING)
    parser.add_argument("--mini", required=True, choices=("full", "lite"))
    args = parser.parse_args()
    configure_coreweave_s3()
    policy = ArtifactStep.adopt("mini/rl-export", MINI_VERSION, args.run_output, kind=SkyRLRun, read_only=True)
    started = monotonic()
    steps = mini_steps(SkyRLPolicyModel(policy), args.model_family, args.mini)
    if args.mini == "lite":
        scores, pooled = run_mini_lite(steps)
        print(
            json.dumps(
                {
                    "seconds": monotonic() - started,
                    "scores": {k: asdict(v) for k, v in scores.items()},
                    "pooled_score": pooled,
                }
            )
        )
        if pooled is None:
            raise SystemExit("Mini-lite did not score every declared trial")
    else:
        run(*steps)


if __name__ == "__main__":
    main()
