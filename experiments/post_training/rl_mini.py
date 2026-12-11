# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind the shared mini to an exported RL policy."""

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Literal

from evalrecords.records import EvaluationSelection, RLAttemptRef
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
    run(*mini_steps(SkyRLPolicyModel(policy), args.model_family, args.mini))


if __name__ == "__main__":
    main()
