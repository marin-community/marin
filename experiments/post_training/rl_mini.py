# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind the shared mini to an exported RL policy."""

from dataclasses import replace
from pathlib import Path
from typing import Literal

from evalrecords.records import EvaluationSelection
from marin.execution.fingerprint import fingerprint_hash
from marin.execution.lazy import ArtifactStep, artifact_identity
from marin.rl.skyrl import SkyRLPolicyModel

from experiments.evaluation.curated import load_evaluations
from experiments.evaluation.models import models
from experiments.evaluation.pipeline import EVALUATION_CONTROLLER_CLUSTER, EvaluationResult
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
    model: SkyRLPolicyModel, model_family: str, size: Literal["full", "lite"]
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
    return tuple(
        evaluate_model(
            model,
            serving,
            evaluations,
            version=MINI_VERSION,
            accelerator=None,
            submission_cluster=EVALUATION_CONTROLLER_CLUSTER,
            federated_cluster=None,
            max_concurrent=lanes,
        )
        for evaluations, lanes in ((chat, chat_lanes or len(chat)), (agent, len(agent)))
    )
