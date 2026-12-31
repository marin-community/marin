# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind the shared mini to an exported RL policy."""

from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Literal

from evalrecords.records import DEFAULT_EVALUATION_CONCURRENCY, EvaluationSelection, RLAttemptRef
from marin.evaluation.eval_env import DAYTONA_EVAL_API_KEY_ENV
from marin.evaluation.hardware import default_platform
from marin.execution.fingerprint import fingerprint_hash
from marin.execution.lazy import ArtifactStep, artifact_identity
from marin.rl.skyrl import SkyRLModelSource
from rigging.secrets import NAMED_SCHEME

from experiments.evaluation.curated import load_evaluations, selection_dataset
from experiments.evaluation.fleet import MARIN_EVAL_HARDWARE
from experiments.evaluation.models import models
from experiments.evaluation.pipeline import EvaluationResult, run_eval_pipeline_step
from experiments.post_training.skyrl_evaluation import evaluate_model

MINI_VERSION = "2026.11.30"
# Two serial groups of either mini fit within the 12-hour storage key lifetime.
MINI_TIMEOUT_SECONDS = 5 * 3600 + 1800
# The wait covers the first pass, the worker's 60-second retry wait, and a second pass over infrastructure errors.
# The 15-minute outage wait leaves less time for the second pass.
CHECKPOINT_MINI_TIMEOUT_SECONDS = 65 * 60
CHECKPOINT_MINI_MAX_TOKENS = 32_768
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
MINI_SERVING = {
    "mochi": "mochi-sft-step400407",
    "snowball": "marin-snowball-67b-a2b-v0.1",
}
MiniSize = Literal["full", "lite", "checkpoint"]


def _checkpoint_selection(evaluation: EvaluationSelection, *, agent: bool) -> EvaluationSelection:
    rows = 12
    if agent:
        trials = selection_dataset(evaluation, None).protocol.trials.count
        concurrency = evaluation.run.concurrency or DEFAULT_EVALUATION_CONCURRENCY
        rows = min(rows, max(1, concurrency // trials))
    run = evaluation.run.model_copy(
        update={
            "source_rows": evaluation.run.source_rows[:rows],
            "max_tokens": min(evaluation.run.max_tokens or CHECKPOINT_MINI_MAX_TOKENS, CHECKPOINT_MINI_MAX_TOKENS),
            "agent_timeout": 15 * 60 if agent else None,
            "max_attempts": 2,
        }
    )
    return evaluation.model_copy(update={"run": run})


def mini_evaluations(size: MiniSize) -> tuple[tuple[EvaluationSelection, ...], tuple[EvaluationSelection, ...]]:
    """Select chat and agent evaluations in their source document order."""
    chat = load_evaluations(MINI_CONFIG_DIR / "chat.yaml")
    agent = load_evaluations(MINI_CONFIG_DIR / "agent.yaml")
    if size == "full":
        return chat, agent
    chat = tuple(entry for entry in chat if entry.name in MINI_LITE_EVALUATIONS)
    agent = tuple(entry for entry in agent if entry.name in MINI_LITE_EVALUATIONS)
    if size == "checkpoint":
        return (
            tuple(_checkpoint_selection(entry, agent=False) for entry in chat),
            tuple(_checkpoint_selection(entry, agent=True) for entry in agent),
        )
    return chat, agent


def mini_secret_names(size: Literal["full", "lite"]) -> tuple[str, ...]:
    """Return the coordinator secrets required by the selected mini."""
    chat, agent = mini_evaluations(size)
    names = {ref.removeprefix(NAMED_SCHEME) for evaluation in (*chat, *agent) for ref in evaluation.run.judge_api_key}
    return tuple(sorted(names | {DAYTONA_EVAL_API_KEY_ENV}))


def mini_steps(
    model: SkyRLModelSource,
    serving_key: str,
    size: MiniSize,
    *,
    federated_cluster: str,
    rl_attempt: RLAttemptRef | None = None,
) -> tuple[ArtifactStep[EvaluationResult], ...]:
    """Build chat and agent mini evaluations for one exported policy."""
    export_key = fingerprint_hash(artifact_identity(model.step))[:12]
    serving = replace(
        models()[serving_key],
        name=f"{serving_key}-rl-{export_key}",
        location="",
        revision=None,
        identity=None,
        tokenizer=None,
        tokenizer_revision=None,
    )
    chat, agent = mini_evaluations(size)
    accelerator = MARIN_EVAL_HARDWARE.select(serving, default_platform(serving), override=None)
    chat_lanes = len(chat) if accelerator.task_count(1) > 1 else min(4, len(chat))
    timeout = CHECKPOINT_MINI_TIMEOUT_SECONDS if size == "checkpoint" else MINI_TIMEOUT_SECONDS
    steps = []
    for group, evaluations, lanes in ((f"{size}-chat", chat, chat_lanes), ("agent", agent, len(agent))):
        step = evaluate_model(
            model,
            serving,
            evaluations,
            version=MINI_VERSION,
            accelerator=None,
            # Mini runs inside the RL coordinator and its children use the same controller.
            submission_cluster=federated_cluster,
            federated_cluster=federated_cluster,
            max_concurrent=lanes,
            rl_attempt=rl_attempt,
        )
        steps.append(
            replace(
                step,
                name=f"evals/{serving.name}/mini-{group}-{step.fingerprint()[:12]}",
                run=partial(run_eval_pipeline_step, timeout=timeout),
            )
        )
    return tuple(steps)
