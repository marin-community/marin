# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind model artifacts to the evaluation pipeline."""

import json
from dataclasses import replace

from evalrecords.records import CheckpointSamplingDefaults, RLAttemptRef
from marin.evaluation.model_config import ModelConfig
from marin.execution.lazy import ArtifactStep, StepContext
from marin.rl.skyrl import SkyRLModelSource, SkyRLPolicyModel
from rigging.filesystem.storage_path import StoragePath

from experiments.evaluation.evals import EvaluationDefinition
from experiments.evaluation.launch import DEFAULT_EVAL_CONCURRENCY
from experiments.evaluation.pipeline import EvaluationResult, eval_step
from vendor.skyrl.marinskyrl.hf_model import GENERATION_CONFIG_NAME


def read_checkpoint_sampling_defaults(export_path: str) -> CheckpointSamplingDefaults | None:
    """Read the exported policy's sampling defaults when it declares them."""
    try:
        config = json.loads((StoragePath(export_path) / GENERATION_CONFIG_NAME).read_text())
    except FileNotFoundError:
        return None
    defaults = CheckpointSamplingDefaults.model_validate(config)
    return defaults if defaults.temperature is not None or defaults.top_p is not None else None


def evaluate_model(
    model: SkyRLModelSource,
    serving: ModelConfig,
    evals: tuple[EvaluationDefinition, ...],
    *,
    version: str,
    accelerator: str | None,
    submission_cluster: str,
    federated_cluster: str | None,
    max_concurrent: int = DEFAULT_EVAL_CONCURRENCY,
    rl_attempt: RLAttemptRef | None = None,
) -> ArtifactStep[EvaluationResult]:
    """Evaluate an artifact using a serving config with an empty location."""
    if serving.location or any(
        value is not None
        for value in (serving.revision, serving.identity, serving.tokenizer, serving.tokenizer_revision)
    ):
        raise ValueError("Evaluation location, revision, identity, tokenizer and tokenizer_revision come from the model")

    def resolve_model(ctx: StepContext) -> ModelConfig:
        resolved = model.resolve(ctx)
        return replace(
            serving,
            location=resolved.uri,
            identity=resolved.identity,
            tokenizer=resolved.tokenizer_uri or resolved.uri,
            tokenizer_revision=resolved.tokenizer_revision,
        )

    def resolve_rl_attempt(ctx: StepContext) -> RLAttemptRef | None:
        reference = rl_attempt
        if isinstance(model, SkyRLPolicyModel):
            run = ctx.resolved(model.step)
            if run.run_id is None or run.attempt_id is None:
                return None
            reference = RLAttemptRef(run_id=run.run_id, attempt_id=run.attempt_id, step=run.global_step)
        if reference is None:
            return None
        defaults = read_checkpoint_sampling_defaults(model.resolve(ctx).uri)
        return reference.model_copy(update={"sampling_defaults": defaults})

    return eval_step(
        serving,
        evals,
        version=version,
        deps=model.deps(),
        resolve_model=resolve_model,
        resolve_rl_attempt=resolve_rl_attempt,
        accelerator=accelerator,
        submission_cluster=submission_cluster,
        federated_cluster=federated_cluster,
        max_concurrent=max_concurrent,
    )
