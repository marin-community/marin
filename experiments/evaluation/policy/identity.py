# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run IDs, checkout state, and version-independent input digests for eval policies."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evalrecords.policy_runs import PolicyRunId, run_base
from evalrecords.records import (
    EvalRef,
    EvalRunRecord,
    EvaluationSelection,
    ModelRef,
    evaluation_identity,
    model_identity,
)
from marin.evaluation.model_config import ModelConfig
from rigging.provenance import Provenance, git_output


@dataclass(frozen=True)
class TargetModel:
    """One model targeted by a policy command and whether it is a declared baseline."""

    model: ModelConfig
    baseline: bool


@dataclass(frozen=True)
class CheckoutState:
    """Git commit and optional dirty tree hash for the current checkout."""

    commit: str
    dirty_tree: str | None = None

    @property
    def short_commit(self) -> str:
        return self.commit[:12]

    @property
    def dirty(self) -> bool:
        return self.dirty_tree is not None

    @property
    def label(self) -> str:
        return f"{self.short_commit}-dirty{self.dirty_tree}" if self.dirty_tree is not None else self.short_commit


def current_checkout(root: Path) -> CheckoutState:
    """Read HEAD commit and uncommitted-change tree hash from ``root``."""
    commit = git_output(["rev-parse", "HEAD"], root)
    provenance = Provenance.from_git(root)
    return CheckoutState(commit=commit, dirty_tree=provenance.tree_hash if provenance.dirty else None)


def compute_inputs_digest(
    *,
    model_ref: ModelRef,
    eval_ref: EvalRef,
    eval_runtime: str,
    inference_build: dict[str, Any],
    accelerator: str,
    checkpoint_digest: str | None,
) -> str:
    """Compute a 32-hex version-independent digest of all inputs that define a policy run."""
    payload = json.dumps(
        {
            "model": model_identity(model_ref),
            "evaluation": evaluation_identity(eval_ref),
            "runtime": eval_runtime,
            "inference": inference_build,
            "accelerator": accelerator,
            "checkpoint": checkpoint_digest,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:32]


@dataclass(frozen=True)
class PlannedEvaluation:
    """One model-evaluation pair resolved against a policy and ready for discovery or launch."""

    selection: EvaluationSelection
    model: ModelConfig
    model_ref: ModelRef
    eval_ref: EvalRef
    eval_runtime: str
    records_prefix: str
    inputs_digest: str
    base: str
    protocol_context_window: int | None = None
    agent_max_input_tokens: int | None = None

    @property
    def name(self) -> str:
        return self.selection.name


@dataclass(frozen=True)
class FoundRun:
    """An existing policy run discovered under a records prefix."""

    parsed: PolicyRunId
    record: EvalRunRecord | None
    step_succeeded: bool

    @property
    def run_id(self) -> str:
        return self.parsed.format()


# Re-exported for policy callers so run-ID helpers stay accessible from policy.identity.
_POLICY_RUN_EXPORTS = (PolicyRunId, run_base)
