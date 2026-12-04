# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Eval policy releases and direct record compliance admission.

A release pins one compliant full run per baseline and evaluation in ``policy-releases/<version>.json``
alongside frozen evaluation specs. The git tag ``eval-policy-<version>`` is pushed before the manifest is
written, so every stored manifest represents a released version.
"""

import hashlib
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from rigging.filesystem.factory import open_url
from rigging.filesystem.step_status import STATUS_SUCCESS
from rigging.filesystem.storage_path import prefix_join

from evalrecords.eval_policy import record_policy_violations
from evalrecords.policy_runs import (
    curated_archive_problems,
    is_dirty_run,
    json_differences,
    short_json,
)
from evalrecords.records import (
    CW_RECORDS_PREFIX,
    EvalRunRecord,
    PromptFormat,
    RunStatus,
    evaluation_identity,
    record_path,
)

RELEASES_PREFIX = prefix_join(CW_RECORDS_PREFIX, "policy-releases")
RELEASE_TAG_PREFIX = "eval-policy-"


def strip_agent_budgets(identity: dict[str, Any]) -> dict[str, Any]:
    """Remove model-window-dependent agent token budgets from an ``evaluation_identity`` dict."""
    curated = identity.get("curated")
    if not isinstance(curated, dict) or not isinstance(curated.get("agent"), dict):
        return identity
    agent = {k: v for k, v in curated["agent"].items() if k not in {"max_input_tokens", "max_output_tokens"}}
    return {**identity, "curated": {**curated, "agent": agent}}


class PolicyFormatSpec(BaseModel):
    """Frozen per-prompt-format evaluation identity and context bounds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    identity: dict[str, Any]
    protocol_context_window: int | None = None
    agent_max_input_tokens: int | None = None
    agent_max_output_tokens: int | None = None


class PolicyEvalSpec(BaseModel):
    """Frozen evaluation specification recorded in a release manifest for direct verification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    eval_runtime: str
    formats: dict[str, PolicyFormatSpec]


class ReleasedRun(BaseModel):
    """One baseline run pinned by a policy release."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str
    evaluation: str
    run_id: str
    records_prefix: str
    inputs_digest: str
    commit: str
    record_sha256: str
    archive_version: str
    scores: dict[str, dict[str, float]]
    carried_from: str | None = None


class PolicyRelease(BaseModel):
    """Immutable manifest for a released policy version."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    commit: str
    base: str | None = None
    baselines: tuple[str, ...] = ()
    evaluations: dict[str, PolicyEvalSpec] = Field(default_factory=dict)
    runs: tuple[ReleasedRun, ...] = ()

    def content(self) -> bytes:
        return self.model_dump_json(indent=2).encode()


def release_tag(version: str) -> str:
    return f"{RELEASE_TAG_PREFIX}{version}"


def release_path(version: str) -> str:
    return prefix_join(RELEASES_PREFIX, f"{version}.json")


def record_sha256(records_prefix: str, run_id: str) -> str:
    """Return the SHA-256 hex digest of a run's ``record.json`` bytes."""
    with open_url(record_path(records_prefix, run_id), "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def _release_record_violations(record: EvalRunRecord, release: PolicyRelease) -> tuple[str, ...]:
    """Check a non-pinned run against a released policy's frozen manifest."""
    reasons: list[str] = []
    if record.model.name in release.baselines:
        reasons.append(f"baseline {record.model.name} run is not pinned by release {release.version}")
    if record.provenance.git_sha != release.commit:
        reasons.append(f"ran at {record.provenance.git_sha[:12]}, not the release commit {release.commit[:12]}")
    if is_dirty_run(record):
        reasons.append("launched from a checkout with uncommitted changes")

    spec = release.evaluations.get(record.evaluation.name)
    if spec is None:
        reasons.append(f"{record.evaluation.name} is not in release {release.version}")
        return tuple(reasons)
    if record.provenance.eval_runtime != spec.eval_runtime:
        reasons.append(
            f"eval_runtime: ran {short_json(record.provenance.eval_runtime)}, "
            f"policy gives {short_json(spec.eval_runtime)}"
        )
    curated = record.evaluation.curated
    if curated is None:
        reasons.append("not a curated evaluation")
        return tuple(reasons)
    if curated.settings.source_limit is not None:
        reasons.append(f"smoke run (source_limit={curated.settings.source_limit})")

    model_config = record.model.config or record.model.source_config
    if model_config is None:
        reasons.append("record contains no model config")
        return tuple(reasons)
    prompt_fmt = PromptFormat.CHAT.value if model_config.apply_chat_template else PromptFormat.COMPLETION.value
    format_spec = spec.formats.get(prompt_fmt)
    if format_spec is None:
        reasons.append(f"{record.evaluation.name} does not support prompt format {prompt_fmt}")
    else:
        actual_identity = strip_agent_budgets(evaluation_identity(record.evaluation))
        reasons.extend(json_differences(format_spec.identity, actual_identity, "eval"))

    reasons.extend(
        curated_archive_problems(
            record,
            expected_model_window=model_config.serve.max_model_len,
            protocol_context_window=format_spec.protocol_context_window if format_spec is not None else None,
            agent_max_input_tokens=format_spec.agent_max_input_tokens if format_spec is not None else None,
            max_tokens=curated.settings.max_tokens,
            full_run=True,
            step_succeeded=(record.step_status == STATUS_SUCCESS),
        )
    )
    if (
        record.status is RunStatus.SUCCEEDED
        and format_spec is not None
        and curated.agent is not None
        and curated.served_context_window is not None
    ):
        window = curated.served_context_window
        expected_input = min(format_spec.agent_max_input_tokens or window, window)
        if curated.agent.max_input_tokens != expected_input:
            reasons.append(f"agent max_input_tokens {curated.agent.max_input_tokens}, expected {expected_input}")
        run_cap = min(
            curated.settings.max_tokens or window,
            model_config.generation.max_gen_toks or window,
            window - 1,
        )
        expected_output = min(run_cap, format_spec.agent_max_output_tokens or run_cap)
        if curated.agent.max_output_tokens != expected_output:
            reasons.append(f"agent max_output_tokens {curated.agent.max_output_tokens}, expected {expected_output}")
    return tuple(reasons)


class ReleaseAdmission(BaseModel):
    """Cohort admission rules for released policy versions, falling back to legacy rules for others."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    releases: dict[str, PolicyRelease] = Field(default_factory=dict)

    def violations(self, record: EvalRunRecord) -> tuple[str, ...]:
        """Return reasons ``record`` is not admitted to its cohort, or empty when admitted."""
        release = self.releases.get(record.version) if record.version is not None else None
        if release is None:
            return record_policy_violations(record)
        if any(run.run_id == record.run_id for run in release.runs):
            return ()
        return _release_record_violations(record, release)

    def pinned_runs(self, version: str | None) -> dict[str, ReleasedRun]:
        """Return pinned runs for ``version`` keyed by run ID, or empty if unreleased."""
        release = self.releases.get(version) if version is not None else None
        if release is None:
            return {}
        return {run.run_id: run for run in release.runs}


NO_RELEASES = ReleaseAdmission()
