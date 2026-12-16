# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Eval policy releases and direct record compliance admission.

A release pins one compliant full run per baseline and evaluation in ``policy-releases/<version>.json``
alongside frozen evaluation specs. The git tag ``eval-policy-<version>`` is pushed before the manifest is
written, so every stored manifest represents a released version.
"""

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from rigging.filesystem.factory import open_url
from rigging.filesystem.step_status import STATUS_SUCCESS
from rigging.filesystem.storage_path import StoragePath, prefix_join

from evalrecords.eval_policy import record_policy_violations
from evalrecords.policy_runs import (
    agent_token_budgets,
    curated_archive_problems,
    effective_served_window,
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
_EMPTY_PINS: Mapping[str, "ReleasedRun"] = MappingProxyType({})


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
    carried_from: str | None = None


@dataclass(frozen=True)
class RecordOrigin:
    """Observed object-storage prefix and raw ``record.json`` SHA-256 of an ingested run."""

    records_prefix: str
    record_sha256: str | None = None


def _pin_matches_origin(pin: ReleasedRun, origins: Mapping[str, RecordOrigin] | None) -> bool:
    if origins is None:
        return True
    origin = origins.get(pin.run_id)
    if origin is None:
        return False
    return (
        origin.records_prefix.rstrip("/") == pin.records_prefix.rstrip("/") and origin.record_sha256 == pin.record_sha256
    )


class PolicyRelease(BaseModel):
    """Immutable manifest for a released policy version."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    commit: str
    base: str | None = None
    baselines: tuple[str, ...] = ()
    evaluations: dict[str, PolicyEvalSpec] = Field(default_factory=dict)
    runs: tuple[ReleasedRun, ...] = ()
    max_chat_infra_failure_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    max_agent_infra_failure_fraction: float = Field(default=0.0, ge=0.0, le=1.0)

    def content(self) -> bytes:
        exclude = (
            {"max_chat_infra_failure_fraction", "max_agent_infra_failure_fraction"}
            if self.max_chat_infra_failure_fraction == 0.0 and self.max_agent_infra_failure_fraction == 0.0
            else None
        )
        return self.model_dump_json(indent=2, exclude=exclude).encode()


def release_tag(version: str) -> str:
    return f"{RELEASE_TAG_PREFIX}{version}"


def release_path(version: str) -> str:
    return prefix_join(RELEASES_PREFIX, f"{version}.json")


def load_releases(prefix: str = RELEASES_PREFIX) -> dict[str, PolicyRelease]:
    """Read every released policy manifest JSON under ``prefix``, verifying each filename matches its version."""
    releases: dict[str, PolicyRelease] = {}
    for path in StoragePath(prefix_join(prefix, "*.json")).glob():
        with open_url(str(path), "rb") as handle:
            release = PolicyRelease.model_validate_json(handle.read())
        expected_name = f"{release.version}.json"
        if path.name != expected_name:
            raise ValueError(f"{path}: filename {path.name!r} does not match release version {release.version!r}")
        releases[release.version] = release
    return releases


def record_sha256(records_prefix: str, run_id: str) -> str:
    """Return the SHA-256 hex digest of a run's ``record.json`` bytes."""
    with open_url(record_path(records_prefix, run_id), "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def _release_record_violations(
    record: EvalRunRecord, release: PolicyRelease, *, require_archive_window: bool = False
) -> tuple[str, ...]:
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

    max_infra = (
        release.max_agent_infra_failure_fraction
        if curated.agent is not None
        else release.max_chat_infra_failure_fraction
    )
    reasons.extend(
        curated_archive_problems(
            record,
            expected_model_window=model_config.serve.max_model_len,
            protocol_context_window=format_spec.protocol_context_window if format_spec is not None else None,
            full_run=True,
            step_succeeded=(record.step_status == STATUS_SUCCESS),
            require_archive_window=require_archive_window,
            max_infra_failure_fraction=max_infra,
        )
    )
    served_window = effective_served_window(record)
    if (
        record.status is RunStatus.SUCCEEDED
        and format_spec is not None
        and curated.agent is not None
        and served_window is not None
    ):
        expected_input, expected_output = agent_token_budgets(
            served_window,
            protocol_max_input_tokens=format_spec.agent_max_input_tokens,
            protocol_max_output_tokens=format_spec.agent_max_output_tokens,
            settings_max_tokens=curated.settings.max_tokens,
            model_max_gen_tokens=model_config.generation.max_gen_toks,
        )
        if curated.agent.max_input_tokens != expected_input:
            reasons.append(f"agent max_input_tokens {curated.agent.max_input_tokens}, expected {expected_input}")
        if curated.agent.max_output_tokens != expected_output:
            reasons.append(f"agent max_output_tokens {curated.agent.max_output_tokens}, expected {expected_output}")
    return tuple(reasons)


def release_violations(
    record: EvalRunRecord,
    release: PolicyRelease,
    *,
    origin: RecordOrigin | None = None,
    require_archive_window: bool = False,
) -> tuple[str, ...]:
    """Check ``record`` against one explicit ``release`` manifest, admitting pinned and carried runs."""
    origins = {record.run_id: origin} if origin is not None else None
    if any(run.run_id == record.run_id and _pin_matches_origin(run, origins) for run in release.runs):
        return ()
    if record.version != release.version:
        return (f"version {record.version!r}, release gives {release.version!r}",)
    return _release_record_violations(record, release, require_archive_window=require_archive_window)


@dataclass(frozen=True)
class ReleaseAdmission:
    """Cohort admission rules for released policy versions, falling back to legacy rules for others."""

    releases: Mapping[str, PolicyRelease] = field(default_factory=lambda: MappingProxyType({}))
    origins: Mapping[str, RecordOrigin] | None = None
    _pinned_by_version: Mapping[str, Mapping[str, ReleasedRun]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "releases", MappingProxyType(dict(self.releases)))
        frozen_origins = MappingProxyType(dict(self.origins)) if self.origins is not None else None
        object.__setattr__(self, "origins", frozen_origins)
        object.__setattr__(
            self,
            "_pinned_by_version",
            MappingProxyType(
                {
                    version: MappingProxyType(
                        {run.run_id: run for run in release.runs if _pin_matches_origin(run, frozen_origins)}
                    )
                    for version, release in self.releases.items()
                }
            ),
        )

    def violations(self, record: EvalRunRecord) -> tuple[str, ...]:
        """Return reasons ``record`` is not admitted to its cohort, or empty when admitted."""
        release = self.releases.get(record.version) if record.version is not None else None
        if release is None:
            return record_policy_violations(record)
        if record.run_id in self.pinned_runs(record.version):
            return ()
        return _release_record_violations(record, release)

    def pinned_runs(self, version: str | None) -> Mapping[str, ReleasedRun]:
        """Return verified pinned runs for ``version`` keyed by run ID, or empty if unreleased."""
        if version is None:
            return _EMPTY_PINS
        return self._pinned_by_version.get(version, _EMPTY_PINS)

    def cohort_record(self, record: EvalRunRecord, version: str | None) -> EvalRunRecord | None:
        """Return ``record`` as seen by cohort ``version``, or None if excluded."""
        if version is not None and record.run_id in self.pinned_runs(version):
            return record if record.version == version else record.model_copy(update={"version": version})
        if version is not None and record.version == version and self.violations(record):
            return None
        return record


NO_RELEASES = ReleaseAdmission()
