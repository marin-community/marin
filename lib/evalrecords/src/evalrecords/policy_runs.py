# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared run-ID parsing, identity diffing, and archive compliance checks for eval policies."""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from evalrecords.records import EvalRunRecord, RunStatus, TaskCoverage

_MAX_VALUE_CHARS = 60
_MISSING = object()
_RUN_ID_PATTERN = re.compile(
    r"^(?P<base>.+-(?P<inputs_digest>[0-9a-f]{32}))-"
    r"(?P<commit>[0-9a-f]{12})(?:-dirty(?P<dirty_tree>[0-9a-f]{7,40}))?-a(?P<attempt>[1-9][0-9]*)$"
)


class Verdict(StrEnum):
    VALID = "valid"
    INVALID = "invalid"


def run_base(version: str, model: str, evaluation: str, inputs_digest: str) -> str:
    """Return the version-scoped base prefix shared by all attempts of one policy evaluation."""
    return f"policy-{version}-{model}-{evaluation}-{inputs_digest}"


@dataclass(frozen=True)
class PolicyRunId:
    """Structured policy run ID: ``policy-<version>-<model>-<eval>-<digest>-<commit>[-dirty<tree>]-a<attempt>``."""

    base: str
    inputs_digest: str
    commit: str
    attempt: int
    dirty_tree: str | None = None

    @property
    def dirty(self) -> bool:
        return self.dirty_tree is not None

    @property
    def checkout(self) -> str:
        return f"{self.commit}-dirty{self.dirty_tree}" if self.dirty_tree is not None else self.commit

    def format(self) -> str:
        return f"{self.base}-{self.checkout}-a{self.attempt}"

    @classmethod
    def make(
        cls,
        *,
        version: str,
        model: str,
        evaluation: str,
        inputs_digest: str,
        commit: str,
        attempt: int,
        dirty_tree: str | None = None,
    ) -> "PolicyRunId":
        return cls(
            base=run_base(version, model, evaluation, inputs_digest),
            inputs_digest=inputs_digest,
            commit=commit[:12],
            attempt=attempt,
            dirty_tree=dirty_tree,
        )

    @classmethod
    def parse(cls, run_id: str) -> "PolicyRunId":
        """Parse a policy run ID string, raising ValueError if it does not match."""
        parsed = cls.try_parse(run_id)
        if parsed is None:
            raise ValueError(f"{run_id!r} is not a policy run ID")
        return parsed

    @classmethod
    def try_parse(cls, run_id: str) -> "PolicyRunId | None":
        """Parse a policy run ID string, or return None for non-policy run IDs."""
        match = _RUN_ID_PATTERN.fullmatch(run_id)
        if match is None:
            return None
        return cls(
            base=match["base"],
            inputs_digest=match["inputs_digest"],
            commit=match["commit"],
            attempt=int(match["attempt"]),
            dirty_tree=match["dirty_tree"],
        )


def short_json(value: object) -> str:
    """Serialize ``value`` as truncated JSON for concise compliance diagnostics."""
    text = json.dumps(value)
    return text if len(text) <= _MAX_VALUE_CHARS else f"{text[:_MAX_VALUE_CHARS]}…"


def json_differences(expected: Mapping[str, Any], actual: Mapping[str, Any], path: str) -> list[str]:
    """Return dotted paths where JSON-decoded ``actual`` differs from ``expected``."""
    return _diff_values(expected, actual, path)


def _diff_values(expected: Any, actual: Any, path: str) -> list[str]:
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        return [
            diff
            for key in sorted(expected.keys() | actual.keys())
            for diff in _diff_values(expected.get(key, _MISSING), actual.get(key, _MISSING), f"{path}.{key}")
        ]
    if expected is _MISSING:
        return [f"{path}: unexpected {short_json(actual)}"]
    if actual is _MISSING:
        return [f"{path}: missing, policy gives {short_json(expected)}"]
    if type(expected) is type(actual) and expected == actual:
        return []
    return [f"{path}: ran {short_json(actual)}, policy gives {short_json(expected)}"]


def is_dirty_run(record: EvalRunRecord) -> bool:
    """Whether ``record`` came from a checkout with uncommitted changes."""
    parsed = PolicyRunId.try_parse(record.run_id)
    return bool((parsed is not None and parsed.dirty) or record.provenance.git_dirty)


def effective_context_window(
    served_window: int | None,
    *,
    protocol_window: int | None = None,
    agent_max_input_tokens: int | None = None,
) -> int | None:
    """Return the effective context window bounding prompts and replies for a curated evaluation."""
    if protocol_window is not None:
        return protocol_window
    if agent_max_input_tokens is not None:
        return min(agent_max_input_tokens, served_window) if served_window is not None else agent_max_input_tokens
    return served_window


def reply_token_budget(
    context_window: int,
    *,
    settings_max_tokens: int | None,
    model_max_gen_tokens: int | None,
) -> int:
    """Return the run's reply token cap under a served context window."""
    return min(settings_max_tokens or context_window, model_max_gen_tokens or context_window, context_window - 1)


def agent_token_budgets(
    context_window: int,
    *,
    protocol_max_input_tokens: int | None,
    protocol_max_output_tokens: int | None,
    settings_max_tokens: int | None,
    model_max_gen_tokens: int | None,
) -> tuple[int, int]:
    """Return ``(max_input_tokens, max_output_tokens)`` for an agent benchmark at ``context_window``."""
    run_budget = reply_token_budget(
        context_window,
        settings_max_tokens=settings_max_tokens,
        model_max_gen_tokens=model_max_gen_tokens,
    )
    return (
        min(protocol_max_input_tokens or context_window, context_window),
        min(run_budget, protocol_max_output_tokens or run_budget),
    )


def effective_served_window(record: EvalRunRecord) -> int | None:
    """Return the effective served context window recorded on ``record.serving``, if any."""
    if record.serving is None or not record.serving.effective:
        return None
    window = record.serving.max_model_len
    return window if window is not None and window > 0 else None


def infra_error_limit_exceeded(coverage: TaskCoverage, max_infra_failure_fraction: float) -> bool:
    """Return whether ``coverage`` has ``infra_error`` attempts exceeding ``max_infra_failure_fraction``."""
    infra_errors = coverage.errors.get("infra_error", 0)
    if not infra_errors:
        return False
    attempted = coverage.n_attempted
    return attempted is None or attempted <= 0 or infra_errors / attempted > max_infra_failure_fraction


def curated_archive_problems(
    record: EvalRunRecord,
    *,
    expected_model_window: int | None,
    protocol_context_window: int | None,
    full_run: bool,
    expected_results_path: str | None = None,
    step_succeeded: bool | None = None,
    require_archive_window: bool = False,
    max_infra_failure_fraction: float = 0.0,
) -> list[str]:
    """Check archive ownership, completion status, served context window, and trial coverage."""
    problems: list[str] = []
    if expected_results_path is not None:
        if record.results_path != expected_results_path:
            problems.append(f"archive path {record.results_path} differs from {expected_results_path}")
    elif not record.results_path.rstrip("/").endswith(f"/{record.run_id}/results"):
        problems.append(f"archive path {record.results_path} is not this run's results directory")
    if record.status is not RunStatus.SUCCEEDED:
        problems.append(f"{record.status.value}: {record.error}")
        return problems
    if step_succeeded is False:
        problems.append("record succeeded but its step did not finish successfully")
    served = effective_served_window(record)
    if record.evaluation.curated is None or served is None:
        problems.append("record has no effective served context window")
        return problems
    archive_window = record.evaluation.curated.archive_context_window
    if archive_window is None:
        if require_archive_window:
            problems.append("archive has no run descriptor")
    elif archive_window != served:
        problems.append(f"archive window {archive_window} differs from served window {served}")
    if expected_model_window is not None and served != expected_model_window:
        problems.append(f"server window {served}, model config gives {expected_model_window}")
    if protocol_context_window is not None and served < protocol_context_window:
        problems.append(f"served at {served}, below benchmark window {protocol_context_window}")
    if not record.coverage:
        problems.append("no coverage in the run archive")
    for task, coverage in sorted(record.coverage.items()):
        if coverage.n_attempted == 0:
            problems.append(f"{task}: selection admitted no trials")
        if unfinished := coverage.errors.get("unfinished", 0):
            problems.append(f"{task}: {unfinished} selected trials never finished")
        if infra_error_limit_exceeded(coverage, max_infra_failure_fraction):
            infra_errors = coverage.errors.get("infra_error", 0)
            problems.append(
                f"{task}: {infra_errors} of {coverage.n_attempted} attempts ended in infra_error "
                f"(exceeds limit {max_infra_failure_fraction:.1%})"
            )
        if full_run and coverage.n_undecided > 0:
            problems.append(f"{task}: selection left {coverage.n_undecided} items undecided")
    return problems
