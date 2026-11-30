# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Typed run policy: validated Pydantic settings paired with prompt templates."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator

from taskforge.content_hash import digest
from taskforge.llm.policy import LLMPolicy, ReasoningEffort
from taskforge.models import BandOutcome, BandRules, Budget

GRADER_BASE_IMAGE = "docker.io/library/python@sha256:a6e34c598f2467ed0e9a8d349809fcd8b5c603269512df273a0bb1784edc11b1"
DEFAULTS_DIR = Path(__file__).parent / "defaults"


class _Section(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class BandSettings(_Section):
    low: float = Field(default=0.25, ge=0.0, le=1.0)
    high: float = Field(default=0.75, ge=0.0, le=1.0)
    accept_too_easy: StrictBool = True

    @model_validator(mode="after")
    def _check_order(self) -> "BandSettings":
        if self.low > self.high:
            raise ValueError("band.low must not exceed band.high")
        return self

    def to_rules(self) -> BandRules:
        accepted = frozenset(
            {BandOutcome.IN_BAND, BandOutcome.TOO_EASY} if self.accept_too_easy else {BandOutcome.IN_BAND}
        )
        return BandRules(self.low, self.high, accepted)


class BudgetSettings(_Section):
    max_validation_retries: StrictInt = Field(default=2, ge=0)
    max_modify_rounds: StrictInt = Field(default=2, ge=0)
    max_missing_trials: StrictInt = Field(default=0, ge=0)
    final_revisions: StrictInt = Field(default=1, ge=0)

    def to_budget(self) -> Budget:
        return Budget(self.max_modify_rounds, self.max_validation_retries, self.max_missing_trials, self.final_revisions)


class ToolsSettings(_Section):
    output_chars: StrictInt = Field(default=20_000, ge=240)


class SandboxSettings(_Section):
    memory_mb: StrictInt = Field(default=8192, gt=0)
    output_budget_mb: StrictInt = Field(default=1024, gt=0)


class ProposalsSettings(_Section):
    environments: tuple[str, ...] = ("reasoning", "shellsim")
    verifications: tuple[str, ...] = ("code", "decision_model", "answer_in_box")


class AuthorSettings(_Section):
    model: str = "deepseek-v4.1-flash"
    context_tokens: StrictInt = Field(default=262_144, gt=0)
    image: str = GRADER_BASE_IMAGE
    packages: tuple[str, ...] = ()
    workdir: str = "/workspace"


class SolverSettings(_Section):
    model: str = "glm-5.3"
    context_tokens: StrictInt = Field(default=262_144, gt=0)
    k: StrictInt = Field(default=3, ge=1)
    confirmation_k: StrictInt = Field(default=5, ge=0)
    attempt_timeout: float = Field(default=8400.0, gt=0.0)
    time_limit: float = Field(default=4200.0, gt=0.0)
    tool_timeout: float = Field(default=120.0, gt=0.0)
    command_timeout: float = Field(default=30.0, gt=0.0)
    cleanup_timeout: float = Field(default=60.0, gt=0.0)
    concurrency: StrictInt = Field(default=8, ge=1)
    heartbeat_interval: float = Field(default=300.0, gt=0.0)


class AdversarySettings(_Section):
    roster: tuple[str, ...] = ()
    model: str = "glm-5.3"
    context_tokens: StrictInt = Field(default=262_144, gt=0)
    image: str = GRADER_BASE_IMAGE
    max_revisions: StrictInt = Field(default=1, ge=0)


class SolveReviewSettings(_Section):
    model: str = "glm-5.3"
    context_tokens: StrictInt = Field(default=262_144, gt=0)


class ProviderSettings(_Section):
    pool: str = "high"
    unavailable_wait: float = Field(default=3600.0, gt=0.0)
    backoff_initial: float = Field(default=1.0, gt=0.0)
    backoff_maximum: float = Field(default=60.0, gt=0.0)
    backoff_factor: float = Field(default=2.0, ge=1.0)
    stall_timeout: float = Field(default=600.0, gt=0.0)
    max_connections: StrictInt = Field(default=512, ge=1)

    @model_validator(mode="after")
    def _check_backoff(self) -> "ProviderSettings":
        if self.backoff_maximum < self.backoff_initial:
            raise ValueError("provider.backoff_maximum must not be less than provider.backoff_initial")
        return self


class SamplingSettings(_Section):
    temperature: float = Field(default=1.0, ge=0.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    reasoning_effort: ReasoningEffort = ReasoningEffort.HIGH

    def to_llm_policy(self) -> LLMPolicy:
        return LLMPolicy(
            reasoning_effort=self.reasoning_effort,
            temperature=self.temperature,
            top_p=self.top_p,
        )


class JudgeSettings(_Section):
    model: str = ""
    pool: str = "high"


class DecisionModelSettings(_Section):
    model: str = ""
    route: str = "glm-5.3"
    concurrency: StrictInt = Field(default=2, ge=1)
    request_timeout: float = Field(default=300.0, gt=0.0)
    unavailable_wait: float = Field(default=900.0, gt=0.0)
    backoff_initial: float = Field(default=1.0, gt=0.0)
    backoff_maximum: float = Field(default=60.0, gt=0.0)
    retry_interval: float = Field(default=300.0, gt=0.0)

    @model_validator(mode="after")
    def _check_backoff(self) -> "DecisionModelSettings":
        if self.backoff_maximum < self.backoff_initial:
            raise ValueError("decision_model.backoff_maximum must not be less than decision_model.backoff_initial")
        return self


class PolicySettings(_Section):
    """All validated configuration knobs for a Taskforge run."""

    band: BandSettings = BandSettings()
    budget: BudgetSettings = BudgetSettings()
    tools: ToolsSettings = ToolsSettings()
    sandbox: SandboxSettings = SandboxSettings()
    proposals: ProposalsSettings = ProposalsSettings()
    author: AuthorSettings = AuthorSettings()
    solver: SolverSettings = SolverSettings()
    adversary: AdversarySettings = AdversarySettings()
    solve_review: SolveReviewSettings = SolveReviewSettings()
    provider: ProviderSettings = ProviderSettings()
    sampling: SamplingSettings = SamplingSettings()
    judge: JudgeSettings = JudgeSettings()
    decision_model: DecisionModelSettings = DecisionModelSettings()

    @model_validator(mode="after")
    def _check_deadlines(self) -> "PolicySettings":
        if not self.solver.time_limit < self.solver.attempt_timeout:
            raise ValueError("solver.attempt_timeout must exceed solver.time_limit")
        min_wait = self.provider.unavailable_wait + self.provider.stall_timeout
        if self.solver.time_limit < min_wait:
            raise ValueError("solver.time_limit must cover provider.unavailable_wait + provider.stall_timeout")
        return self

    def role_model(self, role: str) -> str:
        match role:
            case "author":
                return self.author.model
            case "solver":
                return self.solver.model
            case "adversary":
                return self.adversary.model
            case "solve_review":
                return self.solve_review.model
            case "judge":
                return self.judge.model
            case "decision_model":
                return self.decision_model.model
            case _:
                raise ValueError(f"Unknown model role: {role!r}")

    def role_context_tokens(self, role: str) -> int:
        match role:
            case "author":
                return self.author.context_tokens
            case "solver" | "judge":
                return self.solver.context_tokens
            case "adversary":
                return self.adversary.context_tokens
            case "solve_review":
                return self.solve_review.context_tokens
            case _:
                raise ValueError(f"Unknown context role: {role!r}")

    def role_pool(self, role: str) -> str:
        return self.judge.pool if role == "judge" else self.provider.pool


@dataclass(frozen=True, slots=True)
class Prompt:
    """Prompt template loaded from a ``.md`` file without its trailing newline."""

    template: str

    @property
    def sha256(self) -> str:
        return digest(self.template)

    def render(self, **fields: object) -> str:
        return self.template.format(**fields)


def _expand_placeholders(value: object) -> Any:
    if value == "${GRADER_BASE_IMAGE}":
        return GRADER_BASE_IMAGE
    if isinstance(value, Mapping):
        return {k: _expand_placeholders(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_placeholders(item) for item in value]
    return value


def _flatten_settings(settings: PolicySettings) -> dict[str, Any]:
    return {
        f"{section}.{key}": val
        for section, fields in settings.model_dump(mode="json").items()
        for key, val in fields.items()
    }


@dataclass(frozen=True, slots=True)
class Policy:
    """Typed settings and prompt templates for a run."""

    settings: PolicySettings
    prompts: Mapping[str, Prompt]

    def __post_init__(self) -> None:
        object.__setattr__(self, "prompts", MappingProxyType(dict(self.prompts)))

    def prompt(self, key: str) -> Prompt:
        if key not in self.prompts:
            raise KeyError(f"Policy has no prompt {key!r}")
        return self.prompts[key]

    def stage_digest(self, prefix: str) -> str:
        items: dict[str, object] = {}
        section = getattr(self.settings, prefix, None)
        if isinstance(section, BaseModel):
            items.update({f"{prefix}.{k}": v for k, v in section.model_dump(mode="python").items()})
        for key, prompt in self.prompts.items():
            if key.startswith(f"{prefix}."):
                items[key] = prompt.sha256
        return digest(dict(sorted(items.items())))

    def overlaid(self, *overlays: Mapping[str, object]) -> "Policy":
        """Apply flat dotted or nested section overlays and revalidate."""
        prompts = dict(self.prompts)
        raw_settings: dict[str, dict[str, Any]] = self.settings.model_dump(mode="python")
        for overlay in overlays:
            for key, raw_value in overlay.items():
                value = _expand_placeholders(raw_value)
                if key in prompts:
                    if isinstance(value, Prompt):
                        prompts[key] = value
                    elif isinstance(value, str):
                        prompts[key] = Prompt(value)
                    else:
                        raise ValueError(f"Policy prompt {key!r} must be a string, not {value!r}")
                elif key in raw_settings and isinstance(value, Mapping):
                    raw_settings[key] = {**raw_settings[key], **value}
                elif "." in key:
                    section, field = key.split(".", 1)
                    if section not in raw_settings:
                        raise ValueError(f"Policy has no section {section!r} (for key {key!r})")
                    raw_settings[section] = {**raw_settings[section], field: value}
                else:
                    raise ValueError(f"Policy has no entry {key!r}")
        return Policy(PolicySettings.model_validate(raw_settings), prompts)


def load_policy(defaults_dir: Path = DEFAULTS_DIR) -> Policy:
    """Load prompts under ``defaults_dir/prompts`` and settings from ``defaults_dir/policy.json``."""
    prompts: dict[str, Prompt] = {}
    for path in sorted((defaults_dir / "prompts").rglob("*.md")):
        text = path.read_text()
        if not text.endswith("\n"):
            raise ValueError(f"{path} does not end with a newline")
        prompts[".".join(path.relative_to(defaults_dir / "prompts").with_suffix("").parts)] = Prompt(text[:-1])
    raw = _expand_placeholders(json.loads((defaults_dir / "policy.json").read_text()))
    if not isinstance(raw, dict):
        raise ValueError(f"{defaults_dir / 'policy.json'} must contain a JSON object")
    nested: dict[str, dict[str, Any]] = {}
    for key, value in raw.items():
        if key in prompts:
            raise ValueError(f"{defaults_dir / 'policy.json'} sets prompt key: {key}")
        if "." in key:
            section, field = key.split(".", 1)
            nested.setdefault(section, {})[field] = value
        elif isinstance(value, dict):
            nested[key] = {**nested.get(key, {}), **value}
        else:
            raise ValueError(f"Unrecognized top-level policy key {key!r}")
    return Policy(PolicySettings.model_validate(nested), prompts)


def parse_overlay(text: str) -> dict[str, object]:
    """Parse a JSON policy overlay object."""
    overlay = json.loads(text)
    if not isinstance(overlay, dict):
        raise ValueError(f"Policy overlay must be a JSON object, not {text!r}")
    return overlay


def resolution_lines(declared: Policy, resolved: Policy) -> list[str]:
    """Format ``POLICY <key> declared=<value> resolved=<value>`` lines for logging."""
    declared_flat = _flatten_settings(declared.settings)
    resolved_flat = _flatten_settings(resolved.settings)
    lines = [
        f"POLICY {key} declared={json.dumps(declared_flat[key])} resolved={json.dumps(value)}"
        for key, value in sorted(resolved_flat.items())
    ]
    lines.extend(
        f"POLICY {key} declared=sha256:{declared.prompts[key].sha256[:12]} resolved=sha256:{prompt.sha256[:12]}"
        for key, prompt in sorted(resolved.prompts.items())
    )
    return lines


def sampling(policy: Policy) -> LLMPolicy:
    return policy.settings.sampling.to_llm_policy()


DEFAULT_POLICY: Policy = load_policy(DEFAULTS_DIR)
