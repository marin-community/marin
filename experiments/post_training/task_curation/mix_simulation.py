# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Simulate which selected tasks RL training draws under a sampling policy.

A policy is a YAML file naming how the trainer orders prompts, as an RL preset configures it:

- ``family_quota``: a hard number of prompt groups per family in every update, the trainer's
  ``groups_per_family`` and a preset's ``BatchMix``. Give either ``groups_per_family`` or exact
  ``shares`` such as ``"13/64"``. Each family is drawn in its own seeded passes without replacement.
- ``uniform``: one seeded pass over all rows after another, with no family quota.
- ``domain_weighted``: ``data.sampling.kind=domain_weighted``, which composes every batch-sized
  window of draws from per-family ``weights``.

The replay runs the trainer's own ``PromptLoader`` in the SkyRL runtime
(``vendor/skyrl/cloud/iris/prompt_draws.py``) and reports, for each horizon, how many draws each
family, source, sub-source and difficulty bucket gets relative to its share of tasks, how many tasks
are never drawn, and how often drawn tasks repeat. Beside the replay, a closed-form schedule gives each
family's groups per step and the step at which its first pass ends.
"""

import json
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from marin.rl.skyrl import prepare_skyrl_cpu_python, run_skyrl_cpu, skyrl_project_root
from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt, model_validator

from experiments.post_training.rl_presets import BatchMix
from experiments.post_training.task_curation.mix_report import markdown_table, write_tables

REPLAY_MODULE = "cloud.iris.prompt_draws"
REPLAY_PREPARATION_TIMEOUT = 600
REPLAY_TIMEOUT = 600
# Samples per prompt group in the Mochi presets: a group with every sample passing or every sample
# failing carries no RLOO advantage.
GROUP_SIZE = 8
EXPOSURE_STRATA = ("family", "source", "subsource", "difficulty", "agentic", "topic")


class PolicyKind(StrEnum):
    FAMILY_QUOTA = "family_quota"
    UNIFORM = "uniform"
    DOMAIN_WEIGHTED = "domain_weighted"


class SamplingPolicy(BaseModel):
    """How training orders prompts, and the step counts to report exposure at."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    description: str
    kind: PolicyKind
    batch_size: PositiveInt
    seed: int
    shuffle: bool
    max_staleness_steps: NonNegativeInt
    horizons: tuple[PositiveInt, ...]
    groups_per_family: dict[str, PositiveInt] | None = None
    shares: dict[str, str] | None = None
    weights: dict[str, float] | None = None

    @model_validator(mode="after")
    def matching_fields(self) -> "SamplingPolicy":
        quota = (self.groups_per_family is not None) + (self.shares is not None)
        if self.kind is PolicyKind.FAMILY_QUOTA and quota != 1:
            raise ValueError("a family_quota policy needs exactly one of groups_per_family or shares")
        if self.kind is not PolicyKind.FAMILY_QUOTA and quota:
            raise ValueError(f"a {self.kind} policy takes no groups_per_family or shares")
        if (self.kind is PolicyKind.DOMAIN_WEIGHTED) != (self.weights is not None):
            raise ValueError("weights belong to, and are required by, a domain_weighted policy")
        return self

    def family_groups(self, families: set[str]) -> dict[str, int]:
        """Integer groups per family and update, as the trainer receives them."""
        if self.groups_per_family is not None:
            if self.groups_per_family.keys() != families:
                raise ValueError(f"policy names {sorted(self.groups_per_family)}, selection has {sorted(families)}")
            return dict(self.groups_per_family)
        assert self.shares is not None
        mix = BatchMix({family: Fraction(share) for family, share in self.shares.items()})
        return mix.groups(self.batch_size, families)


def load_policy(path: Path) -> SamplingPolicy:
    return SamplingPolicy.model_validate(yaml.safe_load(path.read_text()))


@dataclass(frozen=True)
class Simulation:
    policy: SamplingPolicy
    schedule: pd.DataFrame
    # Row indices drawn at each step, one array per step.
    draws: list[np.ndarray]


def replay_request(families: Sequence[str], policy: SamplingPolicy) -> dict:
    payload: dict = {
        "kind": policy.kind.value,
        "batch_size": policy.batch_size,
        "seed": policy.seed,
        "shuffle": policy.shuffle,
        "max_staleness_steps": policy.max_staleness_steps,
    }
    if policy.kind is PolicyKind.FAMILY_QUOTA:
        payload["groups_per_family"] = policy.family_groups(set(families))
    if policy.weights is not None:
        payload["weights"] = policy.weights
    return {"families": list(families), "steps": max(policy.horizons), "policy": payload}


def replay_draws(families: Sequence[str], policy: SamplingPolicy) -> list[np.ndarray]:
    """Run the trainer's prompt loader in the SkyRL runtime and return the rows drawn at each step."""
    checkout = skyrl_project_root()
    interpreter = prepare_skyrl_cpu_python(REPLAY_PREPARATION_TIMEOUT, project_root=checkout)
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8") as request:
        json.dump(replay_request(families, policy), request)
        request.flush()
        result = run_skyrl_cpu([str(interpreter), "-I", "-m", REPLAY_MODULE, request.name], timeout=REPLAY_TIMEOUT)
    if result.returncode != 0:
        raise RuntimeError(f"prompt replay failed for policy {policy.name}: {result.stderr[-2000:]}")
    return [np.asarray(step, dtype=np.int64) for step in json.loads(result.stdout)["draws"]]


def informative_rate(pass_rate: pd.Series) -> pd.Series:
    """Chance that a group of ``GROUP_SIZE`` samples mixes passes and failures, so RLOO gives it an advantage."""
    return 1 - pass_rate**GROUP_SIZE - (1 - pass_rate) ** GROUP_SIZE


def family_schedule(facts: pd.DataFrame, policy: SamplingPolicy) -> pd.DataFrame:
    """Closed-form groups per step for each family, and the step at which its first pass over the pool ends.

    Under a family quota or uniform passes, a family's tasks are drawn without replacement, so no task
    repeats before ``steps_per_pass``. The informative rate averages ``informative_rate`` over the
    family's tasks with a joined pass rate.
    """
    tasks = facts["family"].value_counts()
    if policy.kind is PolicyKind.FAMILY_QUOTA:
        groups = pd.Series(policy.family_groups(set(tasks.index)), dtype=float)
    elif policy.kind is PolicyKind.UNIFORM:
        groups = policy.batch_size * tasks / tasks.sum()
    else:
        assert policy.weights is not None
        weights = pd.Series(policy.weights, dtype=float)
        groups = policy.batch_size * weights / weights.sum()
    rated = facts.dropna(subset=["pass_rate"])
    schedule = pd.DataFrame({"tasks": tasks, "groups_per_step": groups.reindex(tasks.index)})
    schedule["task_share"] = schedule["tasks"] / schedule["tasks"].sum()
    schedule["group_share"] = schedule["groups_per_step"] / policy.batch_size
    schedule["weight_vs_uniform"] = schedule["group_share"] / schedule["task_share"]
    schedule["steps_per_pass"] = schedule["tasks"] / schedule["groups_per_step"]
    for horizon in policy.horizons:
        schedule[f"coverage_at_{horizon}"] = np.minimum(1.0, horizon / schedule["steps_per_pass"])
    schedule["rated_tasks"] = rated["family"].value_counts().reindex(tasks.index).fillna(0).astype(int)
    schedule["informative_rate"] = informative_rate(rated["pass_rate"]).groupby(rated["family"]).mean()
    return schedule.rename_axis("family").reset_index()


def exposure(facts: pd.DataFrame, counts: np.ndarray, key: str) -> pd.DataFrame:
    """Draws per bucket, against the bucket's share of tasks, with coverage and repeats."""
    frame = facts[[key]].assign(draws=counts, seen=counts > 0, repeated=counts > 1)
    table = frame.groupby(key, dropna=False).agg(
        tasks=("draws", "size"),
        draws=("draws", "sum"),
        seen=("seen", "sum"),
        repeated=("repeated", "sum"),
        max_draws=("draws", "max"),
    )
    table["task_share"] = table["tasks"] / len(frame)
    table["draw_share"] = table["draws"] / max(1, counts.sum())
    table["weight_vs_uniform"] = table["draw_share"] / table["task_share"]
    table["never_seen"] = table["tasks"] - table["seen"]
    table["coverage"] = table["seen"] / table["tasks"]
    return table.reset_index().sort_values("draws", ascending=False, ignore_index=True)


def repeat_histogram(counts: np.ndarray) -> pd.DataFrame:
    values, tasks = np.unique(counts, return_counts=True)
    return pd.DataFrame({"draws_per_task": values, "tasks": tasks})


def simulate(facts: pd.DataFrame, policy: SamplingPolicy) -> Simulation:
    return Simulation(policy, family_schedule(facts, policy), replay_draws(facts["family"].tolist(), policy))


def horizon_counts(simulation: Simulation, num_rows: int, horizon: int) -> np.ndarray:
    drawn = simulation.draws[:horizon]
    return np.bincount(np.concatenate(drawn), minlength=num_rows) if drawn else np.zeros(num_rows, dtype=np.int64)


def simulation_tables(facts: pd.DataFrame, simulation: Simulation) -> dict[str, pd.DataFrame]:
    tables = {"schedule": simulation.schedule}
    for horizon in simulation.policy.horizons:
        counts = horizon_counts(simulation, len(facts), horizon)
        for key in EXPOSURE_STRATA:
            tables[f"step{horizon}_by_{key}"] = exposure(facts, counts, key)
        tables[f"step{horizon}_repeats"] = repeat_histogram(counts)
    return tables


def write_simulation(facts: pd.DataFrame, simulation: Simulation, directory: Path) -> dict[str, pd.DataFrame]:
    tables = simulation_tables(facts, simulation)
    policy = simulation.policy
    directory.mkdir(parents=True, exist_ok=True)
    write_tables(directory, tables)
    (directory / "policy.json").write_text(policy.model_dump_json(indent=1) + "\n")
    lines = [f"# Sampling simulation: {policy.name}", "", policy.description, ""]
    lines += [f"`{policy.kind}`, {policy.batch_size} groups per step, seed {policy.seed}, shuffle {policy.shuffle}."]
    for name, table in tables.items():
        lines += ["", f"## {name.replace('_', ' ')}", "", markdown_table(table)]
    (directory / "simulation.md").write_text("\n".join(lines) + "\n")
    return tables


def policy_overview(facts: pd.DataFrame, simulations: Mapping[str, Simulation]) -> pd.DataFrame:
    """One row per policy and horizon: tasks drawn at least once, never drawn, and drawn more than once."""
    records = []
    for name, simulation in simulations.items():
        for horizon in simulation.policy.horizons:
            counts = horizon_counts(simulation, len(facts), horizon)
            records.append(
                {
                    "policy": name,
                    "steps": horizon,
                    "draws": int(counts.sum()),
                    "tasks_seen": int((counts > 0).sum()),
                    "never_seen": int((counts == 0).sum()),
                    "repeated": int((counts > 1).sum()),
                    "max_draws": int(counts.max()),
                }
            )
    return pd.DataFrame(records)
