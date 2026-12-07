# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Dataset preparation lowers one real row from each family the combined mix trains.

The #12840 task-machine extraction split ``canonical_machine_selections`` into a
helper whose body still ended with the prompt-lowering tail, so every worker
failed on the first canonical row with ``NameError: session``. These rows are the
first row of each family in the published
``mochi-combined-105-115-native@2026.12.07.1`` selection, verbatim. The test runs
the trainer's own preparation (``_canonical_task_prompt`` through
``_map_task_rows``) so a plan that never lowers rows cannot hide a splice again.
"""

import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
from datasets import Dataset
from omegaconf import OmegaConf
from skyrl_train.config.rollout_validation import FAMILY_COLUMN
from skyrl_train.config.utils import get_default_config
from skyrl_train.dataset.tasks import TASK_SPEC_COLUMN, SourceTaskDataset, _canonical_task_prompt

FIXTURES = Path(__file__).parent.parent / "fixtures" / "combined_105_115_families"
FAMILIES = ("calibforge", "goedel", "math_tir", "polaris", "reasoning_gym", "swe_rebench")

# The launch's composed task_spec overrides on top of the framework defaults.
LAUNCH_TASK_SPEC = {
    "session": {
        "max_turns": 128,
        "model_turn_timeout": 1800,
        "total_turn_timeout": 3600,
        "attempt_timeout": 6600,
        "verifier_timeout": None,
        "cleanup_timeout": 120,
    },
    "task_machine_by_backend": {
        "daytona": {
            "cpus": 2,
            "memory_mb": 4096,
            "storage_mb": 10240,
            "gpus": 0,
            "network": "allow",
            "startup_timeout": 3600,
            "cleanup_timeout": 120,
        },
        "local": {
            "cpus": 1,
            "memory_mb": 8192,
            "storage_mb": None,
            "gpus": 0,
            "network": "deny",
            "startup_timeout": 600,
            "cleanup_timeout": 60,
        },
    },
}


def family_rows() -> dict[str, dict]:
    return {family: {TASK_SPEC_COLUMN: (FIXTURES / f"{family}.json").read_text()} for family in FAMILIES}


def environment_configs() -> dict:
    defaults = OmegaConf.to_container(get_default_config().environment.task_sessions, resolve=True)
    task_spec = {**defaults["task_spec"], **LAUNCH_TASK_SPEC}
    task_spec["session"] = {**defaults["task_spec"]["session"], **LAUNCH_TASK_SPEC["session"]}
    task_spec["task_machine_by_backend"] = {
        **defaults["task_spec"]["task_machine_by_backend"],
        **LAUNCH_TASK_SPEC["task_machine_by_backend"],
    }
    return {**defaults, "task_spec": task_spec}


def test_every_family_row_lowers_through_the_trainer_prompt_path():
    configs = environment_configs()
    for family, row in family_rows().items():
        lowered = _canonical_task_prompt({**row, FAMILY_COLUMN: family}, 0, environment_configs=configs)
        assert lowered[FAMILY_COLUMN] == family
        assert json.loads(lowered["prompt"])


def test_dataset_preparation_maps_every_family_row():
    rows = family_rows()
    table = pa.table(
        {
            TASK_SPEC_COLUMN: [rows[family][TASK_SPEC_COLUMN] for family in FAMILIES],
            FAMILY_COLUMN: [family for family in FAMILIES],
        }
    )
    prepared = SourceTaskDataset._map_task_rows(
        SimpleNamespace(num_workers=1),
        Dataset(table),
        partial(_canonical_task_prompt, environment_configs=environment_configs()),
    )
    assert prepared.num_rows == len(FAMILIES)
    assert set(prepared.column_names) == {"prompt", "env_class", "data_source", "task_rollout_spec", "family"}
    assert prepared["family"] == list(FAMILIES)
