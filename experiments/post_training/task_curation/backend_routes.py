# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Census declared and selected machine backends before an RL allocation."""

from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml
from rigging.config_discovery import find_project_root
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.machine_selection import task_machine_settings, verifier_machine_settings
from rolloutengine.validation import agent_verifier_capabilities
from shellbox.deployment import ShellboxConfig
from shellbox.requirements import machine_spec
from skyrlrecipe.declared import shellbox_options
from skyrlrecipe.documents import merge_mappings
from taskcompendium.models import AgentMachine, NoGrader, TaskSpec, VerifyitGrader, grader_environment, grades_with_judge
from taskcompendium.runtime.grading import required_verifier_capabilities

SESSION_DEFAULTS = (
    find_project_root(Path(__file__)) / "vendor/skyrl/skyrl-train/skyrl_train/config/task_session_config/default.yaml"
)


def task_backend_routes(
    path: StoragePath, sessions: Mapping[str, Any], *, excluded_families: tuple[str, ...] = ()
) -> dict:
    """Resolve every canonical row with the runtime selectors and backend matchers, without allocation."""
    settings = merge_mappings(yaml.safe_load(SESSION_DEFAULTS.read_text())["task_spec"], sessions.get("task_spec", {}))
    deployment, _ = shellbox_options(sessions)
    machines = ShellboxConfig.model_validate(deployment).context()
    declared = {"task_machine": Counter(), "verifier": Counter()}
    effective = {"task_machine": Counter(), "verifier": Counter()}
    families: dict[str, Counter] = {}
    with path.open("rb") as stream:
        parquet = pq.ParquetFile(stream)
        if excluded_families and "family" not in parquet.schema_arrow.names:
            raise ValueError("Training family exclusions require a family column")
        columns = ["task_spec", *(["family"] if "family" in parquet.schema_arrow.names else [])]
        for batch in parquet.iter_batches(batch_size=128, columns=columns):
            for row in batch.to_pylist():
                if row.get("family") in excluded_families:
                    continue
                task = TaskSpec.model_validate_json(row["task_spec"])
                environment = grader_environment(task.grader)
                declared["task_machine"][task.environment_requirements.required_backend or "unspecified"] += 1
                declared["verifier"][
                    environment.required_backend if environment and environment.required_backend else "unspecified"
                ] += 1
                task_runtime = task_machine_settings(settings, task)
                task_backend = "none"
                if task_runtime is not None:
                    request = machine_spec(
                        task.environment_requirements,
                        task_runtime,
                        required_capabilities=agent_verifier_capabilities(task),
                        resources=task.resources.all + task.resources.worker,
                    )
                    task_backend = str(machines.backend_for(request))
                effective["task_machine"][task_backend] += 1
                grader = task.grader
                if isinstance(grader, NoGrader):
                    verifier_backend = "none"
                elif isinstance(grader, VerifyitGrader) and grades_with_judge(grader):
                    verifier_backend = "remote_judge"
                elif grader.placement is None:
                    verifier_backend = "in_process"
                elif isinstance(grader.placement, AgentMachine):
                    verifier_backend = task_backend
                else:
                    runtime = verifier_machine_settings(settings, task)
                    assert runtime is not None and environment is not None
                    request = machine_spec(
                        environment, runtime, required_capabilities=required_verifier_capabilities(task)
                    )
                    verifier_backend = str(machines.backend_for(request))
                effective["verifier"][verifier_backend] += 1
                families.setdefault(row.get("family", "unspecified"), Counter())[verifier_backend] += 1
    return {
        "path": str(path),
        "declared": {role: dict(counts) for role, counts in declared.items()},
        "effective": {role: dict(counts) for role, counts in effective.items()},
        "family_grading_routes": {family: dict(counts) for family, counts in families.items()},
        "machine_allocations": 0,
    }
