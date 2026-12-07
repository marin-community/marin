# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair CalibForge V3 lowered specs to grade in the agent's machine.

CalibForge V3 (``open-athena/calibforge-v3-rebuilt-taskcompendium-20261204``) used a
fresh ``GraderMachine`` with a collect command that archived only the working directory
(``/app``). System-state deliverables outside ``/app`` (``/usr/local``, ``/etc``,
``/report``, ``/tmp``, running daemons) never reached the grader. Additionally, eight
tasks install non-pytest Python verifier dependencies inside ``test.source.sh`` — three
of them calling ``"$PYTHON" -m pip install`` against ``tb2-verifier-base-v1``'s
``uv``-managed ``/opt/verifier/bin/python`` (which ships no ``pip`` module) and failing
silently.

This module applies a deterministic, lossless transform over a CalibForge V3
``tasks.parquet``:
1. Switches ``grader.placement`` from ``GraderMachine`` to ``AgentMachine()`` (keeping
   ``LoweredSpec.verifier_machine`` as-is for envelope schema compatibility;
   ``RolloutEngine`` ignores it under ``AgentMachine``).
2. Replaces the workspace-tar ``test.sh`` wrapper with an in-place ``AgentMachine``
   wrapper that preserves V3's CTRF ``reward.json`` receipt and trailing stdout capture.
3. Pre-installs the eight tasks' non-pytest verifier Python packages in ``setup_commands``
   and rewrites ``"$PYTHON" -m pip install`` in ``test.source.sh`` to
   ``uv pip install --python "$PYTHON"``.
"""

import argparse
import json
import re
import shlex
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from taskcompendium.models import AgentMachine, GraderMachine, ScriptGrader, TaskResource
from taskcompendium.runtime.resources import inline_resource, resource_bytes

from experiments.post_training.task_curation.environment_fidelity import DEFAULT_WORKDIR, missing_environment
from experiments.post_training.task_curation.lowered_envelope import LOWERED_TASK_SPEC_COLUMN, LoweredSpec

REPAIR_IMPORTER_REVISION = "6"
TB2_VERIFIER_PYTHON = "/opt/verifier/bin/python"
TEST_WRAPPER_PATH = "test.sh"
TEST_SOURCE_PATH = "test.source.sh"
VERIFIER_RECEIPT_PATH = "/logs/verifier/reward.json"
VERIFIER_REWARD_PATH = "/logs/verifier/reward.txt"
VERIFIER_STDOUT_LOG = "/logs/verifier/test-stdout.txt"
VERIFIER_STDOUT_TAIL_BYTES = 12288


def _tb2_uv_install(*packages: str) -> str:
    return f"uv pip install --python {TB2_VERIFIER_PYTHON} {' '.join(packages)}"


def _ubuntu_pip_install(*packages: str) -> str:
    return (
        "apt-get update && apt-get install -y python3-pip"
        f" && pip3 install --no-cache-dir --break-system-packages {' '.join(packages)}"
    )


# Non-pytest Python packages installed inside test.source.sh across the 1,347 V3 tasks.
# Pre-installing them during setup avoids offline/missing-pip silent failures at grade time.
VERIFIER_DEP_SETUP_COMMANDS: dict[str, tuple[str, ...]] = {
    "contrastive_solver/optimization_20260617_051646_001": (_tb2_uv_install("numpy"),),
    "contrastive_solver/model-training_20260605_015435_004": (_tb2_uv_install("pandas", "scikit-learn", "joblib"),),
    "contrastive_solver/model-training_20260611_205750_001": (_tb2_uv_install("torch==2.5.1"),),
    "contrastive_solver/machine-learning_20260601_053159_002": (_tb2_uv_install("numpy"),),
    "contrastive_solver/data-querying_20260604_194036_001": (_tb2_uv_install("duckdb", "pyarrow"),),
    "contrastive_solver/mathematics_20260514_134238_003": (
        _ubuntu_pip_install("pytest==8.4.1", "pytest-json-ctrf==0.3.5", "numpy"),
    ),
    "multi_solver/debugging_20260416_020953_001": (
        _ubuntu_pip_install("pytest==8.4.1", "pytest-json-ctrf==0.3.5", "numpy"),
    ),
    "contrastive_solver/security_20260507_093408_001": (_ubuntu_pip_install("pytest", "pytest-json-ctrf", "pyyaml"),),
}

_PYTHON_PIP_INSTALL = re.compile(r'"\$PYTHON"\s+-m\s+pip\s+install(?:\s+--no-cache-dir)?\b')


@dataclass(frozen=True)
class RepairSummary:
    """Measured counts from repairing a CalibForge V3 cohort parquet."""

    total_rows: int
    dep_repaired_ids: tuple[str, ...]


def agent_machine_test_wrapper(workdir: str) -> str:
    """Wrapper script that runs ``test.source.sh`` in-place and writes the CTRF reward receipt."""
    quoted_workdir = shlex.quote(workdir)
    return (
        "#!/usr/bin/env bash\n"
        "set -u\n"
        f"mkdir -p {quoted_workdir} /logs/verifier\n"
        f"cd {quoted_workdir} || exit 1\n"
        f'bash "$(dirname "$0")/{TEST_SOURCE_PATH}" > {VERIFIER_STDOUT_LOG} 2>&1\n'
        "status=$?\n"
        f"reward=$(head -n 1 {VERIFIER_REWARD_PATH} 2>/dev/null || true)\n"
        "receipt=1\n"
        'case "$reward" in\n'
        "  ''|*[[:space:]]*) receipt=0 ;;\n"
        "  *) printf '%s\\n' \"$reward\" | grep -Eq '^-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?$'"
        " || receipt=0 ;;\n"
        "esac\n"
        'if [ "$receipt" -eq 1 ]; then\n'
        "  total=$(sed -n 's/.*\"tests\": *\\([0-9][0-9]*\\).*/\\1/p'"
        " /logs/verifier/ctrf.json 2>/dev/null | head -n 1)\n"
        '  case "$total" in\n'
        "    ''|*[!0-9]*) total=0; report=0 ;;\n"
        "    *) report=1 ;;\n"
        "  esac\n"
        '  printf \'{"reward": %s, "total": %s, "report": %s}\\n\' "$reward" "$total" "$report"'
        f" > {VERIFIER_RECEIPT_PATH}\n"
        "fi\n"
        f"tail -c {VERIFIER_STDOUT_TAIL_BYTES} {VERIFIER_STDOUT_LOG} 2>/dev/null\n"
        'exit "$status"\n'
    )


def rewrite_verifier_pip(script: str) -> str:
    """Replace ``"$PYTHON" -m pip install`` with ``uv pip install --python "$PYTHON"``."""
    return _PYTHON_PIP_INSTALL.sub('uv pip install --python "$PYTHON"', script)


def _repaired_verifier_resources(
    resources: tuple[TaskResource, ...],
    workdir: str,
    task_id: str,
) -> tuple[TaskResource, ...]:
    has_test_source = any(resource.path == TEST_SOURCE_PATH for resource in resources)
    if not has_test_source:
        raise ValueError(f"Expected CalibForge V3 verifier resources to include {TEST_SOURCE_PATH}")
    repaired: list[TaskResource] = []
    replaced_wrapper = False
    for resource in resources:
        if resource.path == TEST_WRAPPER_PATH:
            repaired.append(
                inline_resource(TEST_WRAPPER_PATH, agent_machine_test_wrapper(workdir).encode()).model_copy(
                    update={"mode": resource.mode or "0755"}
                )
            )
            replaced_wrapper = True
        elif task_id in VERIFIER_DEP_SETUP_COMMANDS and resource.path == TEST_SOURCE_PATH:
            rewritten = rewrite_verifier_pip(resource_bytes(resource).decode())
            repaired.append(
                inline_resource(TEST_SOURCE_PATH, rewritten.encode()).model_copy(update={"mode": resource.mode})
            )
        else:
            repaired.append(resource)
    if not replaced_wrapper:
        raise ValueError(f"Expected CalibForge V3 verifier resources to include {TEST_WRAPPER_PATH}")
    return tuple(repaired)


def repair_calibforge_spec(lowered: LoweredSpec) -> LoweredSpec:
    """Convert one CalibForge V3 ``LoweredSpec`` to ``AgentMachine`` grading and repair verifier deps."""
    task = lowered.task
    grader = task.grader
    if not isinstance(grader, ScriptGrader):
        raise ValueError(f"{task.id}: expected ScriptGrader, got {grader.kind}")
    if not isinstance(grader.placement, GraderMachine):
        raise ValueError(f"{task.id}: expected GraderMachine placement, got {grader.placement.kind}")

    workdir = task.environment_requirements.working_directory or DEFAULT_WORKDIR
    extra_setup = VERIFIER_DEP_SETUP_COMMANDS.get(task.id, ())
    existing_setup = task.environment_requirements.setup_commands
    updated_setup = (*existing_setup, *(cmd for cmd in extra_setup if cmd not in existing_setup))

    repaired_task = task.model_copy(
        update={
            "environment_requirements": task.environment_requirements.model_copy(
                update={"setup_commands": updated_setup}
            ),
            "grader": grader.model_copy(update={"placement": AgentMachine()}),
            "resources": task.resources.model_copy(
                update={"verifier": _repaired_verifier_resources(task.resources.verifier, workdir, task.id)}
            ),
            "source": task.source.model_copy(update={"importer_revision": REPAIR_IMPORTER_REVISION}),
        }
    )
    reason = missing_environment(repaired_task)
    if reason is not None:
        raise ValueError(f"{repaired_task.id}: {reason}")
    return LoweredSpec(
        task=repaired_task,
        task_machine=lowered.task_machine,
        verifier_machine=lowered.verifier_machine,
    )


def repair_calibforge_parquet(input_path: Path, output_path: Path) -> RepairSummary:
    """Read a CalibForge V3 ``tasks.parquet``, repair every row, and write the repaired parquet."""
    table = pq.read_table(input_path)
    paths: list[str] = []
    repaired_specs: list[str] = []
    dep_repaired_ids: list[str] = []
    for row in table.to_pylist():
        lowered = LoweredSpec.from_document(json.loads(row[LOWERED_TASK_SPEC_COLUMN]))
        repaired = repair_calibforge_spec(lowered)
        if repaired.task.id in VERIFIER_DEP_SETUP_COMMANDS:
            dep_repaired_ids.append(repaired.task.id)
        paths.append(row["path"])
        repaired_specs.append(json.dumps(repaired.envelope(), separators=(",", ":")))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"path": paths, LOWERED_TASK_SPEC_COLUMN: repaired_specs}),
        output_path,
    )
    return RepairSummary(total_rows=len(paths), dep_repaired_ids=tuple(dep_repaired_ids))


def main() -> None:
    parser = argparse.ArgumentParser(description="Repair CalibForge V3 tasks.parquet for AgentMachine grading.")
    parser.add_argument("--input", type=Path, required=True, help="Path to CalibForge V3 tasks.parquet")
    parser.add_argument("--output", type=Path, required=True, help="Destination path for repaired tasks.parquet")
    args = parser.parse_args()
    summary = repair_calibforge_parquet(args.input, args.output)
    print(f"Repaired {summary.total_rows} rows ({len(summary.dep_repaired_ids)} verifier-dep repairs) -> {args.output}")


if __name__ == "__main__":
    main()
