# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compiler-interactive Lean 4 workspace tasks graded by kernel replay in a separate clean machine.

Each task starts the solver in an offline shell machine with the pinned Lean v4.34.1 + Mathlib +
``lean-verify`` image, one ``bash`` tool (matching the Goedel-Prover-V3 trace tool shape), and
``/work/Main.lean`` seeded with the frozen prefix, theorem statement, and ``sorry``. The solver
edits files and runs ``lean -j1 Main.lean`` over multiple turns; when it finishes, only
``/work/Main.lean`` is captured and graded by ``lean_workspace_grade.py`` (reusing ``lean_grade.py``
and its frozen-declaration prefix checks) in a fresh grader machine. Reference proofs and grader
files stay in ``verifier`` only and never reach the solver's machine.
"""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.convert.answers import evidence_resource
from taskcompendium.convert.script_grader import grade_script, script_package
from taskcompendium.convert.tasks import workspace_task
from taskcompendium.models import (
    EnvironmentRequirements,
    FunctionDefinition,
    ShellToolBinding,
    TaskSpec,
)
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import RawRow, WorkspaceFiles
from taskcompendium.runtime.resources import inline_resource, resource_bytes

from experiments.post_training.task_curation.datasets.lean.lean_grade import LEAN_VERSION, Contract
from experiments.post_training.task_curation.datasets.lean.proofs import (
    LEAN_GRADER_MEMORY_MB,
    LEAN_SCORER_TIMEOUT,
)

HERE = Path(__file__).resolve().parent
WORK_DIR = "/work"
MAIN_LEAN_PATH = "/work/Main.lean"
MAIN_LEAN_RESOURCE = "work/Main.lean"
LEAN_KERNEL_IMAGE = (
    "ghcr.io/marin-community/rollout-images@sha256:f6a9282ebf0b853e36a2509cc338126a6a8f843e8101eab28c4169033ff9badb"
)
"""Pinned Lean v4.34.1 + Mathlib + lean-verify OCI image built from ``lean.Dockerfile``."""
LEAN_DAYTONA_CPUS = 4
LEAN_DAYTONA_STORAGE_MB = 10240
"""Daytona per-sandbox disk limit (10 GiB); shared by agent and grader machines for one snapshot."""

LEAN_WORKSPACE_GRADE = grade_script(
    HERE / "lean_workspace_grade.py",
    inline_resource("lean_grade.py", (HERE / "lean_grade.py").read_bytes()),
)

INSTRUCTIONS = """Please solve this Lean theorem-proving task: replace the `sorry` in `Main.lean` with a complete
Lean 4 proof (Lean v{version}, Mathlib v{version}).

You can execute bash commands and edit files to complete the proof.
Your working directory is `/work`.
The fixed target file is `/work/Main.lean` (relative path `Main.lean`).
The protected declaration is `{target}`. Its statement and all declarations above it must remain unchanged when verified.
{informal_block}
## Recommended Workflow

1. Read `Main.lean` (e.g. `nl -ba Main.lean`) to inspect the imports, definitions, and protected theorem statement.
2. Search Mathlib under `/opt/lean/mathlib` and use scratch `.lean` files when exploring lemmas or tactics.
3. Edit `Main.lean` with a complete proof and check it with `lean -j1 Main.lean`.
4. Read every compiler error or warning, revise `Main.lean`, and re-run `lean -j1 Main.lean` until it exits 0
   with no errors and no `sorry` warnings.
5. Leave the complete checked proof in `/work/Main.lean` and send your final response.

## Correctness Rules

- Do not change or weaken `{target}` or any declaration above it.
- Do not use `sorry`, `admit`, `sorryAx`, `native_decide`, or introduce new axioms.
- Fix every compiler error and treat any warning that a declaration uses `sorry` as a failed proof."""

BASH_TOOL = FunctionDefinition(
    name="bash",
    description="Execute a bash command",
    parameters={
        "type": "object",
        "properties": {"command": {"type": "string", "description": "The bash command to execute"}},
        "required": ["command"],
        "additionalProperties": False,
    },
)

AGENT_SETUP_COMMANDS = (
    "mkdir -p /work /tmp/lean-shims && "
    'printf \'#!/bin/sh\\nexport LEAN_PATH="${LEAN_PATH:-$(cat /opt/lean/lean-path)}"\\n'
    'exec "$(cat /opt/lean/lean-bin)" "$@"\\n\' > /tmp/lean-shims/lean && '
    "chmod 755 /tmp/lean-shims/lean",
)
AGENT_ENV = {"PATH": "/tmp/lean-shims:/opt/elan/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"}


def initial_main_lean(contract: Contract) -> bytes:
    """Initial ``/work/Main.lean`` mounted in the solver's workspace."""
    return f"{contract.prefix.rstrip()}\n\n{contract.statement.rstrip()} by\n  sorry\n".encode()


def lean_workspace_environment() -> EnvironmentRequirements:
    """Pinned Lean v4.34.1 + Mathlib + lean-verify environment sized for Daytona (4 vCPU / 8 GiB / 10 GiB)."""
    return EnvironmentRequirements(
        docker_image=LEAN_KERNEL_IMAGE,
        command_semantics=CommandSemantics.LINUX_PROCESS,
        cpus=LEAN_DAYTONA_CPUS,
        memory_mb=LEAN_GRADER_MEMORY_MB,
        storage_mb=LEAN_DAYTONA_STORAGE_MB,
        network=NetworkPolicy.DENY,
    )


def lean_workspace_task(
    row: RawRow,
    context: ConversionContext,
    contract: Contract,
    informal: str,
    evidence: dict[str, Any],
) -> TaskSpec:
    """A shell workspace task for proving ``contract`` in ``/work/Main.lean`` with kernel-replay grading."""
    grader_env = (context.grader_environment or lean_workspace_environment()).model_copy(
        update={
            "cpus": LEAN_DAYTONA_CPUS,
            "memory_mb": LEAN_GRADER_MEMORY_MB,
            "storage_mb": LEAN_DAYTONA_STORAGE_MB,
            "network": NetworkPolicy.DENY,
        }
    )
    agent_env = grader_env.model_copy(
        update={
            "working_directory": WORK_DIR,
            "setup_commands": AGENT_SETUP_COMMANDS,
            "environment_variables": {**grader_env.environment_variables, **AGENT_ENV},
        }
    )
    package = script_package(
        LEAN_WORKSPACE_GRADE,
        asdict(contract),
        environment=grader_env,
        timeout=LEAN_SCORER_TIMEOUT,
        answer_path=None,
    )
    informal_clean = informal.strip()
    informal_block = f"\nInformal problem statement:\n{informal_clean}\n" if informal_clean else ""
    instruction = INSTRUCTIONS.format(version=LEAN_VERSION, target=contract.target, informal_block=informal_block)
    task = workspace_task(
        row,
        instruction=instruction,
        package=package,
        environment=agent_env,
        output_paths=(MAIN_LEAN_PATH,),
        verifier=(evidence_resource(evidence),),
        worker=(inline_resource(MAIN_LEAN_RESOURCE, initial_main_lean(contract)),),
        tags=("lean", "proof", "kernel-replay", "agentic", "compiler", f"lean-v{LEAN_VERSION}"),
    )
    return task.model_copy(
        update={
            "interaction_tools": (BASH_TOOL,),
            "tool_bindings": {"bash": ShellToolBinding(command_parameter="command")},
        }
    )


def contract_from_task(task: TaskSpec) -> Contract:
    """Decode the frozen statement ``Contract`` stored in a Lean workspace task's verifier config."""
    config_res = next(res for res in task.resources.verifier if res.path == "config.json")
    return Contract.from_config(json.loads(resource_bytes(config_res)))


def sorry_workspace_proof(task: TaskSpec) -> WorkspaceFiles:
    """Negative control: the initial ``/work/Main.lean`` with ``sorry``, which kernel replay must score zero."""
    return WorkspaceFiles({MAIN_LEAN_PATH: initial_main_lean(contract_from_task(task))})
