# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare physical controls in the selected definition's own curation interpreter."""

import argparse
import json
import re
import shutil
from pathlib import Path

import taskcompendium
import tomlkit
from taskcompendium.harbor.adapter import write_harbor_task
from taskcompendium.harbor.execution import native_execution_limits
from taskcompendium.harbor.native_package import write_native_task
from taskcompendium.harbor.negative_control import NegativeControlSetupKind
from taskcompendium.harbor.oracle import write_oracle_command
from taskcompendium.harbor.runtime import write_source_runtime
from taskcompendium.identity import canonical_sha256, task_spec_sha256
from taskcompendium.models import AnswerType, DockerBuildExecution, ExecutionRequirements, NoGrader, TaskSpec
from taskcompendium.runtime.resources import has_oracle_solution

from experiments.post_training.task_curation.release_stages.definition_process import thaw_value


def prepare_packet(request: dict, folder: Path) -> dict:
    """Preserve source contracts and reuse only the exact sealed final allocation."""
    if not Path(taskcompendium.__file__).resolve().is_relative_to(Path(request["code_root"]).resolve()):
        raise ValueError("Packet preparation resolves outside the frozen executable tree")
    task = TaskSpec.model_validate_json(request["task_spec"])
    if task_spec_sha256(task) != request["task_sha256"] or not has_oracle_solution(task):
        raise ValueError("Physical oracle controls require the exact emitted task and preserved original solution")
    sealed = request["qualification"]
    shape = ExecutionRequirements.model_validate(sealed["calibration"]["attempts"][-1]["execution_requirements"])
    verifier = sealed["calibration"]["attempts"][-1].get("verifier_execution_requirements")
    if task.execution_requirements is not None and task.execution_requirements != shape:
        raise ValueError("The emitted task allocation differs from its sealed final allocation")
    # The approved provider cannot enforce larger source contracts. Keep the
    # contract and report UNAVAILABLE instead of lowering any declared limit.
    provider = request["provider_limits"]
    for limits in (shape.model_dump(), verifier or {}):
        if any(limits.get(name, 0) > cap for name, cap in provider.items()):
            raise ValueError("The source's actual allocation exceeds the RL provider's per-sandbox limits")
    folder.mkdir(parents=True, exist_ok=False)
    original, consumed = folder / "source-packet", folder / "consumed-packet"
    native = isinstance(task.grader, NoGrader) and "harbor" in task.tags
    if native:
        write_native_task(task, original)
    else:
        write_harbor_task(task, original, shape, docker_build=DockerBuildExecution.DECLARATIVE)
    runtime = json.loads(request["runtime"])
    expected_runtime = sealed.get("runtime_sha256")
    if not native and expected_runtime is not None and canonical_sha256(runtime) != expected_runtime:
        recovered = (sealed.get("negative_control") or {}).get("prepared_source_runtime")
        if recovered is None or recovered["runtime_sha256"] != expected_runtime:
            raise ValueError("The frozen actor row lacks its original runtime and no sealed binding recovers it")
        runtime = recovered["runtime"]
    if not native:
        if expected_runtime is not None:
            write_source_runtime(task, runtime, original)
        controls = thaw_value(request["controls"])
        if controls is not None and controls.golden is not None:
            write_oracle_command(task, runtime, controls.golden, original, source_revision=request["revision"])
        if (
            task.answer_type not in {AnswerType.FILE, AnswerType.WORKSPACE_STATE}
            and not (original / "oracle-command.json").is_file()
        ):
            raise ValueError("The reply-graded original oracle lacks a declared execution/delivery contract")
    shutil.copytree(original, consumed)
    document = tomlkit.parse((consumed / "task.toml").read_text())
    limits = native_execution_limits(document)
    if any(getattr(shape, name) != value for name, value in limits.declared.items()):
        raise ValueError("The measured allocation conflicts with a source-declared native limit")
    for name in ("cpus", "memory_mb", "storage_mb"):
        document.setdefault("environment", {}).setdefault(name, getattr(shape, name))
        if "environment" in document.get("verifier", {}):
            document["verifier"]["environment"].setdefault(name, getattr(shape, name))
    for phase in ("agent", "verifier"):
        document.setdefault(phase, {}).setdefault("timeout_sec", getattr(shape, f"{phase}_timeout_sec"))
    (consumed / "task.toml").write_text(tomlkit.dumps(document))
    if any(document.get("verifier", {}).get("environment", {}).get(name, 0) > cap for name, cap in provider.items()):
        raise ValueError("The original native verifier exceeds the provider's per-sandbox limits")
    setup = None
    if native:
        negative = sealed.get("negative_control")
        if negative is None:
            raise ValueError("The native source lacks a sealed physical negative control")
        # OracleNegativeControlReceipt's existing policy interprets an omitted
        # setup_kind as NATIVE_SCRIPT. It still requires the unchanged public block.
        setup = negative.get("setup_kind") or NegativeControlSetupKind.NATIVE_SCRIPT.value
        if setup == "native_script":
            instruction = (consumed / "instruction.md").read_text()
            blocks = list(re.finditer(r"```bash\r?\n(.*?)\r?\n```", instruction, re.DOTALL))
            if len(blocks) != 1:
                raise ValueError(
                    "The sealed public-script control does not identify one unambiguous original bash block"
                )
        elif setup not in {"native_no_setup", "declared_setup"}:
            raise ValueError("The native source lacks an explicit sealed public-setup control contract")
    return {
        "task_id": task.id,
        "task_spec": request["task_spec"],
        "task_sha256": task_spec_sha256(task),
        "source_packet": str(original),
        "packet": str(consumed),
        "runtime_sha256": expected_runtime if not native else None,
        "execution_requirements": shape.model_dump(mode="json"),
        "verifier_execution_requirements": verifier,
        "native_setup": setup,
        "native_success_policy": sealed.get("native_success_policy"),
        "docker_build_execution": "native-package" if native else DockerBuildExecution.DECLARATIVE.value,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--packet-root", type=Path, required=True)
    args = parser.parse_args()
    result = prepare_packet(json.loads(args.request.read_text()), args.packet_root)
    args.output.write_text(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
