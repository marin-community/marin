# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Execute unchanged production oracle/nop Trials in the selected Harbor runtime."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path

import taskcompendium
from harbor.host_capabilities import host_capabilities_from_environment
from harbor.models.task.task import Task
from harbor.models.trial.config import AgentConfig, EnvironmentConfig, TaskConfig, TrialConfig
from harbor.models.trial.paths import TrialPaths
from harbor.models.verifier.result import VerifierResult
from harbor.trial.negative_control import run_negative_control
from harbor.trial.trial import Trial
from harbor.verifier.verifier import resolve_verifier_rewards
from rigging.secrets import require_secret
from shellbox.backends.daytona.lifecycle import process_lifecycle_log
from shellbox.backends.daytona.ownership import lifecycle_ownership, resolve_ownership
from taskcompendium.harbor.negative_control import (
    DeclaredSourceSetup,
    NativeInstructionSetup,
    NativeNoSetup,
    NegativeControlSource,
)
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import TaskSpec


def control_host_environment(request: dict, environment: dict[str, str], key: str) -> dict[str, str]:
    """Use the same explicit provider endpoint as the controller's budget admission."""
    endpoint = request.get("daytona") or {}
    if not endpoint.get("api_url") or not endpoint.get("target"):
        raise ValueError("Physical controls require their sealed Daytona endpoint")
    return {
        **environment,
        "DAYTONA_API_KEY": key,
        "DAYTONA_API_URL": endpoint["api_url"],
        "DAYTONA_TARGET": endpoint["target"],
    }


def control_environment(packet: Task) -> EnvironmentConfig:
    """Select the maintained TaskSpec factory while preserving native package execution."""
    return EnvironmentConfig(
        type="daytona",
        kwargs={"provisioning": "declarative"} if packet.paths.task_spec_path.is_file() else {},
    )


def native_grade(path: Path, packet: Task) -> dict | None:
    document = json.loads(path.read_text())
    if (packet.paths.task_dir / "task-spec.json").is_file() or (path.parent / "verifier/verdict.json").exists():
        return None
    if document.get("exception_info") is not None or document.get("verifier_result") is None:
        return None
    grade = resolve_verifier_rewards(TrialPaths(path.parent), [packet.paths.tests_dir])
    rewards = VerifierResult(rewards=grade.rewards).rewards
    if canonical_sha256(rewards) != canonical_sha256(document["verifier_result"]["rewards"]):
        raise ValueError("The native grade differs from its physical reward artifact")
    return {
        "rewards": rewards,
        "artifact_path": str(grade.artifact),
        "artifact_sha256": hashlib.sha256(grade.artifact.read_bytes()).hexdigest(),
        "result_sha256": canonical_sha256(document),
        "task_checksum": packet.checksum,
    }


async def physical_controls(request: dict) -> dict:
    """Run each control once; infrastructure errors remain unscored evidence."""
    if not Path(taskcompendium.__file__).resolve().is_relative_to(Path(request["code_root"]).resolve()):
        raise ValueError("The physical runtime resolves outside the frozen executable tree")
    account = (request.get("daytona") or {}).get("account", "rl")
    if account not in {"rl", "eval"}:
        raise ValueError("Physical controls require an explicitly supported Daytona account")
    key = require_secret(f"DAYTONA_{account.upper()}_API_KEY")
    authority = host_capabilities_from_environment(
        control_host_environment(request, dict(os.environ), key), model_authentication={}
    )
    packet = Task(Path(request["packet"]))
    original = Task(Path(request["source_packet"]))
    if packet.has_steps:
        raise ValueError("The maintained physical nop contract does not support this multi-phase source")
    source = NegativeControlSource(
        task_id=request["task_id"],
        source_task_sha256=request["task_sha256"],
        source_task_checksum=original.checksum,
        task_sha256=request["task_sha256"],
        runtime_sha256=request["runtime_sha256"],
        task_checksum=packet.checksum,
        execution_requirements=request["execution_requirements"],
        verifier_execution_requirements=request["verifier_execution_requirements"],
    )
    task_config = TaskConfig(
        path=Path(request["packet"]),
        verifier_execution_requirements=(
            source.verifier_execution_requirements.model_dump(mode="json")
            if source.verifier_execution_requirements is not None
            else None
        ),
    )
    root = Path(request["control_root"])
    oracle = await Trial.create(
        TrialConfig(
            task=task_config,
            agent=AgentConfig(name="oracle"),
            environment=control_environment(packet),
            trial_name="oracle",
            trials_dir=root / "positive-arm",
        ),
        host_capabilities=authority,
    )
    await oracle.run()
    async with authority.daytona.client_factory()() as client:
        resolved = await resolve_ownership(
            client, lifecycle_ownership([Path(request["lifecycle_log"])]), delete_owned=True
        )
    if not resolved.resolved:
        raise RuntimeError("Oracle cleanup remains unresolved; no noop was admitted")
    setup = request["native_setup"]
    native_setup = None
    task = TaskSpec.model_validate_json(request["task_spec"])
    if setup == "native_no_setup":
        native_setup = NativeNoSetup(kind="native_no_setup", task_spec=task)
    elif setup == "declared_setup":
        native_setup = DeclaredSourceSetup(task_spec=task)
    elif setup == "native_script":
        native_setup = NativeInstructionSetup(block_index=0)
    elif setup is not None:
        raise ValueError("Unknown original public-setup control contract")
    negative_root = root / "negative-arm"
    negative = await run_negative_control(
        TrialConfig(
            task=task_config,
            agent=AgentConfig(name="nop"),
            environment=control_environment(packet),
            trial_name="attempt",
            trials_dir=negative_root / "trials",
        ),
        source,
        negative_root,
        native_setup,
        authority,
    )
    async with authority.daytona.client_factory()() as client:
        final = await resolve_ownership(client, lifecycle_ownership([Path(request["lifecycle_log"])]), delete_owned=True)
    if not final.resolved:
        raise RuntimeError("Noop cleanup remains unresolved")
    oracle_path = Path(oracle.paths.result_path)
    return {
        "oracle_result": str(oracle_path),
        "oracle_native_grade": native_grade(oracle_path, packet),
        "negative_control": str(negative_root / "negative-control.json"),
        "negative_result": negative["trial_result_path"],
        "source_task_checksum": original.checksum,
        "task_checksum": packet.checksum,
        "ownership": final.model_dump(mode="json"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    try:
        with process_lifecycle_log(Path(request["lifecycle_log"])):
            result = {"state": "executed", **asyncio.run(physical_controls(request))}
    except Exception as error:
        result = {"state": "unavailable", "detail": f"{type(error).__name__}: {error}"}
    args.output.write_text(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
