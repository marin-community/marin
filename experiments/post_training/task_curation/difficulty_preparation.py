# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Materialize unchanged sampled contracts for production Harbor candidate trials."""

import argparse
import json
import tomllib
from collections.abc import Sequence
from pathlib import Path

import tomlkit
from finestore.rl.difficulty import DifficultyGap, difficulty_gap_reason, require_difficulty_gaps
from rigging.filesystem.s3_compat import configure_coreweave_s3
from shellbox.machine import NetworkPolicy
from taskcompendium.harbor.adapter import declared_execution_limits, unsupported_harbor_contract, write_harbor_task
from taskcompendium.harbor.native_package import write_native_task
from taskcompendium.harbor.runtime import write_source_runtime
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import (
    ExecutionRequirements,
    NoGrader,
    ScriptGrader,
    TaskSpec,
    VerifyitGrader,
    judge_spec,
)
from taskcompendium.pipeline.resource_calibration import INITIAL_REQUIREMENTS
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.glm import GLM_MODEL
from experiments.post_training.task_curation.calibration_inventory import packages_lock_available
from experiments.post_training.task_curation.difficulty.campaign import (
    JUDGE_VERSION,
    record_judge_redeclaration,
    redeclare_judge,
)
from experiments.post_training.task_curation.difficulty.importer import population_revision
from experiments.post_training.task_curation.difficulty.resource_deviations import prepare_resource_deviation
from experiments.post_training.task_curation.difficulty_artifacts import restore_original_lock
from experiments.post_training.task_curation.difficulty_config import (
    DECLARED_JUDGE_ENV_VAR,
    DECLARED_JUDGE_PINS,
    DECLARED_JUDGE_PROVIDER_PREFIX,
    SUBSTITUTE_JUDGE_MODEL,
    judge_route_repair,
)
from experiments.post_training.task_curation.difficulty_contracts import (
    difficulty_task_contract,
    resolve_receipt_vintage,
)
from experiments.post_training.task_curation.difficulty_prepared import (
    PreparedSource,
    PreparedTask,
    grader_requires_multi_uid,
    resolve_judge_template,
)
from experiments.post_training.task_curation.difficulty_samples import DifficultySource, load_queue_sources
from experiments.post_training.task_curation.judges import JUDGE_TIERS
from experiments.post_training.task_curation.prebuilt import validate_native_package
from experiments.post_training.task_curation.sample_qc import panel_task_runtimes

# Judges the Difficulty campaign can serve: the unjudged default, the GLM route
# and every pinned judge tier. The endpoint itself is validated at serving time
# (judge probe and identity receipt), never assumed here.
SERVED_JUDGE_MODELS = frozenset({"", GLM_MODEL, *(definition.spec.model for definition in JUDGE_TIERS.values())})

# Judges a frozen native bundle may declare for its own verifier on the lane's
# Together route: the qualified declared pins and the standing-ruling substitute.
SERVED_DECLARED_JUDGE_MODELS = frozenset(DECLARED_JUDGE_PINS) | {SUBSTITUTE_JUDGE_MODEL}


def network_stamped_runtime(task: TaskSpec, runtime: dict) -> dict:
    """Declare the network a lowered environment's machine setup requires.

    A TaskSpec machine whose environment carries setup commands runs them at
    machine start, where the original Docker build ran them with network (the
    lowering in ``environment_fidelity`` moves build ``RUN`` steps there). The
    TaskSpec trial path defaults an undeclared runtime machine to DENY, which
    routes the sandbox through Daytona's egress-blocking proxy and fails every
    install with ``403`` through ``172.20.0.1:18080``. Stamp ``allow`` for
    exactly those machines, never overriding an explicit declaration: a native
    package keeps its own ``task.toml`` ``allow_internet`` authoritative, and a
    runtime that already declares a policy is preserved verbatim.
    """
    if isinstance(task.grader, NoGrader) and "harbor" in task.tags:
        return runtime
    machines = [("task_machine", task.environment_requirements)]
    if isinstance(task.grader, (ScriptGrader, VerifyitGrader)):
        machines.append(("verifier_machine", task.grader.environment))
    stamped = dict(runtime)
    for role, environment in machines:
        if environment is None or not environment.setup_commands:
            continue
        machine = stamped.get(role)
        if machine is None:
            stamped[role] = {"network": NetworkPolicy.ALLOW.value}
        elif isinstance(machine, dict) and "network" not in machine:
            stamped[role] = {**machine, "network": NetworkPolicy.ALLOW.value}
    return stamped


def bundle_declared_judge_model(task: TaskSpec) -> str | None:
    """The judge a frozen native bundle's verifier declares, with `${VAR:-default}` templates resolved.

    Reads the frozen task.toml resource bytes directly: the source gate runs
    before staging, so no written bundle exists yet. Returns None when the bundle
    declares no judge or its template carries no default to resolve.
    """
    if not isinstance(task.grader, NoGrader) or "harbor" not in task.tags:
        return None
    resource = next((file for file in task.resources.verifier if file.path == "task.toml"), None)
    if resource is None:
        return None
    document = tomllib.loads(resource_bytes(resource).decode())
    declared = ((document.get("verifier") or {}).get("env") or {}).get(DECLARED_JUDGE_ENV_VAR)
    if declared is None:
        return None
    return resolve_judge_template(declared)


def source_gap_reason(gap: DifficultyGap, detail: str | None = None) -> str:
    """Compose a typed not-measured reason; Difficulty never emits free text here."""
    reason = difficulty_gap_reason(gap, detail)
    require_difficulty_gaps(reason)
    return reason


def grader_tier_backend(source_backend: str, *, native: bool, requires_multi_uid: bool) -> str:
    """The backend serving a task's trials: always Daytona for difficulty grading.

    The 2026-12-04 ruling: on TPU campaigns every grader machine runs on
    Daytona. The source-level safety verdict stops being a grading-backend
    selector (it stays on the source declaration for measurement), and the
    LOCAL bubblewrap tier no longer serves difficulty grading at all — the
    umoci unpack storms were LOCAL-backend contention. A grader that drops
    privileges to a fixed uid previously routed up; now every grader routes
    there, so the multi-uid signal is only diagnostic.
    """
    del source_backend, native, requires_multi_uid
    return "daytona"


def restore_source_locks(tasks: Sequence[TaskSpec]) -> None:
    locks = {
        environment.packages_lock
        for task in tasks
        for environment in (
            task.environment_requirements,
            None if isinstance(task.grader, NoGrader) else task.grader.environment,
        )
        if environment is not None and environment.packages_lock is not None
    }
    restored = False
    for lock in sorted(locks):
        restored = restore_original_lock(lock) or restored
    if restored:
        packages_lock_available.cache_clear()


def prepare_source(source: DifficultySource, root: Path, *, judge_version: str | None = None) -> PreparedSource:
    if judge_version is not None and judge_version != JUDGE_VERSION:
        raise ValueError("Unknown versioned difficulty judge")
    tasks, runtimes = panel_task_runtimes(source.panel)
    frozen = {selected.task_id: selected.task_sha256 for selected in source.sample.tasks}
    for task in tasks:
        if task.id not in frozen:
            raise ValueError("Prepared task is outside the frozen difficulty selection")
    # The receipt was frozen by one code state; reproduce exactly that vintage's
    # serialization instead of assuming the current one (the hosted-v13 break).
    vintage = resolve_receipt_vintage(frozen, tasks, runtimes)
    restore_source_locks(tasks)
    prepared = []
    for task, runtime in zip(tasks, runtimes, strict=True):
        runtime = network_stamped_runtime(task, runtime)
        contract = difficulty_task_contract(task, runtime, vintage)
        selected = next(item for item in source.sample.tasks if item.task_id == task.id)
        if selected.task_sha256 != contract["task_sha256"]:
            raise ValueError("Prepared task differs from the frozen sample receipt")
        native = isinstance(task.grader, NoGrader) and "harbor" in task.tags
        reason = None if native else unsupported_harbor_contract(task)
        if reason is not None:
            reason = source_gap_reason(DifficultyGap.EXECUTABILITY_ADMISSION_PENDING, reason)
        judge = judge_spec(task.grader)
        if reason is None and judge is not None and judge.api != "chat_completions":
            reason = source_gap_reason(DifficultyGap.JUDGE_API_UNQUALIFIED, judge.api)
        if reason is None and judge is not None and judge.model not in SERVED_JUDGE_MODELS and judge_version is None:
            reason = source_gap_reason(DifficultyGap.JUDGE_ROUTE_UNQUALIFIED, judge.model)
        served_judge = None if judge is None else judge.model
        if reason is None and native:
            # A native bundle's own judge declaration is typed at this source gate,
            # never at runtime: the env template resolves to the model the verifier
            # would call, and an unserved one either rides its versioned repair or
            # fails closed here as a typed gap.
            declared = bundle_declared_judge_model(task)
            repair = None if declared is None else judge_route_repair(declared)
            if repair is not None:
                served_judge = repair.served_model
            elif (
                judge_version is None
                and declared is not None
                and declared.removeprefix(DECLARED_JUDGE_PROVIDER_PREFIX) not in SERVED_DECLARED_JUDGE_MODELS
            ):
                reason = source_gap_reason(DifficultyGap.JUDGE_ROUTE_UNQUALIFIED, declared)
            if judge_version is not None and declared is not None:
                served_judge = SUBSTITUTE_JUDGE_MODEL
        if judge_version is not None and judge is not None:
            served_judge = SUBSTITUTE_JUDGE_MODEL
        if reason is None:
            environments = [task.environment_requirements]
            if not isinstance(task.grader, NoGrader):
                environments.append(task.grader.environment)
            missing = sorted(
                {
                    environment.packages_lock
                    for environment in environments
                    if environment is not None
                    and environment.packages_lock is not None
                    and not packages_lock_available(environment.packages_lock)
                }
            )
            if missing:
                reason = source_gap_reason(DifficultyGap.ENVIRONMENT_ARTIFACT_MISSING, ",".join(missing))
        directory = root / canonical_sha256(source.declaration.id)[:20] / canonical_sha256(task.id)[:20]
        if reason is None:
            execution_task = redeclare_judge(task) if judge_version is not None and judge is not None else task
            if native:
                validate_native_package(task)
                write_native_task(task, directory)
            else:
                shape = ExecutionRequirements.model_validate(
                    {
                        **INITIAL_REQUIREMENTS.model_dump(),
                        **declared_execution_limits(task),
                    }
                )
                write_harbor_task(execution_task, directory, shape)
            write_source_runtime(execution_task, runtime, directory)
            if judge_version is not None and judge is not None:
                record_judge_redeclaration(directory, task)
            if judge_version is not None and native and bundle_declared_judge_model(task) is not None:
                config_path = directory / "task.toml"
                original = config_path.read_text()
                config = tomlkit.parse(original)
                config["verifier"]["env"][DECLARED_JUDGE_ENV_VAR] = (
                    DECLARED_JUDGE_PROVIDER_PREFIX + SUBSTITUTE_JUDGE_MODEL
                )
                (directory / "original-judge-task.toml").write_text(original)
                config_path.write_text(tomlkit.dumps(config))
        deviation = (
            prepare_resource_deviation(
                source.sample.source_id,
                population_revision(source.sample.model_dump(mode="json")),
                task.id,
                selected.task_sha256,
                contract["runtime_sha256"],
                directory,
            )
            if native and reason is None
            else None
        )
        prepared.append(
            PreparedTask(
                task_id=task.id,
                runtime_sha256=contract["runtime_sha256"],
                path=str(directory) if reason is None else None,
                workload="native" if native else "task_spec",
                # The 2026-12-04 ruling routes every difficulty grader to Daytona; a
                # source's own backend verdict stays on its declaration and never
                # selects the grading tier.
                backend=(
                    "daytona"
                    if deviation is not None
                    else grader_tier_backend(
                        source.backend,
                        native=native,
                        requires_multi_uid=grader_requires_multi_uid(task.model_dump(mode="json")),
                    )
                ),
                reason=reason,
                resource_deviation=deviation,
                judge_model=(served_judge if served_judge is not None else None if judge is None else judge.model),
            )
        )
    return PreparedSource(sample=source.sample, sample_receipt=source.sample_receipt, tasks=prepared)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True)
    parser.add_argument("--sources-sha256", required=True)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--source-id", action="append")
    args = parser.parse_args()
    configure_coreweave_s3()
    if args.root.exists():
        raise FileExistsError(args.root)
    sources = load_queue_sources(args.sources, args.sources_sha256, tuple(args.source_id or ()))
    args.root.mkdir(parents=True)
    prepared = [prepare_source(source, args.root / "tasks") for source in sources]
    (args.root / "sources.json").write_text(
        json.dumps([source.model_dump(mode="json") for source in prepared], indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
