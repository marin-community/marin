# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind production backend survey and positive/negative grader controls to sealed tasks."""

import asyncio
import hashlib
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

from huggingface_hub import hf_hub_download
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.secrets import get_secret, require_secret
from shellbox.backends.iris.machine import IrisMachineFactory
from shellbox.machine import Command, Machine, NetworkPolicy
from shellbox.survey import production_checkers
from taskcompendium.backend_requirements import RuntimeProfile
from taskcompendium.harbor.shared_source import PROTECTION_CHECK_NAME, PROTECTION_PROBE_MARKER, protection_probe_script
from taskcompendium.identity import canonical_sha256
from taskcompendium.integrity import SharedIntegrityContract
from taskcompendium.models import ScriptGrader, TaskSpec, grades_with_judge
from taskcompendium.pipeline.controls import (
    ORACLE_TIMEOUT,
    OracleFailed,
    oracle_attempt_on_machine,
    run_controls,
)
from taskcompendium.pipeline.models import CheckResult, CheckStatus, Controls
from taskcompendium.pipeline.sampling import seeded_sample
from taskcompendium.pipeline.verification import control_result
from taskcompendium.runtime.environment import setup_user
from taskcompendium.runtime.grading import grade_empty_in_sandbox, grade_in_sandbox
from taskcompendium.runtime.resources import has_oracle_solution
from taskcompendium.runtime.shell import upload_resources
from taskforge.sandbox.image_builder import RegistryCredential
from verifyit.modes.grade_judge import JudgeConnection

from experiments.post_training.task_curation.acceptance_controls import daytona_task_machine, grader_deadline
from experiments.post_training.task_curation.backend_capabilities import build_survey
from experiments.post_training.task_curation.backend_census_manifest import (
    MeasurementRow,
    compose_manifest,
    seal_manifest,
)
from experiments.post_training.task_curation.difficulty_config import (
    SUBSTITUTE_JUDGE_MODEL,
    TOGETHER_API_KEY_ENV,
    TOGETHER_BASE_URL,
)
from experiments.post_training.task_curation.ingest_stages import ruled_exclusions
from experiments.post_training.task_curation.ingest_stages.converter_binding import load_converter
from experiments.post_training.task_curation.ingest_stages.environment_build import (
    REGISTRY_CREDENTIAL_ENV,
    bake_environment,
    publish_with_builder,
    rewrite_baked,
)
from experiments.post_training.task_curation.ingest_stages.graph import StageJob, parent_receipt
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig, IngestMode
from experiments.post_training.task_curation.ingest_stages.placement import regional_worker
from experiments.post_training.task_curation.ingest_stages.receipts import IngestStage
from experiments.post_training.task_curation.lexical_artifacts import SourceTextPopulation
from experiments.post_training.task_curation.pipeline import CampaignMachines
from experiments.post_training.task_curation.published_census import population_rows
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.remediation_publish import ruled_locators, ruled_row_locator

CONTROL_SAMPLE = 12
CONTROL_SEED = 0
IMAGE_BACKEND_JOB_TTL = 1800
"""The driver's sandbox-job TTL for Iris image controls."""
REQUALIFY_SCHEDULING_TIMEOUT = 3600.0
"""The requalify children's start wait: the twins pull cold on the x86 CPU nodes (the smoke19 finding)."""
TWIN_BUILD_WORKERS = 4
"""Concurrent twin-build children; each is an Iris image-builder job."""
REPAIR_INVENTORY_FILE = "identity-inventory.jsonl"
"""The pinned release's per-row repair inventory (the heredoc_repaired rows' contexts and images)."""


def campaign_machines(*, scheduling_timeout: float | None = None) -> CampaignMachines:
    """Sampled-control machines, including the sanctioned in-region image backend.

    Image-declared graders run their controls in gVisor sandbox jobs created through the
    enclosing Iris job's controller, the maintained driver's in-region image route. Outside an
    Iris job there is no controller, and image controls keep their maintained refusal.
    ``scheduling_timeout`` raises the children's start wait above the factory default for
    modes whose images pull cold (the requalify twins on the x86 CPU nodes).
    """
    job = get_job_info()
    factory = (
        IrisMachineFactory(
            controller_url=job.controller_address,
            job_ttl=IMAGE_BACKEND_JOB_TTL,
            secret_env=None,
            scheduling_timeout=scheduling_timeout,
        )
        if job is not None and job.controller_address is not None
        else None
    )
    return CampaignMachines(image_factory=factory)


def repair_inventory(policy: IngestConfig) -> dict[str, dict]:
    """The pinned release's per-row repair inventory, keyed by task id.

    The inventory is part of the declared upstream pin (not a bespoke path); its
    ``heredoc_repaired`` rows carry each row's defect context digest and pinned images.
    """
    local = hf_hub_download(
        policy.upstream.repository, REPAIR_INVENTORY_FILE, repo_type="dataset", revision=policy.upstream.revision
    )
    rows: dict[str, dict] = {}
    for line in Path(local).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("heredoc_repaired"):
            rows[row["id"]] = row
    if not rows:
        raise ValueError(f"the pinned release carries no heredoc_repaired rows: {policy.source_id}")
    return rows


def requalify_image_twins(job: StageJob, tasks: list[TaskSpec]) -> dict[str, str]:
    """Build the amd64 twin of every selected task's pinned image, fail-closed.

    The requalification's children schedule on the x86 CPU nodes (the 2026-12-02
    scheduling ruling: production training holds the GB200 quota), so each pinned
    arm64 image needs an amd64 twin built from the defect's exact staged context. The
    context archive verifies against the row's recorded ``context_sha256`` before any
    build, and the resulting arm64-to-amd64 mapping becomes a stage artifact.
    """
    policy = job.execution.policy
    requalification = policy.requalification
    if requalification is None:
        raise ValueError("image twins require the requalification block")
    inventory = repair_inventory(policy)
    credential = RegistryCredential.from_json(require_secret(REGISTRY_CREDENTIAL_ENV))
    job_info = get_job_info()
    if job_info is None or job_info.controller_address is None:
        raise ValueError("the twin builds submit through the enclosing Iris job's controller")
    missing_inventory = [task.id for task in tasks if task.id not in inventory]
    if missing_inventory:
        raise ValueError(f"selected rows absent from the repair inventory: {missing_inventory[:4]}")

    def build(task: TaskSpec) -> tuple[str, str]:
        environment = task.environment_requirements
        if environment is None or environment.docker_image is None:
            raise ValueError(f"task {task.id} declares no pinned environment image")
        arm64_ref = environment.docker_image
        actor = inventory[task.id]["images"]["actor"]
        if actor["image"] != arm64_ref:
            raise ValueError(f"task {task.id}'s pinned image differs from its inventory record")
        context_digest = actor["context_sha256"]
        archive_uri = f"{requalification.build_context_root.rstrip('/')}/{context_digest}.tar.gz"
        with TemporaryDirectory(prefix="atlas-twin-") as temporary:
            archive = Path(temporary) / "context.tar.gz"
            with StoragePath(archive_uri).open("rb") as incoming, archive.open("wb") as outgoing:
                copyfileobj(incoming, outgoing)
            with archive.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != context_digest:
                    raise ValueError(f"the staged context archive differs from its recorded digest: {task.id}")
            context = Path(temporary) / "context"
            with tarfile.open(archive) as bundle:
                bundle.extractall(context, filter="tar")
            package = arm64_ref.partition("@")[0]
            if not package.startswith(f"{credential.registry}/"):
                raise ValueError(f"the pinned package does not live under the build credential's registry: {package}")
            twin = publish_with_builder(
                context,
                package.removeprefix(f"{credential.registry}/"),
                controller_url=job_info.controller_address,
                credential=credential,
            )
        return arm64_ref, twin

    with ThreadPoolExecutor(max_workers=TWIN_BUILD_WORKERS) as pool:
        mapping = dict(pool.map(build, tasks))
    if len(mapping) != len(tasks):
        raise ValueError("the twin mapping lost a pinned image")
    return mapping


def substitute_image_twins(sampled: list[TaskSpec], twins: dict[str, str]) -> list[TaskSpec]:
    """Rewrite each selected task's actor and grader images to their amd64 twin, fail-closed."""
    substituted: list[TaskSpec] = []
    for task in sampled:
        grader_environment = task.grader.environment
        arm64_ref = task.environment_requirements.docker_image if task.environment_requirements else None
        if arm64_ref is None:
            raise ValueError(f"task {task.id} declares no pinned environment image")
        twin = twins.get(arm64_ref)
        if twin is None:
            raise ValueError(f"task {task.id}'s pinned image has no amd64 twin; the child cannot schedule on x86")
        if grader_environment is not None and grader_environment.docker_image not in (None, arm64_ref):
            raise ValueError(f"task {task.id}'s grader image differs from its actor image")
        task = task.model_copy(
            update={
                "environment_requirements": task.environment_requirements.model_copy(update={"docker_image": twin}),
                "grader": (
                    task.grader.model_copy(
                        update={"environment": grader_environment.model_copy(update={"docker_image": twin})}
                    )
                    if grader_environment is not None
                    else task.grader
                ),
            }
        )
        substituted.append(task)
    return substituted


def runtime_profiles() -> dict[str, dict]:
    """Use declared task resources without inventing absent deployment values."""
    profile = RuntimeProfile(
        network=NetworkPolicy.DENY,
        cpus=None,
        memory_mb=None,
        storage_mb=None,
        gpus=0,
        user=None,
        startup_timeout=None,
        cleanup_timeout=None,
    )
    return {role: profile.model_dump(mode="json") for role in ("agent", "grader")}


def sealed_backend_manifest(job: StageJob) -> dict:
    declaration = read_ref(job.inputs.artifacts["fingerprint-overlap/declaration-input"])
    survey = read_ref(job.inputs.artifacts["fingerprint-overlap/survey"])
    fingerprint = survey["fingerprints"][job.execution.policy.source_id]
    row = MeasurementRow(
        source_id=job.execution.policy.source_id,
        actor_artifact=job.inputs.artifacts["census/actor-record"].model_dump(),
        declaration=declaration,
        input=declaration["actor_census_input"],
        inputs=fingerprint["inputs"],
    )
    return compose_manifest(
        [row],
        snapshot_id=canonical_sha256(job.execution.identity()),
        catalog_root=job.execution.artifact_root,
        source_revision=job.execution.source_revision,
        runtime_defaults=runtime_profiles(),
    )


def served_judge(tasks: list[TaskSpec]) -> JudgeConnection | None:
    """The run's judge connection when any sampled task grades with a judge, else None.

    The declared third-party judges (together_ai/Qwen, gpt-4o-mini) cannot be served, so
    judge-graded controls reach the sanctioned substitute: Together serverless GLM-5.3-Flash
    (the source-judge-substitution ruling), through the existing Together credential resolution.
    The credential rides from the host through the worker's forwarded secrets; a missing key is
    a tooling bug, never a reason to grade without a judge — graders fail closed.
    """
    if not any(grades_with_judge(task.grader) for task in tasks):
        return None
    key = get_secret(TOGETHER_API_KEY_ENV)
    if not key:
        raise ValueError(f"missing {TOGETHER_API_KEY_ENV}: source secrets.env before a judge-graded repair")
    return JudgeConnection(TOGETHER_BASE_URL, key, default_model=SUBSTITUTE_JUDGE_MODEL)


def control_host_environment() -> dict[str, str]:
    """The worker secrets a task-declared grader env may resolve against.

    The grader's own collect/grade commands declare env vars by name (the
    substitute judge's credential rides as ``TOGETHER_API_KEY``); the worker
    receives them as the forwarded secret bundle, not ``os.environ``, so the
    controls resolve them through the maintained bundle lookup. A declared var
    the bundle does not carry still fails closed at resolution.
    """
    return {name: key for name in (TOGETHER_API_KEY_ENV,) if (key := get_secret(name))}


def baked_sample(
    sampled: list[TaskSpec], *, controller_url: str, credential: RegistryCredential
) -> tuple[list[TaskSpec], list[dict]]:
    """Build each sampled task's declared environments into digest-pinned images.

    The declared setup is baked in-region through the maintained Iris image builder
    (the census image machinery's route); the controls then run offline on the built
    images. Identical declared environments build once and share their image. The
    receipt records every environment's identity digest and pushed reference.
    """
    built: dict[str, str] = {}
    receipt: list[dict] = []
    tasks: dict[str, TaskSpec] = {}
    for task in sampled:
        for grader in (False, True):
            environment = task.grader.environment if grader else task.environment_requirements
            if environment is None or not environment.setup_commands:
                continue
            identity = canonical_sha256(environment.model_dump(mode="json"))
            if identity in built:
                task = rewrite_baked(task, grader=grader, reference=built[identity])
            else:
                task, entry = bake_environment(task, grader=grader, controller_url=controller_url, credential=credential)
                built[identity] = entry["image"]
                receipt.append({"task_id": task.id, **entry})
        tasks[task.id] = task
    return [tasks[task.id] for task in sampled], receipt


def apply_ruled_exclusions(
    source_id: str, rows: list[dict], selected: list[dict], *, replace: bool = True
) -> tuple[list[dict], list[dict]]:
    """Swap ruled-excluded sampled tasks for the next same-stratum tasks in seeded order.

    The checked-in ruled-exclusion document names coordinator-ruled task
    exclusions for the source by their upstream row locator (the ``Source.row``
    the converter stamps on every task; the per-conversion id hashes the
    importer revision and cannot carry a durable ruling). A sampled task the
    document rules out never runs controls: the sample replaces it with the
    next non-excluded candidate of the same grader-kind stratum in the original
    seeded order — deterministic, no hand-picking. When no same-stratum
    candidate remains the pass fails closed rather than borrowing another
    stratum (the release flow's replacement rule). The retained publication
    drops the same ruled tasks from its selection; here they only leave the
    control sample. Returns the replacement sample and the applied rulings for
    the stage receipt.
    """
    exclusions = ruled_exclusions.load_ruled_exclusions(source_id)
    if not exclusions:
        return selected, []
    excluded_rows = ruled_locators(exclusions)
    by_row = {entry.task_id: entry for entry in exclusions}

    def row_locator(spec: dict) -> str:
        return ruled_row_locator(spec)

    kept = [row for row in selected if row_locator(json.loads(row["task_spec"])) not in excluded_rows]
    selected_ids = {json.loads(row["task_spec"])["id"] for row in selected}
    applied = []
    for row in selected:
        spec = json.loads(row["task_spec"])
        entry = by_row.get(row_locator(spec))
        if entry is None:
            continue
        applied.append(
            {
                "task_id": spec["id"],
                "row": row_locator(spec),
                "reason": entry.reason,
                "ruling": entry.ruling,
                "evidence": [{"uri": ref.uri, "sha256": ref.sha256} for ref in entry.evidence],
            }
        )
    ordered = sorted(
        rows, key=lambda row: canonical_sha256({"seed": CONTROL_SEED, "task": json.loads(row["task_spec"])["id"]})
    )
    replacements: list[dict] = []
    if not replace:
        # A defect-scoped pass drops the ruled rows without swapping: the scope's size
        # is the defect's own selection, not a fixed sample to preserve.
        return kept, applied
    strata = {task_id: _grader_stratum(json.loads(row["task_spec"])) for task_id, row in by_task_rows(rows).items()}
    for record in applied:
        want = strata.get(record["task_id"])
        replacement = next(
            (
                row
                for row in ordered
                if json.loads(row["task_spec"])["id"] not in selected_ids
                and row_locator(json.loads(row["task_spec"])) not in excluded_rows
                and strata.get(json.loads(row["task_spec"])["id"]) == want
            ),
            None,
        )
        if replacement is None:
            raise ValueError(
                f"no same-stratum replacement candidate remains for ruled-excluded task {record['task_id']}; "
                "the pass stops rather than borrowing another stratum"
            )
        replacement_id = json.loads(replacement["task_spec"])["id"]
        selected_ids.add(replacement_id)
        kept.append(replacement)
        replacements.append(replacement_id)
        record["replacement"] = replacement_id
    kept.sort(key=lambda row: canonical_sha256({"seed": CONTROL_SEED, "task": json.loads(row["task_spec"])["id"]}))
    return kept, applied


def _grader_stratum(task_spec: dict) -> str:
    grader = task_spec.get("grader") or {}
    return str(grader.get("kind"))


def by_task_rows(rows: list[dict]) -> dict[str, dict]:
    return {json.loads(row["task_spec"])["id"]: row for row in rows}


def sampled_task_controls(
    task: TaskSpec,
    controls: Controls,
    machines: CampaignMachines,
    judge: JudgeConnection | None = None,
) -> tuple[bool, list[CheckResult]]:
    """Sampled controls for one task: whether it bears an oracle, and its control checks.

    Oracle-bearing tasks run the production trial path with a reference control; a no-oracle
    task is retained under the current static-retention ruling and proves its grader fails closed
    through the noop (empty-submission) control. A collect/artifact grader runs both through a
    Daytona task machine (the maintained acceptance-controls construction), because its collect
    commands grade the task machine's workspace. A judge-graded task's controls are decided by
    the served judge connection — a local gate is never a judge verdict.
    """
    oracle_bearing = has_oracle_solution(task)
    if oracle_bearing and (controls.golden is None or controls.golden(task) is None):
        raise ValueError("reference control is missing for a sampled task")
    if grader_collects_from_task(task):
        return oracle_bearing, asyncio.run(task_machine_control_checks(task, controls, oracle_bearing=oracle_bearing))
    positive = (
        run_controls(task, controls=controls, machines=machines, judge_connection=judge) if oracle_bearing else None
    )
    negative = run_controls(
        task,
        controls=Controls(
            memory_mb=controls.memory_mb,
            negative=controls.negative,
            negative_reward=controls.negative_reward,
        ),
        machines=machines,
        judge_connection=judge,
    )
    return oracle_bearing, [*(positive.checks if positive is not None else []), *negative.checks]


def grader_collects_from_task(task: TaskSpec) -> bool:
    """Whether the grader's collect/artifact steps read the task machine's workspace.

    A collect grader's controls cannot run in a standalone grader machine: the
    runtime refuses them without the task machine that carries the workspace
    the collect commands grade.
    """
    grader = task.grader
    return isinstance(grader, ScriptGrader) and bool(grader.collect or grader.artifacts)


async def task_machine_control_checks(task: TaskSpec, controls: Controls, *, oracle_bearing: bool) -> list[CheckResult]:
    """Run the sampled controls for a collect/artifact grader through a Daytona task machine.

    The maintained acceptance-controls construction stages the task's own
    environment as the task machine; the oracle command and the grader's collect
    commands run on that machine and bridge to the verifier, exactly as a rollout
    grades. Fail closed: a machine that does not start raises
    ``TaskMachineUnavailable``. Machine and grading failures during a control
    report as that control's failing check, never as a pass. A task carrying the
    shared-source contract first runs the in-sandbox protection probe on the
    prepared machine: a failed probe refuses the task.
    """
    deadline = grader_deadline(task)
    checks: list[CheckResult] = []
    golden = controls.golden
    contract = task.integrity_contract
    if oracle_bearing:
        if golden is None:
            raise ValueError("reference control is missing for a sampled task")
        command = golden(task)
        async with daytona_task_machine(task) as handle:
            if isinstance(contract, SharedIntegrityContract):
                checks.append(await shared_source_protection_check(handle.machine, contract))
            try:
                await upload_resources(
                    handle.machine,
                    (*task.resources.all, *task.resources.worker, *task.resources.oracle),
                    ORACLE_TIMEOUT,
                    user=setup_user(handle.factory.backend),
                )
                attempt = await oracle_attempt_on_machine(
                    task, command, handle.machine, workspace=handle.grading_spec.workdir
                )
                grade = await grade_in_sandbox(
                    task,
                    attempt,
                    handle.factory,
                    handle.grading_spec,
                    timeout=deadline,
                    task_machine=handle.machine,
                    host_environment=control_host_environment(),
                )
            except OracleFailed as error:
                checks.append(CheckResult(check="golden", status=CheckStatus.FAIL, detail=str(error)))
            except (RuntimeError, OSError) as error:
                checks.append(CheckResult(check="golden", status=CheckStatus.INFRA_ERROR, detail=str(error)))
            else:
                checks.append(control_result(grade, "golden", 1.0))
    async with daytona_task_machine(task) as handle:
        if not oracle_bearing and isinstance(contract, SharedIntegrityContract):
            checks.append(await shared_source_protection_check(handle.machine, contract))
        try:
            grade = await grade_empty_in_sandbox(
                task,
                handle.factory,
                handle.grading_spec,
                timeout=deadline,
                task_machine=handle.machine,
                host_environment=control_host_environment(),
            )
        except (RuntimeError, OSError) as error:
            checks.append(CheckResult(check="empty", status=CheckStatus.INFRA_ERROR, detail=str(error)))
        else:
            checks.append(control_result(grade, "empty", 0.0))
    return checks


async def shared_source_protection_check(machine: Machine, contract: SharedIntegrityContract) -> CheckResult:
    """The shared-source contract's in-sandbox protection probe as a control check.

    Run as root on the prepared task machine (coordinator ruling 2026-11-28): the
    agent identity must fail to read and write the protected root, the grader
    identity and the root collect user must still read the pinned controller, and
    the test-path write mode is recorded as the check's observation (test-path
    tampering is detection-enforced at grading). A failed probe is a failing
    check, so the stage refuses with the probe's typed evidence.
    """
    result = await machine.run(Command(("bash", "-c", protection_probe_script(contract)), timeout=120.0))
    output = result.stdout.decode(errors="replace")
    if result.exit_code != 0 or PROTECTION_PROBE_MARKER not in output:
        return CheckResult(
            check=PROTECTION_CHECK_NAME,
            status=CheckStatus.FAIL,
            detail=f"probe exit {result.exit_code}: {output[-400:]}",
        )
    lines = output.strip().splitlines()
    observation = lines[-2] if len(lines) >= 2 else ""
    return CheckResult(
        check=PROTECTION_CHECK_NAME,
        status=CheckStatus.PASS,
        detail=f"image-enforced protection verified in-sandbox; {observation}",
    )


def backend_oracle_stage(job: StageJob) -> dict[str, ArtifactRef]:
    """Measure the whole population, then run the stage-g control split fail-closed.

    An oracle-bearing task requires the reference control beside the noop control; a
    no-oracle task proves its grader fails closed through the noop (empty-submission)
    control alone (ruling 2026-11-28) and is retained through static retention.
    """
    regional_worker(job.execution.policy.cluster, job.execution.artifact_root, job.output_root)
    parent = parent_receipt(
        job.execution, IngestStage.FINGERPRINT_OVERLAP, job.inputs.dependencies[IngestStage.FINGERPRINT_OVERLAP]
    )
    if parent.outputs["survey"] != job.inputs.artifacts["fingerprint-overlap/survey"]:
        raise ValueError("backend population differs from its fingerprint dependency")
    manifest = sealed_backend_manifest(job)
    root = prefix_join(job.output_root, f"attempts/{uuid4().hex}")
    with TemporaryDirectory(prefix="atlas-backend-") as temporary:
        scratch = Path(temporary)
        local_manifest = {**manifest, "inputs": []}
        inputs = read_ref(job.inputs.artifacts["fingerprint-overlap/survey"])["fingerprints"][
            job.execution.policy.source_id
        ]["inputs"]
        for entry in manifest["inputs"]:
            local_paths = []
            for index, uri in enumerate(entry["paths"]):
                target = scratch / f"specs-{index}.parquet"
                with StoragePath(uri).open("rb") as incoming, target.open("wb") as outgoing:
                    copyfileobj(incoming, outgoing)
                with target.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != inputs[uri]:
                        raise ValueError("backend survey shard differs from its sealed input")
                local_paths.append(str(target))
            local_manifest["inputs"].append({**entry, "paths": local_paths})
        survey = build_survey(local_manifest, production_checkers(), job.execution.source_revision)
    population = SourceTextPopulation.model_validate(read_ref(job.inputs.artifacts["dedup/population"]))
    rows = population_rows(population)
    mode = job.execution.policy.mode
    if mode is IngestMode.REQUALIFY:
        # The requalification's defect is scoped to the selected population: every row
        # the converter selected runs its controls (no seeded sample), minus the
        # source's ruled exclusions, which drop without replacement.
        count = len(rows)
        selected, ruled = apply_ruled_exclusions(job.execution.policy.source_id, rows, list(rows), replace=False)
    else:
        count, selected = seeded_sample(
            rows,
            size=CONTROL_SAMPLE,
            key=lambda row: canonical_sha256({"seed": CONTROL_SEED, "task": json.loads(row["task_spec"])["id"]}),
        )
        if count != population.task_count:
            raise ValueError("oracle sample input count differs from the declared population")
        selected, ruled = apply_ruled_exclusions(job.execution.policy.source_id, rows, selected)
    controls = load_converter(job.execution.policy.converter_module).controls
    if controls.golden is None and any(
        has_oracle_solution(TaskSpec.model_validate_json(row["task_spec"])) for row in rows
    ):
        raise ValueError("reference-solution controls are required before backend/oracle qualification")
    machines = campaign_machines(
        scheduling_timeout=REQUALIFY_SCHEDULING_TIMEOUT if mode is IngestMode.REQUALIFY else None
    )
    sampled = [TaskSpec.model_validate_json(row["task_spec"]) for row in selected]
    sampled, environment_builds = baked_sample(
        sampled,
        controller_url=get_job_info().controller_address,
        credential=RegistryCredential.from_json(require_secret(REGISTRY_CREDENTIAL_ENV)),
    )
    twins: dict[str, str] = {}
    if mode is IngestMode.REQUALIFY:
        twins = requalify_image_twins(job, sampled)
        sampled = substitute_image_twins(sampled, twins)
    judge = served_judge(sampled)
    outcomes: list[dict[str, Any]] = []
    refused = []
    for task in sampled:
        oracle_bearing, checks = sampled_task_controls(task, controls, machines, judge)
        dumped = [check.model_dump(mode="json") for check in checks]
        outcome = {"task_id": task.id, "oracle_solution": oracle_bearing, "checks": dumped}
        outcomes.append(outcome)
        if any(check.status is not CheckStatus.PASS for check in checks):
            refused.append(outcome)
    # Every sampled task runs in one pass: the full outcome report seals whether or not
    # admission proceeds, so one pass reports the whole defect rate (coordinator ruling
    # 2026-11-29). Admission still fails closed on any failing check.
    seal_manifest({"outcomes": outcomes}, prefix_join(root, "control-outcomes.json"))
    if refused:
        seal_manifest({"outcomes": refused}, prefix_join(root, "refused-controls.json"))
        raise ValueError("reference or noop grading control failed; source cannot be admitted")
    return {
        "manifest": seal_manifest(manifest, prefix_join(root, "manifest.json")),
        "survey": seal_manifest(survey.model_dump(mode="json"), prefix_join(root, "survey.json")),
        "environment-builds": seal_manifest(
            {"builds": environment_builds}, prefix_join(root, "environment-builds.json")
        ),
        **(
            {"image-twins": seal_manifest({"twins": twins}, prefix_join(root, "image-twins.json"))}
            if mode is IngestMode.REQUALIFY
            else {}
        ),
        "oracle": seal_manifest(
            {
                "population_count": count,
                "sample_count": len(selected),
                "seed": CONTROL_SEED,
                "ruled_exclusions": ruled,
                "outcomes": outcomes,
            },
            prefix_join(root, "oracle.json"),
        ),
    }
