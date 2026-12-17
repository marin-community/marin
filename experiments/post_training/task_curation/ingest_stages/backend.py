# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind production backend survey and positive/negative grader controls to sealed tasks."""

import asyncio
import hashlib
import importlib
import json
from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from functools import partial
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from uuid import uuid4

from daytona.common.errors import DaytonaError
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.secrets import get_secret, require_secret
from rolloutengine.machines import _Cleanup, _prepare_machine
from shellbox.backends.daytona.machine import MachineTerminated
from shellbox.backends.iris.machine import IrisMachineFactory
from shellbox.machine import Command, Machine, NetworkPolicy
from shellbox.survey import production_checkers
from taskcompendium.backend_requirements import RuntimeProfile
from taskcompendium.harbor.shared_source import PROTECTION_CHECK_NAME, PROTECTION_PROBE_MARKER, protection_probe_script
from taskcompendium.identity import canonical_sha256
from taskcompendium.integrity import SharedIntegrityContract
from taskcompendium.models import NoGrader, ScriptGrader, TaskSpec, grades_with_judge, judge_spec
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

from experiments.post_training.task_curation.acceptance_controls import (
    DEFAULT_CLEANUP_TIMEOUT,
    TaskMachineControls,
    TaskMachineUnavailable,
    control_runtime,
    daytona_task_machine,
    grader_deadline,
    grader_environment,
    setup_staging_resources,
)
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
    TOGETHER_MODEL_ROUTES,
)
from experiments.post_training.task_curation.ingest_stages import ruled_exclusions
from experiments.post_training.task_curation.ingest_stages.converter_binding import load_converter
from experiments.post_training.task_curation.ingest_stages.environment_build import (
    REGISTRY_CREDENTIAL_ENV,
    bake_environment,
    rewrite_baked,
)
from experiments.post_training.task_curation.ingest_stages.graph import StageJob, parent_receipt
from experiments.post_training.task_curation.ingest_stages.improve_carry import (
    ControlCarry,
    contract_rows,
    control_carry,
)
from experiments.post_training.task_curation.ingest_stages.improve_diff import (
    release_rows,
    served_rows,
)
from experiments.post_training.task_curation.ingest_stages.ingest_config import (
    ImprovementChange,
    IngestMode,
    IngestStage,
)
from experiments.post_training.task_curation.ingest_stages.placement import regional_worker
from experiments.post_training.task_curation.ingest_stages.receipts import verify_evidence
from experiments.post_training.task_curation.ingest_stages.upstream import StagedUpstream
from experiments.post_training.task_curation.lexical_artifacts import SourceTextPopulation
from experiments.post_training.task_curation.pipeline import CampaignMachines
from experiments.post_training.task_curation.published_census import population_rows
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.remediation_publish import ruled_locators, ruled_row_locator

CONTROL_SAMPLE = 12
CONTROL_SEED = 0
IMAGE_BACKEND_JOB_TTL = 1800
"""The driver's sandbox-job TTL for Iris image controls."""


def campaign_machines() -> CampaignMachines:
    """Sampled-control machines, including the sanctioned in-region image backend.

    Image-declared graders run their controls in gVisor sandbox jobs created through the
    enclosing Iris job's controller, the maintained driver's in-region image route. Outside an
    Iris job there is no controller, and image controls keep their maintained refusal.
    """
    job = get_job_info()
    factory = (
        IrisMachineFactory(controller_url=job.controller_address, job_ttl=IMAGE_BACKEND_JOB_TTL, secret_env=None)
        if job is not None and job.controller_address is not None
        else None
    )
    return CampaignMachines(image_factory=factory)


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
    A spec that pins its own judge name resolves through the maintained provider-name mapping
    when the route serves that judge under another identity (coordinator ruling 2026-11-30:
    serve the declared judge — ``glm-5.3`` is Together's ``zai-org/GLM-5.3``); a pinned name
    the route cannot serve fails closed here instead of surfacing as a provider 404.
    The credential rides from the host through the worker's forwarded secrets; a missing key is
    a tooling bug, never a reason to grade without a judge — graders fail closed.
    """
    if not any(grades_with_judge(task.grader) for task in tasks):
        return None
    key = get_secret(TOGETHER_API_KEY_ENV)
    if not key:
        raise ValueError(f"missing {TOGETHER_API_KEY_ENV}: source secrets.env before a judge-graded repair")
    served = {str(judge_spec(task.grader).model) for task in tasks if grades_with_judge(task.grader)}
    served_names = {*TOGETHER_MODEL_ROUTES.keys(), *TOGETHER_MODEL_ROUTES.values(), SUBSTITUTE_JUDGE_MODEL}
    unmapped = {name for name in served if name and name not in served_names}
    if unmapped:
        raise ValueError(
            f"no served route for the pinned judge models {sorted(unmapped)}: extend the provider-name mapping "
            "or re-declare the source's judge"
        )
    return JudgeConnection(
        TOGETHER_BASE_URL,
        key,
        default_model=SUBSTITUTE_JUDGE_MODEL,
        model_routes=TOGETHER_MODEL_ROUTES,
    )


def control_host_environment() -> dict[str, str]:
    """The grading environment the task-declared judge env resolves against.

    The source-judge-substitution ruling (2026-11-23): a source judge we cannot
    serve is replaced by the served Together GLM-5.3-Flash route. The
    nemotron-gym agentic graders read their endpoint, key and model from the
    environment (OPENAI_API_KEY / OPENAI_BASE_URL / JUDGE_MODEL through
    REWARDKIT_JUDGE), so the routing supplies the Together values under the
    declared names — the grader payloads, rubric and contract stay untouched.
    The declared vars resolve from the forwarded secret bundle (the Together
    grant); a bundle without the grant fails closed at resolution.
    """
    routing = {
        "OPENAI_BASE_URL": TOGETHER_BASE_URL,
        "JUDGE_MODEL": SUBSTITUTE_JUDGE_MODEL,
    }
    together = get_secret(TOGETHER_API_KEY_ENV)
    if together:
        routing["OPENAI_API_KEY"] = together
    return routing


def baked_sample(
    sampled: list[TaskSpec], *, controller_url: str, credential: RegistryCredential
) -> tuple[list[TaskSpec], list[dict]]:
    """Build each sampled task's declared environments into digest-pinned images.

    The declared setup is baked in-region through the maintained Iris image builder
    (the census image machinery's route); the controls then run offline on the built
    images. Identical declared environments build once and share their image. The
    receipt records every environment's identity digest and pushed reference, and the
    bases a build could not pull without credentials — mirrored first through the
    trusted pre-fetch, the same digest at the credential-free in-cluster registry.
    """
    built: dict[str, str] = {}
    receipt: list[dict] = []
    tasks: dict[str, TaskSpec] = {}
    pull_config = get_secret("GHCR_READ_PULL_DOCKER_CONFIG")
    probed: dict[str, bool] = {}
    for task in sampled:
        for grader in (False, True):
            # A native-package task's verifier (NoGrader) rides the actor package's
            # own trial: there is no grader machine to bake.
            if grader and isinstance(task.grader, NoGrader):
                continue
            environment = task.grader.environment if grader else task.environment_requirements
            # A docker_build-declared environment bakes even without setup: the
            # production rollout's verifier machine takes no declared context, so
            # the environment must resolve to a digest-pinned image regardless.
            if environment is None or (not environment.setup_commands and environment.docker_build is None):
                continue
            identity = canonical_sha256(environment.model_dump(mode="json"))
            if identity in built:
                task = rewrite_baked(task, grader=grader, reference=built[identity])
            else:
                task, entry = bake_environment(
                    task,
                    grader=grader,
                    controller_url=controller_url,
                    credential=credential,
                    pull_config=pull_config,
                    probed=probed,
                )
                built[identity] = entry["image"]
                receipt.append({"task_id": task.id, **entry})
        tasks[task.id] = task
    return [tasks[task.id] for task in sampled], receipt


def apply_ruled_exclusions(source_id: str, rows: list[dict], selected: list[dict]) -> tuple[list[dict], list[dict]]:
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
    if isinstance(task.grader, NoGrader) and native_package_verifier(task):
        # A native-package task's verifier is its own tests/test.sh executed inside
        # the trial: the controls run that script inside the baked actor machine —
        # golden passes it, noop fails it — instead of a judge-reachable grader.
        return oracle_bearing, asyncio.run(native_package_control_checks(task, oracle_bearing=oracle_bearing))
    if grader_collects_from_task(task):
        return oracle_bearing, asyncio.run(
            task_machine_control_checks(task, controls, oracle_bearing=oracle_bearing, machines=machines)
        )
    golden_available = controls.golden is not None and controls.golden(task) is not None
    positive = (
        run_controls(task, controls=controls, machines=machines, judge_connection=judge)
        if oracle_bearing or golden_available
        else None
    )
    negative = run_controls(
        task,
        controls=Controls(
            memory_mb=controls.memory_mb,
            negative=controls.negative,
            negative_reward=controls.negative_reward,
            negative_ceiling=controls.negative_ceiling,
        ),
        machines=machines,
        judge_connection=judge,
    )
    return oracle_bearing, [*(positive.checks if positive is not None else []), *negative.checks]


def native_package_verifier(task: TaskSpec) -> bool:
    """Whether a NoGrader task's contract is the native package's own test.sh."""
    return isinstance(task.grader, NoGrader) and any(
        str(resource.path) == "tests/test.sh" for resource in task.resources.verifier
    )


async def native_package_control_checks(task: TaskSpec, *, oracle_bearing: bool) -> list[CheckResult]:
    """The sampled controls for a native-package (NoGrader) task, through the task machine.

    The package's own ``tests/test.sh`` — run by the trial inside the baked actor
    machine — is the control instrument, exactly as a rollout grades. Golden and
    noop run in SEPARATE fresh machine instances so neither ``/app/solution.py``
    nor ``/logs/verifier/reward.txt`` leaks across arms. The golden arm stages +
    runs the row's real ``solution/solve.sh`` (whose payload writes the
    solution); the noop arm leaves the actor workdir untouched. Fail closed: a
    missing, empty, or unparseable ``reward.txt`` is a failing check on both
    arms, never a pass; a machine that ends before its controls run reports as
    that arm's infrastructure outcome (a retryable diagnostic).
    """
    deadline = grader_deadline(task)
    checks: list[CheckResult] = []
    for arm, expected in (("golden", 1.0), ("noop", 0.0)):
        try:
            async with daytona_task_machine(task) as handle:
                user = setup_user(handle.factory.backend)
                await upload_resources(handle.machine, task.resources.verifier, deadline, user=user)
                if arm == "golden" and oracle_bearing:
                    # Only the golden arm sees the oracle: staging it on the noop
                    # machine would leak the answer into the arm that must fail.
                    await upload_resources(handle.machine, task.resources.oracle, deadline, user=user)
                script = "mkdir -p /logs/verifier\n"
                if arm == "golden" and oracle_bearing:
                    script += "bash /solution/solve.sh\n"
                script += "bash /tests/test.sh\ncat /logs/verifier/reward.txt"
                result = await handle.machine.run(Command(("bash", "-c", script), timeout=deadline))
                checks.append(_reward_check(arm, result, expected))
        except (MachineTerminated, DaytonaError) as error:
            checks.append(CheckResult(check=arm, status=CheckStatus.INFRA_ERROR, detail=str(error)[:400]))
    return checks


def _reward_check(arm: str, result, expected: float) -> CheckResult:
    """Map one arm's machine run to its check: the reward file decides, fail closed."""
    if result.exit_code not in (0, 1):
        return CheckResult(
            check=arm,
            status=CheckStatus.FAIL,
            detail=f"{arm}: test.sh exited {result.exit_code}: {result.stdout[-200:]!r} {result.stderr[-200:]!r}",
        )
    text = result.stdout.decode(errors="replace").strip().splitlines()
    payload = text[-1].strip() if text else ""
    try:
        reward = float(payload)
    except ValueError:
        return CheckResult(
            check=arm,
            status=CheckStatus.FAIL,
            detail=f"{arm}: the verifier reward file is missing or unparseable ({payload!r})",
        )
    if reward == expected:
        return CheckResult(check=arm, status=CheckStatus.PASS, detail=f"{arm}: reward {reward} == expected")
    return CheckResult(check=arm, status=CheckStatus.FAIL, detail=f"{arm}: reward {reward} != expected {expected}")


def grader_collects_from_task(task: TaskSpec) -> bool:
    """Whether the grader's collect/artifact steps read the task machine's workspace.

    A collect grader's controls cannot run in a standalone grader machine: the
    runtime refuses them without the task machine that carries the workspace
    the collect commands grade.
    """
    grader = task.grader
    return isinstance(grader, ScriptGrader) and bool(grader.collect or grader.artifacts)


@asynccontextmanager
async def package_task_machine(
    task: TaskSpec, *, machines: CampaignMachines, memory_mb: int
) -> AsyncIterator[TaskMachineControls]:
    """Prepare the declared package-backed actor and preserve the grader's own backend."""
    actor = task.environment_requirements
    actor_factory, actor_spec = machines.machine(actor, memory_mb)
    runtime = control_runtime(task, allow_network=False).model_copy(
        update={"backend": actor_factory.backend.value, "cpus": actor_spec.cpus, "memory_mb": memory_mb}
    )
    grading = grader_environment(task)
    assert grading is not None
    grading_factory, grading_spec = machines.machine(grading, memory_mb)
    async with AsyncExitStack() as owned:
        machine = await _prepare_machine(
            actor,
            runtime,
            setup_staging_resources(task),
            {runtime.backend: actor_factory},
            _Cleanup(DEFAULT_CLEANUP_TIMEOUT),
            owned,
        )
        if machine is None:
            raise TaskMachineUnavailable("the package-backed task machine did not start")
        yield TaskMachineControls(machine, grading_factory, grading_spec)


async def task_machine_control_checks(
    task: TaskSpec, controls: Controls, *, oracle_bearing: bool, machines: CampaignMachines | None = None
) -> list[CheckResult]:
    """Run the sampled controls for a grader that collects from the actor workspace.

    The maintained acceptance-controls construction stages the task's own
    environment as the task machine; the oracle command and the grader's collect
    commands run on that machine and bridge to the verifier, exactly as a rollout
    grades. Fail closed: a machine that does not start raises
    ``TaskMachineUnavailable``. Machine and grading failures during a control
    report as that control's failing check, never as a pass. A task carrying the
    shared-source contract first runs the in-sandbox protection probe on the
    prepared machine: a failed probe refuses the task. A machine that ends before
    its controls run — terminated, stopped, or failed by the provider — reports as
    the control's infrastructure outcome (a retryable diagnostic), never as the
    raw provider error.
    """
    deadline = grader_deadline(task)
    checks: list[CheckResult] = []
    golden = controls.golden
    contract = task.integrity_contract
    actor = task.environment_requirements
    task_machine = daytona_task_machine
    if actor.docker_image is None and actor.docker_build is None:
        task_machine = partial(
            package_task_machine, machines=machines or CampaignMachines(), memory_mb=controls.memory_mb
        )
    if oracle_bearing:
        if golden is None:
            raise ValueError("reference control is missing for a sampled task")
        command = golden(task)
        try:
            async with task_machine(task) as handle:
                if isinstance(contract, SharedIntegrityContract):
                    checks.append(await shared_source_protection_check(handle.machine, contract))
                try:
                    await upload_resources(
                        handle.machine,
                        (*task.resources.all, *task.resources.worker, *task.resources.oracle),
                        ORACLE_TIMEOUT,
                        user=setup_user(handle.factory.backend),
                    )
                    # The oracle is the actor's solution: its cwd is the task
                    # machine's own resolved actor workdir (the declared
                    # working directory or the image WORKDIR), never the
                    # grading spec's. The machine's build creates that
                    # directory — its provider start directory — so no
                    # initialization is needed, and a grader cwd of "/" or of
                    # an absent grading workspace cannot break the oracle
                    # (row 455's file-relative oc calls, 2026-12-01; the
                    # d09.urban_plan_evaluation/11 fork/exec refusal).
                    attempt = await oracle_attempt_on_machine(
                        task, command, handle.machine, workspace=handle.machine.spec.workdir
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
        except (MachineTerminated, DaytonaError) as error:
            checks.append(CheckResult(check="golden", status=CheckStatus.INFRA_ERROR, detail=str(error)[:400]))
            return checks
    try:
        async with task_machine(task) as handle:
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
    except (MachineTerminated, DaytonaError) as error:
        checks.append(CheckResult(check="empty", status=CheckStatus.INFRA_ERROR, detail=str(error)[:400]))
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


def staged_release_rows(job: StageJob) -> dict[str, dict]:
    """The candidate pin's staged release rows, keyed by stable TaskSpec identity."""
    policy = job.execution.policy
    staged_ref = job.inputs.artifacts.get("stage-upstream/staged")
    if staged_ref is None:
        raise ValueError("the improve stage requires the staged candidate release (stage-upstream/staged)")
    staged = StagedUpstream.model_validate(read_ref(staged_ref))
    release_ref = staged.files.get(policy.upstream.path)
    if release_ref is None:
        raise ValueError(f"the improve stage requires the staged candidate release file {policy.upstream.path}")
    return release_rows(release_ref.uri)


def improve_claimed_rows(job: StageJob, rows: dict[str, dict] | None = None) -> list[tuple[TaskSpec, ImprovementChange]]:
    """The claimed rows' TaskSpecs at the candidate pin's staged bytes, fail closed.

    The claimed rows come from the converter module's ``IMPROVE_ROW_CLAIMS`` keyed by the
    stable TaskSpec identity — the same identity the improve diff partitions on — and the
    candidate pin's bytes are the staged release documents. A claimed id the staged release
    lacks refuses.
    """
    policy = job.execution.policy
    claims = getattr(importlib.import_module(policy.converter_module), "IMPROVE_ROW_CLAIMS", None)
    if not isinstance(claims, Mapping):
        raise ValueError("the improve backend requires the converter's IMPROVE_ROW_CLAIMS")
    rows = staged_release_rows(job) if rows is None else rows
    claimed: list[tuple[TaskSpec, ImprovementChange]] = []
    for change_value, identities in claims.items():
        change = ImprovementChange(change_value)
        for identity in identities:
            document = rows.get(identity)
            if document is None:
                raise ValueError(
                    f"the improve backend's claimed row {identity} is absent from the staged candidate release"
                )
            claimed.append((TaskSpec.model_validate(document), change))
    return claimed


def control_pass(
    sampled: list[TaskSpec],
    controls: Controls,
    machines: CampaignMachines,
    judge: JudgeConnection | None,
    root: str,
    refusal: str,
) -> list[dict]:
    """Run every sampled task's controls in one pass and seal the full outcome report.

    One pass reports the whole defect rate whether or not admission proceeds (coordinator
    ruling 2026-11-29); the caller's refusal message fails the stage closed on any failing
    check.
    """
    outcomes: list[dict] = []
    refused: list[dict] = []
    for task in sampled:
        oracle_bearing, checks = sampled_task_controls(task, controls, machines, judge)
        dumped = [check.model_dump(mode="json") for check in checks]
        outcome = {"task_id": task.id, "oracle_solution": oracle_bearing, "checks": dumped}
        outcomes.append(outcome)
        if any(check.status is not CheckStatus.PASS for check in checks):
            refused.append(outcome)
    seal_manifest({"outcomes": outcomes}, prefix_join(root, "control-outcomes.json"))
    if refused:
        seal_manifest({"outcomes": refused}, prefix_join(root, "refused-controls.json"))
        # A refused row's passing checks (its noop control beside a failed golden) are not
        # defects; only the failing checks decide the typed retry (the 2026-12-01
        # forge-main rerun: one golden infra error beside its passing noop arm).
        failing = [
            check for outcome in refused for check in outcome["checks"] if check["status"] != CheckStatus.PASS.value
        ]
        infra_only = all(check["status"] == CheckStatus.INFRA_ERROR.value for check in failing)
        if infra_only:
            raise ValueError(
                "CONTROL_INFRASTRUCTURE_FAILED: the controls' machines ended before their "
                "controls ran (a provider infrastructure outcome — a retryable diagnostic, "
                "never an admission defect); retry the execution"
            )
        raise ValueError(refusal)
    return outcomes


def improve_control_carry(job: StageJob, rows: dict[str, dict]) -> ControlCarry | None:
    """The unchanged rows' per-row control carry, when the parent staged its receipts.

    The parent's control receipts stage as ``initial_artifacts['served-controls']`` (the
    parent oracle document's outcome shape); the parent rows resolve through the
    served-release artifact and the current rows key by contract identity over the staged
    candidate bytes. An execution whose parent staged no per-row control receipts carries
    none.
    """
    controls_ref = job.execution.initial_artifacts.get("served-controls")
    if controls_ref is None:
        return None
    verify_evidence([controls_ref])
    parent_outcomes = read_ref(controls_ref).get("outcomes") or []
    served_ref = job.execution.initial_artifacts.get("served-release")
    if served_ref is None:
        raise ValueError(
            "the improve execution requires the served release staged as initial_artifacts['served-release']"
        )
    verify_evidence([served_ref])
    parent_rows = served_rows(served_ref).by_identity
    return control_carry(parent_outcomes, parent_rows, contract_rows(rows))


def improve_backend_oracle(job: StageJob) -> dict[str, ArtifactRef]:
    """The improve BACKEND_ORACLE branch: full oracle+NoP pairs on every claimed row.

    The claimed rows run the complete control scope at the candidate pin's bytes — no
    seeded sample (DESIGN section 2.6); a claimed row whose pinned environment still
    declares setup commands bakes through the maintained builder route. The unchanged
    rows' admission-time controls carry by per-row contract identity (the per-row carry);
    a failing claimed-row control is Lane A: the execution stops without landing.
    """
    parent_receipt(
        job.execution, IngestStage.FINGERPRINT_OVERLAP, job.inputs.dependencies[IngestStage.FINGERPRINT_OVERLAP]
    )
    rows = staged_release_rows(job)
    claimed = improve_claimed_rows(job, rows)
    controls = load_converter(job.execution.policy.converter_module).controls
    machines = campaign_machines()
    sampled = [task for task, _ in claimed]
    sampled, environment_builds = baked_sample(
        sampled,
        controller_url=get_job_info().controller_address,
        credential=RegistryCredential.from_json(require_secret(REGISTRY_CREDENTIAL_ENV)),
    )
    judge = served_judge(sampled)
    root = prefix_join(job.output_root, f"attempts/{uuid4().hex}")
    outcomes = control_pass(
        sampled,
        controls,
        machines,
        judge,
        root,
        "CONTROL_FAILED_ON_CLAIMED_ROW: a claimed row's oracle or NoP control failed; "
        "the execution stops without landing (Lane A)",
    )
    carry = improve_control_carry(job, rows)
    outputs = {
        "environment-builds": seal_manifest(
            {"builds": environment_builds}, prefix_join(root, "environment-builds.json")
        ),
        "oracle": seal_manifest(
            {"scope": "claimed-rows", "claimed_count": len(sampled), "outcomes": outcomes},
            prefix_join(root, "oracle.json"),
        ),
    }
    if carry is not None:
        outputs["control-carry"] = seal_manifest(carry.model_dump(mode="json"), prefix_join(root, "control-carry.json"))
    return outputs


def backend_oracle_stage(job: StageJob) -> dict[str, ArtifactRef]:
    """Measure the whole population, then run the stage-g control split fail-closed.

    An oracle-bearing task requires the reference control beside the noop control; a
    no-oracle task proves its grader fails closed through the noop (empty-submission)
    control alone (ruling 2026-11-28) and is retained through static retention. An improve
    execution runs the claimed-row branch instead: full control pairs on every claimed row
    at the candidate pin's bytes.
    """
    regional_worker(job.execution.policy.cluster, job.execution.artifact_root, job.output_root)
    if job.execution.policy.mode is IngestMode.IMPROVE:
        return improve_backend_oracle(job)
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
    machines = campaign_machines()
    sampled = [TaskSpec.model_validate_json(row["task_spec"]) for row in selected]
    sampled, environment_builds = baked_sample(
        sampled,
        controller_url=get_job_info().controller_address,
        credential=RegistryCredential.from_json(require_secret(REGISTRY_CREDENTIAL_ENV)),
    )
    judge = served_judge(sampled)
    outcomes = control_pass(
        sampled,
        controls,
        machines,
        judge,
        root,
        "reference or noop grading control failed; source cannot be admitted",
    )
    return {
        "manifest": seal_manifest(manifest, prefix_join(root, "manifest.json")),
        "survey": seal_manifest(survey.model_dump(mode="json"), prefix_join(root, "survey.json")),
        "environment-builds": seal_manifest(
            {"builds": environment_builds}, prefix_join(root, "environment-builds.json")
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
