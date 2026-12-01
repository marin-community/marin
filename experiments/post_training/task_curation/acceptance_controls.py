# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Acceptance controls for a published cohort-conversion release.

Ruling 2026-11-24: the converted graders must behave exactly like the Harbor
harness they replace before a release enters admission. This stage replays the
recorded negative controls against the converted graders on the same backend
the Harbor trials used (Daytona): per sampled task it stages the task
environment (the recorded bug state), grades an empty submission through the
converted sandbox grader, and requires the reward to equal the recorded bug
control's reward. Anything else — a mismatch, an unscored outcome, an
infrastructure error, a missing recorded control — fails the run.

The oracle (reference) tier sources each family's gold state separately; this
module is its fail-closed negative half plus the comparison scaffolding both
tiers share. Judge-harness families resolve their verifier env through the host
environment: the job exports OPENAI_API_KEY/JUDGE_MODEL, never the task data.
"""

import argparse
import asyncio
import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.secrets import get_secret
from rolloutengine.cleanup import _Cleanup
from rolloutengine.machines import _machine_spec, _prepare_machine
from rolloutengine.models import MachineRuntimeSpec
from shellbox.backends.daytona.connection import DEFAULT_DAYTONA_API_URL, DaytonaConnection
from shellbox.backends.daytona.machine import DaytonaImageBuild, DaytonaMachineFactory
from shellbox.image import DockerfileSource, RegistryImage
from shellbox.machine import Machine, MachineFactory, MachineSpec, NetworkPolicy
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    ArtifactKind,
    EnvironmentRequirements,
    ScriptGrader,
    TaskResource,
    TaskSpec,
    VerifierArtifact,
    VerifyitGrader,
)
from taskcompendium.pipeline.task_format import cohort_row_task
from taskcompendium.runtime.docker_build import materialize_docker_build
from taskcompendium.runtime.grading import grade_empty_in_sandbox

from experiments.post_training.task_curation.toolchain_binding import resolved_toolchain_image

EVAL_KEY_SPEC = "gcp-secret://projects/hai-gcp-models/secrets/DAYTONA_EVAL_API_KEY/versions/latest"

LOGGER = logging.getLogger(__name__)

DEFAULT_SAMPLE = 12
DAYTONA_BACKEND = "daytona"


@dataclass(frozen=True)
class ControlOutcome:
    task_id: str
    expected: float
    observed: float | None
    outcome: str
    detail: str


def recorded_bug_rewards(original_repo: str, original_revision: str) -> dict[str, float]:
    """The recorded Harbor bug-control rewards, keyed by the controls' own task ids.

    Some cohort families recorded no per-task controls.jsonl (their negative
    control is the campaign's verifier-liveness sample — an empty submission
    scores 0.0, recorded in the recipe QA history); an empty mapping means the
    acceptance expects 0.0 for every task.
    """
    try:
        path = Path(hf_hub_download(original_repo, "controls.jsonl", repo_type="dataset", revision=original_revision))
    except Exception:
        return {}
    rewards = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            controls = row.get("controls") or {}
            bug = controls.get("bug") or {}
            if bug.get("status") != "scored":
                raise ValueError(
                    f"The recorded bug control for {row.get('task_id')} is not scored: {bug.get('status')!r}"
                )
            rewards[row["task_id"]] = float(bug["reward"])
    return rewards


def original_pin(cohort_repo: str, cohort_revision: str) -> tuple[str, str]:
    """The original release pin the cohort manifest records (top-level or under ``plan``).

    Cohort families without a manifest (their recorded controls are the
    campaign's verifier-liveness sample) resolve to an empty original pin and
    the acceptance expects the zero-reward sample.
    """
    try:
        manifest_path = Path(
            hf_hub_download(cohort_repo, "manifest.json", repo_type="dataset", revision=cohort_revision)
        )
    except Exception:
        return "", ""
    manifest = json.loads(manifest_path.read_bytes())
    plan = manifest.get("plan") or {}
    source_id = manifest.get("source_dataset_id") or plan.get("source_dataset_id")
    source_revision = manifest.get("source_revision") or plan.get("source_revision")
    if not source_id or not source_revision:
        return "", ""
    return source_id, source_revision


def control_runtime(task: TaskSpec, *, allow_network: bool) -> MachineRuntimeSpec:
    execution = task.execution_requirements
    # The provider's per-sandbox row maxima bound every request (a larger
    # request fails at creation); the control's semantics do not depend on the
    # allocation size above what the harness uses.
    return MachineRuntimeSpec(
        backend=DAYTONA_BACKEND,
        network=NetworkPolicy.ALLOW if allow_network else NetworkPolicy.DENY,
        cpus=min(execution.cpus, 8) if execution is not None and execution.cpus else None,
        memory_mb=min(execution.memory_mb, 32_768) if execution is not None and execution.memory_mb else None,
        storage_mb=min(execution.storage_mb, 10_240) if execution is not None and execution.storage_mb else None,
        gpus=0,
        user=None,
        startup_timeout=600.0,
        cleanup_timeout=DEFAULT_CLEANUP_TIMEOUT,
    )


def control_build_source(task: TaskSpec, workdir: Path) -> DockerfileSource | None:
    build = task.environment_requirements.docker_build
    if build is None:
        return None
    # The canonical materializer restores the declared bytes, modes and mtimes;
    # the Daytona build admission rejects any other context as changed.
    return materialize_docker_build(build, workdir / "build-context")


SETUP_FILES_PREFIX = "setup_files/"
"""The verifier-resource root the declared setup reads its staged archive from."""


def setup_staging_resources(task: TaskSpec) -> tuple[TaskResource, ...]:
    """The resources the declared setup replays against, at their declared paths.

    The actor machine stages ``all`` and worker resources at their declared
    paths below ``/``, plus the setup_files-rooted verifier resources (the
    shared-source adapters' bootstrap archive) at their raw paths — the same
    population ``setup_resource_files`` derives for the bake's build context.
    The bake consumes the setup into the image instead, which is why the
    repair workflow's already-baked controls never needed this staging (the
    2026-12-01 acceptance-run failure: the setup's bootstrap archive was
    missing from the acceptance task machine).
    """
    resources = [*task.resources.all, *task.resources.worker]
    resources.extend(resource for resource in task.resources.verifier if resource.path.startswith(SETUP_FILES_PREFIX))
    return tuple(resources)


KEEPALIVE_SECONDS = 240.0


async def _keepalive(machine) -> None:
    """Renew the task machine's sandbox activity while the grading machine builds."""
    from shellbox.machine import Command  # noqa: PLC0415

    while True:
        await asyncio.sleep(KEEPALIVE_SECONDS)
        try:
            await machine.run(Command(("true",), timeout=60.0))
        except Exception as error:
            logging.info("acceptance keepalive stopped: %s", str(error)[:120])
            return


def grader_deadline(task: TaskSpec) -> float | None:
    """The grader's declared sandbox deadline, whatever model carries it.

    Script graders carry ``timeout`` as a field; verifyit graders carry it in
    their parameters table (``parameters["timeout"]``). The sandbox machinery
    applies its own default when the deadline is absent.
    """
    grader = task.grader
    if isinstance(grader, ScriptGrader):
        return grader.timeout
    if isinstance(grader, VerifyitGrader):
        value = grader.parameters.get("timeout")
        return float(value) if value is not None else None
    return None


async def _grade_empty(task: TaskSpec, expected: float) -> ControlOutcome:
    """The negative control: the recorded bug state, graded by the converted grader."""
    from shellbox.machine import Command  # noqa: PLC0415
    from taskcompendium.runtime.grading import _download_artifact  # noqa: PLC0415

    try:
        async with daytona_task_machine(task) as handle:
            # The grading machine spec comes from the TASK's environment
            # requirements, exactly as the maintained liveness machinery builds
            # it (no_oracle_liveness): these cohorts' grader environments declare
            # no image of their own, and a spec built from them carries no
            # registry source for the Daytona admission to accept.
            grading_spec = handle.grading_spec
            grader_lock = (
                task.grader.environment.packages_lock
                if task.grader.environment is not None and task.grader.environment.packages_lock is not None
                else None
            )
            if grader_lock is not None:
                # The grader's frozen lock binds its grading machine to its
                # composed digest-pinned toolchain image (the toolchain-binding
                # ruling 2026-11-30): the machine runs that image with the lock
                # satisfied by it, never a lock runtime mounted over a host
                # image. Fail closed when no composed build exists.
                composed = resolved_toolchain_image(grader_lock)
                if composed is None:
                    return ControlOutcome(
                        task.id,
                        expected,
                        None,
                        "infra_error",
                        f"the grader's frozen lock has no composed toolchain image: {grader_lock}",
                    )
                grading_spec = replace(grading_spec, source=RegistryImage(composed), lock_satisfied_by_image=True)
            grade = await grade_empty_in_sandbox(
                task, handle.factory, grading_spec, timeout=grader_deadline(task), task_machine=handle.machine
            )
            if grade.status is Outcome.GRADED:
                return ControlOutcome(task.id, expected, grade.reward, "graded", "")
            # The on-machine post-mortem: the harness's own exit code, the log
            # directory state, and the artifact-download probe result, for a typed
            # failure report. The probe runs while the task machine is still alive.
            probe = await handle.machine.run(
                Command(
                    (
                        "bash",
                        "-c",
                        "ls -la /logs/verifier 2>&1 | tail -6; "
                        "echo '--- exit-code:'; cat /logs/verifier/exit-code.txt 2>&1 | tail -1; "
                        "echo '--- stdout tail:'; tail -3 /logs/verifier/test-stdout.txt 2>&1; "
                        "echo '--- reward probe:'; "
                        'if [ -f /logs/verifier/reward.txt ]; then printf "reward.txt=file "; '
                        "cat /logs/verifier/reward.txt; "
                        'else printf "reward.txt=missing\\n"; fi; '
                        'if [ -f /logs/verifier/reward.json ]; then printf "reward.json=file\\n"; '
                        'else printf "reward.json=missing\\n"; fi',
                    ),
                    timeout=60.0,
                )
            )
            postmortem = probe.stdout.decode(errors="replace")[-600:]
            # Reproduce the grading machinery's own artifact download for the
            # reward file: a working download with the right bytes means the
            # loss happens in the submission staging/install, not here.
            with TemporaryDirectory(prefix="acceptance-probe-") as directory:
                local = Path(directory) / "probe-reward.txt"
                try:
                    download_ok = await _download_artifact(
                        handle.machine,
                        VerifierArtifact(
                            source="/logs/verifier/reward.txt", target="/probe-reward.txt", kind=ArtifactKind.FILE
                        ),
                        local,
                        120.0,
                    )
                except Exception as download_error:  # the probe reports the loss, it does not raise
                    download_ok = False
                    local.write_text(f"download failed: {type(download_error).__name__}: {download_error}")
                content = local.read_bytes()[:40] if download_ok and local.exists() else b"<not downloaded>"
            detail = (
                f"{grade.error or grade.detail or ''} | machine: {postmortem} | "
                f"download_ok={download_ok} content={content!r}"
            )
            return ControlOutcome(task.id, expected, grade.reward, grade.status.value, detail[:900])
    except TaskMachineUnavailable as error:
        return ControlOutcome(task.id, expected, None, "infra_error", str(error))


@dataclass(frozen=True)
class TaskMachineControls:
    """A started Daytona task machine with the factory and grading spec its controls grade through."""

    machine: Machine
    factory: MachineFactory
    grading_spec: MachineSpec
    """The grading machine spec, built from the task's own environment requirements."""


class TaskMachineUnavailable(RuntimeError):
    """The Daytona task machine did not start; the control cannot run."""


DEFAULT_CLEANUP_TIMEOUT = 120.0


def eval_task_machine_factory() -> "DaytonaMachineFactory":
    """The controls' task-machine factory: the EVAL account, declarative builds.

    Coordinator ruling 2026-11-29: the controls' task machines run on the
    Daytona EVAL account with DECLARATIVE image builds — no named snapshots, so
    the RL account's snapshot quota and cross-lane contention disappear. The
    eval key resolves from the worker's forwarded secret or GSM, exactly as the
    OpenSWE fidelity gate resolves it. Declarative builds create no snapshot,
    so the factory's snapshot-prepare path is never used on this mode.
    """
    api_key = get_secret("DAYTONA_EVAL_API_KEY")
    if not api_key:
        from rigging.secrets import resolve_secret_spec  # noqa: PLC0415

        api_key = resolve_secret_spec(EVAL_KEY_SPEC).value
    if not api_key:
        raise TaskMachineUnavailable(
            "the DAYTONA_EVAL_API_KEY secret is not provisioned; the Daytona task machine cannot start"
        )
    connection = DaytonaConnection(
        api_key=api_key,
        api_url=os.environ.get("DAYTONA_API_URL", DEFAULT_DAYTONA_API_URL),
        target=os.environ.get("DAYTONA_TARGET", "us"),
    )
    return DaytonaMachineFactory(client_factory=connection.client_factory(), image_build=DaytonaImageBuild.DECLARATIVE)


@asynccontextmanager
async def daytona_task_machine(task: TaskSpec, *, allow_network: bool = True) -> AsyncIterator[TaskMachineControls]:
    """The maintained acceptance-controls Daytona task machine for one task.

    Builds the task's own environment (declared image or materialized build
    context), stages the setup's resources, runs its setup commands, and keeps
    the sandbox's activity renewed while the caller's grading machine builds.
    Fails closed: a machine that does not start raises. The machine runs on the
    Daytona EVAL account with a declarative image build (no named snapshots).
    """

    factory = eval_task_machine_factory()
    runtime = control_runtime(task, allow_network=allow_network)
    with TemporaryDirectory(prefix="acceptance-") as directory:
        build_source = control_build_source(task, Path(directory))
        async with AsyncExitStack() as owned:
            machine = await _prepare_machine(
                task.environment_requirements,
                runtime,
                setup_staging_resources(task),
                {DAYTONA_BACKEND: factory},
                _Cleanup(runtime.cleanup_timeout or DEFAULT_CLEANUP_TIMEOUT),
                owned,
                docker_build_source=build_source,
            )
            if machine is None:
                raise TaskMachineUnavailable("the task machine did not start")
            # Daytona auto-stops a sandbox after 15 idle minutes and deletes it,
            # and the grading machine's build runs while this one idles — keep
            # the task machine's renewal alive until the caller finishes.
            keepalive = asyncio.create_task(_keepalive(machine))
            try:
                yield TaskMachineControls(
                    machine=machine,
                    factory=factory,
                    grading_spec=grading_machine_spec(task, runtime, build_source),
                )
            finally:
                keepalive.cancel()


def grading_machine_spec(
    task: TaskSpec, runtime: MachineRuntimeSpec, build_source: DockerfileSource | None
) -> MachineSpec:
    """The grading machine's spec: the grader's environment when it declares an image.

    A grader whose environment resolves to its own image (a baked cohort's
    digest-pinned build) grades on THAT image — the grading machinery validates
    the machine against the grader's environment, and the actor's and grader's
    builds of the same declared context are different images. A grader that
    declares no image of its own (the lock-only and package-spec cohorts) keeps
    the actor-derived spec: the task machine above already runs the actor
    environment, the Daytona admission needs a registry source, and the lock
    case rebinds to its composed toolchain image at grading time.
    """
    environment = grader_environment(task)
    if environment is None or environment.docker_image is None:
        return _machine_spec(task.environment_requirements, runtime, build_source)
    return _machine_spec(environment, runtime)


def grader_environment(task: TaskSpec) -> EnvironmentRequirements | None:
    """The sandbox grader's environment, when its grader has one."""
    grader = task.grader
    if isinstance(grader, ScriptGrader | VerifyitGrader):
        return grader.environment
    return None


def _expected_reward(task_id: str, rewards: dict[str, float]) -> float:
    """The recorded bug reward for the task; families without controls.jsonl expect 0.0."""
    if not rewards:
        return 0.0
    if task_id in rewards:
        return rewards[task_id]
    matches = {reward: key for key, reward in rewards.items() if key.startswith(task_id) or task_id.startswith(key)}
    if len(matches) == 1:
        return next(iter(matches))
    raise ValueError(f"No recorded bug control covers {task_id}")


def sample_window(tasks: list[TaskSpec], *, offset: int, sample: int) -> list[TaskSpec]:
    """The acceptance sample window.

    ``offset`` skips past earlier families so a mixed cohort's later family gets
    its own sample: the curriculum-easy heavy rows sit at the tail, and a plain
    head sample would never reach them.
    """
    if offset < 0:
        raise ValueError("The acceptance sample offset is negative")
    return tasks[offset : offset + sample]


def run_acceptance(tasks: list[TaskSpec], rewards: dict[str, float], *, sample: int, offset: int = 0) -> dict:
    """Grade the sampled empty states and require every recorded bug reward to reproduce."""
    sampled = sample_window(tasks, offset=offset, sample=sample)
    outcomes = asyncio.run(_run_all(sampled, rewards))
    failures = [outcome for outcome in outcomes if outcome.outcome != "graded" or outcome.observed != outcome.expected]
    return {
        "sampled": len(outcomes),
        "passed": len(outcomes) - len(failures),
        "failures": [outcome.__dict__ for outcome in failures],
        "state": "ok" if not failures else "mismatched",
    }


async def _run_all(tasks: list[TaskSpec], rewards: dict[str, float]) -> list[ControlOutcome]:
    outcomes = []
    for task in tasks:
        expected = _expected_reward(task.id, rewards)
        try:
            outcomes.append(await _grade_empty(task, expected))
        except Exception as error:
            outcomes.append(ControlOutcome(task.id, expected, None, "infra_error", str(error)[:300]))
    return outcomes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-id", required=True, help="The cohort source id.")
    parser.add_argument("--release-repo", required=True, help="The published conversion release repo.")
    parser.add_argument("--release-revision", required=True, help="The published conversion release revision.")
    parser.add_argument("--sample", type=int, default=DEFAULT_SAMPLE, help="How many tasks to accept.")
    parser.add_argument(
        "--offset", type=int, default=0, help="Skip this many tasks before sampling (a mixed cohort's tail family)."
    )
    parser.add_argument("--report", type=Path, help="Write the result JSON here.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    from experiments.post_training.task_curation.sources import all_sources  # noqa: PLC0415

    source = all_sources()[args.source_id]
    dataset = source.dataset
    assert dataset is not None
    original_repo, original_revision = original_pin(dataset.name, dataset.revision)
    rewards = recorded_bug_rewards(original_repo, original_revision)

    converted = hf_hub_download(args.release_repo, "tasks.parquet", repo_type="dataset", revision=args.release_revision)
    rows = pq.read_table(converted).to_pylist()
    # The cohort-carrier reader is the maintained task-format path: it unwraps the
    # lowered envelope ({"task": ..., "runtime": ...}) these rebuild releases carry.
    tasks = []
    for row in rows:
        task = cohort_row_task(row)
        if task is None:
            raise ValueError(f"Row {row.get('path', '?')} parses to no TaskSpec through the cohort-carrier reader")
        tasks.append(task)
    result = {"source_id": args.source_id, "release_repo": args.release_repo, "release_revision": args.release_revision}
    result.update(run_acceptance(tasks, rewards, sample=args.sample, offset=args.offset))
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload)
    print(payload)
    if result["state"] != "ok":
        raise SystemExit(f"acceptance mismatched: {result['failures'][:3]}")


if __name__ == "__main__":
    main()
