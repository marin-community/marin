# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade a sealed cohort's official fixes offline, under the settings training uses.

One task is graded per machine: the machine runs the package's setup online, the official
``solution/solve.sh`` runs as the agent, and the package's ``tests/test.sh`` grades the resulting
workspace with the network cut off. ``--online`` keeps the network up for grading, which tells an
internet-dependent test apart from a task that fails either way.

Run it inside an Iris job so the child sandboxes and the release download stay in region::

    uv run python -m experiments.post_training.task_curation.datasets.swe_rebench_v2.offline_oracle_wave \
        --deployment /path/to/shellbox.json --workers 24 \
        --variant repaired --output results.jsonl

``--variant published`` keeps the release's own controller; a task that fails there and passes
under ``repaired`` is a ``test_output.log`` overwrite victim. ``--report`` summarizes the result
files of one cohort::

    uv run python -m ... --report published.jsonl repaired.jsonl online.jsonl

A deployment JSON is a ``ShellboxConfig`` document, for example
``{"order": ["iris"], "options": {"iris": {}}}`` inside an Iris job, which submits a CPU SANDBOX
per task through the enclosing job's controller.
"""

import argparse
import asyncio
import base64
import json
import logging
import re
import shlex
from collections import Counter
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath
from time import monotonic

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.machines import MachineSetupError, prepare_machine
from shellbox.context import ShellboxContext
from shellbox.deployment import DAYTONA_API_KEY, ShellboxConfig
from shellbox.image import TaskResource
from shellbox.machine import Backend, Command, NetworkPolicy
from shellbox.requirements import MachineRuntimeSpec
from shellbox.users import without_user
from taskcompendium.grading_result import GradeResult
from taskcompendium.grading_result import Outcome as GradeOutcome
from taskcompendium.models import ConversationTrace, GradingAttempt, ResourceGroups, TaskSpec, TextMessage
from taskcompendium.runtime.grading import grade_in_agent_machine

from experiments.post_training.task_curation.datasets.swe_rebench_v2.sealed import (
    published_sealed_task,
    sealed_task,
)

logger = logging.getLogger(__name__)

TASKS_FILENAME = "tasks.parquet"
ORACLE_COMMAND = "bash /solution/solve.sh"
FILE_SUBMISSION_MESSAGE = TextMessage(role="assistant", content="The submission is in the workspace.")
ORACLE_TIMEOUT = 1800.0
STARTUP_TIMEOUT = 3600.0
CLEANUP_TIMEOUT = 300.0
OUTPUT_LIMIT_BYTES = 1_048_576
DETAIL_LIMIT = 2000


class Variant(StrEnum):
    """Which controller the package's image carries."""

    REPAIRED = "repaired"
    PUBLISHED = "published"


class Verdict(StrEnum):
    """Why one task's official fix did or did not pass."""

    PASS = "pass"
    SCORED_ZERO = "scored_zero"
    ORACLE_FAILED = "oracle_failed"
    SETUP_FAILED = "setup_failed"
    LOWERING_FAILED = "lowering_failed"
    INFRA_ERROR = "infra_error"


@dataclass(frozen=True)
class WaveResult:
    task_id: str
    variant: str
    online: bool
    verdict: Verdict
    reward: float | None
    exit_code: int | None
    detail: str = ""
    seconds: float = 0.0


def release_rows(
    repo: str,
    revision: str,
    limit: int = 0,
    shard: int = 0,
    shards: int = 1,
    only_failed: Path | None = None,
    tasks: tuple[str, ...] = (),
):
    """The cohort's rows in published order, filtered to one shard and to a previous run's failures."""
    wanted: set[str] | None = None
    if only_failed is not None:
        latest: dict[str, WaveResult] = {row.task_id: row for row in read_results(only_failed)}
        wanted = {task_id for task_id, row in latest.items() if row.verdict is not Verdict.PASS}
    local = Path(hf_hub_download(repo, TASKS_FILENAME, repo_type="dataset", revision=revision))
    position = selected = 0
    for batch in pq.ParquetFile(local).iter_batches(batch_size=64):
        for row in batch.to_pylist():
            candidate = position
            position += 1
            if candidate % shards != shard:
                continue
            if wanted is not None and not any(name in wanted for name in (Path(row["path"]).name, row["path"])):
                continue
            if tasks and not any(name in tasks for name in (Path(row["path"]).name, row["path"])):
                continue
            yield row["path"], row["task_spec"]
            selected += 1
            if limit and selected >= limit:
                return


def wave_task(document: str, variant: Variant) -> TaskSpec:
    """The row's task with the selected controller, replayed on its pinned base image."""
    lower = sealed_task if variant is Variant.REPAIRED else published_sealed_task
    return replay_build_context(lower(document).task)


REPLAY_DIRECTIVE = re.compile(r"^\s*(?P<directive>[A-Z]+)\s+(?P<body>.*)$")
REPLAY_STEPS = frozenset({"FROM", "RUN", "COPY", "USER", "WORKDIR"})


def replay_build_context(task: TaskSpec) -> TaskSpec:
    """Run a task built from a Dockerfile on its pinned base image, replaying the recipe's steps.

    The wave submits registry images only, so a package whose environment is a build context runs
    its own steps in setup instead: every ``RUN`` becomes a setup command and every ``COPY`` from
    the context becomes a staged resource installed at its destination. A recipe step the replay
    cannot express fails closed rather than running a task somewhere it never specified.
    """
    environment = task.environment_requirements
    build = environment.docker_build
    if build is None:
        return task
    contexts = {entry.path.removeprefix("environment/"): entry for entry in build.files}
    dockerfile = base64.b64decode(contexts.pop("Dockerfile").source.content_base64).decode()
    base: str | None = None
    workdir = environment.working_directory or "/"
    commands: list[str] = []
    resources: list[TaskResource] = []
    for line in dockerfile.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = REPLAY_DIRECTIVE.match(line)
        if match is None or match["directive"] not in REPLAY_STEPS:
            raise ValueError(f"Unsupported recipe step in sealed build context: {line!r}")
        directive, body = match["directive"], match["body"].strip()
        if directive == "FROM":
            if base is not None:
                raise ValueError("A sealed build context declares more than one FROM")
            base = body.split()[0]
        elif directive == "WORKDIR":
            workdir = body
            commands.append(f"mkdir -p {shlex.quote(workdir)}")
        elif directive == "USER":
            # Every sandbox starts as root; the controller drops to the grading identities itself.
            continue
        elif directive == "RUN":
            commands.append(f"cd {shlex.quote(workdir)} && {body}")
        elif directive == "COPY":
            (source, destination) = shlex.split(body)
            entry = contexts[source]
            staged = f"setup_files/{source}"
            resources.append(entry.model_copy(update={"path": staged}))
            commands.append(
                f"mkdir -p {shlex.quote(str(PurePosixPath(destination).parent))} && "
                f"cp {shlex.quote('/' + staged)} {shlex.quote(destination)} && chmod 0644 {shlex.quote(destination)}"
            )
    if base is None or "@sha256:" not in base:
        raise ValueError("A sealed build context must declare one digest-pinned FROM")
    return task.model_copy(
        update={
            "environment_requirements": environment.model_copy(
                update={
                    "docker_image": base,
                    "docker_build": None,
                    "working_directory": workdir,
                    "setup_commands": (*commands, *environment.setup_commands),
                }
            ),
            "resources": environment_resources(task, resources),
        }
    )


def environment_resources(task: TaskSpec, staged: list[TaskResource]) -> ResourceGroups:
    """The task's resources with the replayed build context staged beside its setup files."""
    groups = task.resources
    return ResourceGroups(
        all=groups.all,
        worker=tuple(staged) + groups.worker,
        verifier=groups.verifier,
        oracle=groups.oracle,
    )


def machine_runtime(task: TaskSpec) -> MachineRuntimeSpec:
    """The training machine shape; ``prepare_machine`` cuts the network after setup."""
    environment = task.environment_requirements
    return MachineRuntimeSpec(
        network=NetworkPolicy.ALLOW,
        cpus=environment.cpus,
        memory_mb=environment.memory_mb,
        storage_mb=environment.storage_mb,
        gpus=0,
        startup_timeout=STARTUP_TIMEOUT,
        cleanup_timeout=CLEANUP_TIMEOUT,
    )


def classify_grade(grade: GradeResult) -> tuple[Verdict, str]:
    """A scored reward of one is a pass; an unscored or failed grader is an infrastructure error."""
    if grade.status is GradeOutcome.INFRA_ERROR:
        return Verdict.INFRA_ERROR, grade.error or ""
    if grade.status is not GradeOutcome.GRADED:
        return Verdict.INFRA_ERROR, f"{grade.status}: {grade.error or ''}"
    if grade.reward is not None and grade.reward >= 1.0:
        return Verdict.PASS, ""
    return Verdict.SCORED_ZERO, json.dumps(grade.detail or {}, default=str)[:DETAIL_LIMIT]


async def grade_official_fix(
    task: TaskSpec, machines: ShellboxContext, *, variant: Variant, online: bool, attempts: int
) -> WaveResult:
    """Run the official fix and grade it, retrying a machine that failed before scoring."""
    started = monotonic()
    failure: WaveResult | None = None
    for _ in range(attempts):
        result = await _grade_once(task, machines, variant=variant, online=online, started=started)
        if result.verdict not in {Verdict.INFRA_ERROR, Verdict.SETUP_FAILED}:
            return result
        failure = result
    assert failure is not None
    return failure


async def _grade_once(
    task: TaskSpec, machines: ShellboxContext, *, variant: Variant, online: bool, started: float
) -> WaveResult:
    # The maintained import already declares the training boundary; --online opens it back up.
    environment = task.environment_requirements.model_copy(update={"offline_after_setup": not online})
    resources = (*task.resources.all, *task.resources.worker, *task.resources.oracle)
    try:
        async with prepare_machine(
            environment,
            resources,
            machines,
            machine_runtime(task),
            cleanup_timeout=CLEANUP_TIMEOUT,
        ) as machine:
            oracle = await machine.run(
                Command(
                    ("bash", "-lc", ORACLE_COMMAND),
                    cwd=environment.working_directory,
                    timeout=ORACLE_TIMEOUT,
                    output_limit_bytes=OUTPUT_LIMIT_BYTES,
                )
            )
            if oracle.exit_code != 0:
                return _result(
                    task, variant, online, Verdict.ORACLE_FAILED, None, oracle.exit_code, _tail(oracle), started
                )
            attempt = GradingAttempt(
                ConversationTrace(events=(*task.context.events, FILE_SUBMISSION_MESSAGE)),
                {},
            )
            grade = await grade_in_agent_machine(task, attempt, without_user(machine), timeout=task.grader.timeout)
    except MachineSetupError as error:
        return _result(task, variant, online, Verdict.SETUP_FAILED, None, None, str(error)[:DETAIL_LIMIT], started)
    except (RuntimeError, OSError, TimeoutError) as error:
        detail = f"{type(error).__name__}: {error}"[:DETAIL_LIMIT]
        return _result(task, variant, online, Verdict.INFRA_ERROR, None, None, detail, started)
    verdict, detail = classify_grade(grade)
    return _result(task, variant, online, verdict, grade.reward, grade.diagnostics.get("exit_code"), detail, started)


def _tail(result) -> str:
    return (
        result.stderr.decode(errors="replace")[-DETAIL_LIMIT:] or result.stdout.decode(errors="replace")[-DETAIL_LIMIT:]
    )


def _result(
    task: TaskSpec,
    variant: Variant,
    online: bool,
    verdict: Verdict,
    reward: float | None,
    exit_code: int | None,
    detail: str,
    started: float,
) -> WaveResult:
    return WaveResult(
        task_id=task.id,
        variant=variant.value,
        online=online,
        verdict=verdict,
        reward=reward,
        exit_code=exit_code,
        detail=detail,
        seconds=round(monotonic() - started, 1),
    )


async def run_wave(
    rows,
    *,
    output: str,
    deployment: ShellboxConfig,
    variant: Variant,
    online: bool,
    workers: int,
    attempts: int,
) -> None:
    """Grade each row concurrently within ``workers``, appending one JSON line per finished task."""
    pending: set[asyncio.Task[None]] = set()
    semaphore = asyncio.Semaphore(workers)
    write_lock = asyncio.Lock()
    counts: Counter[str] = Counter()
    destination = StoragePath(output) if "://" in output else Path(output).resolve()
    async with deployment.context() as machines:
        with destination.open("a") as handle:

            async def grade(row_id: str, document: str) -> None:
                async with semaphore:
                    try:
                        task = wave_task(document, variant)
                    except (ValueError, TypeError) as error:
                        result = WaveResult(
                            row_id, variant.value, online, Verdict.INFRA_ERROR, None, None, f"lowering: {error}"
                        )
                    else:
                        result = await grade_official_fix(
                            task, machines, variant=variant, online=online, attempts=attempts
                        )
                async with write_lock:
                    handle.write(json.dumps(asdict(result)) + "\n")
                    handle.flush()
                    counts[result.verdict.value] += 1
                    logger.info(
                        "%s %s reward=%s %.0fs", result.task_id, result.verdict.value, result.reward, result.seconds
                    )

            for row_id, document in rows:
                while len(pending) >= workers * 2:
                    _, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                pending.add(asyncio.create_task(grade(row_id, document)))
            if pending:
                await asyncio.gather(*pending)
    print(json.dumps(dict(sorted(counts.items()))), flush=True)


def _load(paths: list[Path]) -> dict[str, dict[str, WaveResult]]:
    results: dict[str, dict[str, WaveResult]] = {}
    for path in paths:
        for row in read_results(path):
            key = f"{row.variant}{'-online' if row.online else ''}"
            results.setdefault(key, {})[row.task_id] = row
    return results


def read_results(path: Path) -> list[WaveResult]:
    """One result file's rows, with each verdict restored to its enum."""
    results = []
    for line in path.read_text().splitlines():
        if line.strip():
            fields = json.loads(line)
            fields["verdict"] = Verdict(fields["verdict"])
            results.append(WaveResult(**fields))
    return results


def report(paths: list[Path]) -> dict:
    """Combine variant result files into the cohort's pass and failure categories."""
    results = _load(paths)
    offline_repaired = results.get(Variant.REPAIRED.value, {})
    offline_published = results.get(Variant.PUBLISHED.value, {})
    online_repaired = results.get(f"{Variant.REPAIRED.value}-online", {})
    counts: Counter[str] = Counter()
    for task_id, repaired in offline_repaired.items():
        published = offline_published.get(task_id)
        if repaired.verdict is Verdict.PASS:
            broke = published is not None and published.verdict in {Verdict.SCORED_ZERO, Verdict.ORACLE_FAILED}
            counts["fixed_by_log_append" if broke else "pass_offline"] += 1
        elif online_repaired.get(task_id, repaired).verdict is Verdict.PASS:
            counts["fails_offline_needs_internet"] += 1
        else:
            counts["persistent_failure"] += 1
    return {"tasks": len(offline_repaired), **dict(sorted(counts.items()))}


def deployment_for(backend: str) -> ShellboxConfig:
    """The sandbox backend a wave submits task machines to."""
    if backend == "iris":
        return ShellboxConfig(order=(Backend.IRIS,), options={Backend.IRIS: {}})
    if backend == "daytona":
        return ShellboxConfig(
            order=(Backend.DAYTONA,),
            options={Backend.DAYTONA: {"api_key_env": DAYTONA_API_KEY}},
        )
    raise ValueError(f"Unknown backend: {backend}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release", required=True, help="The cohort's Hugging Face dataset repository")
    parser.add_argument("--revision", required=True, help="The cohort's pinned revision")
    parser.add_argument("--output", help="JSONL results to append: a local path or an s3:// URL")
    parser.add_argument("--deployment", type=Path, help="ShellboxConfig JSON")
    parser.add_argument("--backend", choices=["iris", "daytona"], default="iris")
    parser.add_argument("--variant", choices=[item.value for item in Variant], default=Variant.REPAIRED.value)
    parser.add_argument("--online", action="store_true", help="Keep the network during grading")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--only-failed", type=Path, help="Grade only the tasks a previous result file did not pass")
    parser.add_argument("--task", action="append", default=[], help="Grade only these task ids")
    parser.add_argument("--report", type=Path, nargs="+", help="Summarize these result files instead of grading")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.report:
        print(json.dumps(report(args.report), indent=1), flush=True)
        return
    if args.output is None:
        parser.error("grading requires --output")
    deployment = (
        deployment_for(args.backend)
        if args.deployment is None
        else ShellboxConfig.model_validate_json(args.deployment.read_text())
    )
    asyncio.run(
        run_wave(
            release_rows(
                args.release, args.revision, args.limit, args.shard, args.shards, args.only_failed, tuple(args.task)
            ),
            output=args.output,
            deployment=deployment,
            variant=Variant(args.variant),
            online=args.online,
            workers=args.workers,
            attempts=args.attempts,
        )
    )


if __name__ == "__main__":
    main()
