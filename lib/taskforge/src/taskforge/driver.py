# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One subprocess and durable replay log per proposal."""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import subprocess
import sys
import traceback
from dataclasses import asdict, dataclass, replace
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from pydantic import TypeAdapter
from rigging.filesystem.factory import open_url, url_to_fs
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import prefix_join
from rigging.log_setup import configure_logging
from rigging.secrets import get_secret, list_secret_names, require_secret

from taskforge.checkpoint import CheckpointSink
from taskforge.coordinator import run_workpiece
from taskforge.effects.events import StageCompleted
from taskforge.effects.issues import Hold, LogFailure, Restart, Transient, exception_reasons
from taskforge.effects.log import EventLog, JsonlSink, Status, fold
from taskforge.models import WORKPIECE, Incomplete, Terminal, Workpiece
from taskforge.policy import DEFAULTS_DIR, Policy, load_policy, parse_overlay
from taskforge.proposal import TASK_PROPOSAL, TaskProposal
from taskforge.report import report
from taskforge.stages.classify import replayable_grade
from taskforge.wiring import endpoint_source, install, runtime

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SampleEntry:
    rank: int
    proposal: str


def proposal_key(path: str) -> PurePosixPath:
    file = PurePosixPath(urlsplit(path).path)
    return PurePosixPath(file.parent.name, file.name.removesuffix(".proposal.json").removeprefix("slot-"))


def proposal_bucket(path: str, buckets: int) -> int:
    return int.from_bytes(hashlib.sha256(str(proposal_key(path)).encode()).digest()) % buckets


def inputs(source: str, ranks: tuple[int, ...] = ()) -> tuple[str, ...]:
    fs, prefix = url_to_fs(source)
    if source.endswith(".proposal.json"):
        paths = (source,)
    elif source.endswith(".json"):
        with open_url(source, "rt") as stream:
            sample = TypeAdapter(tuple[SampleEntry, ...]).validate_python(json.load(stream)["sample"])
        if set(ranks) - {entry.rank for entry in sample}:
            raise ValueError("Requested ranks are missing from the sample")
        paths = tuple(entry.proposal for entry in sample if not ranks or entry.rank in ranks)
    elif fs.isfile(prefix):
        with open_url(source, "rt") as stream:
            paths = tuple(line.strip() for line in stream if line.strip())
    else:
        paths = tuple(fs.unstrip_protocol(path) for path in sorted(fs.glob(prefix_join(prefix, "*.proposal.json"))))
    if ranks and not source.endswith("sample.json"):
        raise ValueError("Rank selection requires sample.json")
    if not paths:
        raise ValueError(f"No proposal files at {source}")
    if len({proposal_key(path) for path in paths}) != len(paths):
        raise ValueError("Proposal inputs have duplicate output identities")
    return paths


SNAPSHOT_FILES = ("events.jsonl", "workpiece.json", "status.json")
"""Published in order so an interrupted publish leaves the stream without its status."""


def publish(workdir: Path, destination: str, names: tuple[str, ...] = SNAPSHOT_FILES) -> None:
    for name in names:
        with (workdir / name).open("rb") as source, open_url(prefix_join(destination, name), "wb") as target:
            target.write(source.read())


async def recover(workdir: Path, destination: str) -> Status | None:
    """Restore a published snapshot, falling back to the event stream when status is missing."""
    sink = JsonlSink(prefix_join(destination, "events.jsonl"))
    try:
        snapshot = {"events.jsonl": await asyncio.to_thread(sink.read_bytes)}
    except FileNotFoundError:
        return None
    for name in SNAPSHOT_FILES[1:]:
        try:
            with open_url(prefix_join(destination, name), "rb") as source:
                snapshot[name] = source.read()
        except FileNotFoundError:
            logger.warning("Published %s lacks %s; resuming from its event stream", destination, name)
    for name, data in snapshot.items():
        (workdir / name).write_bytes(data)
    if "status.json" in snapshot:
        return TypeAdapter(Status).validate_json(snapshot["status.json"])
    return fold(tuple(record.event for record in await sink.read()))


def run_policy(path: str) -> tuple[Policy, Policy]:
    declared = load_policy(DEFAULTS_DIR)
    with open_url(path, "rt") as source:
        return declared, declared.overlaid(parse_overlay(source.read()))


def eligible(proposal: TaskProposal, policy: Policy) -> bool:
    proposals_cfg = policy.settings.proposals
    if proposal.header.environment.value not in proposals_cfg.environments:
        logger.info("SKIP %s: environment=%s", proposal.header.id, proposal.header.environment.value)
        return False
    if proposal.header.verification.value not in proposals_cfg.verifications:
        logger.info("SKIP %s: verification=%s", proposal.header.id, proposal.header.verification.value)
        return False
    return True


async def run_one(args: argparse.Namespace) -> None:
    configure_coreweave_s3()
    with open_url(args.proposals, "rt") as source:
        proposal = TASK_PROPOSAL.validate_json(source.read())
    _, policy = run_policy(args.policy)
    if not eligible(proposal, policy):
        return
    identity = proposal_key(args.proposals)
    if identity.is_absolute() or ".." in identity.parts:
        raise ValueError("Proposal id must be a relative path without '..'")
    workdir = Path(args.work_dir) / identity
    workdir.mkdir(parents=True, exist_ok=True)
    destination = prefix_join(args.output, str(identity))
    sink = JsonlSink(str(workdir / "events.jsonl"))
    wp = Workpiece(proposal)
    log: EventLog | None = None
    skipped = False
    try:
        restored = await recover(workdir, destination)
        if restored is not None and (restored.finished or (restored.terminal is Terminal.HELD and not args.resume_held)):
            logger.info("SKIP %s: published terminal=%s", identity, restored.terminal)
            skipped = True
            return
        previous = await sink.read() if Path(sink.path).exists() else ()
        checkpoints = CheckpointSink(sink, destination, WORKPIECE.dump_json(wp))
        log = EventLog(sink=checkpoints, replay_from=previous, replayable=replayable_grade)
        async with checkpoints.running():
            source = endpoint_source(
                os.environ.get("GLM_BASE_URL"),
                os.environ.get("GLM_RELAY_JOB"),
                require_secret("GLM_API_KEY"),
                policy.settings.author.model,
                policy.settings.provider.pool,
            )
            async with runtime(policy, source, get_secret("PARALLEL_API_KEY") or "") as (config, resources):
                wp = await run_workpiece(proposal, config, resources, log, install=install)
    except* (Hold, Restart, Transient, LogFailure) as error:
        reasons_list = exception_reasons(error)
        wp = replace(wp, terminal=Terminal.HELD, decisions=(*wp.decisions, Incomplete(reasons_list)))
        if log is not None:
            await log.record(StageCompleted(None, "", "Held", wp.round, Terminal.HELD))
        logger.warning("Taskforge workpiece %s held: %s", proposal.header.id, reasons_list)
    except* Exception as error:
        detail = traceback.format_exc()
        wp = replace(wp, terminal=Terminal.HELD, decisions=(*wp.decisions, Incomplete((f"bug: {detail}",))))
        if log is not None:
            await log.record(StageCompleted(None, "", "bug", wp.round, Terminal.HELD))
        logger.exception("Taskforge workpiece %s failed", proposal.header.id)
        if len(error.exceptions) == 1:
            raise error.exceptions[0] from None
        raise
    finally:
        if not skipped:
            (workdir / "workpiece.json").write_bytes(WORKPIECE.dump_json(wp))
            status = (
                fold(tuple(record.event for record in log.records)) if log is not None else Status(terminal=wp.terminal)
            )
            (workdir / "status.json").write_text(json.dumps(asdict(status)))
            publish(workdir, destination, SNAPSHOT_FILES if log is not None else SNAPSHOT_FILES[1:])


async def run_batch(args: argparse.Namespace) -> None:
    configure_coreweave_s3()
    logger.info("Secret files (names only): %s", ", ".join(list_secret_names()) or "none")
    start, end = args.bucket_range or (0, args.buckets)
    if args.concurrency < 1 or not 0 <= start < end <= args.buckets:
        raise ValueError("Concurrency must be positive and bucket range nonempty within buckets")
    proposals = (
        path for path in inputs(args.proposals, args.ranks) if start <= proposal_bucket(path, args.buckets) < end
    )
    active: dict[asyncio.Task[int], tuple[str, subprocess.Popen[bytes]]] = {}
    failures: list[str] = []
    _, policy = run_policy(args.policy)
    skipped = 0
    completed = 0
    submitted = 0
    try:
        exhausted = False
        while active or not exhausted:
            while len(active) < args.concurrency and not exhausted:
                path = next(proposals, None)
                if path is None:
                    exhausted = True
                    break
                with open_url(path, "rt") as source:
                    proposal = TASK_PROPOSAL.validate_json(source.read())
                if not eligible(proposal, policy):
                    skipped += 1
                    continue
                command = [sys.executable, "-u", "-m", "taskforge.driver", "one", "--proposals", path]
                command += [
                    item
                    for name in ("output", "policy", "work_dir")
                    for item in (f"--{name.replace('_', '-')}", getattr(args, name))
                ]
                if args.resume_held:
                    command.append("--resume-held")
                process = subprocess.Popen(command)
                submitted += 1
                active[asyncio.create_task(asyncio.to_thread(process.wait))] = (path, process)
            if active:
                done, _ = await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    path, _ = active.pop(task)
                    completed += 1
                    if task.result() != 0:
                        failures.append(path)
    finally:
        for _, process in active.values():
            if process.poll() is None:
                process.terminate()
        await asyncio.gather(*active, return_exceptions=True)
    print(f"SUMMARY submitted={submitted} completed={completed} failed={len(failures)} skipped={skipped}", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} workpieces failed: {failures}")


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    summary = commands.add_parser("report")
    summary.add_argument("output_root")
    summary.add_argument("--since-hours", type=float)
    for name in ("run", "one"):
        command = commands.add_parser(name)
        command.add_argument("--proposals", required=True)
        command.add_argument("--output", required=True)
        command.add_argument("--policy", required=True)
        command.add_argument("--work-dir", default="forge-work")
        command.add_argument("--resume-held", action="store_true", help="Explicitly resume published held workpieces")
        if name == "run":
            command.add_argument("--concurrency", type=int, required=True)
            command.add_argument("--buckets", type=int, default=4096)
            command.add_argument("--bucket-range", type=lambda value: tuple(map(int, value.split(":"))))
            command.add_argument("--ranks", type=lambda value: tuple(map(int, value.split(","))), default=())
    args = parser.parse_args()
    if args.command == "report":
        configure_coreweave_s3()
        print("\n".join(asyncio.run(report(args.output_root, args.since_hours))))
    else:
        asyncio.run(run_batch(args) if args.command == "run" else run_one(args))


if __name__ == "__main__":
    main()
