# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run Taskforge proposals: ``run`` a shard (one subprocess per proposal), ``one`` proposal, or ``report``.

Exit codes for ``one``:
- 0: published a terminal head or skipped an ineligible / already-finished proposal
- 3: another writer owns the root (superseded)
- 4: root holds another state/journal format (rerun at a fresh output prefix)
- 5: root state or cache failed to decode (corrupt)
- 75: held only on a decision-model outage (deferred; ``run`` parks it and resumes it once the model is healthy)
- 143: SIGTERM or parent lifeline EOF (crash exit; last committed state and cache survive)
"""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import select
import signal
import subprocess
import sys
import threading
import traceback
from collections import Counter
from collections.abc import Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from types import MappingProxyType
from typing import cast
from urllib.parse import urlsplit

import httpx
from pydantic import TypeAdapter
from rigging.filesystem.factory import open_url, url_to_fs
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import prefix_join
from rigging.log_setup import configure_logging
from rigging.secrets import get_secret, list_secret_names, require_secret

from taskforge.coordinator import run_workpiece
from taskforge.effects.cache import ObjectEffectCache, ObjectTraceSink
from taskforge.effects.issues import (
    CorruptState,
    DecisionModelUnavailable,
    Hold,
    LogFailure,
    PublicationFailed,
    Restart,
    Superseded,
    Transient,
    UnsupportedFormat,
    exception_reasons,
)
from taskforge.llm.transport import API_ROOT, EndpointSource, endpoint_source
from taskforge.models import Incomplete, Stage, Terminal, Workpiece
from taskforge.policy import DEFAULTS_DIR, Policy, load_policy, parse_overlay
from taskforge.proposal import TASK_PROPOSAL, TaskProposal
from taskforge.report import report
from taskforge.resources.decision_model import DEFERRED, OutagePark, clef_reader
from taskforge.state import RunStatus, StateWriter, read_state
from taskforge.wiring import install, runtime

logger = logging.getLogger(__name__)

SUPERSEDED, NEEDS_MIGRATION, CORRUPT = 3, 4, 5
OUTCOMES: Mapping[int, tuple[str, str]] = MappingProxyType(
    {
        SUPERSEDED: ("superseded", "another writer owns this root now; nothing to do"),
        NEEDS_MIGRATION: ("needs_migration", "rerun at a fresh output prefix (no migration ships)"),
        CORRUPT: ("corrupt", "move this root aside, then rerun the proposal"),
        DEFERRED: ("deferred", "the decision model was unavailable; rerun with --resume-held once it recovers"),
    }
)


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


def run_policy(path: str) -> Policy:
    declared = load_policy(DEFAULTS_DIR)
    with open_url(path, "rt") as source:
        return declared.overlaid(parse_overlay(source.read()))


def eligible(proposal: TaskProposal, policy: Policy) -> bool:
    proposals_cfg = policy.settings.proposals
    if proposal.header.environment.value not in proposals_cfg.environments:
        logger.info("SKIP %s: environment=%s", proposal.header.id, proposal.header.environment.value)
        return False
    if proposal.header.verification.value not in proposals_cfg.verifications:
        logger.info("SKIP %s: verification=%s", proposal.header.id, proposal.header.verification.value)
        return False
    return True


def awaits_decision_model(wp: Workpiece) -> bool:
    """Return whether ``wp`` is held only on a decision-model outage, so a batch parks and resumes it."""
    last = wp.decisions[-1] if wp.decisions else None
    return (
        wp.terminal is Terminal.HELD and isinstance(last, Incomplete) and last.awaits == DecisionModelUnavailable.awaits
    )


def glm_source(policy: Policy, args: argparse.Namespace) -> EndpointSource:
    """Resolve the GLM gateway from explicit ``--glm-base-url`` or ``--glm-relay-job`` flags."""
    return endpoint_source(
        args.glm_base_url,
        args.glm_relay_job,
        require_secret("GLM_API_KEY"),
        policy.settings.author.model,
        policy.settings.provider.pool,
    )


async def run_one(args: argparse.Namespace, controller_url: str | None = None) -> int:
    """Run one proposal to a published fenced ``state.json`` head."""
    configure_coreweave_s3()
    with open_url(args.proposals, "rt") as source:
        proposal = TASK_PROPOSAL.validate_json(source.read())
    policy = run_policy(args.policy)
    if not eligible(proposal, policy):
        return 0
    identity = proposal_key(args.proposals)
    if identity.is_absolute() or ".." in identity.parts:
        raise ValueError("Proposal id must be a relative path without '..'")
    destination = prefix_join(args.output, str(identity))

    existing = await asyncio.to_thread(read_state, destination)
    if existing is not None:
        status = existing.head.status
        if status.finished:
            logger.info("SKIP %s: published terminal=%s", identity, status.terminal)
            return 0
        if status.terminal is Terminal.HELD and not args.resume_held:
            if awaits_decision_model(existing.head.workpiece):
                logger.info("DEFER %s: published held awaiting decision_model", identity)
                return DEFERRED
            logger.info("SKIP %s: published terminal=%s", identity, status.terminal)
            return 0

    wp = Workpiece(proposal)
    last_stage: Stage | None = None
    writer = StateWriter(destination)
    cache = ObjectEffectCache(destination)
    trace = ObjectTraceSink(destination)
    await asyncio.to_thread(writer.claim, existing, wp)

    async def on_stage(current_wp: Workpiece, next_stage: Stage | None) -> None:
        nonlocal wp, last_stage
        wp = current_wp
        last_stage = next_stage
        if current_wp.terminal is None:
            chunk = await trace.flush()
            await writer.publish(RunStatus(next_stage, current_wp.round, None), current_wp, trace_chunk=chunk)

    controller = controller_url or getattr(args, "controller_url", None) or os.environ.get("IRIS_CONTROLLER_URL")
    try:
        gateway = glm_source(policy, args)
        parallel_key = get_secret("PARALLEL_API_KEY") or ""
        async with runtime(policy, gateway, parallel_key, controller_url=controller) as (config, resources):
            wp = await run_workpiece(
                proposal,
                config,
                resources,
                cache=cache,
                trace=trace,
                install=install,
                on_stage=on_stage,
                resume_held=args.resume_held,
            )
    except* (Superseded, CorruptState, PublicationFailed):
        raise
    except* (Hold, Restart, Transient, LogFailure) as error:
        if writer.stopped is not None:
            raise
        reasons_list = exception_reasons(error)
        awaits = DecisionModelUnavailable.awaits if error.split(DecisionModelUnavailable)[1] is None else None
        wp = replace(wp, terminal=Terminal.HELD, decisions=(*wp.decisions, Incomplete(reasons_list, awaits=awaits)))
        logger.warning("Taskforge workpiece %s held: %s", proposal.header.id, reasons_list)
    except* Exception as error:
        if writer.stopped is not None:
            raise
        detail = traceback.format_exc()
        wp = replace(wp, terminal=Terminal.HELD, decisions=(*wp.decisions, Incomplete((f"bug: {detail}",))))
        logger.exception("Taskforge workpiece %s failed", proposal.header.id)
        if len(error.exceptions) == 1:
            raise error.exceptions[0] from None
        raise
    finally:
        if writer.stopped is None:
            chunk = await trace.flush()
            await writer.publish(RunStatus(last_stage, wp.round, wp.terminal), wp, trace_chunk=chunk, final=True)
    return DEFERRED if awaits_decision_model(wp) else 0


async def run_batch(args: argparse.Namespace) -> None:
    """Run a shard of proposals, each in an isolated ``one`` subprocess with a parent lifeline pipe.

    A proposal deferred on a decision-model outage is parked, and so is every later decision-model proposal, until
    the decision model's health endpoint answers; parked proposals then resume with ``--resume-held``.
    """
    configure_coreweave_s3()
    logger.info("Secret files (names only): %s", ", ".join(list_secret_names()) or "none")
    start, end = args.bucket_range or (0, args.buckets)
    if args.concurrency < 1 or not 0 <= start < end <= args.buckets:
        raise ValueError("Concurrency must be positive and bucket range nonempty within buckets")
    proposals = (
        path for path in inputs(args.proposals, args.ranks) if start <= proposal_bucket(path, args.buckets) < end
    )
    active: dict[asyncio.Task[int], tuple[str, subprocess.Popen[bytes]]] = {}
    labels: Counter[str] = Counter()
    failures: list[str] = []
    policy = run_policy(args.policy)
    skipped = completed = submitted = 0
    lifeline, kept = os.pipe()

    def launch(path: str, resume_held: bool) -> None:
        nonlocal submitted
        command = [sys.executable, "-u", "-m", "taskforge.driver", "one", "--proposals", path]
        command += ["--die-with-parent", str(lifeline)]
        for name in ("output", "policy", "glm_base_url", "glm_relay_job", "controller_url"):
            if (value := getattr(args, name, None)) is not None:
                command += [f"--{name.replace('_', '-')}", value]
        if resume_held:
            command.append("--resume-held")
        process = subprocess.Popen(command, pass_fds=(lifeline,))
        submitted += 1
        active[asyncio.create_task(asyncio.to_thread(process.wait))] = (path, process)

    park: OutagePark | None = None
    async with AsyncExitStack() as owned:
        if policy.settings.decision_model.enabled:
            http = await owned.enter_async_context(httpx.AsyncClient())
            reader = clef_reader(glm_source(policy, args), policy.settings.decision_model.route, http)
            park = OutagePark(
                reader,
                policy.settings.decision_model.retry_interval,
                max_deferrals=policy.settings.decision_model.max_deferrals,
            )
            owned.push_async_callback(park.close)
        try:
            exhausted = False
            while active or not exhausted or (park is not None and (park.parked or park.ready)):
                while park is not None and len(active) < args.concurrency and (entry := park.next_ready()):
                    launch(*entry)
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
                    if park is not None and park.should_park(proposal.header.verification.value == "decision_model"):
                        park.park(path, resume_held=args.resume_held)
                        continue
                    launch(path, args.resume_held)
                waits: set[asyncio.Task[int] | asyncio.Task[None]] = set(active)
                if park is not None and park.waiting is not None:
                    waits.add(park.waiting)
                if not waits:
                    continue
                done, _ = await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    if park is not None and task is park.waiting:
                        task.result()
                        park.on_recovered()
                        continue
                    path, _ = active.pop(cast(asyncio.Task[int], task))
                    code = cast(int, task.result())
                    if code == DEFERRED and park is not None and park.defer(path):
                        continue
                    completed += 1
                    if code != 0:
                        label, action = OUTCOMES.get(code, ("failed", "see its log"))
                        labels[label] += 1
                        print(f"OUTCOME {label} exit={code} proposal={path}: {action}", flush=True)
                        if code != SUPERSEDED:
                            failures.append(path)
        finally:
            os.close(lifeline)
            os.close(kept)
            for _, process in active.values():
                if process.poll() is None:
                    process.terminate()
            await asyncio.gather(*active, return_exceptions=True)
    outcomes = " ".join(f"{label}={labels[label]}" for label, _ in OUTCOMES.values())
    print(
        f"SUMMARY submitted={submitted} completed={completed} failed={len(failures)} skipped={skipped} {outcomes}",
        flush=True,
    )
    if failures:
        raise RuntimeError(f"{len(failures)} workpieces failed: {failures}")


def exit_code(error: Exception) -> int | None:
    """Map homogeneous terminal storage errors to operator exit codes; return ``None`` otherwise."""
    group = error if isinstance(error, ExceptionGroup) else ExceptionGroup("one", [error])
    for code, issue in ((SUPERSEDED, Superseded), (NEEDS_MIGRATION, UnsupportedFormat), (CORRUPT, CorruptState)):
        if group.split(issue)[1] is None:
            return code
    return None


def _relay_job(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError(f"must name an Iris relay job, got {value!r}")
    return value


def _base_url(value: str) -> str:
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.query
        or parsed.fragment
        or not parsed.path.endswith(API_ROOT)
    ):
        raise argparse.ArgumentTypeError(f"must be an http(s) URL ending in {API_ROOT}, got {value!r}")
    return value


def cli() -> argparse.ArgumentParser:
    """Build the Taskforge driver CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    summary = commands.add_parser("report")
    summary.add_argument("output_root")
    summary.add_argument("--since-hours", type=float)
    for name in ("run", "one"):
        command = commands.add_parser(name)
        command.add_argument("--proposals", required=True)
        command.add_argument("--output", required=True)
        command.add_argument("--policy", required=True)
        gateway = command.add_mutually_exclusive_group(required=True)
        gateway.add_argument("--glm-relay-job", type=_relay_job, help="Iris relay job resolving the GLM gateway")
        gateway.add_argument("--glm-base-url", type=_base_url, help=f"Direct GLM gateway URL ending in {API_ROOT}")
        command.add_argument(
            "--controller-url", help="Iris controller URL for sandboxes (defaults to IRIS_CONTROLLER_URL)"
        )
        command.add_argument("--resume-held", action="store_true", help="Explicitly resume published held workpieces")
        if name == "run":
            command.add_argument("--concurrency", type=int, required=True)
            command.add_argument("--buckets", type=int, default=4096)
            command.add_argument("--bucket-range", type=lambda value: tuple(map(int, value.split(":"))))
            command.add_argument("--ranks", type=lambda value: tuple(map(int, value.split(","))), default=())
        else:
            command.add_argument("--die-with-parent", type=int, metavar="FD", help="Exit 143 on EOF of FD")
    return parser


def die_with_parent(lifeline: int) -> None:
    """Exit 143 once ``lifeline`` reads EOF (immediately if the parent already exited)."""
    poller = select.poll()
    poller.register(lifeline, select.POLLIN)
    if poller.poll(0):
        os._exit(143)
    threading.Thread(target=lambda: os.read(lifeline, 1) or os._exit(143), daemon=True).start()


def exit_on_sigterm() -> None:
    """Exit 143 on SIGTERM via both signal handler and non-blocking wakeup-fd watcher thread."""
    signal.signal(signal.SIGTERM, lambda *_: os._exit(143))
    wakeup, woken = os.pipe()
    os.set_blocking(woken, False)
    signal.set_wakeup_fd(woken)

    def watch() -> None:
        while number := os.read(wakeup, 1):
            if number[0] == signal.SIGTERM:
                os._exit(143)

    threading.Thread(target=watch, daemon=True).start()


def main() -> None:
    args = cli().parse_args()
    if threading.current_thread() is threading.main_thread():
        exit_on_sigterm()
        if getattr(args, "die_with_parent", None) is not None:
            die_with_parent(args.die_with_parent)
    configure_logging()
    if args.command == "report":
        configure_coreweave_s3()
        print("\n".join(asyncio.run(report(args.output_root, args.since_hours))))
    elif args.command == "run":
        asyncio.run(run_batch(args))
    else:
        try:
            code = asyncio.run(run_one(args))
        except Exception as error:
            if (code := exit_code(error)) is None:
                raise
            logger.exception("Taskforge workpiece published nothing: %s", OUTCOMES[code][0])
        sys.exit(code)


if __name__ == "__main__":
    main()
