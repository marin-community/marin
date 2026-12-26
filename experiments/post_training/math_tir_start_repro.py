# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure local-backend sandbox start latency at rollout concurrency.

One node, one image: the preflight unpacks the digest once into the node's
rootfs cache, then ~200 machines start through ``LocalMachineFactory.create_queued``
under the same admission cap and the same two-phase startup split the rollout gets
from Shellbox — the admission-queue wait untimed, the post-queue startup work
bounded by the 600 s budget. The repro drives the factory directly because it
measures both phases; ``rolloutengine``'s own tests cover the same split through
``ShellboxContext``. A distribution that stays well inside the budget with no
timeouts is the evidence that the local backend serves a rollout at this
concurrency.

Usage (inside a privileged Iris task, from a checkout of this branch):

    uv run python experiments/post_training/math_tir_start_repro.py \
        --image ghcr.io/marin-community/rl-data-nemo-skills-sandbox@sha256:... \
        --concurrency 200

The task's ``--disk`` must cover the peak. Only a bwrap overlay start costs its
written bytes: kubelet's du-style accounting charges a reflinked clone the whole
rootfs, so a clone layout needs the cache plus one rootfs per admitted machine,
and the run refuses to start without that room.
"""

import argparse
import asyncio
import base64
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import get_secret
from shellbox.backends.local.images import (
    IMAGE_CACHE_HOME_SUBDIR,
    UNPACK_CACHE_SUBDIR,
    PreparedLocalImage,
    unpack_cached_rootfs,
)
from shellbox.backends.local.machine import LocalMachine, LocalMachineFactory, admission_limit
from shellbox.image import ImageCache, PreparedImage, RegistryImage
from shellbox.machine import Command, MachineSpec, NetworkPolicy

IMAGE_DEFAULT = (
    "ghcr.io/marin-community/rl-data-nemo-skills-sandbox"
    "@sha256:fdf1637dd948d0aacda5c3c3d023273f3b5476cc6dbda24a80715597b66f1b67"
)
PULL_TOKEN_ENV = "GH_GHCR_PULL"
"""The canonical ghcr.io pull credential, projected into task containers by the launch contract."""
STARTUP_BUDGET_SECONDS = 600
"""The rollout's math_tir startup_timeout: the per-start budget the repro must fit inside.

Mirrors the task-machine default in the skyrl-train session config; the repro's
goal is showing starts complete well under it.
"""


REPORTED_FAILURES = 20
"""How many failures the report keeps."""

FAILURE_DETAIL_CHARS = 200
"""How much of a failure's message the report keeps."""

REPORT_NAME = "start-latency.json"
"""The report filename, for the task's output directory and the object-storage copy."""

MACHINE_RESERVATION_MB = 8192
"""One local machine's declared memory, the reservation the admission cap divides the node by."""

MACHINE_MEMORY_FRACTION = 0.5
"""The share of the node the machines may occupy; the rest is the worker's own headroom."""


def _cgroup_memory_mb() -> int | None:
    """This process's cgroup memory limit in MiB, or None when the cgroup sets none."""
    try:
        text = Path("/sys/fs/cgroup/memory.max").read_text().strip()
    except FileNotFoundError:
        return None  # No cgroup v2 limit file: nothing to size the cap from.
    if text == "max":
        return None
    return int(text) // (1024 * 1024)


def percentiles(samples: list[float]) -> dict[str, float]:
    if not samples:
        return {}
    ordered = sorted(samples)

    def at(fraction: float) -> float:
        return ordered[min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))]

    return {
        "count": len(ordered),
        "min": round(ordered[0], 3),
        "p50": round(at(0.50), 3),
        "p90": round(at(0.90), 3),
        "p99": round(at(0.99), 3),
        "max": round(ordered[-1], 3),
        "mean": round(statistics.fmean(ordered), 3),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default=IMAGE_DEFAULT, help="Digest-pinned task image")
    parser.add_argument("--concurrency", type=int, default=200, help="Concurrent machine starts")
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=None,
        help="The admission cap on live machines (default: derived from the pod memory limit)",
    )
    parser.add_argument("--output", default=None, help="Where to write the JSON report")
    parser.add_argument(
        "--pull-token-env",
        default=PULL_TOKEN_ENV,
        help=f"Environment variable holding the ghcr.io pull credential (default {PULL_TOKEN_ENV})",
    )
    parser.add_argument(
        "--s3-output",
        default=None,
        help="Optional s3:// URL prefix; the report is also written to <prefix>/start-latency.json",
    )
    return parser.parse_args()


def _pull_authfile(token_env: str) -> Path | None:
    """Write a private skopeo authfile for the ghcr.io pull credential, or None without one.

    The credential arrives through the standard secret forwarding: a read-only
    file when the task carries ``--secret``, the environment otherwise.
    """
    token = get_secret(token_env) or ""
    if not token:
        return None
    pair = token if ":" in token else f"pull:{token}"
    descriptor, name = tempfile.mkstemp(prefix="skyrl-registry-", suffix=".json")
    authfile = Path(name)
    with os.fdopen(descriptor, "w") as handle:
        json.dump(
            {"auths": {"ghcr.io": {"auth": base64.b64encode(pair.encode()).decode()}}, "credsStore": ""},
            handle,
        )
    return authfile


async def _preflight(cache: ImageCache, cache_directory: Path, image: str) -> tuple[PreparedImage, PreparedLocalImage]:
    """Pull and verify the pinned image, then unpack it once for the node."""
    pull_started = time.monotonic()
    prepared = await asyncio.to_thread(cache.prepare, RegistryImage(reference=image))
    pull_seconds = time.monotonic() - pull_started

    umoci = shutil.which("umoci")
    if umoci is None:
        raise RuntimeError("umoci is required on the repro node")
    unpack_started = time.monotonic()
    cached = await asyncio.to_thread(unpack_cached_rootfs, prepared, cache_directory / UNPACK_CACHE_SUBDIR, Path(umoci))
    unpack_seconds = time.monotonic() - unpack_started
    print(f"preflight: pull/verify {pull_seconds:.1f}s, unpack {unpack_seconds:.1f}s")
    return prepared, cached


def _pod_disk_limit(task_resources: str | None) -> int | None:
    """The pod's ephemeral-storage limit in the task's resource JSON, or None when it sets none."""
    if not task_resources:
        return None
    limit = int(json.loads(task_resources).get("disk_bytes") or 0)
    return limit or None


def _disk_report(
    factory: LocalMachineFactory,
    cached: PreparedLocalImage,
    admission_cap: int,
    disk_limit_bytes: int | None,
) -> dict[str, object]:
    """Check the layout against the pod's disk budget and report how each start spends disk.

    Kubelet sums each file's blocks and dedups only hardlinks, so it charges a
    reflinked clone its whole rootfs: only an overlay's upper directory is new
    disk. A clone layout therefore needs a disk request of one rootfs per
    admitted machine, and the guard fails the run rather than let kubelet kill it.
    """
    temp_root = Path(tempfile.gettempdir())
    cached_bytes = sum(
        entry.stat().st_size for entry in cached.root.rglob("*") if entry.is_file() and not entry.is_symlink()
    )
    per_start = 0 if factory.overlay_supported else cached_bytes
    needed_bytes = cached_bytes + admission_cap * per_start
    free_bytes = shutil.disk_usage(temp_root).free
    budget_bytes = (
        min(limit for limit in (disk_limit_bytes, free_bytes) if limit is not None)
        if (disk_limit_bytes is not None or free_bytes)
        else None
    )
    if budget_bytes is not None and needed_bytes > budget_bytes:
        raise RuntimeError(
            f"Insufficient disk for {admission_cap} concurrent machines: need {needed_bytes / 2**30:.1f} GiB,"
            f" have {budget_bytes / 2**30:.1f} GiB; a host without bwrap overlay support needs a disk"
            " request of one cached rootfs per admitted machine"
        )
    return {
        "cached_rootfs_gib": round(cached_bytes / 2**30, 2),
        "pod_limit_gib": round(disk_limit_bytes / 2**30, 2) if disk_limit_bytes else None,
        "free_gib": round(free_bytes / 2**30, 2),
        "needed_gib": round(needed_bytes / 2**30, 2),
        "clone_mode": "overlay" if factory.overlay_supported else "reflink-clone",
        "cache_st_dev": os.stat(factory.image_cache.directory).st_dev,
        "temp_st_dev": os.stat(temp_root).st_dev,
    }


@dataclass(frozen=True)
class Starts:
    """One run's start measurements."""

    total_wall: float
    succeeded: int
    errors: int
    latency: dict[str, float]
    queue_wait: dict[str, float]
    failures: list[str]

    def as_report(self) -> dict[str, object]:
        return {
            "total_wall": round(self.total_wall, 3),
            "succeeded": self.succeeded,
            "errors": self.errors,
            "latency": self.latency,
            "queue_wait": self.queue_wait,
            "failures": self.failures,
        }


async def _measure_starts(factory: LocalMachineFactory, spec: MachineSpec, concurrency: int) -> Starts:
    """Start ``concurrency`` machines at once and record each one's queue wait and start latency.

    Every start contributes at most one latency sample; a start that fails before
    admission has no queue wait to record, and its error is reported separately.
    """
    latencies: list[float] = []
    queue_waits: list[float] = []
    failures: list[str] = []
    failed_starts: set[int] = set()
    started_all = time.monotonic()

    async def close_quietly(machine: LocalMachine) -> None:
        # A teardown failure must not mask the start-latency report.
        try:
            await machine.close()
        except Exception as error:  # teardown diagnostics only, never fatal here
            failures.append(f"close: {type(error).__name__}: {str(error)[:FAILURE_DETAIL_CHARS]}")

    async def start_one(index: int) -> None:
        started = time.monotonic()
        machine = None
        recorded = False
        # The same two-phase contract Shellbox applies: the admission-queue wait is
        # untimed, and the startup work after the queue releases runs under the
        # budget. Both phases are recorded so the report shows the split paid.
        admitted = asyncio.Event()
        creation = asyncio.create_task(factory.create_queued(spec, admitted))
        waiting = asyncio.create_task(admitted.wait())
        try:
            await asyncio.wait((creation, waiting), return_when=asyncio.FIRST_COMPLETED)
            queue_seconds = time.monotonic() - started
            if creation.done():
                machine = creation.result()
            else:
                async with asyncio.timeout(STARTUP_BUDGET_SECONDS):
                    machine = await asyncio.shield(creation)
            # create resolves only once the keeper is up and the root pivoted.
            # ``elapsed`` spans the queue wait too; the budget covers what follows.
            elapsed = time.monotonic() - started
            latencies.append(elapsed)
            recorded = True
            queue_waits.append(queue_seconds)
            print(f"start {index}: up in {elapsed:.1f}s (queue {queue_seconds:.1f}s)")
            probe = await machine.run(Command(("true",), timeout=60))
            if probe.exit_code != 0:
                failed_starts.add(index)
                detail = probe.stderr.decode(errors="replace")[:FAILURE_DETAIL_CHARS]
                failures.append(f"start {index}: probe exit {probe.exit_code}: {detail}")
        except Exception as error:  # the report names every failure it keeps
            failed_starts.add(index)
            if not recorded:
                latencies.append(time.monotonic() - started)
                recorded = True
            failures.append(f"start {index}: {type(error).__name__}: {str(error)[:FAILURE_DETAIL_CHARS]}")
            if not creation.done():
                creation.cancel()
                try:
                    await creation
                except asyncio.CancelledError:
                    pass
                except Exception as late:  # the creation failed after the start gave up
                    failures.append(
                        f"start {index}: late creation {type(late).__name__}: {str(late)[:FAILURE_DETAIL_CHARS]}"
                    )
        finally:
            waiting.cancel()
            if machine is not None:
                await close_quietly(machine)

    await asyncio.gather(*(start_one(index) for index in range(concurrency)))
    return Starts(
        total_wall=time.monotonic() - started_all,
        succeeded=concurrency - len(failed_starts),
        errors=len(failures),
        latency=percentiles(latencies),
        queue_wait=percentiles(queue_waits),
        failures=failures[:REPORTED_FAILURES],
    )


def _publish(report: dict[str, object], output: Path, s3_output: str | None) -> None:
    """Write the finished report, and its object-storage copy when a prefix is given."""
    output.write_text(json.dumps(report, indent=2))
    if s3_output:
        destination = StoragePath(s3_output) / REPORT_NAME
        destination.write_text(json.dumps(report, indent=2))
        print(f"report written to {destination}")


async def main() -> int:
    args = _parse_args()
    # Line buffering keeps the progress lines visible in the log stream while the
    # run is up; the JSON report is written once every start has finished.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(line_buffering=True)

    output = Path(args.output) if args.output else Path(os.environ.get("IRIS_OUTPUT_DIR", ".") or ".") / REPORT_NAME
    output.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {
        "image": args.image,
        "concurrency": args.concurrency,
        "node": os.uname().nodename,
        "bwrap_overlay_supported": None,
        "preflight": {},
        "starts": {},
    }

    authfile = _pull_authfile(args.pull_token_env)
    if authfile is not None:
        report["authfile"] = str(authfile)
    # The cache root is the OS temp filesystem, so digest trees and clone roots
    # share one filesystem and clones reflink instead of full-copying across mounts.
    cache_directory = Path(tempfile.gettempdir()) / IMAGE_CACHE_HOME_SUBDIR
    prepared, cached = await _preflight(ImageCache(cache_directory, authfile=authfile), cache_directory, args.image)
    report["preflight"] = {"cached_rootfs": str(cached.root)}

    # Size the cap the way a local deployment does: Shellbox's admission_limit over
    # the node's cgroup limit and one machine's reservation.
    node_memory_mb = _cgroup_memory_mb()
    if args.max_concurrent is not None:
        admission_cap = args.max_concurrent
    else:
        # No readable node limit leaves the cap at the requested concurrency.
        sized = admission_limit(node_memory_mb, MACHINE_RESERVATION_MB, MACHINE_MEMORY_FRACTION)
        admission_cap = args.concurrency if sized is None else sized
    factory = LocalMachineFactory(
        max_concurrent_machines=admission_cap,
        image_cache=cache_directory,
        authfile=authfile,
        reflink_required=True,
    )
    report["bwrap_overlay_supported"] = factory.overlay_supported
    report["admission"] = {
        "cap": admission_cap,
        "node_memory_mb": node_memory_mb,
        "machine_reservation_mb": MACHINE_RESERVATION_MB,
    }
    report["disk"] = _disk_report(factory, cached, admission_cap, _pod_disk_limit(os.environ.get("IRIS_TASK_RESOURCES")))

    # A PreparedImage skips re-resolution: the preflight's verified layout is the source.
    spec = MachineSpec(prepared, workdir="", network=NetworkPolicy.DENY)
    starts = await _measure_starts(factory, spec, args.concurrency)
    report["starts"] = starts.as_report()
    _publish(report, output, args.s3_output)

    if authfile is not None:
        authfile.unlink(missing_ok=True)
    print(json.dumps(report, indent=2))
    print(f"\nreport written to {output}")
    return 0 if not starts.errors else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
