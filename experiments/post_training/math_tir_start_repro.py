# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure local-backend sandbox start latency at rollout concurrency.

One node, one image: the preflight unpacks the digest once into the node's
rootfs cache (as the rollout preflight would), then ~200 machines start
through ``LocalMachineFactory`` under the same admission cap and two-phase
startup budget the rollout applies — the admission-queue wait untimed, the
post-queue startup work bounded by the 600 s budget. The distribution answers
whether math_tir can return to the #105 mix: starts must complete well inside
the budget with no timeouts.

Usage (inside a privileged Iris task, from a checkout of this branch):

    uv run python experiments/post_training/math_tir_start_repro.py \
        --image ghcr.io/marin-community/rl-data-nemo-skills-sandbox@sha256:... \
        --concurrency 200

The task's ``--disk`` must cover the peak: every live machine's clone counts
its full rootfs size against the pod's ephemeral-storage limit (du-style
accounting counts reflinked files whole), and the cache and the clone targets
sit on different pod mounts, so copies may not reflink at all.
"""

import argparse
import asyncio
import base64
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import get_secret
from shellbox.backends.local.images import IMAGE_CACHE_HOME_SUBDIR, UNPACK_CACHE_SUBDIR, unpack_cached_rootfs
from shellbox.backends.local.machine import LocalMachine, LocalMachineFactory
from shellbox.image import ImageCache, RegistryImage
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


def percentiles(samples: list[float]) -> dict[str, float]:
    if not samples:
        return {}
    ordered = sorted(samples)

    def at(fraction: float) -> float:
        return ordered[min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))]

    return {
        "count": len(ordered),
        "min_s": round(ordered[0], 3),
        "p50_s": round(at(0.50), 3),
        "p90_s": round(at(0.90), 3),
        "p99_s": round(at(0.99), 3),
        "max_s": round(ordered[-1], 3),
        "mean_s": round(statistics.fmean(ordered), 3),
    }


def reflink_supported(source: Path, target: Path) -> bool:
    """Whether a copy from ``source`` to ``target`` can reflink.

    The probe copies in the real direction — the cached rootfs's filesystem to
    the clone targets' — because ``cp --reflink=auto`` silently falls back to a
    full copy when the two ends sit on different filesystems, which is the case
    an Iris task's layout produces (cache under ``$HOME`` on the container's
    writable layer, clone targets under ``/tmp`` on an emptyDir).
    """
    source_file = source / "shellbox-reflink-probe"
    target_file = target / "shellbox-reflink-probe-copy"
    source_file.write_text("probe")
    try:
        result = subprocess.run(
            ["cp", "--reflink=always", str(source_file), str(target_file)], capture_output=True, text=True
        )
        return result.returncode == 0
    finally:
        source_file.unlink(missing_ok=True)
        target_file.unlink(missing_ok=True)


async def main() -> int:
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
    args = parser.parse_args()

    # The report must survive a mid-run kill: the container's stdout is
    # block-buffered on a pipe, so an unflushed buffer is lost with the pod.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(line_buffering=True)

    output = (
        Path(args.output) if args.output else Path(os.environ.get("IRIS_OUTPUT_DIR", ".") or ".") / "start-latency.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    report: dict[str, object] = {
        "image": args.image,
        "concurrency": args.concurrency,
        "node": os.uname().nodename,
        "bwrap_overlay_supported": None,
        "preflight": {},
        "starts": {},
    }

    # The pull credential arrives through the standard secret forwarding: a
    # read-only file when the task carries --secret, the environment otherwise.
    token = get_secret(args.pull_token_env) or ""
    authfile = None
    if token:
        # The same skopeo authfile shape the task factory writes for a private pull.
        pair = token if ":" in token else f"pull:{token}"
        descriptor, name = tempfile.mkstemp(prefix="skyrl-registry-", suffix=".json")
        authfile = Path(name)
        with os.fdopen(descriptor, "w") as handle:
            json.dump(
                {"auths": {"ghcr.io": {"auth": base64.b64encode(pair.encode()).decode()}}, "credsStore": ""},
                handle,
            )
        report["authfile"] = str(authfile)

    cache_directory = Path.home() / IMAGE_CACHE_HOME_SUBDIR
    cache = ImageCache(cache_directory, authfile=authfile)

    # Preflight, untimed: pull/verify, then the node's once-per-digest unpack.
    pull_started = time.monotonic()
    prepared = await asyncio.to_thread(cache.prepare, RegistryImage(reference=args.image))
    pull_seconds = time.monotonic() - pull_started

    umoci = shutil.which("umoci")
    if umoci is None:
        raise RuntimeError("umoci is required on the repro node")

    unpack_started = time.monotonic()
    cached = await asyncio.to_thread(unpack_cached_rootfs, prepared, cache_directory / UNPACK_CACHE_SUBDIR, Path(umoci))
    unpack_seconds = time.monotonic() - unpack_started
    report["preflight"] = {
        "pull_or_verify_s": round(pull_seconds, 3),
        "unpack_s": round(unpack_seconds, 3),
        "cached_rootfs": str(cached.root),
    }

    # The admission cap mirrors production's local_admission_limit: half the
    # pod's memory limit divided by one machine's reservation. 200 concurrent
    # starts is a storm the cap exists to prevent, so the repro's starts queue
    # at the same boundary production's do.
    def admission_limit() -> int:
        """The concurrent-machine cap, from the pod's memory limit and a 4 GiB reservation."""
        if args.max_concurrent is not None:
            return args.max_concurrent
        raw = os.environ.get("IRIS_TASK_RESOURCES")
        try:
            resources = json.loads(raw) if raw else {}
            memory_bytes = int(resources.get("memory_bytes") or 0)
        except (ValueError, TypeError):
            memory_bytes = 0
        if memory_bytes <= 0:
            return 8
        return max(1, memory_bytes // 2 // (4 * 1024**3))

    admission_cap = admission_limit()

    factory = LocalMachineFactory(max_concurrent_machines=admission_cap, image_cache=cache_directory, authfile=authfile)
    report["bwrap_overlay_supported"] = factory.overlay_supported
    report["admission_cap"] = admission_cap

    # Disk guard: every live machine's clone counts its full rootfs size against
    # the task pod's ephemeral-storage limit (du-style accounting charges
    # reflinked files whole), and a cross-filesystem clone fallback costs the
    # same full copy with real write bandwidth. The bound is therefore the pod's
    # own limit, not the node's free space: a task that crosses its limit is
    # killed by kubelet mid-run, not by this guard.
    def task_disk_limit() -> int | None:
        """The pod's ephemeral-storage limit from IRIS_TASK_RESOURCES, or None outside Iris."""
        raw = os.environ.get("IRIS_TASK_RESOURCES")
        if not raw:
            return None
        try:
            resources = json.loads(raw)
            limit = int(resources.get("disk_bytes") or 0)
            return limit or None
        except (ValueError, TypeError):
            return None

    temp_root = Path(tempfile.gettempdir())
    # The probe's source sits in the cache directory — the same filesystem the
    # cached rootfs lives on — never inside the read-only cached tree itself.
    fast_clones = reflink_supported(cache_directory, temp_root)
    cached_bytes = sum(
        entry.stat().st_size for entry in cached.root.rglob("*") if entry.is_file() and not entry.is_symlink()
    )
    per_start = 0 if factory.overlay_supported else cached_bytes
    needed_bytes = cached_bytes + admission_cap * per_start
    limit_bytes = task_disk_limit()
    free_bytes = shutil.disk_usage(temp_root).free
    report["disk"] = {
        "cached_rootfs_gib": round(cached_bytes / 2**30, 2),
        "pod_limit_gib": round(limit_bytes / 2**30, 2) if limit_bytes else None,
        "free_gib": round(free_bytes / 2**30, 2),
        "needed_gib": round(needed_bytes / 2**30, 2),
        "clone_mode": "overlay" if factory.overlay_supported else ("reflink" if fast_clones else "full-copy"),
        "reflink_supported": None if factory.overlay_supported else fast_clones,
    }
    budget_bytes = (
        min((limit for limit in (limit_bytes, free_bytes) if limit is not None), default=None)
        if (limit_bytes or free_bytes)
        else None
    )
    if budget_bytes is not None and needed_bytes > budget_bytes:
        raise RuntimeError(
            f"Insufficient disk for {admission_cap} concurrent machines: need {needed_bytes / 2**30:.1f} GiB,"
            f" have {budget_bytes / 2**30:.1f} GiB"
        )

    spec = MachineSpec(
        # A PreparedImage skips re-resolution: the preflight's verified layout is the source.
        prepared,
        workdir="",
        network=NetworkPolicy.DENY,
    )

    latencies: list[float] = []
    queue_waits: list[float] = []
    failures: list[str] = []
    started_all = time.monotonic()

    async def close_quietly(machine: LocalMachine) -> None:
        # A teardown failure must not mask the start-latency report.
        try:
            await machine.close()
        except Exception as error:  # teardown diagnostics only, never fatal here
            failures.append(f"close: {type(error).__name__}: {str(error)[:200]}")

    async def start_one(index: int) -> None:
        started = time.monotonic()
        machine = None
        # The same two-phase contract the rollout applies (rolloutengine's
        # _start_within_budget): the admission-queue wait is untimed, and the
        # startup work after the queue releases runs under the budget. Both
        # phases are recorded so the report shows the split the contract pays.
        queue_released = asyncio.get_running_loop().create_future()
        creation = asyncio.create_task(factory.create(spec))
        creation.queue_released = queue_released  # type: ignore[attr-defined]
        try:
            await asyncio.wait({creation, queue_released}, return_when=asyncio.FIRST_COMPLETED)
            queued_at = time.monotonic()
            if creation.done():
                machine = creation.result()
                queue_seconds = queued_at - started
            else:
                queue_seconds = queued_at - started
                async with asyncio.timeout(STARTUP_BUDGET_SECONDS):
                    machine = await asyncio.shield(creation)
            # create resolves only once the keeper is up and the root pivoted:
            # this is the latency the rollout startup budget pays.
            elapsed = time.monotonic() - started
            latencies.append(elapsed)
            queue_waits.append(queue_seconds)
            print(f"start {index}: up in {elapsed:.1f}s (queue {queue_seconds:.1f}s)")
            probe = await machine.run(Command(("true",), timeout=60))
            if probe.exit_code != 0:
                detail = probe.stderr.decode(errors="replace")[:200]
                failures.append(f"start {index}: probe exit {probe.exit_code}: {detail}")
        except Exception as error:  # the report names every failure
            latencies.append(time.monotonic() - started)
            failures.append(f"start {index}: {type(error).__name__}: {str(error)[:200]}")
            if not creation.done():
                creation.cancel()
                try:
                    await creation
                except (asyncio.CancelledError, Exception):
                    pass
        finally:
            if machine is not None:
                await close_quietly(machine)

    await asyncio.gather(*(start_one(index) for index in range(args.concurrency)))
    total_seconds = time.monotonic() - started_all

    report["starts"] = {
        "total_wall_s": round(total_seconds, 3),
        "succeeded": args.concurrency - len(failures),
        "failed": len(failures),
        "latency_s": percentiles(latencies),
        "queue_wait_s": percentiles(queue_waits),
        "failures": failures[:20],
    }

    output.write_text(json.dumps(report, indent=2))
    if args.s3_output:
        destination = StoragePath(args.s3_output) / "start-latency.json"
        destination.write_text(json.dumps(report, indent=2))
        print(f"report written to {destination}")
    if authfile is not None:
        authfile.unlink(missing_ok=True)
    print(json.dumps(report, indent=2))
    print(f"\nreport written to {output}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
