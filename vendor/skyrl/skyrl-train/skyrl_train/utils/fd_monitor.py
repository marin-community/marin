"""Sample process file descriptors and container host-memory attribution."""

from __future__ import annotations

import json
import logging
import os
import resource
import socket
import threading
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

DEFAULT_FD_MONITOR_INTERVAL = 120  # 2 minutes


def _get_fd_usage() -> tuple:
    """Get current file descriptor usage.

    Returns:
        Tuple of (current_open_fds, soft_limit, hard_limit, percent_used).
        Returns (-1, -1, -1, 0.0) on any failure (e.g. /proc unavailable).
    """
    try:
        pid = os.getpid()
        fd_dir = Path(f"/proc/{pid}/fd")
        if fd_dir.exists():
            current_fds = len(list(fd_dir.iterdir()))
        else:
            # Fallback for non-Linux systems (no /proc) — count via fstat.
            current_fds = 0
            for fd in range(1024):
                try:
                    os.fstat(fd)
                    current_fds += 1
                except OSError:
                    pass

        soft_limit, hard_limit = resource.getrlimit(resource.RLIMIT_NOFILE)
        percent_used = (current_fds / soft_limit * 100) if soft_limit > 0 else 0
        return current_fds, soft_limit, hard_limit, percent_used
    except Exception:
        return -1, -1, -1, 0.0


def _get_mem_usage() -> tuple:
    """Get this process's RSS + system available memory (Linux /proc).

    Added 2026-05-28 to test the OOM hypothesis: the driver aborts in
    `uv__epoll_ctl_prep` with plenty of FD headroom, so the suspected cause is
    host memory exhaustion (ENOMEM), not file descriptors. Self-contained
    (no psutil) — reads /proc directly.

    Returns:
        Tuple of (rss_kb, mem_avail_kb, mem_total_kb, system_percent_used).
        Returns (-1, -1, -1, 0.0) on any failure (e.g. /proc unavailable).
    """
    try:
        rss_kb = -1
        with open(f"/proc/{os.getpid()}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_kb = int(line.split()[1])
                    break
        mem_avail_kb = mem_total_kb = -1
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    mem_avail_kb = int(line.split()[1])
                elif line.startswith("MemTotal:"):
                    mem_total_kb = int(line.split()[1])
        system_pct = (mem_total_kb - mem_avail_kb) / mem_total_kb * 100 if mem_total_kb > 0 else 0.0
        return rss_kb, mem_avail_kb, mem_total_kb, system_pct
    except Exception:
        return -1, -1, -1, 0.0


class ProcessRole(StrEnum):
    DRIVER = "driver"
    POLICY_WORKER = "policy_worker"
    RAY_WORKER = "ray_worker"
    RAYLET = "raylet"
    PLASMA = "plasma"
    OTHER = "other"


@dataclass(frozen=True)
class MemoryCgroup:
    member: Path
    mount: Path
    version: str


@dataclass(frozen=True)
class PinnedMemory:
    allocated_bytes: int | None
    active_bytes: int | None
    error: str | None


@dataclass(frozen=True)
class CgroupMemory:
    path: Path
    current_bytes: int
    limit_bytes: int | None


@dataclass(frozen=True)
class ProcessMemory:
    pid: int
    role: ProcessRole
    rss_bytes: int


@dataclass(frozen=True)
class HostMemory:
    cgroup: CgroupMemory | None
    processes: tuple[ProcessMemory, ...]
    unreadable_pids: tuple[int, ...]
    pinned: PinnedMemory


def _mount_path(raw: str) -> Path:
    # mountinfo escapes whitespace and backslashes with octal sequences.
    for escaped, value in ((r"\040", " "), (r"\011", "\t"), (r"\012", "\n"), (r"\134", "\\")):
        raw = raw.replace(escaped, value)
    return Path(raw)


def _memory_cgroups(proc_root: Path) -> Iterator[MemoryCgroup]:
    try:
        memberships = (proc_root / "self/cgroup").read_text().splitlines()
        mounts = (proc_root / "self/mountinfo").read_text().splitlines()
    except OSError:
        return
    for membership in memberships:
        _, controllers, relative = membership.split(":", 2)
        version = "v2" if not controllers else "v1"
        if version == "v1" and "memory" not in controllers.split(","):
            continue
        for mount in mounts:
            before, after = mount.split(" - ", 1)
            fields, filesystem = before.split(), after.split()
            if filesystem[0] != ("cgroup2" if version == "v2" else "cgroup"):
                continue
            if version == "v1" and "memory" not in filesystem[2].split(","):
                continue
            root, target = _mount_path(fields[3]), _mount_path(fields[4])
            member = Path(relative)
            if member.is_relative_to(root):
                yield MemoryCgroup(target / member.relative_to(root), target, version)
            elif member == Path("/"):
                # A cgroup namespace can expose its own membership as root.
                yield MemoryCgroup(target, target, version)


def read_cgroup_memory(proc_root: Path = Path("/proc")) -> CgroupMemory | None:
    """Read the current cgroup, accounting at its tightest visible memory cap."""
    for location in _memory_cgroups(proc_root):
        usage_file, limit_file = (
            ("memory.current", "memory.max")
            if location.version == "v2"
            else ("memory.usage_in_bytes", "memory.limit_in_bytes")
        )
        selected = None
        path = location.member
        while True:
            try:
                current = int((path / usage_file).read_text())
                raw_limit = (path / limit_file).read_text().strip()
                limit = None if raw_limit == "max" else int(raw_limit)
                if location.version == "v1" and limit is not None and limit > 1 << 50:
                    limit = None
                candidate = CgroupMemory(path, current, limit)
                if selected is None or (
                    limit is not None and (selected.limit_bytes is None or limit <= selected.limit_bytes)
                ):
                    selected = candidate
            except OSError:
                # A mount root may lack controller files.
                pass
            if path == location.mount:
                break
            path = path.parent
        if selected is not None:
            return selected
    return None


def _process_role(cmdline: str) -> ProcessRole:
    command = cmdline.lower()
    executable = Path(command.partition(" ")[0]).name
    if executable == "raylet":
        return ProcessRole.RAYLET
    if executable == "plasma_store_server":
        return ProcessRole.PLASMA
    if "policyworker" in command or "policy_worker" in command:
        return ProcessRole.POLICY_WORKER
    if any(name in command for name in ("skyrl_entrypoint", "rolloutcoordinator", "rollout_coordinator")):
        return ProcessRole.DRIVER
    if "ray::" in command or "default_worker.py" in command:
        return ProcessRole.RAY_WORKER
    return ProcessRole.OTHER


def _pinned_memory() -> PinnedMemory:
    try:
        import torch  # Optional for driver-only FD monitoring.

        stats = torch.cuda.host_memory_stats()
    except (ImportError, RuntimeError) as error:
        return PinnedMemory(None, None, type(error).__name__)
    if not stats:
        return PinnedMemory(None, None, "allocator_stats_unavailable")
    return PinnedMemory(int(stats["allocated_bytes.current"]), int(stats["active_bytes.current"]), None)


def read_host_memory(proc_root: Path = Path("/proc")) -> HostMemory:
    """Read per-PID RSS in the accounted cgroup and this worker's pinned allocator."""
    cgroup = read_cgroup_memory(proc_root)
    pids: set[int] = set()
    if cgroup is not None:
        for process_file in cgroup.path.rglob("cgroup.procs"):
            try:
                pids.update(int(value) for value in process_file.read_text().split())
            except OSError:
                # A child cgroup can disappear while the sample is collected.
                continue
    processes = []
    unreadable = []
    for pid in sorted(pids):
        try:
            status = (proc_root / str(pid) / "status").read_text()
            rss = next((int(line.split()[1]) * 1024 for line in status.splitlines() if line.startswith("VmRSS:")), None)
            if rss is None:
                unreadable.append(pid)
                continue
            cmdline = (proc_root / str(pid) / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
            processes.append(ProcessMemory(pid, _process_role(cmdline), rss))
        except OSError:
            unreadable.append(pid)
    return HostMemory(cgroup, tuple(processes), tuple(unreadable), _pinned_memory())


def _get_shm_bytes() -> int:
    try:
        stats = os.statvfs("/dev/shm")
        return (stats.f_blocks - stats.f_bfree) * stats.f_frsize
    except OSError:
        return -1


def _log_host_ram_breakdown(peaks: dict | None = None) -> None:
    sample = read_host_memory()
    buckets = {role: 0 for role in ProcessRole}
    for process in sample.processes:
        buckets[process.role] += process.rss_bytes
    if peaks is not None:
        peaks["bd_workers_kb"] = max(peaks.get("bd_workers_kb", 0), buckets[ProcessRole.POLICY_WORKER] // 1024)
    record = {
        "node": socket.gethostname(),
        "sampler_pid": os.getpid(),
        "cgroup": asdict(sample.cgroup) if sample.cgroup is not None else None,
        "processes": [asdict(process) for process in sample.processes],
        "rss_by_role_bytes": buckets,
        "unreadable_pids": sample.unreadable_pids,
        "shm_bytes": _get_shm_bytes(),
        "policy_pinned_bytes": sample.pinned.allocated_bytes,
        "policy_pinned_active_bytes": sample.pinned.active_bytes,
        "pinned_error": sample.pinned.error,
    }
    # RSS can count shared pages more than once. Pinned bytes are for sampler_pid,
    # not the sum across all policy ranks; neither is additive to cgroup usage.
    print(f"[fd-monitor] [{time.strftime('%H:%M:%S')}] HOST_RAM_BREAKDOWN {json.dumps(record, default=str)}", flush=True)


def _log_status(peaks: dict | None = None, breakdown: bool = False) -> None:
    """Log current file descriptor status with the [fd-monitor] prefix.

    When ``breakdown`` is True, ALSO emit the ``HOST_RAM_BREAKDOWN`` attribution
    line (cgroup total bucketed across pids + shm + pinned). ``breakdown`` is
    enabled by ``trainer.policy.host_memory_monitor`` on policy workers;
    driver FD monitors do not emit the process census."""
    current, soft, hard, percent = _get_fd_usage()

    if current < 0:
        print("[fd-monitor] Unable to read file descriptor usage", flush=True)
        return

    if percent >= 90:
        level = "CRITICAL"
    elif percent >= 75:
        level = "WARNING"
    elif percent >= 50:
        level = "INFO"
    else:
        level = "OK"

    timestamp = time.strftime("%H:%M:%S")
    print(
        f"[fd-monitor] [{timestamp}] {level}: {current:,} / {soft:,} FDs open "
        f"({percent:.1f}% of soft limit, hard limit: {hard:,})",
        flush=True,
    )

    if percent >= 75:
        print(
            "[fd-monitor] Consider reducing --n_concurrent or increasing ulimit -n",
            flush=True,
        )

    # Memory telemetry (RSS + system available) — the suspected cause of the
    # driver SIGABRT once FDs were ruled out (see
    # agent_logs/2026-05-28_fresh_a3_chain_crash_not_fd.md).
    rss_kb, avail_kb, total_kb, sys_pct = _get_mem_usage()
    if rss_kb >= 0 and total_kb > 0:
        if sys_pct >= 95:
            mlevel = "CRITICAL"
        elif sys_pct >= 85:
            mlevel = "WARNING"
        elif sys_pct >= 70:
            mlevel = "INFO"
        else:
            mlevel = "OK"
        gib = 1048576.0  # KiB per GiB
        # Track the peak RSS across the process lifetime (the number that matters
        # for a cgroup-OOM post-mortem — the instantaneous sample rarely catches
        # the exact pre-kill peak).
        peak_str = ""
        if peaks is not None:
            peaks["rss_kb"] = max(peaks.get("rss_kb", 0), rss_kb)
            peak_str = f", peak RSS {peaks['rss_kb'] / gib:.2f} GiB"
        print(
            f"[fd-monitor] [{timestamp}] {mlevel}: RSS {rss_kb / gib:.2f} GiB{peak_str} | "
            f"node mem {(total_kb - avail_kb) / gib:.1f}/{total_kb / gib:.1f} GiB used "
            f"({sys_pct:.1f}%), avail {avail_kb / gib:.1f} GiB",
            flush=True,
        )
        if sys_pct >= 85:
            print(
                "[fd-monitor] Node memory pressure HIGH — consider reducing "
                "harbor.n_concurrent_trials / trainer.rollout_buffer.max_in_flight",
                flush=True,
            )

    # CGROUP telemetry — the ACTUAL binding cap on CoreWeave (the `--memory`
    # limit is smaller than the node's physical RAM, so `node mem` above never
    # sees the wall that OOM-kills the pod). This is the decisive host-RAM signal
    # for the 80B GDN-scan policy-node OOM.
    gib_b = 1073741824.0  # bytes per GiB
    cgroup = read_cgroup_memory()
    cg_cur = cgroup.current_bytes if cgroup is not None else -1
    cg_max = cgroup.limit_bytes if cgroup is not None and cgroup.limit_bytes is not None else -1
    if cg_cur >= 0:
        cg_peak_str = ""
        if peaks is not None:
            peaks["cg_cur"] = max(peaks.get("cg_cur", 0), cg_cur)
            cg_peak_str = f", peak {peaks['cg_cur'] / gib_b:.2f} GiB"
        if cg_max > 0:
            cg_pct = cg_cur / cg_max * 100
            if cg_pct >= 95:
                clevel = "CRITICAL"
            elif cg_pct >= 85:
                clevel = "WARNING"
            elif cg_pct >= 70:
                clevel = "INFO"
            else:
                clevel = "OK"
            print(
                f"[fd-monitor] [{timestamp}] {clevel}: cgroup mem "
                f"{cg_cur / gib_b:.2f}/{cg_max / gib_b:.2f} GiB ({cg_pct:.1f}% of cap)"
                f"{cg_peak_str}",
                flush=True,
            )
            if cg_pct >= 85:
                print(
                    "[fd-monitor] CGROUP memory pressure HIGH — approaching the "
                    "--memory cap; OOM-kill imminent (reduce policy ranks/node, "
                    "GDN scan working set, or n_concurrent_trials)",
                    flush=True,
                )
        else:
            print(
                f"[fd-monitor] [{timestamp}] OK: cgroup mem {cg_cur / gib_b:.2f} GiB (no cap){cg_peak_str}",
                flush=True,
            )

    # Host-RAM allocation BREAKDOWN — only on the gated policy-worker monitor
    # (breakdown=True). This is the decisive signal for the 80B gs1 host-RAM OOM:
    # WHICH bucket (policy workers / plasma / shm / pinned / ...) holds the ~750 GiB.
    if breakdown:
        try:
            _log_host_ram_breakdown(peaks)
        except Exception:  # Telemetry must not interrupt training.
            logging.getLogger(__name__).exception("Unable to sample host-memory attribution")


def _run(stop_event: threading.Event, interval: int, breakdown: bool = False) -> None:
    """Background thread loop: log immediately, then every `interval` seconds.

    Maintains a per-thread ``peaks`` dict so each sample can report the running
    peak RSS + peak cgroup usage (the numbers that matter for a cgroup-OOM
    post-mortem — the instantaneous sample rarely lands on the pre-kill peak).
    ``breakdown`` is threaded to ``_log_status`` (policy-worker monitor only).
    """
    peaks: dict = {}
    _log_status(peaks, breakdown)
    while not stop_event.is_set():
        stop_event.wait(interval)
        if not stop_event.is_set():
            _log_status(peaks, breakdown)


def start_fd_monitor(interval_seconds: int = DEFAULT_FD_MONITOR_INTERVAL, breakdown: bool = False) -> threading.Event:
    """Start a daemon thread that periodically logs FD usage of this process.

    Self-contained and best-effort: never raises into the caller. Intended to
    run once in the driver, or once per policy host when attribution is enabled.

    Args:
        interval_seconds: How often to log FD usage (default: 120s). A value
            <= 0 disables the monitor (no-op).
        breakdown: When True, ALSO emit the ``HOST_RAM_BREAKDOWN`` cgroup
            allocation-attribution line each sample. Passed True only by the
            policy-worker monitor; driver monitors keep the default False.

    Returns:
        The threading.Event used to stop the loop. Set it to stop early; the
        thread is a daemon so it does not need to be joined for shutdown.
    """
    stop_event = threading.Event()
    if interval_seconds <= 0:
        print("[fd-monitor] Disabled (interval <= 0)", flush=True)
        return stop_event

    thread = threading.Thread(
        target=_run,
        args=(stop_event, interval_seconds, breakdown),
        daemon=True,
        name="fd-monitor",
    )
    thread.start()
    print(f"[fd-monitor] Started monitoring (every {interval_seconds}s)", flush=True)
    return stop_event
