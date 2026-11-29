"""Container memory attribution across mounted cgroup and process namespaces."""

from pathlib import Path

import pytest
import torch

from skyrl_train.utils.fd_monitor import ProcessRole, read_host_memory


@pytest.mark.parametrize("mount_layout", ["host", "subtree", "namespace"])
@pytest.mark.parametrize("version", [1, 2])
def test_host_memory_resolves_container_cap_and_reports_process_rss(tmp_path, monkeypatch, mount_layout, version):
    proc = tmp_path / "proc"
    mount = tmp_path / "cgroup"
    membership = Path(
        "/kubepods.slice/kubepods-burstable.slice/"
        "kubepods-burstable-poddd7742d6_cfe3_4c1a_aea0_31bd0ce521d8.slice/"
        "cri-containerd-3689b53e151ba1f2a4b9e8e52e3034cc245195c942996c21920d3eafc1677d50.scope"
    )
    if mount_layout == "host":
        mount_root = Path("/")
        member = membership / "worker"
        container = mount / membership.relative_to("/")
    elif mount_layout == "subtree":
        mount_root = membership
        member = membership / "worker"
        container = mount
    else:
        mount_root = membership
        member = Path("/")
        container = mount
    (proc / "self").mkdir(parents=True)
    membership_record = f"0::{member}" if version == 2 else f"3:memory:{member}"
    filesystem = "cgroup2 cgroup rw" if version == 2 else "cgroup cgroup rw,memory"
    (proc / "self/cgroup").write_text(membership_record + "\n")
    (proc / "self/mountinfo").write_text(f"3745 3534 0:33 {mount_root} {mount} rw - {filesystem}\n")
    current_file = "memory.current" if version == 2 else "memory.usage_in_bytes"
    limit_file = "memory.max" if version == 2 else "memory.limit_in_bytes"
    worker = container / "worker"
    ranks = worker / "ranks"
    ranks.mkdir(parents=True)
    # The observed CoreWeave /worker has no cap; its container ancestor does.
    (container / current_file).write_text(str(475 * 2**30))
    (container / limit_file).write_text(str(813 * 2**30))
    (container / "cgroup.procs").write_text("")
    (worker / current_file).write_text(str(400 * 2**30))
    (worker / limit_file).write_text("max" if version == 2 else str(2**63 - 4096))
    (worker / "cgroup.procs").write_text("101\n102\n104\n")
    (ranks / "cgroup.procs").write_text("103\n")
    # These unrelated host processes must not appear in the container census.
    if mount != container:
        (mount / "cgroup.procs").write_text("999\n")
    for pid, cmdline, rss_gib in (
        (101, b"ray::skyrl_entrypoint\0", 40),
        (102, b"ray::MegatronPolicyWorkerBase.forward\0", 100),
        (103, b"python\0default_worker.py\0--raylet-ip-address=10.0.0.1\0", 15),
        (999, b"unrelated\0", 500),
    ):
        directory = proc / str(pid)
        directory.mkdir()
        (directory / "status").write_text(f"Name:\tpython\nVmRSS:\t{rss_gib * 2**20} kB\n")
        (directory / "cmdline").write_bytes(cmdline)
    monkeypatch.setattr(
        torch.cuda,
        "host_memory_stats",
        lambda: {"allocated_bytes.current": 3 * 2**30, "active_bytes.current": 2 * 2**30},
    )

    sample = read_host_memory(proc)

    assert sample.cgroup.path == container
    assert sample.cgroup.current_bytes == 475 * 2**30
    assert sample.cgroup.limit_bytes == 813 * 2**30
    assert [(row.pid, row.role, row.rss_bytes) for row in sample.processes] == [
        (101, ProcessRole.DRIVER, 40 * 2**30),
        (102, ProcessRole.POLICY_WORKER, 100 * 2**30),
        (103, ProcessRole.RAY_WORKER, 15 * 2**30),
    ]
    assert sample.unreadable_pids == (104,)
    assert sample.pinned.allocated_bytes == 3 * 2**30
    assert sample.pinned.active_bytes == 2 * 2**30
    assert sample.pinned.error is None
