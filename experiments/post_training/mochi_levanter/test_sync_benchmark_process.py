# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the native worker pipes with four CPU subprocesses and no Ray cluster."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.post_training.mochi_levanter.sync_benchmark_process import LearnerHost, serve


def _run_child():
    rank = None

    def handle(method, payload):
        nonlocal rank
        if method == "initialize":
            rank = payload["rank"]
            return os.getpid()
        if method == "train_batch":
            return rank, payload["step"], payload["batch"].context_rank
        if method == "write":
            # Ordinary stdout must never enter the binary response channel.
            print(f"Worker {rank} processing payload", flush=True)
            device = os.environ["CUDA_VISIBLE_DEVICES"]
            path = Path(payload["directory"]) / f"{rank}-{device}"
            path.write_bytes(payload["data"])
        if method == "fail" and rank == 9:
            raise ValueError("failed native rank 9")
        return None

    serve(handle)


def _host():
    return LearnerHost(
        sys.executable,
        timeout_seconds=30,
        runtime_module="experiments.post_training.mochi_levanter.test_sync_benchmark_process",
    )


def test_four_isolated_ranks_receive_large_payload_and_exit(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,1,0,2")
    host = _host()
    payload = bytes(range(256)) * 4096
    try:
        pids = host.request("initialize", {"first_rank": 8})
        assert len(set(pids)) == 4 and os.getpid() not in pids
        shards = tuple(SimpleNamespace(context_rank=i) for i in range(4))
        assert host.request("train_batch", {"step": 17, "shards": shards}) == [
            (8, 17, 0),
            (9, 17, 1),
            (10, 17, 2),
            (11, 17, 3),
        ]
        host.request("write", {"directory": str(tmp_path), "data": payload})
        host.request("shutdown", {})
        assert all(child.process.returncode == 0 for child in host.children)
        for name in ("8-3", "9-1", "10-0", "11-2"):
            assert (tmp_path / name).read_bytes() == payload
    finally:
        host.resources.close()


def test_failure_reaps_other_native_ranks(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    host = _host()
    try:
        host.request("initialize", {"first_rank": 8})
        with pytest.raises(RuntimeError, match="failed native rank 9"):
            host.request("fail", {})
        assert all(child.process.poll() is not None for child in host.children)
    finally:
        host.resources.close()


if __name__ == "__main__":
    _run_child()
