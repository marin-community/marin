# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the rank exporter in the same isolated process environment as a learner."""

import json
import os
import socket
import subprocess
import sys

import pytest
from rigging import telemetry
from rigging.testing import RecordingTelemetryTransport, use_telemetry_transport

from experiments.post_training.mochi_levanter.sync_benchmark_process import native_environment


def test_rank_observations_flush_failures_and_preserve_identity():
    env = native_environment(sys.executable, "")
    env.pop("SKYRL_EXECUTION_UID", None)
    env.update(
        SKYRL_TELEMETRY_ENDPOINT="http://finelog.test/v1/telemetry",
        SKYRL_RUN_ID="ppo-test",
        IRIS_ATTEMPT_UID="attempt-1",
        IRIS_TASK_ID="/owner/ppo/5:0",
    )
    output = subprocess.check_output([sys.executable, __file__], env=env, text=True)
    resources, records, first, second, failures, has_ray, pid = json.loads(output)
    assert not has_ray
    for resource in resources:
        assert resource["service"] == "marinskyrl"
        assert (
            resource["attributes"].items()
            >= {
                "host": socket.gethostname(),
                "run_id": "ppo-test",
                "execution_uid": "iris:attempt-1",
                "role": "worker",
                "process_uid": f"{socket.gethostname()}:{pid}",
                "job_id": "/owner/ppo",
                "task_id": "/owner/ppo/5",
                "attempt": "0",
            }.items()
        )
    assert not any(row["name"] == "terminal" for row in records[:second])
    assert records[-1]["name"] == "terminal"
    # Each completed PPO step and shutdown report one snapshot, regardless of detailed spans.
    for interval in (records[:first], records[first:second], records[second:]):
        for counter in ("telemetry_lost_records", "telemetry_rejected_records"):
            (snapshot,) = [row for row in interval if row["name"] == counter]
            assert snapshot["value"] == 0
            assert snapshot["attributes"]["source_temporality"] == "cumulative_snapshot"
    assert {row["attributes"]["phase"] for row in failures} == {"ppo_train", "levanter_compile", "ppo_train_residual"}
    phases = [row for row in records if row["name"] == "phase_duration_seconds"]
    assert {row["attributes"]["step"] for row in phases} == {"7", "8"}
    for row in phases:
        attrs = row["attributes"]
        assert attrs["rank"] == "23" and attrs["role"] == "worker" and attrs["backend"] == "levanter"
        assert attrs["clock_domain"] == "rank_wall" and attrs["root"] == "ppo_train"
        assert attrs["outcome"] == ("failure" if attrs["step"] == "8" else "success")
        assert attrs.get("parent") == (None if attrs["phase"] == "ppo_train" else "ppo_train")
    durations = {row["attributes"]["phase"]: row["value"] for row in phases if row["attributes"]["step"] == "7"}
    assert durations["ppo_train"] == pytest.approx(
        durations["levanter_pack"] + durations["levanter_update"] + durations["ppo_train_residual"]
    )
    (memory,) = [row for row in records if row["name"] == "cuda_memory_observation"]
    assert (
        memory["attributes"].items()
        >= {
            "gpu_uuid": "gpu-23",
            "rank": "23",
            "worker_role": "policy",
            "step": "7",
            "phase": "ppo_train",
            "peak_scope": "process_lifetime",
            "allocator_backend": "jax",
        }.items()
    )
    assert memory["body"] == {
        "allocated_bytes": 20,
        "peak_allocated_bytes": 42,
        "device_free_bytes": 16,
        "device_total_bytes": 80,
    }


if __name__ == "__main__":
    # These vendor modules are on the native subprocess's staged PYTHONPATH.
    from skyrl_train.telemetry import WORKER_ROLE, process_telemetry

    from experiments.post_training.mochi_levanter.training_observability import ppo_timing, record_ppo_memory

    transport = RecordingTelemetryTransport()
    with pytest.MonkeyPatch.context() as patch:
        use_telemetry_transport(patch, transport)
        with process_telemetry(WORKER_ROLE):
            with ppo_timing(rank=23, step=6, enabled=False):
                pass
            assert telemetry.flush()
            first = len(transport.records)
            with ppo_timing(rank=23, step=7, enabled=True) as timing:
                with timing.span("levanter_pack"):
                    pass
                with timing.span("levanter_update"):
                    pass
                record_ppo_memory(
                    rank=23,
                    step=7,
                    gpu_uuid="gpu-23",
                    stats={"bytes_in_use": 20, "peak_bytes_in_use": 42, "bytes_limit": 64},
                    device_memory=(16, 80),
                )
            assert telemetry.flush()
            second = len(transport.records)
            with pytest.raises(ValueError, match="failed to compile"):
                with ppo_timing(rank=23, step=8, enabled=True) as timing:
                    with timing.span("levanter_compile"):
                        raise ValueError("failed to compile")
            # A failure can trigger a kill as soon as the subprocess returns its error.
            flushed = [row for row in transport.records if row["attributes"].get("step") == "8"]
    print(
        json.dumps([transport.resources, transport.records, first, second, flushed, "ray" in sys.modules, os.getpid()])
    )
