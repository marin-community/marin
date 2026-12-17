# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
from dataclasses import replace

import pytest
from rigging import telemetry
from rigging.testing import RecordingTelemetryTransport, use_telemetry_transport

from skyrl_train.inference_engines.vllm.stats import (
    InferenceStatsSnapshot,
    VLLMCumulativeStats,
    VLLMCurrentStats,
    VLLMEngineActivity,
    VLLMEngineActivitySnapshot,
    VLLMEngineStatsSnapshot,
    VLLMIntervalStats,
)
from skyrl_train.inference_observability import FinelogInferenceMetricsSink


def test_inference_activity_tracks_serving_time_with_overlapping_requests(monkeypatch):
    second = 0
    monkeypatch.setattr("time.monotonic_ns", lambda: second * 10**9)
    monkeypatch.setattr("time.time_ns", lambda: second * 10**9)
    activity = VLLMEngineActivity()
    pending = set()
    admit = activity.observe_requests(pending.add, lambda: bool(pending))
    finish = activity.observe_requests(pending.remove, lambda: bool(pending))

    second = 3
    admit("first")
    second = 4
    admit("second")
    second = 5
    finish("first")
    second = 7
    activity.set_ready(False)
    second = 8
    assert activity.snapshot() == VLLMEngineActivitySnapshot(7, 3, 8_000)
    assert activity.snapshot() == VLLMEngineActivitySnapshot(7, 3, 8_001)

    second = 10
    activity.set_ready(True)
    second = 11

    def abort_last():
        pending.remove("second")
        raise RuntimeError("native abort failed after removing the request")

    abort = activity.observe_requests(abort_last, lambda: bool(pending))
    with pytest.raises(RuntimeError, match="native abort failed"):
        abort()
    second = 13
    assert activity.snapshot() == VLLMEngineActivitySnapshot(10, 5, 13_000)


@pytest.mark.asyncio
async def test_inference_activity_recovers_after_an_unconfirmed_transition(monkeypatch):
    second = 0
    sleeping = False
    monkeypatch.setattr("time.monotonic_ns", lambda: second * 10**9)
    monkeypatch.setattr("skyrl_train.inference_engines.vllm.stats._ACTIVITY_READINESS_TIMEOUT_SECONDS", 0)
    activity = VLLMEngineActivity()

    async def is_sleeping():
        return sleeping

    async def reject_pause():
        raise RuntimeError("native pause rejected")

    async def cancel_pause():
        raise asyncio.CancelledError

    async def unavailable_status():
        await asyncio.Event().wait()

    second = 2
    with pytest.raises(RuntimeError, match="native pause rejected"):
        await activity.suspend(reject_pause(), is_sleeping)
    second = 3
    with pytest.raises(asyncio.CancelledError):
        await activity.suspend(cancel_pause(), is_sleeping)
    second = 4
    await activity.refresh_readiness(unavailable_status)
    second = 6
    sleeping = True
    await activity.refresh_readiness(is_sleeping)
    second = 8
    sleeping = False
    await activity.refresh_readiness(is_sleeping)
    second = 10
    observed = activity.snapshot()
    assert (observed.ready_seconds, observed.idle_seconds) == (6, 6)


def test_finelog_publishes_each_activity_pair_in_a_stable_series(monkeypatch):
    transport = RecordingTelemetryTransport()
    use_telemetry_transport(monkeypatch, transport)
    telemetry.configure(
        endpoint="http://finelog/v1/telemetry",
        service="marinskyrl",
        attributes={"run_id": "control", "execution_uid": "iris:attempt"},
    )
    try:
        engine = VLLMEngineStatsSnapshot(
            engine_id="worker",
            timestamp=0.0,
            current=VLLMCurrentStats(),
            cumulative=VLLMCumulativeStats(),
            interval=VLLMIntervalStats(),
        )
        other = replace(engine, engine_id="without-activity")
        sink = FinelogInferenceMetricsSink()
        sink.publish(InferenceStatsSnapshot((replace(engine, activity=VLLMEngineActivitySnapshot(10, 5, 13_000)), other)), step=3)
        sink.publish(InferenceStatsSnapshot((replace(engine, activity=VLLMEngineActivitySnapshot(13, 6, 17_000)), other)), step=4)
        transport.wait_for_value("idle_seconds", {"engine": "worker"}, 6)
        transport.record("num_requests_running", {"engine": "without-activity", "step": "4"})
    finally:
        telemetry.shutdown(0.1)

    activity_records = [record for record in transport.records if record["name"] in {"ready_seconds", "idle_seconds"}]
    assert sorted((r["timestamp_ms"], r["name"], r["value"]) for r in activity_records) == [
        (13_000, "idle_seconds", 5),
        (13_000, "ready_seconds", 10),
        (17_000, "idle_seconds", 6),
        (17_000, "ready_seconds", 13),
    ]
    for record in activity_records:
        assert record["unit"] == "s"
        assert record["attributes"] == {
            "engine": "worker",
            "metric_source": "vllm",
            "source_kind": "counter",
            "source_temporality": "cumulative_snapshot",
        }
