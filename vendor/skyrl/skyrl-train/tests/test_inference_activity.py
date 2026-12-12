# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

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
    assert activity.snapshot() == VLLMEngineActivitySnapshot(7, 3, 8 * 10**9)

    second = 10
    activity.set_ready(True)
    second = 11
    finish("second")
    second = 13
    assert activity.snapshot() == VLLMEngineActivitySnapshot(10, 5, 13 * 10**9)


def test_finelog_publishes_a_paired_engine_activity_snapshot(monkeypatch):
    transport = RecordingTelemetryTransport()
    use_telemetry_transport(monkeypatch, transport)
    telemetry.configure(
        endpoint="http://finelog/v1/telemetry",
        service="marinskyrl",
        attributes={"run_id": "control", "execution_uid": "iris:attempt"},
    )
    try:
        snapshot = InferenceStatsSnapshot(
            (
                VLLMEngineStatsSnapshot(
                    engine_id="worker",
                    timestamp=0.0,
                    current=VLLMCurrentStats(),
                    cumulative=VLLMCumulativeStats(),
                    interval=VLLMIntervalStats(),
                    activity=VLLMEngineActivitySnapshot(10, 5, 13 * 10**9),
                ),
            )
        )
        FinelogInferenceMetricsSink().publish(snapshot, step=3)
        for name, seconds in (("ready_seconds", 10), ("idle_seconds", 5)):
            record = transport.record(name, {"engine": "worker"})
            assert (record["value"], record["unit"]) == (seconds, "s")
            assert record["attributes"] == {
                "engine": "worker",
                "activity_sample_ns": str(13 * 10**9),
                "metric_source": "vllm",
                "source_kind": "counter",
                "source_temporality": "cumulative_snapshot",
            }
    finally:
        telemetry.shutdown(0.1)
