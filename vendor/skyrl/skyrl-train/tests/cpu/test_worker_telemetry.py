import os
import socket

import pytest

from skyrl_train.telemetry import WORKER_ROLE, process_telemetry, record_training_metrics


def test_native_worker_delivers_exporter_health_on_failure(telemetry_endpoint):
    with pytest.raises(RuntimeError, match="step failed"):
        with process_telemetry(WORKER_ROLE):
            raise RuntimeError("step failed")

    (terminal,) = [row for row in telemetry_endpoint.rows if row["name"] == "terminal"]
    assert terminal["body"]["status"] == "failed"
    assert terminal["resource"]["process_uid"] == f"{socket.gethostname()}:{os.getpid()}"
    for name in ("telemetry_lost_records", "telemetry_rejected_records"):
        (health,) = [row for row in telemetry_endpoint.rows if row["name"] == name]
        assert health["resource"] == terminal["resource"]
        assert health["value"] == 0


def test_rollout_credit_reaches_training_metrics(delivered_telemetry):
    record_training_metrics({"rollout/trained_multi_turn_rows": 17}, step=8, kind="train")
    assert delivered_telemetry.values(
        "training_metric_value", metric="rollout/trained_multi_turn_rows", step="8", payload_kind="train"
    ) == [17]
