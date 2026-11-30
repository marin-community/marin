# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import threading
import uuid
from wsgiref.simple_server import make_server

import pytest
from iris.client import IrisClient
from iris.cluster.client.remote_client import RemoteClusterClient
from iris.cluster.runtime.env import IRIS_SLICE_COUNT, IRIS_TASKS_PER_SLICE
from iris.cluster.types import Entrypoint, EnvironmentSpec, ResourceSpec
from iris.rpc import controller_pb2, job_pb2
from rigging.secrets import SecretBehavior


@pytest.mark.parametrize("variant, replicas, expected_replicas", [(None, 1, 1), ("v6e-32", 1, 8), ("v6e-32", 16, 16)])
def test_prepared_request_matches_legacy_wire_and_accepts_server_digest(tmp_path, variant, replicas, expected_replicas):
    requests = []

    def controller(environ, start_response):
        payload = environ["wsgi.input"].read(int(environ["CONTENT_LENGTH"]))
        request = controller_pb2.Controller.LaunchJobRequest.FromString(payload)
        requests.append(request)
        if environ["PATH_INFO"].endswith("/SubmitJob"):
            response = controller_pb2.Controller.SubmissionReceipt(
                request_id=request.submission_id,
                # A different protobuf schema can compute a different digest.
                request_sha256="f" * 64,
                admission_id=uuid.uuid4().hex,
                job_id=request.name,
                submitted_at_ms=123,
            )
        else:
            response = controller_pb2.Controller.LaunchJobResponse(job_id=request.name)
        start_response("200 OK", [("Content-Type", "application/proto")])
        return [response.SerializeToString()]

    (tmp_path / "runner.py").write_text("print('fixture')\n")
    server = make_server("127.0.0.1", 0, controller)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    remote = RemoteClusterClient(f"http://127.0.0.1:{server.server_port}", workspace=tmp_path)
    client = IrisClient(remote)
    device = job_pb2.DeviceConfig(tpu=job_pb2.TpuDevice(variant=variant)) if variant else None
    resources = ResourceSpec(cpu=1, memory="1g", device=device)
    environment = EnvironmentSpec(
        setup_scripts=[], secrets={"API_KEY": "fixture-pinned-secret"}, secret_behavior=SecretBehavior.ISOLATE
    )
    entrypoint = Entrypoint.from_command("python", "runner.py")
    try:
        prepared = client.prepare_job(entrypoint, "prepared", resources, environment, user="fixture", replicas=replicas)
        assert requests == []
        assert prepared.existing_job_policy == job_pb2.EXISTING_JOB_POLICY_ERROR
        assert prepared.replicas == expected_replicas
        if replicas == 16:
            assert prepared.environment.env_vars[IRIS_TASKS_PER_SLICE] == "8"
            assert prepared.environment.env_vars[IRIS_SLICE_COUNT] == "2"
        client.submit(
            entrypoint,
            "prepared",
            resources,
            environment,
            user="fixture",
            replicas=replicas,
            existing_job_policy=job_pb2.EXISTING_JOB_POLICY_ERROR,
        )
        assert requests[0].SerializeToString(deterministic=True) == prepared.SerializeToString(deterministic=True)
        prepared.submission_id = uuid.uuid4().hex
        receipt = client.submit_durable(prepared)
        assert receipt.request_sha256 == "f" * 64
        assert requests[1].SerializeToString(deterministic=True) == prepared.SerializeToString(deterministic=True)
    finally:
        client.shutdown()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
