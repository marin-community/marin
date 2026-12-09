# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from iris.cluster.backends.rpc.backend import RpcTaskBackend, RpcWorkerStubFactory
from iris.preemption import TERMINATION_GRACE_ENV
from iris.rpc import controller_pb2, job_pb2
from iris.testing.controller import make_test_entrypoint


def test_termination_grace_defaults_are_visible_on_submitted_job(controller_service):
    response = controller_service.launch_job(
        controller_pb2.Controller.LaunchJobRequest(name="/test-user/default-grace", entrypoint=make_test_entrypoint()),
        None,
    )
    stored = controller_service.get_job_status(
        controller_pb2.Controller.GetJobStatusRequest(job_id=response.job_id), None
    ).request
    assert stored.termination_grace.milliseconds == 10_000


def test_kubernetes_admits_and_persists_ten_minute_grace(coreweave_service):
    request = controller_pb2.Controller.LaunchJobRequest(
        name="/test-user/long-grace",
        entrypoint=make_test_entrypoint(),
        container_profile=job_pb2.CONTAINER_PROFILE_SANDBOX,
        resources=job_pb2.ResourceSpecProto(cpu_millicores=1000, memory_bytes=1024**3),
    )
    request.termination_grace.milliseconds = 600_000
    response = coreweave_service.launch_job(request, None)
    stored = coreweave_service.get_job_status(
        controller_pb2.Controller.GetJobStatusRequest(job_id=response.job_id), None
    ).request
    assert stored.termination_grace.milliseconds == 600_000


def test_rpc_admission_rejects_kubernetes_grace_without_creating_job(controller_service, mock_controller):
    mock_controller.backend = RpcTaskBackend(
        descriptor=mock_controller.backend.descriptor, stub_factory=RpcWorkerStubFactory()
    )
    request = controller_pb2.Controller.LaunchJobRequest(
        name="/test-user/long-worker-grace", entrypoint=make_test_entrypoint()
    )
    request.termination_grace.milliseconds = 600_000
    with pytest.raises(ConnectError) as error:
        controller_service.launch_job(request, None)
    assert error.value.code == Code.INVALID_ARGUMENT
    with pytest.raises(ConnectError) as missing:
        controller_service.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id=request.name), None)
    assert missing.value.code == Code.NOT_FOUND


def test_termination_grace_rejected_at_admission_without_creating_job(controller_service):
    request = controller_pb2.Controller.LaunchJobRequest(
        name="/test-user/excessive-grace", entrypoint=make_test_entrypoint()
    )
    request.termination_grace.milliseconds = 86400_000
    with pytest.raises(ConnectError) as error:
        controller_service.launch_job(request, None)
    assert error.value.code == Code.INVALID_ARGUMENT
    with pytest.raises(ConnectError) as missing:
        controller_service.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id=request.name), None)
    assert missing.value.code == Code.NOT_FOUND


def test_runtime_termination_grace_cannot_be_supplied_as_user_environment(controller_service):
    request = controller_pb2.Controller.LaunchJobRequest(
        name="/test-user/spoofed-grace", entrypoint=make_test_entrypoint()
    )
    request.environment.env_vars[TERMINATION_GRACE_ENV] = "86400000"
    with pytest.raises(ConnectError) as error:
        controller_service.launch_job(request, None)
    assert error.value.code == Code.INVALID_ARGUMENT
