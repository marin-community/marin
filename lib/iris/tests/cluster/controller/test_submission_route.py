# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import threading
from wsgiref.simple_server import make_server

from iris.rpc import controller_pb2
from iris.rpc.controller_connect import ControllerServiceClientSync, ControllerServiceWSGIApplication


def test_legacy_rpc_remains_available_when_submission_route_is_registered(controller_service):
    # Endpoint resolution must succeed before the subsequent admission PR exists.
    server = make_server("127.0.0.1", 0, ControllerServiceWSGIApplication(controller_service))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = ControllerServiceClientSync(address=f"http://127.0.0.1:{server.server_port}")
    try:
        response = client.get_job_state(controller_pb2.Controller.GetJobStateRequest(job_ids=["/user/absent"]))
        assert dict(response.states) == {}
    finally:
        client.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
