# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Execute the native login-shell wrapper in the built image, up to identity validation."""

import json
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest
from iris.cluster.backends.k8s.tasks import _build_task_script
from iris.rpc import job_pb2
from rigging.telemetry.serialization import json_bytes

from experiments.post_training.task_curation.atlas_recovery.bootstrap import bootstrap_request
from experiments.post_training.task_curation.atlas_recovery.manifest import jobs

LOCAL_IMAGE = "atlas-recovery-r4-validation:frozen"


@pytest.mark.docker
@pytest.mark.manual
@pytest.mark.parametrize("role_index", [0, 1])
def test_native_wrapper_reaches_both_role_startup_identity_guards(gate_manifest, tmp_path, role_index):
    # Local transport substitutes only. No real Iris identity or credentials are
    # supplied: startup must retain its native refusal after parsing the manifest.
    content = json_bytes(gate_manifest.model_dump(mode="json"))
    requests = []

    class Storage(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("ETag", '"fixture"')
            self.end_headers()

        def do_GET(self):
            requests.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, fmt, *args):
            pass

    repository = Path(__file__).resolve().parents[4]
    with ThreadingHTTPServer(("0.0.0.0", 0), Storage) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            manifest = gate_manifest
            request = bootstrap_request(
                manifest,
                jobs()[role_index],
                manifest_uri="s3://marin-us-east-02a/atlas-db-recovery/local/manifest",
                workspace_bytes=b"code fixture",
                secrets={},
                now=manifest.started_at,
            )
            script = _build_task_script(job_pb2.RunTaskRequest(entrypoint=request.entrypoint))
            (tmp_path / "native-entrypoint.sh").write_text(script)
            config = json.dumps(
                {
                    "key": "fixture-key",
                    "secret": "fixture-secret",
                    "client_kwargs": {"endpoint_url": f"http://host.docker.internal:{server.server_port}"},
                    "config_kwargs": {"s3": {"addressing_style": "path"}},
                }
            )
            result = subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--platform",
                    "linux/amd64",
                    "--entrypoint",
                    "bash",
                    "-e",
                    "IRIS_VENV=/app/.venv",
                    "-e",
                    "AWS_EC2_METADATA_DISABLED=true",
                    "-e",
                    "CW_KEY_ID=fixture-key",
                    "-e",
                    "CW_KEY_SECRET=fixture-secret",
                    "-e",
                    f"FSSPEC_S3={config}",
                    "-e",
                    f"CW_S3_ENDPOINT=http://host.docker.internal:{server.server_port}",
                    "-v",
                    f"{repository}:/app:ro",
                    LOCAL_IMAGE,
                    "-lc",
                    script,
                ],
                capture_output=True,
                text=True,
                timeout=90,
            )
            (tmp_path / "startup.stderr").write_text(result.stderr)
            assert result.returncode == 1, result.stderr
            assert "runtime verb does not match its registered root identity" in result.stderr
            assert requests == ["/marin-us-east-02a/atlas-db-recovery/local/manifest"]
        finally:
            server.shutdown()
            thread.join()
