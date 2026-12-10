"""Native FineStore maintenance authentication in the Ray worker environment."""

import http.server
import json
import threading
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import fsspec.config
from hydra import compose, initialize_config_dir
from rigging.filesystem.conditional_object import S3ConditionalObject
from rigging.filesystem.distributed_lock import S3Lease
from rigging.secrets import render_aws_credential_process_ini

from skyrl_train.utils import utils


@contextmanager
def lease_server():
    objects = {}
    signatures = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            signatures.append((self.headers.get("Authorization", ""), self.headers.get("X-Amz-Security-Token")))
            value = objects.get(self.path)
            self.send_response(200 if value is not None else 404)
            if value is not None:
                self.send_header("ETag", '"lease"')
            body = value if value is not None else b"<Error><Code>NoSuchKey</Code></Error>"
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_PUT(self):
            signatures.append((self.headers.get("Authorization", ""), self.headers.get("X-Amz-Security-Token")))
            objects[self.path] = self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("ETag", '"lease"')
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *_args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever)
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", signatures
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def test_ray_worker_finestore_lease_uses_and_refreshes_mounted_credentials(tmp_path, monkeypatch):
    directory = Path(__file__).parents[1] / "skyrl_train" / "config"
    with initialize_config_dir(config_dir=str(directory.resolve()), version_base=None):
        config = compose(config_name="ppo_base_config")
    monkeypatch.setattr(utils, "peer_access_supported", lambda **_kwargs: True)
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "CW_KEY_ID", "CW_KEY_SECRET"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(fsspec.config.conf, "s3", {})
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    payload = tmp_path / "lease.json"
    profile = tmp_path / "credentials"
    profile.write_text(render_aws_credential_process_ini(payload, profile="worker"))
    settings = tmp_path / "config"
    settings.write_text("[profile worker]\nregion = us-east-1\n")
    empty = tmp_path / "empty"
    empty.write_text("[default]\nregion = us-east-1\n")

    def rotate(identity):
        payload.write_text(
            json.dumps(
                {
                    "Version": 1,
                    "AccessKeyId": f"fixture-{identity}",
                    "SecretAccessKey": "fixture-secret",
                    "SessionToken": f"session-{identity}",
                    "Expiration": (datetime.now(UTC) + timedelta(minutes=1)).isoformat(),
                }
            )
        )

    rotate("first")
    with lease_server() as (endpoint, signatures):
        for name, value in {
            "AWS_SHARED_CREDENTIALS_FILE": str(profile),
            "AWS_CONFIG_FILE": str(settings),
            "AWS_PROFILE": "worker",
            "AWS_ENDPOINT_URL": endpoint,
            "AWS_DEFAULT_REGION": "us-east-1",
        }.items():
            monkeypatch.setenv(name, value)
        runtime = utils.prepare_runtime_environment(config)
        # A clean worker sees only its projected settings; never read a developer's AWS files.
        monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(empty))
        monkeypatch.setenv("AWS_CONFIG_FILE", str(empty))
        monkeypatch.delenv("AWS_PROFILE")
        for name, value in runtime.items():
            monkeypatch.setenv(name, value)
        S3ConditionalObject._client.cache_clear()
        try:
            lease = S3Lease("s3://fixture-bucket/maintenance", worker_id="fixture-worker")
            assert lease.try_acquire()
            assert all("Credential=fixture-first/" in auth and token == "session-first" for auth, token in signatures)
            signatures.clear()
            rotate("second")
            lease.refresh()
            assert signatures
            assert all("Credential=fixture-second/" in auth and token == "session-second" for auth, token in signatures)
            assert (
                not {"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "CW_KEY_ID", "CW_KEY_SECRET"}
                & runtime.keys()
            )
            assert "fixture-secret" not in runtime.values()
        finally:
            S3ConditionalObject._client.cache_clear()
