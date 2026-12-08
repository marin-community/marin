#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repeatable Hub+Spoke CoreWeave S3 credential refresh smoke on `cw-us-west-04a`.

Deploys an ephemeral Hub + Spoke pair in `iris-ci` on `marin_US-WEST-04A` using
the cluster's live OpenBao OIDC JWT auth (`k8s-cw-us-west-04a` against
`https://openbao.oa.dev`) with a short broker TTL (default 120s -> 60s rotation),
runs two concurrent non-sandbox CPU jobs plus a sandbox job, and verifies:

1. Pod Secrets contain `.iris-credential-process.py`, `.iris-task-token`,
   `.aws-credentials`, and `.aws-storage-credentials`, with zero static
   `CW_KEY_ID`/`CW_KEY_SECRET`.
2. Two concurrent jobs receive distinct CoreWeave S3 `AccessKeyId`s (no
   cross-job credential sharing).
3. Live `s3fs` and `botocore` handles inside each running pod automatically
   rotate across real CoreWeave WIF keypairs while reading/writing
   `s3://marin-us-west-04a/tmp/s3-refresh-smoke/...` via LOTA (`http://cwlota.com`).
4. Sandbox jobs receive neither `IRIS_TASK_TOKEN` nor storage credentials.
5. Replaying a completed job's `IRIS_TASK_TOKEN` against the spoke's
   `MintStorageCredentials` RPC returns HTTP 403 immediately after exit.

Usage:
    uv run python lib/iris/tests/e2e/cw_storage_creds_smoke.py \
        --image ghcr.io/marin-community/iris-controller:s3-refresh-test
"""

from __future__ import annotations

import base64
import io
import json
import logging
import socket
import subprocess
import tarfile
import tempfile
import textwrap
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path

import click
from iris.cluster.config import OPENBAO_SA_TOKEN_DIR, AuthConfig
from iris.cluster.controller.auth import create_controller_auth
from iris.cluster.credential_process import CREDENTIAL_PROCESS_SCRIPT_FILENAME, TASK_TOKEN_FILENAME
from iris.cluster.secrets import AWS_STORAGE_CREDENTIALS_FILENAME
from iris.rpc import controller_pb2, job_pb2
from iris.rpc.controller_connect import ControllerServiceClientSync
from rigging.auth import StaticTokenProvider
from rigging.credentials import ClientCredentials
from rigging.token_authority import generate_ed25519_keypair

logger = logging.getLogger("cw_storage_creds_smoke")

DEFAULT_BASE_IMAGE = (
    "ghcr.io/marin-community/iris-controller:logship-friendly-tokens-amd64"
    "@sha256:c422d88494f1f287e94c9f1cc1464a547242e44d709de106eeaffe3c6c0589e1"
)
DEFAULT_TASK_IMAGE = "ghcr.io/marin-community/iris-task:latest"
SMOKE_USER = "smoke-tester@openathena.ai"
CONTROL_PLANE_NODE_SELECTOR = {"kubernetes.io/arch": "amd64", "marin.oa.dev/control-plane": "true"}
CONTROL_PLANE_TOLERATIONS = [
    {"key": "marin.oa.dev/control-plane", "operator": "Equal", "value": "true", "effect": "NoSchedule"}
]


def _kubectl(kubeconfig: str, context: str, namespace: str, *args: str, input_json: dict | None = None) -> str:
    cmd = ["kubectl", "--kubeconfig", kubeconfig, "--context", context, "-n", namespace, *args]
    result = subprocess.run(
        cmd,
        input=json.dumps(input_json) if input_json is not None else None,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"kubectl {' '.join(args)} failed ({result.returncode}): {result.stderr.strip()}")
    return result.stdout


def _kubectl_ignore_missing(kubeconfig: str, context: str, namespace: str, *args: str) -> None:
    cmd = ["kubectl", "--kubeconfig", kubeconfig, "--context", context, "-n", namespace, *args, "--ignore-not-found"]
    subprocess.run(cmd, text=True, capture_output=True, check=False)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_http_ok(url: str, *, timeout: float = 120.0) -> None:
    deadline = time.monotonic() + timeout
    last_err = ""
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last_err = str(exc)
        time.sleep(1.0)
    raise TimeoutError(f"Timed out waiting for {url} ({last_err})")


@contextmanager
def _port_forward(kubeconfig: str, context: str, namespace: str, target: str, remote_port: int):
    local_port = _free_port()
    proc = subprocess.Popen(
        [
            "kubectl",
            "--kubeconfig",
            kubeconfig,
            "--context",
            context,
            "-n",
            namespace,
            "port-forward",
            target,
            f"{local_port}:{remote_port}",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        url = f"http://127.0.0.1:{local_port}"
        _wait_http_ok(f"{url}/health", timeout=60.0)
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


_OVERLAY_CHUNK_BYTES = 512 * 1024
_OVERLAY_LABEL = "iris-test-overlay"


def _tar_gz_bytes(repo_root: Path, rel_paths: tuple[str, ...]) -> bytes:
    """Create a deterministic gzipped tar archive of ``rel_paths`` under ``repo_root``."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in rel_paths:
            full = repo_root / rel
            if not full.exists():
                continue

            def _filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
                parts = Path(info.name).parts
                if "__pycache__" in parts or info.name.endswith(".pyc"):
                    return None
                return info

            tar.add(full, arcname=rel, filter=_filter)
    return buf.getvalue()


def _upload_checkout_overlay(
    repo_root: Path,
    *,
    kubeconfig: str,
    context: str,
    namespace: str,
) -> list[str]:
    """Upload checkout ``iris``, ``rigging``, and ``config`` into chunked ConfigMaps."""
    archive = _tar_gz_bytes(repo_root, ("lib/iris/src/iris", "lib/rigging/src/rigging", "config"))
    names: list[str] = []
    for idx, offset in enumerate(range(0, len(archive), _OVERLAY_CHUNK_BYTES)):
        chunk = archive[offset : offset + _OVERLAY_CHUNK_BYTES]
        cm_name = f"iris-test-overlay-{idx:02d}"
        _kubectl(
            kubeconfig,
            context,
            namespace,
            "create",
            "-f",
            "-",
            input_json={
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "metadata": {
                    "name": cm_name,
                    "namespace": namespace,
                    "labels": {_OVERLAY_LABEL: "true"},
                },
                "binaryData": {"chunk": base64.b64encode(chunk).decode("ascii")},
            },
        )
        names.append(cm_name)
    logger.info("Uploaded checkout overlay (%d bytes across %d ConfigMaps)", len(archive), len(names))
    return names


def _build_and_push_overlay_image(repo_root: Path, *, base_image: str, tag: str) -> str:
    """Build a thin Python-overlay controller image from this checkout and push to GHCR."""
    full_ref = f"ghcr.io/marin-community/iris-controller:{tag}"
    dockerfile = textwrap.dedent(
        f"""\
        FROM {base_image}
        COPY config /app/config
        COPY lib/rigging/src/rigging /app/lib/rigging/src/rigging
        COPY lib/iris/src/iris /app/lib/iris/src/iris
        """
    )
    with tempfile.NamedTemporaryFile("w", suffix=".Dockerfile", delete=False) as handle:
        handle.write(dockerfile)
        dockerfile_path = Path(handle.name)
    try:
        logger.info("Building overlay controller image %s from %s", full_ref, base_image)
        subprocess.run(
            ["docker", "build", "-f", str(dockerfile_path), "-t", full_ref, str(repo_root)],
            check=True,
        )
        logger.info("Pushing %s", full_ref)
        subprocess.run(["docker", "push", full_ref], check=True)
    finally:
        dockerfile_path.unlink(missing_ok=True)
    return full_ref


def _hub_config(namespace: str, *, image: str, ttl_seconds: int) -> dict:
    return {
        "name": "test-hub",
        "dashboard_url": "http://iris-test-hub-svc:10000",
        "platform": {
            "label_prefix": "iris-test-hub",
            "coreweave": {
                "region": "US-WEST-04A",
                "namespace": namespace,
                "object_storage_endpoint": "http://cwlota.com",
                "external_object_storage_endpoint": "https://cwobject.com",
            },
        },
        "storage": {
            "remote_state_dir": "file:///var/cache/iris/controller/remote-state",
            "local_state_dir": "/var/cache/iris/controller/state",
        },
        "auth": {
            "signing_key": "file:/run/rigging/secrets/IRIS_SIGNING_KEY",
            "trusted_cidrs": ["127.0.0.1/32", "::1/128"],
            "storage_credentials_broker": {
                "openbao_addr": "https://openbao.oa.dev",
                "k8s_auth_mount": "k8s-cw-us-west-04a",
                "k8s_auth_role": "iris-spoke-cw-us-west-04a",
                "k8s_auth_audience": "vault",
                "cw_object_endpoint": "https://api.coreweave.com",
                "cw_org_id": "208261",
                "default_oidc_role": "cw-task-user",
                "user_oidc_roles": {"belay": "cw-task-belay", "loom": "cw-task-belay"},
                "ttl_seconds": ttl_seconds,
            },
        },
        "peers": {
            "cw-us-west-04a": {
                "controller_address": f"http://iris-ci-controller-svc.{namespace}.svc.cluster.local:10000",
            }
        },
        "worker_provider": {},
        "controller": {
            "image": image,
            "coreweave": {"port": 10000, "service_name": "iris-test-hub-svc"},
        },
        "defaults": {
            "worker": {
                "docker_image": image,
                "default_task_image": image,
            },
        },
    }


def _spoke_config(namespace: str, *, image: str, hub_public_pem: str) -> dict:
    return {
        "name": "cw-us-west-04a",
        "dashboard_url": f"http://iris-ci-controller-svc.{namespace}.svc.cluster.local:10000",
        "platform": {
            "label_prefix": "iris-ci",
            "coreweave": {
                "region": "US-WEST-04A",
                "namespace": namespace,
                "object_storage_endpoint": "http://cwlota.com",
                "external_object_storage_endpoint": "https://cwobject.com",
            },
        },
        "storage": {
            "remote_state_dir": "file:///var/cache/iris/controller/remote-state",
            "local_state_dir": "/var/cache/iris/controller/state",
        },
        "auth": {
            "signing_key": "file:/run/rigging/secrets/IRIS_SIGNING_KEY",
            "trusted_cidrs": ["127.0.0.1/32", "::1/128"],
            "federation_peers": {"test-hub": hub_public_pem},
            "allowed_submitters": [SMOKE_USER],
        },
        "kubernetes_provider": {
            "namespace": namespace,
            "sandbox_runtime_class": "iris-ci-gvisor-cpu",
            "host_network": True,
            "cache_dir": "/mnt/local/iris-cache",
            "controller_address": f"http://iris-ci-controller-svc.{namespace}.svc.cluster.local:10000",
            "kueue": {"cluster_queue": "iris-cq"},
        },
        "controller": {
            "image": image,
            "coreweave": {"port": 10000, "service_name": "iris-ci-controller-svc"},
        },
        "defaults": {
            "task_env": {
                "MARIN_PREFIX": "s3://marin-us-west-04a/marin",
                "NCCL_SOCKET_IFNAME": "^ibs,ibp,lo,docker,veth,cilium,lxc",
            },
            "worker": {
                "runtime": "kubernetes",
                "default_task_image": DEFAULT_TASK_IMAGE,
                "docker_image": image,
            },
        },
    }


def _controller_deployment(
    *,
    name: str,
    namespace: str,
    image: str,
    configmap_name: str,
    key_secret_name: str,
    mount_openbao_sa_token: bool,
    overlay_configmaps: Sequence[str] = (),
) -> dict:
    volume_mounts = [
        {"name": "config", "mountPath": "/etc/iris", "readOnly": True},
        {"name": "local-state", "mountPath": "/var/cache/iris/controller"},
        {"name": "keys", "mountPath": "/run/rigging/secrets", "readOnly": True},
    ]
    volumes: list[dict] = [
        {"name": "config", "configMap": {"name": configmap_name}},
        {"name": "local-state", "emptyDir": {}},
        {"name": "keys", "secret": {"secretName": key_secret_name, "defaultMode": 0o440}},
    ]
    init_containers: list[dict] = []
    env: list[dict] = [
        {"name": "AWS_ENDPOINT_URL", "value": "http://cwlota.com"},
        {"name": "AWS_REGION", "value": "auto"},
        {"name": "AWS_DEFAULT_REGION", "value": "auto"},
        {"name": "CW_S3_ENDPOINT", "value": "http://cwlota.com"},
        {"name": "MARIN_PREFIX", "value": "s3://marin-us-west-04a/marin"},
        {"name": "RIGGING_SECRETS_DIR", "value": "/run/rigging/secrets"},
    ]
    if overlay_configmaps:
        volume_mounts.append({"name": "checkout-overlay", "mountPath": "/opt/overlay", "readOnly": True})
        volumes.append({"name": "checkout-overlay", "emptyDir": {}})
        init_mounts: list[dict] = [{"name": "checkout-overlay", "mountPath": "/opt/overlay"}]
        for idx, cm_name in enumerate(overlay_configmaps):
            vol_name = f"overlay-chunk-{idx:02d}"
            volumes.append({"name": vol_name, "configMap": {"name": cm_name}})
            init_mounts.append({"name": vol_name, "mountPath": f"/overlay-chunks/{idx:02d}", "readOnly": True})
        init_containers.append(
            {
                "name": "unpack-overlay",
                "image": image,
                "imagePullPolicy": "IfNotPresent",
                "command": ["sh", "-c", "cat /overlay-chunks/*/chunk | tar xzf - -C /opt/overlay"],
                "volumeMounts": init_mounts,
            }
        )
        env.append({"name": "PYTHONPATH", "value": "/opt/overlay/lib/iris/src:/opt/overlay/lib/rigging/src"})
    if mount_openbao_sa_token:
        volume_mounts.append({"name": "openbao-sa-token", "mountPath": OPENBAO_SA_TOKEN_DIR, "readOnly": True})
        volumes.append(
            {
                "name": "openbao-sa-token",
                "projected": {
                    "sources": [
                        {
                            "serviceAccountToken": {
                                "audience": "vault",
                                "expirationSeconds": 600,
                                "path": "token",
                            }
                        }
                    ]
                },
            }
        )
    pod_spec: dict = {
        "serviceAccountName": "iris-controller",
        "nodeSelector": CONTROL_PLANE_NODE_SELECTOR,
        "tolerations": CONTROL_PLANE_TOLERATIONS,
        "containers": [
            {
                "name": "iris-controller",
                "image": image,
                "imagePullPolicy": "IfNotPresent" if overlay_configmaps else "Always",
                "command": [
                    ".venv/bin/python",
                    "-m",
                    "iris.cluster.controller.main",
                    "serve",
                    "--host=0.0.0.0",
                    "--port=10000",
                    "--config=/etc/iris/config.json",
                    "--fresh",
                ],
                "ports": [{"containerPort": 10000}],
                "env": env,
                "resources": {
                    "requests": {"cpu": "2", "memory": "4Gi"},
                    "limits": {"memory": "8Gi"},
                },
                "volumeMounts": volume_mounts,
                "readinessProbe": {
                    "httpGet": {"path": "/health", "port": 10000},
                    "initialDelaySeconds": 5,
                    "periodSeconds": 5,
                },
            }
        ],
        "volumes": volumes,
    }
    if init_containers:
        pod_spec["initContainers"] = init_containers
    return {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": name, "namespace": namespace, "labels": {"app": name}},
        "spec": {
            "replicas": 1,
            "strategy": {"type": "Recreate"},
            "selector": {"matchLabels": {"app": name}},
            "template": {
                "metadata": {"labels": {"app": name}},
                "spec": pod_spec,
            },
        },
    }


def _service_manifest(name: str, app_label: str, namespace: str) -> dict:
    return {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": name, "namespace": namespace},
        "spec": {
            "selector": {"app": app_label},
            "ports": [{"port": 10000, "targetPort": 10000}],
        },
    }


def _rotation_workload_script(
    s3_prefix: str,
    *,
    duration_seconds: int,
    poll_interval: int,
) -> str:
    return textwrap.dedent(
        f"""\
        import json, os, time
        from pathlib import Path
        import botocore.config
        import botocore.session
        import s3fs

        secrets_dir = Path(os.environ.get("RIGGING_SECRETS_DIR", "/run/rigging/secrets"))
        assert not (secrets_dir / "CW_KEY_ID").exists(), "static CW_KEY_ID must not exist"
        assert not (secrets_dir / "CW_KEY_SECRET").exists(), "static CW_KEY_SECRET must not exist"
        assert (secrets_dir / ".iris-credential-process.py").exists()
        assert (secrets_dir / ".iris-task-token").exists()
        assert (secrets_dir / ".aws-credentials").exists()

        prefix = {s3_prefix!r}
        assert prefix.startswith("s3://"), prefix
        bucket, key_prefix = prefix[len("s3://") :].split("/", 1)

        # Matches rigging.filesystem.buckets._s3_filesystem when s3_auth_kwargs returns {{}}
        # for a CoreWeave credential_process profile (lets AioProcessProvider refresh live handles).
        fs = s3fs.S3FileSystem(
            endpoint_url="http://cwlota.com",
            client_kwargs={{"region_name": "US-WEST-04A"}},
            config_kwargs={{"s3": {{"addressing_style": "virtual"}}}},
        )
        boto_client = botocore.session.get_session().create_client(
            "s3",
            endpoint_url="http://cwlota.com",
            region_name="US-WEST-04A",
            config=botocore.config.Config(s3={{"addressing_style": "virtual"}}),
        )

        observed = []
        errors = []
        deadline = time.monotonic() + {duration_seconds}
        step = 0
        while True:
            step += 1
            key = f"{{key_prefix}}/step-{{step}}.txt"
            body = f"step={{step}} ts={{time.time():.1f}}".encode()
            try:
                fs.pipe_file(f"{{bucket}}/{{key}}", body)
                resp = boto_client.get_object(Bucket=bucket, Key=key)
                got = resp["Body"].read()
                assert got == body, f"mismatch {{got!r}} != {{body!r}}"
                boto_key = boto_client._request_signer._credentials.get_frozen_credentials().access_key
                s3fs_key = ""
                if getattr(fs, "s3", None) is not None:
                    s3fs_creds = fs.s3._request_signer._credentials
                    if s3fs_creds is not None:
                        s3fs_key = (
                            getattr(s3fs_creds, "_access_key", None)
                            or getattr(s3fs_creds, "access_key", "")
                            or ""
                        )
                observed.append({{"step": step, "boto_key": boto_key, "s3fs_key": s3fs_key}})
                print(f"STEP {{step}} boto_key={{boto_key}} s3fs_key={{s3fs_key}}", flush=True)
            except Exception as exc:
                errors.append(f"step={{step}}: {{type(exc).__name__}}: {{exc}}")
                print(f"ERROR step={{step}}: {{exc}}", flush=True)
            if time.monotonic() >= deadline:
                break
            time.sleep({poll_interval})

        output_dir = os.environ.get("IRIS_OUTPUT_DIR")
        if output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            (Path(output_dir) / "summary.json").write_text(json.dumps({{"steps": step}}))

        report = {{"observed": observed, "errors": errors}}
        print("SMOKE_REPORT_JSON=" + json.dumps(report), flush=True)
        if errors:
            raise SystemExit(1)
        """
    )


def _sandbox_workload_script() -> str:
    return textwrap.dedent(
        """\
        import os
        from pathlib import Path

        assert not os.environ.get("IRIS_TASK_TOKEN"), "sandbox must not receive IRIS_TASK_TOKEN"
        assert not os.environ.get("AWS_SHARED_CREDENTIALS_FILE"), "sandbox must not receive AWS_SHARED_CREDENTIALS_FILE"
        assert not Path("/run/rigging/secrets/.iris-credential-process.py").exists()
        assert not Path("/run/rigging/secrets/CW_KEY_ID").exists()
        print("SANDBOX_OK=true", flush=True)
        """
    )


def _dump_diagnostics(kubeconfig: str, context: str, namespace: str) -> None:
    logger.warning("=== Diagnostic snapshot in %s/%s ===", context, namespace)
    for args in (
        ("get", "pods", "-o", "wide"),
        ("logs", "deployment/iris-test-hub", "--tail=60"),
        ("logs", "deployment/iris-controller", "--tail=60"),
    ):
        cmd = ["kubectl", "--kubeconfig", kubeconfig, "--context", context, "-n", namespace, *args]
        res = subprocess.run(cmd, text=True, capture_output=True, check=False)
        output = (res.stdout or res.stderr).strip()
        if output:
            logger.warning("kubectl %s:\n%s", " ".join(args), output)
    pods_res = subprocess.run(
        [
            "kubectl",
            "--kubeconfig",
            kubeconfig,
            "--context",
            context,
            "-n",
            namespace,
            "get",
            "pods",
            "-l",
            "iris.managed=true",
            "-o",
            "json",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    if pods_res.returncode == 0:
        for pod in json.loads(pods_res.stdout).get("items", []):
            pod_name = pod["metadata"]["name"]
            for container in ("task", "output-uploader"):
                log_res = subprocess.run(
                    [
                        "kubectl",
                        "--kubeconfig",
                        kubeconfig,
                        "--context",
                        context,
                        "-n",
                        namespace,
                        "logs",
                        pod_name,
                        "-c",
                        container,
                        "--tail=40",
                    ],
                    text=True,
                    capture_output=True,
                    check=False,
                )
                out = (log_res.stdout or log_res.stderr).strip()
                if out and "is not valid for pod" not in out:
                    logger.warning("pod %s[%s]:\n%s", pod_name, container, out)


def _teardown(kubeconfig: str, context: str, namespace: str) -> None:
    logger.info("Tearing down test hub and spoke resources in %s/%s", context, namespace)
    for kind, name in (
        ("deployment", "iris-test-hub"),
        ("service", "iris-test-hub-svc"),
        ("configmap", "iris-test-hub-config"),
        ("secret", "iris-test-hub-keys"),
        ("deployment", "iris-controller"),
        ("configmap", "iris-test-spoke-config"),
        ("secret", "iris-test-spoke-keys"),
    ):
        _kubectl_ignore_missing(kubeconfig, context, namespace, "delete", kind, name)
    _kubectl_ignore_missing(kubeconfig, context, namespace, "delete", "configmap", "-l", f"{_OVERLAY_LABEL}=true")
    _kubectl_ignore_missing(kubeconfig, context, namespace, "delete", "pods", "-l", "iris.managed=true")
    _kubectl_ignore_missing(kubeconfig, context, namespace, "delete", "secrets", "-l", "iris.managed=true")


def _wait_for_no_pods(kubeconfig: str, context: str, namespace: str, label_selector: str, timeout: float = 90.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        raw = _kubectl(kubeconfig, context, namespace, "get", "pods", "-l", label_selector, "-o", "json")
        if not json.loads(raw).get("items"):
            return
        time.sleep(2.0)
    raise TimeoutError(f"Pods matching {label_selector} did not terminate within {timeout}s")


@click.command()
@click.option("--kubeconfig", default=str(Path.home() / ".kube/coreweave-iris"), show_default=True)
@click.option("--kube-context", default="marin_US-WEST-04A", show_default=True)
@click.option("--namespace", default="iris-ci", show_default=True)
@click.option("--image", default="", help="Pre-built controller image to deploy (disables checkout overlay).")
@click.option("--build-overlay-tag", default="", help="Build & push a Docker overlay image to GHCR with this tag.")
@click.option("--base-image", default=DEFAULT_BASE_IMAGE, show_default=True)
@click.option("--ttl-seconds", default=120, type=int, show_default=True)
@click.option("--duration-seconds", default=140, type=int, show_default=True)
@click.option("--poll-interval", default=15, type=int, show_default=True)
@click.option("--teardown/--no-teardown", default=True, show_default=True)
def main(
    kubeconfig: str,
    kube_context: str,
    namespace: str,
    image: str,
    build_overlay_tag: str,
    base_image: str,
    ttl_seconds: int,
    duration_seconds: int,
    poll_interval: int,
    teardown: bool,
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    repo_root = Path(__file__).resolve().parents[4]

    use_checkout_overlay = False
    if build_overlay_tag:
        image = _build_and_push_overlay_image(repo_root, base_image=base_image, tag=build_overlay_tag)
    elif not image:
        image = base_image
        use_checkout_overlay = True

    run_id = uuid.uuid4().hex[:8]
    hub_keys = generate_ed25519_keypair()
    spoke_keys = generate_ed25519_keypair()
    overlay_configmaps: list[str] = []

    try:
        # Clean slate for iris-controller and iris-test-hub.
        _teardown(kubeconfig, kube_context, namespace)
        _wait_for_no_pods(kubeconfig, kube_context, namespace, "app in (iris-controller,iris-test-hub)")

        if use_checkout_overlay:
            overlay_configmaps = _upload_checkout_overlay(
                repo_root, kubeconfig=kubeconfig, context=kube_context, namespace=namespace
            )

        # Apply ephemeral keys and configs.
        for name, pem in (
            ("iris-test-hub-keys", hub_keys.private_pem),
            ("iris-test-spoke-keys", spoke_keys.private_pem),
        ):
            _kubectl(
                kubeconfig,
                kube_context,
                namespace,
                "apply",
                "-f",
                "-",
                input_json={
                    "apiVersion": "v1",
                    "kind": "Secret",
                    "metadata": {"name": name, "namespace": namespace},
                    "type": "Opaque",
                    "stringData": {"IRIS_SIGNING_KEY": pem},
                },
            )
        _kubectl(
            kubeconfig,
            kube_context,
            namespace,
            "apply",
            "-f",
            "-",
            input_json={
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "metadata": {"name": "iris-test-hub-config", "namespace": namespace},
                "data": {"config.json": json.dumps(_hub_config(namespace, image=image, ttl_seconds=ttl_seconds))},
            },
        )
        _kubectl(
            kubeconfig,
            kube_context,
            namespace,
            "apply",
            "-f",
            "-",
            input_json={
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "metadata": {"name": "iris-test-spoke-config", "namespace": namespace},
                "data": {
                    "config.json": json.dumps(_spoke_config(namespace, image=image, hub_public_pem=hub_keys.public_pem))
                },
            },
        )

        # Deploy spoke first, then hub.
        _kubectl(
            kubeconfig,
            kube_context,
            namespace,
            "apply",
            "-f",
            "-",
            input_json=_service_manifest("iris-ci-controller-svc", "iris-controller", namespace),
        )
        _kubectl(
            kubeconfig,
            kube_context,
            namespace,
            "apply",
            "-f",
            "-",
            input_json=_controller_deployment(
                name="iris-controller",
                namespace=namespace,
                image=image,
                configmap_name="iris-test-spoke-config",
                key_secret_name="iris-test-spoke-keys",
                mount_openbao_sa_token=False,
                overlay_configmaps=overlay_configmaps,
            ),
        )
        _kubectl(
            kubeconfig,
            kube_context,
            namespace,
            "apply",
            "-f",
            "-",
            input_json=_service_manifest("iris-test-hub-svc", "iris-test-hub", namespace),
        )
        _kubectl(
            kubeconfig,
            kube_context,
            namespace,
            "apply",
            "-f",
            "-",
            input_json=_controller_deployment(
                name="iris-test-hub",
                namespace=namespace,
                image=image,
                configmap_name="iris-test-hub-config",
                key_secret_name="iris-test-hub-keys",
                mount_openbao_sa_token=True,
                overlay_configmaps=overlay_configmaps,
            ),
        )

        _kubectl(
            kubeconfig, kube_context, namespace, "rollout", "status", "deployment/iris-controller", "--timeout=180s"
        )
        _kubectl(kubeconfig, kube_context, namespace, "rollout", "status", "deployment/iris-test-hub", "--timeout=180s")

        hub_auth = create_controller_auth(
            AuthConfig(trusted_cidrs=["127.0.0.1/32"]),
            cluster_name="test-hub",
            signing_key_pem=hub_keys.private_pem,
        )
        assert hub_auth.jwt_manager is not None
        user_token = hub_auth.jwt_manager.create_token(SMOKE_USER, "user", key_id="smoke-user", ttl_seconds=3600)
        creds = ClientCredentials(token_provider=StaticTokenProvider(user_token))

        with ExitStack() as stack:
            hub_url = stack.enter_context(
                _port_forward(kubeconfig, kube_context, namespace, "svc/iris-test-hub-svc", 10000)
            )
            spoke_url = stack.enter_context(
                _port_forward(kubeconfig, kube_context, namespace, "svc/iris-ci-controller-svc", 10000)
            )
            hub_client = ControllerServiceClientSync(address=hub_url)
            headers = creds.headers()

            # Wait until hub sees cw-us-west-04a reachable.
            peer_deadline = time.monotonic() + 60.0
            while time.monotonic() < peer_deadline:
                peers = hub_client.list_peers(controller_pb2.Controller.ListPeersRequest(), headers=headers).peers
                if any(p.peer_id == "cw-us-west-04a" and p.reachable for p in peers):
                    break
                time.sleep(2.0)
            else:
                raise RuntimeError("Hub never observed cw-us-west-04a peer as reachable")
            logger.info("Hub connected to spoke cw-us-west-04a")

            submitted_rotation_jobs: list[str] = []
            for tag in ("a", "b"):
                prefix = f"s3://marin-us-west-04a/tmp/s3-refresh-smoke/{run_id}/{tag}"
                script = _rotation_workload_script(
                    prefix,
                    duration_seconds=duration_seconds,
                    poll_interval=poll_interval,
                )
                req = controller_pb2.Controller.LaunchJobRequest(
                    name=f"/{SMOKE_USER}/s3-rot-{tag}-{run_id}",
                    entrypoint=job_pb2.RuntimeEntrypoint(
                        run_command=job_pb2.CommandEntrypoint(
                            argv=[
                                "uv",
                                "run",
                                "--with",
                                "botocore>=1.35",
                                "--with",
                                "s3fs>=2025.1",
                                "python3",
                                "-c",
                                script,
                            ]
                        ),
                    ),
                    resources=job_pb2.ResourceSpecProto(cpu_millicores=1000, memory_bytes=2 * 1024**3),
                    replicas=1,
                    environment=job_pb2.EnvironmentConfig(secrets={"SMOKE_DUMMY": f"val-{tag}"}),
                )
                resp = hub_client.launch_job(req, headers=headers)
                submitted_rotation_jobs.append(resp.job_id)
                logger.info("Submitted %s", resp.job_id)
            job_a, job_b = submitted_rotation_jobs

            sb_req = controller_pb2.Controller.LaunchJobRequest(
                name=f"/{SMOKE_USER}/s3-sandbox-{run_id}",
                container_profile=job_pb2.CONTAINER_PROFILE_SANDBOX,
                entrypoint=job_pb2.RuntimeEntrypoint(
                    run_command=job_pb2.CommandEntrypoint(argv=["python3", "-c", _sandbox_workload_script()]),
                ),
                resources=job_pb2.ResourceSpecProto(cpu_millicores=500, memory_bytes=1024**3),
                replicas=1,
            )
            job_sb = hub_client.launch_job(sb_req, headers=headers).job_id
            logger.info("Submitted sandbox job %s", job_sb)

            # Inspect running pod Secrets and capture job_a's attempt-bound task token.
            captured_tokens: dict[str, str] = {}
            pod_names: dict[str, str] = {}
            inspect_deadline = time.monotonic() + 120.0
            while len(captured_tokens) < 2 and time.monotonic() < inspect_deadline:
                raw_pods = _kubectl(
                    kubeconfig, kube_context, namespace, "get", "pods", "-l", "iris.managed=true", "-o", "json"
                )
                for pod in json.loads(raw_pods).get("items", []):
                    ann = pod.get("metadata", {}).get("annotations", {})
                    task_id = ann.get("iris.task_id", "")
                    pod_name = pod["metadata"]["name"]
                    for job_name in (job_a, job_b):
                        if task_id == f"{job_name}/0" and job_name not in captured_tokens:
                            pod_names[job_name] = pod_name
                            secret_raw = _kubectl(
                                kubeconfig, kube_context, namespace, "get", "secret", f"{pod_name}-secrets", "-o", "json"
                            )
                            data = {
                                k: base64.b64decode(v).decode("utf-8")
                                for k, v in json.loads(secret_raw).get("data", {}).items()
                            }
                            assert "CW_KEY_ID" not in data, f"Static CW_KEY_ID leaked into {pod_name}-secrets"
                            assert "CW_KEY_SECRET" not in data, f"Static CW_KEY_SECRET leaked into {pod_name}-secrets"
                            for required_key in (
                                CREDENTIAL_PROCESS_SCRIPT_FILENAME,
                                TASK_TOKEN_FILENAME,
                                ".aws-credentials",
                                AWS_STORAGE_CREDENTIALS_FILENAME,
                            ):
                                assert required_key in data, f"Missing {required_key} in {pod_name}-secrets"
                            captured_tokens[job_name] = data[TASK_TOKEN_FILENAME]
                            logger.info("Verified Secret for %s (%s)", job_name, pod_name)
                time.sleep(2.0)
            assert len(captured_tokens) == 2, f"Expected to inspect Secrets for both jobs, got {list(captured_tokens)}"

            # Wait for all three jobs to finish.
            terminal = {
                job_pb2.JOB_STATE_SUCCEEDED,
                job_pb2.JOB_STATE_FAILED,
                job_pb2.JOB_STATE_KILLED,
                job_pb2.JOB_STATE_UNSCHEDULABLE,
                job_pb2.JOB_STATE_WORKER_FAILED,
            }
            wait_deadline = time.monotonic() + duration_seconds + 240
            states: dict[str, int] = {}
            while time.monotonic() < wait_deadline:
                all_done = True
                for job_name in (job_a, job_b, job_sb):
                    st = hub_client.get_job_status(
                        controller_pb2.Controller.GetJobStatusRequest(job_id=job_name), headers=headers
                    ).job.state
                    states[job_name] = st
                    if st not in terminal:
                        all_done = False
                if all_done:
                    break
                time.sleep(5.0)
            logger.info("Final job states: %s", {k: job_pb2.JobState.Name(v) for k, v in states.items()})
            for job_name, st in states.items():
                assert st == job_pb2.JOB_STATE_SUCCEEDED, f"{job_name} ended in {job_pb2.JobState.Name(st)}"

            # Parse reports from pod logs.
            reports: dict[str, dict] = {}
            for job_name in (job_a, job_b):
                logs = _kubectl(kubeconfig, kube_context, namespace, "logs", pod_names[job_name], "-c", "task")
                report_line = next(
                    (
                        line.split("SMOKE_REPORT_JSON=", 1)[1]
                        for line in logs.splitlines()
                        if "SMOKE_REPORT_JSON=" in line
                    ),
                    None,
                )
                assert report_line is not None, f"Missing SMOKE_REPORT_JSON in {pod_names[job_name]} logs:\n{logs}"
                reports[job_name] = json.loads(report_line)

            keys_a = {row["boto_key"] for row in reports[job_a]["observed"]}
            keys_b = {row["boto_key"] for row in reports[job_b]["observed"]}
            s3fs_a = {row["s3fs_key"] for row in reports[job_a]["observed"] if row.get("s3fs_key")}
            s3fs_b = {row["s3fs_key"] for row in reports[job_b]["observed"] if row.get("s3fs_key")}
            logger.info(
                "Observed keys job_a=(boto=%s, s3fs=%s) job_b=(boto=%s, s3fs=%s)",
                sorted(keys_a),
                sorted(s3fs_a),
                sorted(keys_b),
                sorted(s3fs_b),
            )
            assert len(keys_a) >= 2, f"Expected >=2 rotated boto keys for job_a, saw {keys_a}"
            assert len(keys_b) >= 2, f"Expected >=2 rotated boto keys for job_b, saw {keys_b}"
            assert len(s3fs_a) >= 2, f"Expected >=2 rotated s3fs keys for job_a, saw {s3fs_a}"
            assert len(s3fs_b) >= 2, f"Expected >=2 rotated s3fs keys for job_b, saw {s3fs_b}"
            assert keys_a.isdisjoint(keys_b), f"Cross-job key sharing detected: {keys_a & keys_b}"
            assert s3fs_a.isdisjoint(s3fs_b), f"Cross-job s3fs key sharing detected: {s3fs_a & s3fs_b}"

            # Verify post-completion revocation: replaying job_a's task token against spoke must return 403.
            revoke_req = urllib.request.Request(
                f"{spoke_url}/iris.cluster.ControllerService/MintStorageCredentials",
                data=b"{}",
                headers={
                    "Content-Type": "application/json",
                    "Connect-Protocol-Version": "1",
                    "Authorization": f"Bearer {captured_tokens[job_a]}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(revoke_req, timeout=10) as resp:
                    raise AssertionError(f"Expected HTTP 403 after job completion, got {resp.status}")
            except urllib.error.HTTPError as exc:
                assert exc.code == 403, f"Expected HTTP 403 after job completion, got {exc.code}: {exc.read()}"
                logger.info("Verified post-completion token revocation (HTTP 403)")

            logger.info("ALL LIVE COREWEAVE S3 CREDENTIAL REFRESH CHECKS PASSED!")
    except Exception:
        _dump_diagnostics(kubeconfig, kube_context, namespace)
        raise
    finally:
        if teardown:
            _teardown(kubeconfig, kube_context, namespace)


if __name__ == "__main__":
    main()
