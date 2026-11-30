# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The candidate builder: staged Docker contexts through BuildKit, fail closed.

The atlas-improve lane's candidate production builds every claimed row's context for the
NON-consumer architecture and pushes digest-pinned images (the pending-sweep campaign's
builder, maintained here with one change the RST prepare measured: the shard FAILS —
nonzero exit — unless every context builds and pushes; a SUCCEEDED job with zero bindings
was exactly the no-op trap the fifth prepare's arm64 finding grew from).

Run inside an Iris job (a privileged container profile; the native snapshotter's bind
mounts need it) as ``python -m experiments.post_training.task_curation.candidate_build``
with the shard spec JSON on argv. The spec: prefix (the context/bindings root), shard,
package, platform, hashes (the context digests), and optional parallel/frontend/net.
"""

import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret

BUILDKIT = (
    "docker.io/moby/buildkit@sha256:" "5769c54b98840147b74128f38fb0b0a049e24b11a75bd81664131edd2854593f"
)  # v0.18.2 linux/amd64


def shard_incomplete(spec: dict, bindings: dict, failures: dict) -> str | None:
    """The shard-completion gate: every context must build and push, or the shard failed.

    Returns the human-readable refusal, or None when the shard is complete. A SUCCEEDED
    job with zero bindings (or fewer bindings than contexts) is the no-op trap this gate
    exists to refuse.
    """
    if len(bindings) != len(spec["hashes"]) or failures or not bindings:
        return (
            f"shard {spec['shard']} incomplete: {len(bindings)} bindings for "
            f"{len(spec['hashes'])} contexts, {len(failures)} failures — the job fails "
            "closed so a SUCCEEDED state cannot mask a no-op"
        )
    return None


def build_and_push(spec: dict, scratch: Path, prefix: StoragePath, socket: str) -> tuple[dict, dict, str]:
    bindings: dict[str, str] = {}
    failures: dict[str, str] = {}
    out_uri = prefix / f"bindings/{spec['shard']}.json"
    lock = threading.Lock()

    def build(digest: str) -> tuple[str, str | None, str]:
        work = Path(tempfile.mkdtemp(prefix="ctx-", dir=scratch))
        try:
            with tarfile.open(fileobj=io.BytesIO((prefix / f"contexts/{digest}.tar.gz").read_bytes())) as tar:
                tar.extractall(work, filter="tar")
            destination = f"{spec['package']}:ctx-{digest[:16]}-{spec['platform'].split('/', 1)[1]}"
            metadata = work.parent / f"{digest}.metadata.json"
            frontend = (
                ["--frontend", "gateway.v0", "--opt", f"source={spec['frontend']}"]
                if spec.get("frontend")
                else ["--frontend", "dockerfile.v0"]
            )
            command = [
                "buildctl",
                "--addr",
                socket,
                "build",
                *frontend,
                "--local",
                f"context={work}",
                "--local",
                f"dockerfile={work}",
                "--opt",
                f"platform={spec['platform']}",
                "--output",
                f"type=image,name={destination},push=true",
                "--metadata-file",
                str(metadata),
            ]
            result = None
            for _ in range(3):
                result = subprocess.run(command, capture_output=True, text=True)
                if result.returncode == 0 or "i/o timeout" not in result.stderr:
                    break
                time.sleep(20)
            if result.returncode == 0:
                return digest, f"{spec['package']}@{json.loads(metadata.read_text())['containerimage.digest']}", ""
            return digest, None, result.stderr[-2000:]
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def record(digest: str, image: str | None, error: str) -> None:
        with lock:
            if image is not None:
                bindings[digest] = image
                failures.pop(digest, None)
                print("BUILT", digest, image, flush=True)
            else:
                failures[digest] = error
                print("FAILED", digest, error[-600:].replace("\n", " | "), flush=True)
            out_uri.write_text(json.dumps({"bindings": bindings, "failures": failures, "builder": BUILDKIT}, indent=1))
            if len(bindings) % 25 == 0:
                subprocess.run(["buildctl", "--addr", socket, "prune", "--all"], capture_output=True)

    with ThreadPoolExecutor(int(spec.get("parallel", 1))) as pool:
        for item in pool.map(build, spec["hashes"]):
            record(*item)
    for digest in sorted(failures):  # one serial retry: concurrent builds share the host network
        record(*build(digest))
    return bindings, failures, out_uri.as_posix() if hasattr(out_uri, "as_posix") else str(out_uri)


def main(argv: list[str] | None = None) -> int:
    spec = json.loads(sys.argv[1] if argv is None else argv[0])
    expected_arch = spec.get("platform", "linux/amd64").split("/", 1)[1]
    host_arch = {"amd64": "x86_64", "arm64": "aarch64"}[expected_arch]
    if platform.machine() != host_arch:
        print(f"WRONG_ARCH {platform.machine()} (the shard builds {spec['platform']})", flush=True)
        return 3
    configure_coreweave_s3()
    scratch = Path(tempfile.mkdtemp(prefix="buildkit-"))
    subprocess.run(
        ["skopeo", "copy", "--retry-times", "3", f"docker://{BUILDKIT}", f"oci:{scratch}/oci:buildkit"], check=True
    )
    subprocess.run(
        ["umoci", "raw", "unpack", "--rootless", "--image", f"{scratch}/oci:buildkit", str(scratch / "rootfs")],
        check=True,
    )
    bin_dir = scratch / "bin"
    bin_dir.mkdir()
    for name in ("buildkitd", "buildctl", "buildkit-runc"):
        shutil.copy2(scratch / "rootfs/usr/bin" / name, bin_dir / name)
    os.environ["PATH"] = f"{bin_dir}:{os.environ['PATH']}"
    docker_config = scratch / "docker-config"
    docker_config.mkdir()
    (docker_config / "config.json").write_text(require_secret("GHCR_PUSH_DOCKER_CONFIG"))
    os.environ["DOCKER_CONFIG"] = str(docker_config)
    socket = f"unix://{scratch}/buildkitd.sock"
    daemon = subprocess.Popen(
        [
            "buildkitd",
            "--root",
            str(scratch / "state"),
            "--addr",
            socket,
            "--oci-worker-snapshotter=native",
            "--oci-worker-binary=buildkit-runc",
            *(
                ["--oci-worker-net=bridge", f"--oci-cni-binary-dir={scratch / 'rootfs/usr/libexec/cni'}"]
                if spec.get("net") == "bridge"
                else ["--oci-worker-net=host"]
            ),
        ],
        stdout=(scratch / "buildkitd.log").open("w"),
        stderr=subprocess.STDOUT,
    )
    for _ in range(60):
        if subprocess.run(["buildctl", "--addr", socket, "debug", "workers"], capture_output=True).return_code == 0:
            break
        time.sleep(2)
    else:
        raise RuntimeError("buildkitd did not start: " + (scratch / "buildkitd.log").read_text()[-2000:])
    prefix = StoragePath(spec["prefix"])
    try:
        bindings, failures, _ = build_and_push(spec, scratch, prefix, socket)
    finally:
        daemon.terminate()
    refusal = shard_incomplete(spec, bindings, failures)
    print(
        "SHARD_DONE " + json.dumps({"shard": spec["shard"], "built": len(bindings), "failed": len(failures)}), flush=True
    )
    if refusal is not None:
        print("SHARD_FAILED " + refusal, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
