# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Qualify an immutable task image with a cold native LOCAL OCI sandbox."""

import argparse
import asyncio
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from cloud.iris.runtime_environment import IRIS_TASK_IMAGE, local_sandbox_preflight_script
from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.image import RegistryImage
from shellbox.machine import Command, MachineSpec

COLD_IMAGE = "docker.io/library/alpine@sha256:bc21487101ae47172509130ee1092cc273a831968d64b617776d1f69c81e42ab"
CANDIDATE = "ghcr.io/marin-community/iris-task@sha256:867a7158fbfa8d95ffe137bfb3b768f8557c51e7224d6f50db7c0df271b58b14"


async def check(expected_architecture: str) -> dict:
    architecture = platform.machine()
    if architecture != expected_architecture:
        raise RuntimeError(f"Expected {expected_architecture}, got {architecture}")
    if architecture == "aarch64" and not platform.release().startswith("6.17."):
        raise RuntimeError(f"Expected the affected ARM kernel, got {platform.release()}")
    if IRIS_TASK_IMAGE != CANDIDATE:
        raise RuntimeError("Qualification source does not select the candidate image")
    subprocess.run(["bash", "-c", local_sandbox_preflight_script()], check=True)
    versions = {}
    for tool in ("bwrap", "skopeo", "umoci"):
        versions[tool] = {
            "path": shutil.which(tool),
            "version": subprocess.check_output([tool, "--version"], text=True).strip(),
        }
    system_python = subprocess.check_output(
        ["python3.12", "-c", "import platform; print(platform.python_version())"], text=True
    ).strip()
    if system_python != "3.12.16":
        raise RuntimeError(f"Candidate interpreter differs from its manifest: {system_python}")
    results = []
    with tempfile.TemporaryDirectory(prefix="cold-local-oci-") as directory:
        cache = Path(directory) / "images"
        cache.mkdir()
        assert not list(cache.iterdir())
        factory = LocalMachineFactory(image_cache=cache, cgroup_pool_size=16)
        source = RegistryImage(COLD_IMAGE)
        for index in range(3):
            machine = await factory.create(MachineSpec(source=source, workdir="/tmp", cpus=1, memory_mb=256))
            try:
                result = await machine.run(
                    Command(
                        (
                            "/bin/sh",
                            "-c",
                            "test ! -e /tmp/smoke-marker && uname -m && "
                            "printf sandbox-ready > /tmp/smoke-marker && cat /tmp/smoke-marker",
                        ),
                        timeout=30,
                    )
                )
                expected = f"{architecture}\nsandbox-ready".encode()
                if result.exit_code != 0 or result.stdout != expected:
                    raise RuntimeError(f"Cold LOCAL command failed: exit={result.exit_code}, stderr={result.stderr!r}")
                results.append({"machine": index, "exit_code": result.exit_code, "stdout": result.stdout.decode()})
            finally:
                await machine.close()
        prepared = factory.image_cache.prepare(source)
        image = {
            "source": COLD_IMAGE,
            "architecture": prepared.architecture.value,
            "manifest_digest": prepared.manifest_digest,
        }
    return {
        "state": "succeeded",
        "architecture": architecture,
        "kernel": platform.release(),
        "system_python": system_python,
        "python": sys.version,
        "candidate_image": CANDIDATE,
        "source_commit": os.environ["GIT_COMMIT"],
        "tools": versions,
        "cold_image": image,
        "machines": results,
        "training": False,
        "gpu_compute": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected-architecture", required=True)
    args = parser.parse_args()
    result = asyncio.run(check(args.expected_architecture))
    output = Path(os.environ["IRIS_OUTPUT_DIR"])
    (output / "qualification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
