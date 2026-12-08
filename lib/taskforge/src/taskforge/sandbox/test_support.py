# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Machine and object-store fakes for offline sandbox tests."""

import hashlib
import http.server
import json
import threading
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

from pydantic import JsonValue
from shellbox.backends.shellsim.machine import ShellSimMachine, ShellSimMachineFactory
from shellbox.image import RegistryImage
from shellbox.machine import (
    LINUX_PROCESS_CAPABILITIES,
    Backend,
    Command,
    CommandSemantics,
    DockerImage,
    ExecutionRequirements,
    ExitReason,
    Machine,
    MachineSpec,
    PackageSpec,
    Result,
    check_execution_requirements,
)
from taskcompendium.grader import GraderPackage
from taskcompendium.models import EnvironmentRequirements
from taskcompendium.runtime.resources import inline_resource

from taskforge.spec.draft import GRADER_RESOURCE_ROOT, PYTHON_GRADER_ARGV, script_grader
from taskforge.spec.verdict import VERDICT_REWARD

SHELL_GRADER_ARGV = ("sh", f"{GRADER_RESOURCE_ROOT}/grade.sh")


class PortlessShellSimFactory(ShellSimMachineFactory):
    """ShellSim machines without the catalog's CPython that ``draft.requirements(image=None)`` asks for.

    TESTING.md leaves ShellSim's guest interpreter and ports to ShellSim's own suite, so the unit suite
    never fetches the port: a machine here has ShellSim's built-in shell tools only, and stays offline.
    """

    async def create(self, spec: MachineSpec) -> ShellSimMachine:
        if isinstance(spec.source, PackageSpec):
            spec = replace(spec, source=replace(spec.source, pypi_packages=None))
        return await super().create(spec)


@dataclass(frozen=True)
class FixtureImageFactory:
    """Stand in for a container backend: every image's commands run on ShellSim's built-in filesystem.

    A bare ShellSim machine has ``sh`` and ``jq`` but no ``python3`` (shellsim 0.1.36), so a grader
    program on the grader-base image or a task image is a ``sh`` script (``shell_grader``); the image
    itself is never pulled.
    """

    backend: Backend = Backend.DOCKER

    def check_environment(self, requirements: ExecutionRequirements, spec: MachineSpec) -> None:
        """Check ``requirements`` as the Docker factory does, against the image ``spec`` names."""
        reference = spec.source.reference if isinstance(spec.source, DockerImage | RegistryImage) else None
        check_execution_requirements(
            requirements,
            spec,
            semantics=CommandSemantics.LINUX_PROCESS,
            capabilities=LINUX_PROCESS_CAPABILITIES,
            image_reference=reference,
        )

    async def create(self, spec: MachineSpec) -> ShellSimMachine:
        return await ShellSimMachineFactory().create(
            replace(spec, source=PackageSpec(), workdir=spec.workdir or "/workspace")
        )


@dataclass
class ShellGradedMachine:
    """A fixture machine that runs ``PYTHON_GRADER_ARGV`` (``python3 /tests/grade.py``) with ``sh``."""

    machine: Machine

    async def run(self, command: Command) -> Result:
        if command.argv == PYTHON_GRADER_ARGV:
            command = replace(command, argv=("sh", *PYTHON_GRADER_ARGV[1:]))
        return await self.machine.run(command)

    async def upload(self, source: Path, target: str) -> None:
        await self.machine.upload(source, target)

    async def download(self, source: str, target: Path) -> None:
        await self.machine.download(source, target)

    async def close(self) -> None:
        await self.machine.close()


@dataclass(frozen=True)
class ShellGraderImageFactory:
    """``FixtureImageFactory`` machines that run Taskforge's grader command, ``python3 /tests/grade.py``, with ``sh``.

    The build template packages every script grader a model writes as that command, and a bare ShellSim
    machine has no python3. A test on these machines writes its grader programs in sh: it checks how the
    template packages, runs and reads a grader, not the language of the program.
    """

    images: FixtureImageFactory = FixtureImageFactory()

    @property
    def backend(self) -> Backend:
        return self.images.backend

    def check_environment(self, requirements: ExecutionRequirements, spec: MachineSpec) -> None:
        self.images.check_environment(requirements, spec)

    async def create(self, spec: MachineSpec) -> ShellGradedMachine:
        return ShellGradedMachine(await self.images.create(spec))


@dataclass
class SlowGraderMachine:
    """A fixture machine whose grader command may come back ``TIMED_OUT``, as ``SlowGraderFactory`` decides."""

    machine: Machine
    factory: "SlowGraderFactory"

    async def run(self, command: Command) -> Result:
        if command.argv in (PYTHON_GRADER_ARGV, SHELL_GRADER_ARGV):
            self.factory.grader_runs += 1
            if self.factory.grader_runs <= self.factory.timeouts:
                return Result(None, b"", b"", False, False, ExitReason.TIMED_OUT)
        return await self.machine.run(command)

    async def upload(self, source: Path, target: str) -> None:
        await self.machine.upload(source, target)

    async def download(self, source: str, target: Path) -> None:
        await self.machine.download(source, target)

    async def close(self) -> None:
        await self.machine.close()


@dataclass
class SlowGraderFactory:
    """``ShellGraderImageFactory`` machines on a sandbox too slow for the grader: the first ``timeouts`` grader
    commands, counted across every machine it creates, come back ``TIMED_OUT`` without running.

    ``machines`` and ``grader_runs`` count the machines created and the grader commands run.
    """

    timeouts: int
    machines: int = 0
    grader_runs: int = 0
    images: ShellGraderImageFactory = field(default_factory=ShellGraderImageFactory)

    @property
    def backend(self) -> Backend:
        return self.images.backend

    def check_environment(self, requirements: ExecutionRequirements, spec: MachineSpec) -> None:
        self.images.check_environment(requirements, spec)

    async def create(self, spec: MachineSpec) -> SlowGraderMachine:
        self.machines += 1
        return SlowGraderMachine(await self.images.create(spec), self)


def shell_grader(
    script: str,
    config: Mapping[str, JsonValue],
    *,
    environment: EnvironmentRequirements,
    answer_path: str | None,
    timeout: float,
) -> GraderPackage:
    """``python_grader``'s package with a ``sh`` program: ``script`` is ``/tests/grade.sh``, run as
    ``SHELL_GRADER_ARGV``, ``config`` its private ``/tests/config.json``, and it writes its verdict to
    ``GRADER_VERDICT_PATH``."""
    files = (
        inline_resource("grade.sh", script.encode()),
        inline_resource("config.json", json.dumps(dict(config), sort_keys=True).encode()),
    )
    return script_grader(
        SHELL_GRADER_ARGV,
        VERDICT_REWARD,
        environment=environment,
        answer_path=answer_path,
        timeout=timeout,
        files=files,
    )


class FakeObjectStore:
    """A path-style S3 fake: multipart uploads, GETs and DELETEs over plain HTTP."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.uploads: dict[str, dict[int, bytes]] = {}
        self.deleted: list[str] = []
        self.started = 0

    def serve(self) -> tuple[str, http.server.HTTPServer]:
        store = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _body(self) -> bytes:
                length = int(self.headers.get("Content-Length", "0"))
                return self.rfile.read(length) if length else b""

            def do_POST(self) -> None:
                query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query, keep_blank_values=True)
                key = self.path.split("?")[0].lstrip("/")
                if "uploads" in query:
                    store.started += 1
                    upload_id = f"upload-{store.started}"
                    store.uploads[upload_id] = {}
                    body = (
                        '<?xml version="1.0"?><InitiateMultipartUploadResult>'
                        f"<UploadId>{upload_id}</UploadId></InitiateMultipartUploadResult>"
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif "uploadId" in query:
                    upload_id = query["uploadId"][0]
                    parts = store.uploads.pop(upload_id, {})
                    store.objects[key] = b"".join(parts[number] for number in sorted(parts))
                    body = b'<?xml version="1.0"?><CompleteMultipartUploadResult/>'
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(400)
                    self.end_headers()

            def do_PUT(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                query = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
                key = parsed.path.lstrip("/")
                body = self._body()
                if "partNumber" in query:
                    store.uploads[query["uploadId"][0]][int(query["partNumber"][0])] = body
                    self.send_response(200)
                    self.send_header("ETag", f'"{hashlib.sha256(body).hexdigest()}"')
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                else:
                    store.objects[key] = body
                    self.send_response(200)
                    self.send_header("Content-Length", "0")
                    self.end_headers()

            def do_GET(self) -> None:
                key = urllib.parse.urlparse(self.path).path.lstrip("/")
                body = store.objects.get(key)
                if body is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                for offset in range(0, len(body), 8 * 1024 * 1024):
                    self.wfile.write(body[offset : offset + (8 * 1024 * 1024)])

            def do_DELETE(self) -> None:
                key = urllib.parse.urlparse(self.path).path.lstrip("/")
                store.deleted.append(key)
                store.objects.pop(key, None)
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - Match the parent keyword API.
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return f"http://127.0.0.1:{server.server_port}", server
