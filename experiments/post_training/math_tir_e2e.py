# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise a retained math_tir row through LOCAL startup, Python tools, and grading.

Run in a private mount namespace in a privileged, one-CPU Iris task. The model
replays tool calls and the reference answer; this measures runtime correctness,
not model accuracy. The single and concurrent batches use fresh machines.
"""

import argparse
import asyncio
import base64
import json
import os
import stat
import subprocess
import tempfile
import time
import traceback
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

from rigging.secrets import get_secret
from rolloutengine.engine import RolloutEngine
from rolloutengine.harness.shell import ShellHarness
from rolloutengine.models import CLEANUP_ERRORS_DIAGNOSTIC
from rolloutengine.test_support import ReplayModel, machine_runtime, rollout_spec, tool_call
from shellbox.backends.local.images import IMAGE_CACHE_HOME_SUBDIR, UNPACK_CACHE_SUBDIR, unpack_cached_rootfs
from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.image import RegistryImage, process_image_cache
from skyrl_gym.nemotron_python_tools import NemotronPythonProvider
from taskcompendium.grading_result import Outcome
from taskcompendium.models import TaskSpec, verifyit_spec
from taskcompendium.nemotron_python import NEMOTRON_PYTHON_ACTION_INTERFACE, PYTHON_TOOL_NAME
from verifyit.spec import MathSpec

RETAINED_ROW = Path("vendor/skyrl/skyrl-train/tests/fixtures/retained_math_tir_row.json")
NVIDIA_PARAMS = Path("/proc/driver/nvidia/params")


@contextmanager
def proc_overmount(directory: Path) -> Iterator[str]:
    """Ensure the inherited proc overmount that blocked root image guests exists."""
    if NVIDIA_PARAMS.is_file():
        yield "native"
        return
    driver = directory / "driver"
    (driver / "nvidia").mkdir(parents=True)
    (driver / "nvidia/params").touch()
    parameters = directory / "params"
    parameters.write_text("MathTirRepro: 1\n")
    with ExitStack() as mounts:
        subprocess.run(["mount", "--bind", str(driver), "/proc/driver"], check=True)
        mounts.callback(subprocess.run, ["umount", "/proc/driver"], check=True)
        subprocess.run(["mount", "--bind", str(parameters), str(NVIDIA_PARAMS)], check=True)
        mounts.callback(subprocess.run, ["umount", str(NVIDIA_PARAMS)], check=True)
        yield "recreated on CPU node in private mount namespace"


async def run_batch(task: TaskSpec, factory: LocalMachineFactory, count: int) -> dict:
    engine = RolloutEngine(
        {"local": factory},
        {"shell": ShellHarness(command_timeout=30, tools={NEMOTRON_PYTHON_ACTION_INTERFACE: NemotronPythonProvider()})},
    )
    grader = verifyit_spec(task.grader)
    assert isinstance(grader, MathSpec)
    spec = rollout_spec(
        task,
        machine=machine_runtime(startup_timeout=600, cleanup_timeout=60),
        max_turns=3,
        verifier_timeout=60,
        cleanup_timeout=60,
    )
    # Every attempt must reach its first model turn before any can finish. This
    # proves the requested number of machines coexist instead of draining a queue.
    ready = asyncio.Barrier(count)

    async def one(index: int) -> dict:
        started = time.monotonic()
        model = ReplayModel(
            [
                tool_call(PYTHON_TOOL_NAME, {"code": f"value = {index}; print(value)"}, call_id="initialize"),
                tool_call(PYTHON_TOOL_NAME, {"code": "print(value + 1)"}, call_id="reuse"),
                {"role": "assistant", "content": f"\\boxed{{{grader.expected}}}"},
            ]
        )

        async def complete(request):
            if not model.requests:
                await ready.wait()
            return await model.complete(request)

        try:
            result = await engine.run_task(spec, complete)
            observations = [
                message["content"] for message in result.rollout.conversations[0].messages if message["role"] == "tool"
            ]
            assert observations == [str(index), str(index + 1)], observations
            assert (result.grade.status, result.grade.reward) == (Outcome.GRADED, 1.0), result.grade
            assert not result.grade.diagnostics.get(CLEANUP_ERRORS_DIAGNOSTIC), result.grade.diagnostics
            record = {"index": index, "passed": True, "observations": observations, "reward": result.grade.reward}
        except Exception as error:
            await ready.abort()
            traceback.print_exc()
            record = {"index": index, "passed": False, "error": f"{type(error).__name__}: {error}"}
        record["seconds"] = round(time.monotonic() - started, 3)
        print(json.dumps(record), flush=True)
        return record

    records = await asyncio.gather(*(one(index) for index in range(count)))
    return {"concurrency": count, "passed": sum(row["passed"] for row in records), "results": records}


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrency", type=int, default=32)
    args = parser.parse_args()
    assert os.geteuid() == 0, "The deployment repro requires root UID 0"
    task = TaskSpec.model_validate_json(RETAINED_ROW.read_text())
    image = task.environment_requirements.docker_image
    assert image is not None
    output = Path(os.environ["IRIS_OUTPUT_DIR"]) / "math-tir-e2e.json"
    report = {"uid": os.geteuid(), "node": os.uname().nodename, "task": task.id, "image": image, "batches": []}
    with (
        tempfile.TemporaryDirectory(prefix="math-tir-e2e-") as temporary,
        proc_overmount(Path(temporary)) as overmount,
    ):
        directory = Path(temporary)
        report["nvidia_proc_overmount"] = overmount
        token = get_secret("GH_GHCR_PULL")
        assert token, "GH_GHCR_PULL must be forwarded with --secret"
        pair = token if ":" in token else f"pull:{token}"
        authfile = directory / "auth.json"
        authfile.write_text(json.dumps({"auths": {"ghcr.io": {"auth": base64.b64encode(pair.encode()).decode()}}}))
        authfile.chmod(0o600)
        cache_directory = Path(tempfile.gettempdir()) / IMAGE_CACHE_HOME_SUBDIR
        cache = process_image_cache(cache_directory, authfile, None)
        print(json.dumps(report), flush=True)
        prepared = await asyncio.to_thread(cache.prepare, RegistryImage(image))
        factory = LocalMachineFactory(
            image_cache=cache_directory, authfile=authfile, max_concurrent_machines=args.concurrency
        )
        cached = await asyncio.to_thread(
            unpack_cached_rootfs, prepared, cache_directory / UNPACK_CACHE_SUBDIR, factory.umoci
        )
        assert cached.root_marker is not None
        mode = (cached.root / cached.root_marker).stat().st_mode
        report["overlay_supported"] = factory.overlay_supported
        report["marker"] = {
            "path": cached.root_marker,
            "is_directory": stat.S_ISDIR(mode),
            "is_regular": stat.S_ISREG(mode),
        }
        print(json.dumps(report), flush=True)
        assert factory.overlay_supported, "This repro must exercise overlay readiness"
        for count in (1, args.concurrency):
            report["batches"].append(await run_batch(task, factory, count))
            output.write_text(json.dumps(report, indent=2))
            if report["batches"][-1]["passed"] != count:
                break
    print(json.dumps(report), flush=True)
    return (
        0
        if len(report["batches"]) == 2 and all(batch["passed"] == batch["concurrency"] for batch in report["batches"])
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
