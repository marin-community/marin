# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reproduce one ProgramGym verifier setup on a LOCAL machine and print its full output."""

import asyncio
import json
import os
import sys

sys.path.insert(0, ".")

import fsspec
from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.context import ShellboxContext
from shellbox.machine import Command
from taskcompendium.models import GraderMachine
from taskcompendium.models import TaskSpec as TaskCompendiumSpec
from taskcompendium.pipeline.controls import control_machine_spec
from taskcompendium.pipeline.models import Controls

from experiments.post_training.atlas_v2.adapters.s3_store import open_object_store
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import TASKCOMPENDIUM_SPEC_KEY, StageName, TaskSpec
from experiments.post_training.atlas_v2.stages.convert import CONVERT_LEASE_TTL  # noqa: F401

BASE = "s3://marin-us-east-02a/marin/scratch/atlas-manager/repair-programgym-155"
RUN = "run21-shard"
STORAGE = f"{BASE}/storage-shard5"
TASK_INDEX = int(os.environ.get("TASK_INDEX", "0"))


def read(uri: str) -> bytes:
    fs, path = fsspec.core.url_to_fs(uri, skip_instance_cache=True)
    with fs.open(path, "rb") as handle:
        return handle.read()


def main() -> None:
    import tempfile
    from pathlib import Path

    workdir = Path(tempfile.mkdtemp(prefix="verifier-probe-"))
    db_path = workdir / "atlas_v2.db"
    db_path.write_bytes(read(f"{BASE}/{RUN}/atlas_v2.db"))
    db = LocalAtlasDb(str(db_path))
    store = open_object_store(STORAGE)
    receipts = db.get_valid_receipts("ProgramGym:programgym-1648")
    convert = receipts[StageName.CONVERT]
    rows = store.read_parquet_verified(
        convert.output_ref["converted_uri"], expected_sha256=convert.output_ref["converted_sha256"]
    )
    row = TaskSpec.from_row(rows[TASK_INDEX])
    spec = TaskCompendiumSpec.model_validate(row.grader_config[TASKCOMPENDIUM_SPEC_KEY])
    placement = spec.grader.placement
    assert isinstance(placement, GraderMachine)
    environment = placement.environment.model_copy(update={"storage_mb": None, "execution_user": None})

    async def run() -> None:
        context = ShellboxContext((LocalMachineFactory(),))
        machine = await context.create_machine(control_machine_spec(environment, Controls()))
        try:
            for resource in spec.resources.verifier:
                await machine.upload_resource(resource.model_copy(update={"path": f"tests/{resource.path}"}))
            import base64

            script = next(r for r in spec.resources.verifier if r.path.endswith("programgym-verifier-setup.sh"))
            text = base64.b64decode(script.source.content_base64).decode(errors="replace")
            print("SCRIPT_HEAD", text[:1200], flush=True)
            print("SCRIPT_LINES", len(text.splitlines()), flush=True)
            inspect = await machine.run(
                Command(
                    (
                        "sh",
                        "-c",
                        "wc -l /tests/programgym-verifier-setup.sh; wc -c /tests/programgym-verifier-setup.sh; head -c 400 /tests/programgym-verifier-setup.sh; ls -l /tests | head -20",
                    )
                )
            )
            print("INSPECT", inspect.stdout.decode(errors="replace"), flush=True)
            result = await machine.run(Command(("sh", "-eux", "/tests/programgym-verifier-setup.sh"), cwd="/"))
            print("EXIT", result.exit_code, "REASON", result.reason, flush=True)
            print("STDOUT_ALL", result.stdout.decode(errors="replace")[-3000:], flush=True)
            print("STDERR_ALL", result.stderr.decode(errors="replace")[-8000:], flush=True)
        finally:
            await machine.close()

    asyncio.run(run())
    print(
        "PROBE_DONE", json.dumps({"task": row.task_id, "scripts": [r.path for r in spec.resources.verifier]}), flush=True
    )


if __name__ == "__main__":
    main()
