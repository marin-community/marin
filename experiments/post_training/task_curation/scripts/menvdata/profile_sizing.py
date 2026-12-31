# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure the smallest sandbox that runs each language's MEnvData-SWE rows.

Runs inside an Iris CPU job on the marin cluster and drives Daytona directly, because the curation
worker image does not carry the Daytona SDK. It samples a fixed number of retained rows per language
and, for each one, walks the sizing grid in ascending order: the first point where the row's own
evaluation script passes its gold patch is that row's requirement, and a submission that only adds an
unrelated file must then fail in the same machine. A row that fails at every point is reported as
unmeasured rather than sized by guesswork.

Each sandbox is created from the row's digest-pinned image with the network denied, stops after its
probe, and is always closed, so the run holds one sandbox per concurrent worker and never a fleet.
"""

import asyncio
import io
import json
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import requests
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from shellbox.backends.daytona.connection import DaytonaConnection
from shellbox.backends.daytona.machine import DaytonaMachineFactory
from shellbox.backends.daytona.snapshot import list_snapshots, snapshot_request_for_spec
from shellbox.image import RegistryImage
from shellbox.machine import Command, MachineCapability, MachineSpec, NetworkPolicy

REPO = "ernie-research/MEnvData-SWE"
REVISION = "edfaa7bf15ada849c3bd63f55a5e3ab9e85359c2"
DATA_URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/swe-images.jsonl"
OUT_URI = "s3://marin-us-east-02a/marin/atlas/menvdata-swe/2026.12.30.1/profiling/sizing.json"
COHORT = "experiments/post_training/task_curation/datasets/menvdata_swe_cohort.json"
LOCK = "experiments/post_training/task_curation/datasets/menvdata_swe_images.json"
EVAL_TEMPLATE = "experiments/post_training/task_curation/datasets/menvdata_swe_eval.sh"

ROWS_PER_LANGUAGE = 2
ONLY_LANGUAGES: tuple[str, ...] = ()
"""Languages this pass measures; the earlier pass measured the other six."""
CONCURRENCY = 3
SEED = 0
PROBE_TIMEOUT = 7200.0
SETUP_TIMEOUT = 1800.0
STARTUP_TIMEOUT = 1800.0
WORKDIR = "/testbed"
ROOT = "root"
TESTS = "/tmp/menv-tests"
LOG = "/tmp/verifier/post_patch_log.txt"

GRID = (
    (1, 2048, 2048),
    (1, 2048, 4096),
    (2, 4096, 4096),
    (2, 4096, 10240),
    (4, 8192, 10240),
)
LANGUAGE_SLUGS = {
    "C": "c",
    "C++": "cpp",
    "Go": "go",
    "Java": "java",
    "JavaScript": "javascript",
    "PHP": "php",
    "Python": "python",
    "Ruby": "ruby",
    "Rust": "rust",
    "TypeScript": "typescript",
}
INSTANCE = re.compile(r"^(?P<owner>.+?)__(?P<name>.+?)-(?P<pr>\d+)$")


@dataclass(frozen=True)
class Row:
    instance: str
    language: str
    repo: str
    base_commit: str
    image: str
    eval_script: str
    gold_patch: str


@dataclass(frozen=True)
class Probe:
    language: str
    instance: str
    point: tuple[int, int, int]
    gold_exit: int | None
    negative_exit: int | None
    seconds: float
    detail: str

    def line(self) -> str:
        cpus, memory_mb, storage_mb = self.point
        return (
            f"PROBE {self.language} {self.instance} {cpus}cpu/{memory_mb}mb/{storage_mb}mb "
            f"gold={self.gold_exit} negative={self.negative_exit} seconds={self.seconds:.0f} {self.detail}"
        )


def rows(languages: tuple[str, ...] = ONLY_LANGUAGES) -> list[Row]:
    """Two retained rows per language, seeded, with everything a probe needs."""
    cohort = json.loads(Path(COHORT).read_text(encoding="utf-8"))
    images = json.loads(Path(LOCK).read_text(encoding="utf-8"))["images"]
    response = requests.get(DATA_URL, timeout=600)
    response.raise_for_status()
    pinned: dict[str, dict] = {}
    with io.BytesIO(response.content) as handle:
        for line in handle:
            line = line.strip()
            if line:
                row = json.loads(line)
                pinned[str(row.get("instance_id"))] = row
    excluded = (
        set(cohort["banned_instance_ids"])
        | set(cohort["overlap_instance_ids"])
        | set(cohort["unavailable_instance_ids"])
    )
    generator = random.Random(SEED)
    selected: list[Row] = []
    for language, ids in sorted(cohort["candidate_instance_ids"].items()):
        if languages and language not in languages:
            continue
        retained = sorted(instance for instance in ids if instance not in excluded)
        for instance in generator.sample(retained, min(ROWS_PER_LANGUAGE, len(retained))):
            row = pinned[instance]
            declared = str(row.get("image_name"))
            reference = declared if "/" in declared else f"mcatwj/{declared}"
            digest = images.get(reference)
            if digest is None:
                continue
            selected.append(
                Row(
                    instance=instance,
                    language=language,
                    repo=str(row.get("repo")),
                    base_commit=str(row.get("base_commit")),
                    image=f"{reference}@{digest}",
                    eval_script=str(row.get("eval_script")),
                    gold_patch=str(row.get("patch")),
                )
            )
    return selected


async def delete_own_snapshot(client, spec: MachineSpec, preexisting: set[str]) -> str | None:
    """Delete the snapshot this probe created, and only a name our run introduced."""
    name = snapshot_request_for_spec(spec).name
    if name in preexisting:
        return None
    try:
        snapshot = await client.snapshot.get(name)
    except Exception as error:
        print("SNAPSHOT_ABSENT", name, type(error).__name__, flush=True)
        return None
    await client.snapshot.delete(snapshot)
    print("SNAPSHOT_DELETED", name, flush=True)
    return name


async def probe(
    row: Row, point: tuple[int, int, int], factory: DaytonaMachineFactory, client, preexisting: set[str]
) -> Probe:
    """Run the gold patch and an unrelated change in one sandbox at one grid point."""
    cpus, memory_mb, storage_mb = point
    started = time.monotonic()
    spec = MachineSpec(
        source=RegistryImage(row.image),
        workdir=WORKDIR,
        network=NetworkPolicy.DENY,
        cpus=cpus,
        memory_mb=memory_mb,
        storage_mb=storage_mb,
        startup_timeout=STARTUP_TIMEOUT,
        required_command_user=ROOT,
        capabilities=MachineCapability.SHELL | MachineCapability.FILESYSTEM | MachineCapability.GIT_REPOSITORY,
    )
    machine = await factory.create(spec)
    try:
        setup = await machine.run(
            Command(
                (
                    "bash",
                    "-lc",
                    f"cd {WORKDIR} || exit 1; "
                    f"git -c safe.directory={WORKDIR} -c core.logAllRefUpdates=false "
                    f"reset --hard {row.base_commit} >/tmp/setup.log 2>&1 || {{ "
                    "rm -rf /tmp/gitdir; cp -a .git /tmp/gitdir && chmod -R u+w /tmp/gitdir; "
                    f"GIT_DIR=/tmp/gitdir GIT_WORK_TREE={WORKDIR} "
                    f"git -c safe.directory={WORKDIR} -c core.logAllRefUpdates=false "
                    f"reset --hard {row.base_commit} || {{ tail -5 /tmp/setup.log; exit 1; }}; }}; "
                    f"git -c safe.directory={WORKDIR} clean -qfd >/dev/null 2>&1 || true; "
                    f"git -c safe.directory={WORKDIR} status --short | head -3",
                ),
                cwd="/",
                user=ROOT,
                timeout=SETUP_TIMEOUT,
            )
        )
        if setup.exit_code != 0:
            detail = (setup.stderr or setup.stdout or b"").decode(errors="replace").strip().splitlines()
            return Probe(
                row.language,
                row.instance,
                point,
                None,
                None,
                time.monotonic() - started,
                f"setup_failed:{detail[-1][:120] if detail else 'no output'}",
            )
        template = Path(EVAL_TEMPLATE).read_bytes()
        await machine.upload_files(
            (
                (f"{TESTS}/evaluate.sh", template),
                (f"{TESTS}/row_eval.sh", row.eval_script.encode()),
                ("/tmp/gold.patch", row.gold_patch.encode()),
                ("/tmp/negative.patch", b""),
            )
        )
        environment = {"MENV_WORKDIR": WORKDIR, "MENV_TESTS": TESTS, "MENV_LOG": LOG}
        gold = await machine.run(
            Command(
                ("bash", f"{TESTS}/evaluate.sh", "/tmp/gold.patch"),
                cwd=WORKDIR,
                env=environment,
                user=ROOT,
                timeout=PROBE_TIMEOUT,
            )
        )
        if gold.exit_code != 0:
            detail = (gold.stderr or b"").decode(errors="replace").strip().splitlines()
            return Probe(
                row.language,
                row.instance,
                point,
                gold.exit_code,
                None,
                time.monotonic() - started,
                f"gold_failed:{detail[-1][:120] if detail else 'no output'}",
            )
        reset = await machine.run(
            Command(
                ("bash", "-lc", f"cd {WORKDIR} && git checkout -- . && git clean -qfd"),
                cwd=WORKDIR,
                user=ROOT,
                timeout=SETUP_TIMEOUT,
            )
        )
        if reset.exit_code != 0:
            return Probe(
                row.language, row.instance, point, gold.exit_code, None, time.monotonic() - started, "reset_failed"
            )
        negative = await machine.run(
            Command(
                ("bash", f"{TESTS}/evaluate.sh", "/tmp/negative.patch"),
                cwd=WORKDIR,
                env={**environment, "MENV_ALLOW_EMPTY": "1"},
                user=ROOT,
                timeout=PROBE_TIMEOUT,
            )
        )
        return Probe(
            row.language,
            row.instance,
            point,
            gold.exit_code,
            negative.exit_code,
            time.monotonic() - started,
            "selected" if negative.exit_code not in (0, None) else "negative_passed",
        )
    finally:
        await machine.close()
        await delete_own_snapshot(client, spec, preexisting)


async def profile(rows_: list[Row]) -> list[Probe]:
    """Walk the grid per row, stopping at the first point where the row's gold patch passes."""
    connection = DaytonaConnection(api_key=require_secret("DAYTONA_API_KEY"))
    factory = DaytonaMachineFactory(connection.client_factory(), labels={"owner": "atlas-menvdata-sizing"})
    semaphore = asyncio.Semaphore(CONCURRENCY)
    probes: list[Probe] = []
    async with connection.client_factory()() as client:
        preexisting = {snapshot.name for snapshot in await list_snapshots(client)}
        print("PREEXISTING_SNAPSHOTS", len(preexisting), flush=True)

        async def walk(row: Row) -> None:
            async with semaphore:
                for point in GRID:
                    result = await probe(row, point, factory, client, preexisting)
                    probes.append(result)
                    print(result.line(), flush=True)
                    if result.gold_exit == 0:
                        return

        await asyncio.gather(*(walk(row) for row in rows_))
    return probes


def main() -> None:
    configure_coreweave_s3()
    selected = rows(tuple(sys.argv[1:]))
    print("ROWS", len(selected), flush=True)
    probes = asyncio.run(profile(selected))
    measured = [probe for probe in probes if probe.gold_exit == 0]
    summary = {
        "revision": REVISION,
        "rows_sampled": len(selected),
        "rows_measured": len({probe.instance for probe in measured}),
        "grid": [list(point) for point in GRID],
        "probes": [probe.__dict__ for probe in probes],
    }
    StoragePath(OUT_URI).write_bytes(json.dumps(summary, indent=2, default=list, sort_keys=True).encode())
    print("SUMMARY rows", len(selected), "measured", summary["rows_measured"], "probes", len(probes), flush=True)
    sys.exit(0 if summary["rows_measured"] == len(selected) else 1)


if __name__ == "__main__":
    main()
