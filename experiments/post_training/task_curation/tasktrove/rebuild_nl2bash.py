# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regenerate nl2bash references using reviewed commands in fresh actor containers."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from taskcompendium.models import DOCKER_IMAGE_PATTERN

from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import (
    archive_files,
    archive_requirements,
    unpack_task_files,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.nl2bash import (
    OUTPUT_PATH,
    REFERENCE_COLUMN,
    SEED_SCRIPT,
    WORKSPACE,
    RuntimeReference,
    nl2bash_instruction,
    nl2bash_oracle,
    validate_effect_paths,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.nl2bash_check import records
from experiments.post_training.task_curation.datasets.tasktrove.conversion.result import Rejected
from experiments.post_training.task_curation.datasets.tasktrove.nl2bash import CONFIG
from experiments.post_training.task_curation.datasets.tasktrove.source_defects import SOURCE_DEFECTS
from experiments.post_training.task_curation.tasktrove.harbor_export import archive_bytes

SCRIPT_NAME = "qualification.sh"
RUNNER = """\
import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path

MAX_BYTES = 1_048_576
script, output, *paths = sys.argv[1:]
capture = Path(output)
with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as archive:
    archive.extractall("/", filter="data")
subprocess.run(
    ["/bin/bash", script], stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL, check=True, timeout=60,
)
if not capture.is_file() or capture.is_symlink() or capture.stat().st_size > MAX_BYTES:
    raise ValueError("Missing or oversized command capture")
effects = {}
for name in paths:
    path = Path(name)
    if path.is_file() and path.resolve() == path:
        if path.stat().st_size > MAX_BYTES:
            raise ValueError("Oversized workspace file")
        with path.open("rb") as stream:
            effects[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
print(json.dumps({"capture": capture.read_bytes().decode(), "effects": effects}))
"""


class ReviewCase(BaseModel):
    """An independent solution and all required workspace file effects."""

    model_config = ConfigDict(extra="forbid")
    command: str = Field(min_length=1)
    files: tuple[str, ...]


class Observation(BaseModel):
    capture: str
    effects: dict[str, str]


def observe(
    image: str,
    seeds: dict[str, bytes],
    modes: dict[str, str],
    env: dict[str, str],
    command: str,
    paths: tuple[str, ...],
) -> Observation:
    bundle = archive_bytes({**seeds, SCRIPT_NAME: command.encode()}, modes)
    result = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--interactive",
            "--pull=never",
            "--network=none",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--memory=512m",
            "--cpus=1",
            "--pids-limit=128",
            f"--workdir={WORKSPACE}",
            *(f"--env={key}={value}" for key, value in env.items()),
            "--entrypoint=python3",
            image,
            "-c",
            RUNNER,
            f"/{SCRIPT_NAME}",
            OUTPUT_PATH,
            *paths,
        ],
        input=bundle,
        capture_output=True,
        check=True,
        timeout=90,
    )
    return Observation.model_validate_json(result.stdout)


def qualification_inputs(row: dict[str, Any]) -> tuple[dict[str, bytes], dict[str, str], dict[str, str], str, str]:
    """Read the public seeds, launch environment, oracle and archive hash for one case."""
    data = unpack_task_files(row)
    environment = archive_requirements(data)
    if environment.working_directory != WORKSPACE:
        raise ValueError("The archive must run from /workspace")
    task = archive_files(data)
    instruction = nl2bash_instruction(task, row["path"])
    if isinstance(instruction, Rejected):
        raise ValueError(instruction.detail)
    oracle = nl2bash_oracle(task, row["path"])
    if isinstance(oracle, Rejected):
        raise ValueError(oracle.detail)
    seeds = task.under("setup_files/")
    if any(PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts for name in seeds):
        raise ValueError("The archive has an invalid seed path")
    if any(name.startswith("setup_files/") for name in data["archive_links"]):
        raise ValueError("The archive has unsupported seed links")
    modes = {name: data["file_metadata"][name]["mode"] for name in seeds}
    return seeds, modes, environment.environment_variables, oracle, data["archive_sha256"]


def qualify(row: dict[str, Any], case: ReviewCase, image: str) -> RuntimeReference:
    validate_effect_paths(case.files)
    seeds, modes, env, oracle, archive_sha256 = qualification_inputs(row)
    setup = f"set -euo pipefail\nbash {SEED_SCRIPT}\n"
    actual = observe(image, seeds, modes, env, oracle, case.files)
    independent = observe(
        image,
        seeds,
        modes,
        env,
        setup + "{\n" + case.command + f"\n}} > {OUTPUT_PATH} 2>&1\n",
        case.files,
    )
    baseline = observe(image, seeds, modes, env, setup + f": > {OUTPUT_PATH}\n", case.files)
    if records(actual.capture) != records(independent.capture) or actual.effects != independent.effects:
        raise ValueError("The oracle disagrees with the independent solution")
    if actual.effects.keys() != set(case.files):
        raise ValueError("The oracle did not produce all declared file effects")
    if any(baseline.effects.get(path) == sha for path, sha in actual.effects.items()):
        raise ValueError("A declared file's contents did not change from the seeded workspace")
    return RuntimeReference(
        archive_sha256=archive_sha256,
        oracle_sha256=hashlib.sha256(oracle.encode()).hexdigest(),
        image=image,
        expected_output=actual.capture,
        file_sha256=actual.effects,
    )


def rebuild(source_path: Path, review: dict[str, ReviewCase], image: str, output: Path) -> int:
    """Write qualified rows and the disposition of each reviewed path."""
    source = pq.read_table(source_path, columns=["path", "task_binary"])
    rows = source.to_pylist()
    paths = {row["path"] for row in rows}
    if unknown := review.keys() - paths:
        raise ValueError(f"Unknown source rows: {sorted(unknown)}")
    output.mkdir(parents=True)
    report: dict[str, str] = {}
    references = []
    for row in rows:
        path = row["path"]
        reference = None
        if path in review:
            try:
                if reason := SOURCE_DEFECTS.get((CONFIG, path)):
                    raise ValueError(reason)
                reference = qualify(row, review[path], image).model_dump_json()
            except (ValueError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                report[path] = str(error)
            else:
                report[path] = "qualified"
        references.append(reference)
    pq.write_table(
        source.append_column(REFERENCE_COLUMN, pa.array(references, type=pa.string())),
        output / "tasks.parquet",
    )
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    admitted = sum(value is not None for value in references)
    print(f"Qualified {admitted}/{len(review)} reviewed rows ({len(rows)} source rows)")
    return admitted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Pinned TaskTrove tasks.parquet")
    parser.add_argument("--review", type=Path, required=True, help="JSON object keyed by the Parquet path column")
    parser.add_argument("--image", required=True, help="Locally available, digest-pinned prepared actor image")
    parser.add_argument("--output", type=Path, required=True, help="Private, new output directory")
    args = parser.parse_args()
    if re.fullmatch(DOCKER_IMAGE_PATTERN, args.image) is None:
        parser.error("--image must specify an immutable image reference")
    subprocess.run(["docker", "image", "inspect", args.image], stdout=subprocess.DEVNULL, check=True)
    review = TypeAdapter(dict[str, ReviewCase]).validate_json(args.review.read_bytes())
    if rebuild(args.source, review, args.image, args.output) != len(review):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
