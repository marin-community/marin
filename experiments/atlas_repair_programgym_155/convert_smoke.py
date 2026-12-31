# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert real ProgramGym packages with the repaired converter, in region.

The census showed 3 base images, 33 distinct environment Dockerfiles and 468 Compose ``build`` mappings
that carry only host-templated arguments. This job lowers a sample that covers both Compose and
non-Compose packages and every base image, through the repository's own converter, so the repair is
proven on shipped bytes before the whole population is ingested.
"""

import collections
import json
from pathlib import Path

from huggingface_hub import snapshot_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets import programgym
from experiments.post_training.task_curation.harbor_packages import package_archive

REPO = "ProgramGym/programgym-1648"
REVISION = "f5316a06083461745124f8e12b290b4733356402"
SAMPLE = 12
OUTPUT = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/atlas-repair-programgym-155/20261231/convert.json"
COMPOSE_NAMES = ("docker-compose.yaml", "docker-compose.yml", "compose.yaml", "compose.yml")


def row_for(directory: Path) -> RawRow:
    return RawRow(
        id=f"ProgramGym:programgym-1648:{directory.name}",
        source=Source(
            dataset="ProgramGym/programgym-1648", revision=REVISION, row=directory.name, importer_revision="1"
        ),
        data={"name": directory.name, "archive": package_archive(directory)},
    )


def summarize_result(task: TaskSpec | ImportRejection) -> dict:
    if isinstance(task, ImportRejection):
        return {"outcome": str(task.kind), "reason": task.reason, "detail": str(task.detail)[:300]}
    agent = task.environment_requirements
    placement = task.grader.placement
    environment = getattr(placement, "environment", None)
    return {
        "outcome": "task",
        "network": agent.network.value,
        "offline_after_setup": agent.offline_after_setup,
        "docker_image": agent.docker_image,
        "setup_commands": [str(command)[:200] for command in agent.setup_commands],
        "grader_network": None if environment is None else environment.network.value,
        "grader_image": None if environment is None else environment.docker_image,
        "grader_setup": None if environment is None else [str(c)[:200] for c in environment.setup_commands],
        "grader_kind": task.grader.kind,
        "grader_argv": list(task.grader.argv),
        "placement": placement.kind,
        "docker_build_files": sorted(file.path for file in (agent.docker_build.files if agent.docker_build else ())),
        "cpus": agent.cpus,
        "memory_mb": agent.memory_mb,
        "storage_mb": agent.storage_mb,
        "working_directory": agent.working_directory,
        "prompt_head": (task.context.events[0].content if task.context.events else "")[:200],
        "labels": task.labels,
    }


def sample_directories(root: Path) -> tuple[list[Path], dict[str, int]]:
    """One Compose and one non-Compose package per base image, so the sample covers both shapes."""
    directories = sorted(path.parent for path in root.glob("**/task.toml"))
    bases: dict[str, list[Path]] = collections.defaultdict(list)
    for directory in directories:
        text = (directory / "environment" / "Dockerfile").read_text()
        base = next(line.split()[1] for line in text.splitlines() if line.strip().upper().startswith("FROM "))
        bases[base].append(directory)
    compose = {
        directory for directory in directories if any((directory / "environment" / name).is_file() for name in COMPOSE_NAMES)
    }
    sample: list[Path] = []
    for items in bases.values():
        sample.append(next((item for item in items if item in compose), items[0]))
        sample.append(next((item for item in items if item not in compose), items[0]))
    return list(dict.fromkeys(sample))[:SAMPLE], {base: len(items) for base, items in bases.items()}


def main() -> None:
    configure_coreweave_s3()
    config_root = Path(
        snapshot_download(
            REPO,
            repo_type="dataset",
            revision=REVISION,
            local_dir="/tmp/programgym-configs",
            allow_patterns=["**/task.toml", "**/Dockerfile", *(f"**/{name}" for name in COMPOSE_NAMES)],
        )
    )
    sample, bases = sample_directories(config_root)
    print(f"BASES {json.dumps(bases, sort_keys=True)} SAMPLE {[directory.name for directory in sample]}", flush=True)

    root = Path(
        snapshot_download(
            REPO,
            repo_type="dataset",
            revision=REVISION,
            local_dir="/tmp/programgym-sample",
            allow_patterns=[f"{directory.name}/**" for directory in sample],
        )
    )
    results = {}
    for directory in sample:
        package = root / directory.name
        try:
            results[directory.name] = summarize_result(programgym.convert(row_for(package), ConversionContext({}, None)))
        except Exception as error:  # noqa: BLE001 - the exception class is the finding
            results[directory.name] = {"outcome": "raised", "detail": f"{type(error).__name__}: {error}"[:400]}
        print(f"CONVERT {directory.name} {json.dumps(results[directory.name], sort_keys=True)}", flush=True)

    outcomes = collections.Counter(result["outcome"] for result in results.values())
    payload = {"repo": REPO, "revision": REVISION, "sample": [d.name for d in sample], "results": results}
    encoded = json.dumps(payload, indent=1, sort_keys=True).encode()
    StoragePath(OUTPUT).write_bytes(encoded)
    print(f"OUTCOMES {json.dumps(dict(outcomes), sort_keys=True)}", flush=True)
    print(f"OUTPUT {OUTPUT} BYTES {len(encoded)}", flush=True)


if __name__ == "__main__":
    main()
