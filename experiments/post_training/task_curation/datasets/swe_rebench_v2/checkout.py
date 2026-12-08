# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Lower the released SWE-rebench Harbor package with a base-only solver checkout."""

import re
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory

import tomlkit
from pydantic import BaseModel
from shellbox.image import write_resource
from taskcompendium.importers.harbor.package import HarborTask, JobSettings, PackageTests, lower_package
from taskcompendium.models import ResourceGroups, Source
from taskcompendium.pipeline.models import RawRow

# Match the archived setup verbatim so a changed checkout recipe requires review.
TESTBED = "/testbed"
CHECKOUT = re.compile(
    rf"^git clone -o origin (?P<url>https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+) {TESTBED}\n"
    rf"chmod -R 777 {TESTBED}\ncd {TESTBED}\ngit reset --hard (?P<base>[a-f0-9]{{40}})\ngit remote remove origin$",
    re.MULTILINE,
)


def base_only_setup(command: str) -> str:
    """Replace the archived full clone with a shallow fetch of the exact base commit."""
    matches = list(CHECKOUT.finditer(command))
    if len(matches) != 1:
        raise ValueError("Expected exactly one published SWE-rebench checkout block")
    match = matches[0]
    checkout = (
        f"git init -q {TESTBED}\n"
        f"cd {TESTBED}\n"
        f"git fetch --no-tags --depth=1 --no-recurse-submodules {match['url']} {match['base']}\n"
        f"git checkout -q --detach {match['base']}"
    )
    return command[: match.start()] + checkout + command[match.end() :]


class ArchivedEnvironment(BaseModel):
    setup_commands: tuple[str, ...]


class ArchivedPackage(BaseModel):
    """Fields of the historical wrapper used to recover its native Harbor package."""

    id: str
    source: Source
    resources: ResourceGroups
    environment_requirements: ArchivedEnvironment


def _write_package(resources: ResourceGroups, package: Path) -> None:
    if resources.all or resources.worker:
        raise ValueError("Expected the native archive in verifier and oracle resources only")
    for resource in (*resources.verifier, *resources.oracle):
        target = package / resource.path
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise ValueError(f"Duplicate archived package path: {resource.path}")
        write_resource(resource, target)


def lower_repaired_package(row: RawRow, wrapper: ArchivedPackage) -> HarborTask:
    """Recover the native package and its episode limits with the repaired setup."""
    with TemporaryDirectory(prefix="swe-rebench-package-") as folder:
        package = Path(folder) / "task"
        _write_package(wrapper.resources, package)
        manifest = package / "task.toml"
        config = tomlkit.parse(manifest.read_text()).unwrap()
        setup = config["environment"]["setup"]
        command = setup["command"]
        if wrapper.environment_requirements.setup_commands != (command,):
            raise ValueError(f"Archived Harbor and solver setup differ for {wrapper.id}")
        # ShellBox launches setup with sh, while these packages declare a Bash script.
        setup["command"] = "exec bash -c " + shlex.quote(base_only_setup(command))
        manifest.write_text(tomlkit.dumps(config))
        lowered = lower_package(
            package,
            task_id=row.id,
            source=row.source,
            rule=PackageTests(),
            image_digests={},
            job=JobSettings(setup_timeout=setup["timeout_sec"]),
        )
    labels = {
        **lowered.task.labels,
        "source_task_id": wrapper.id,
        "upstream_id": config["metadata"]["instance_id"],
        "harbor_agent_timeout_sec": str(lowered.episode.agent_timeout),
    }
    return HarborTask(lowered.task.model_copy(update={"labels": labels}), lowered.episode)
