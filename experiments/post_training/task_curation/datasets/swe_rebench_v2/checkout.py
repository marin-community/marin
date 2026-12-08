# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Lower the released SWE-rebench Harbor package with a base-only solver checkout."""

import re
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory

import tomlkit
from shellbox.image import TaskResource, write_resource
from taskcompendium.importers.harbor.package import HarborTask, JobSettings, PackageTests, lower_package
from taskcompendium.pipeline.models import RawRow

# Both the sealed release and the PR pilot used this exact checkout block. Reject a
# different recipe rather than leave a second repository or unspecified refs on disk.
CHECKOUT = re.compile(
    r"^git clone -o origin (?P<url>https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+) /testbed\n"
    r"chmod -R 777 /testbed\ncd /testbed\ngit reset --hard (?P<base>[a-f0-9]{40})\ngit remote remove origin$",
    re.MULTILINE,
)


def base_only_setup(command: str) -> str:
    """Fetch the exact base commit, retaining its identity and tree without future objects."""
    matches = list(CHECKOUT.finditer(command))
    if len(matches) != 1:
        raise ValueError("Expected exactly one published SWE-rebench checkout block")
    match = matches[0]
    checkout = (
        "git init -q /testbed\n"
        "cd /testbed\n"
        f"git fetch --no-tags --depth=1 --no-recurse-submodules {match['url']} {match['base']}\n"
        f"git checkout -q --detach {match['base']}"
    )
    return command[: match.start()] + checkout + command[match.end() :]


def lower_repaired_package(row: RawRow, wrapper: dict) -> HarborTask:
    """Rebuild the native environment and shared verifier from the archived package files."""
    with TemporaryDirectory(prefix="swe-rebench-package-") as folder:
        package = Path(folder) / "task"
        for scope in ("verifier", "oracle"):
            for item in wrapper["resources"][scope]:
                resource = TaskResource.model_validate(item)
                target = package / resource.path
                target.parent.mkdir(parents=True, exist_ok=True)
                write_resource(resource, target)
        manifest = package / "task.toml"
        config = tomlkit.parse(manifest.read_text()).unwrap()
        setup = config["environment"]["setup"]
        command = setup["command"]
        if wrapper["environment_requirements"]["setup_commands"] != [command]:
            raise ValueError(f"Archived Harbor and solver setup differ for {wrapper['id']}")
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
        "source_task_id": wrapper["id"],
        "upstream_id": config["metadata"]["instance_id"],
        "harbor_agent_timeout_sec": str(lowered.episode.agent_timeout),
    }
    return HarborTask(lowered.task.model_copy(update={"labels": labels}), lowered.episode)
