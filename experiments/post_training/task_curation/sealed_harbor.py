# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Lower a sealed Harbor wrapper into a task that Marin runs and grades.

A sealed wrapper is a released task with no grader whose resources carry a Harbor package that
only a Harbor trial grades. Lowering the package, as Harbor runs it, gives the task its setup files
on the agent's machine and the package's own grader.
"""

from collections.abc import Callable, Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

from shellbox.image import TaskResource
from taskcompendium.importers.harbor.package import JobSettings, PackageTests, lower_package
from taskcompendium.models import NoGrader, TaskSpec
from taskcompendium.runtime.resources import write_resources


def lower_sealed_wrapper(
    wrapper: TaskSpec,
    package_files: tuple[TaskResource, ...],
    *,
    image_digests: Mapping[str, str],
    job: Callable[[Path], JobSettings],
) -> TaskSpec:
    """Lower the package that ``package_files`` hold, keeping the wrapper's tags and labels.

    ``job`` reads the written package, may repair its files in place before lowering, raises when
    the package fails the source's own checks, and returns the settings to lower it with.
    """
    if not isinstance(wrapper.grader, NoGrader):
        raise ValueError(f"A sealed wrapper already has a grader: {wrapper.id}")
    with TemporaryDirectory(prefix="sealed-harbor-package-") as directory:
        package = Path(directory)
        write_resources(package_files, package)
        task = lower_package(
            package,
            task_id=wrapper.id,
            source=wrapper.source,
            rule=PackageTests(),
            image_digests=image_digests,
            job=job(package),
        ).task
    # The wrapper's labels replace the lowered ones, which name the temporary package directory.
    return task.model_copy(update={"tags": wrapper.tags, "labels": wrapper.labels})
