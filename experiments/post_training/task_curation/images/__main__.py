# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build registered environments into MARIN_PREFIX artifacts or publish named grader images to GHCR.

Run with ``python -m experiments.post_training.task_curation.images``. The artifact types and build steps
live in ``images.build``: an artifact recorded from ``__main__`` would name ``__main__`` as its result
type, which a driver could not load.
"""

import logging
from functools import partial
from pathlib import Path

import click
from marin.execution.lazy import run
from rigging.filesystem.s3_compat import configure_coreweave_s3
from taskcompendium.runtime.local import IDENTITY_CHARS

from experiments.evaluation.benchmarks.environments import (
    ALIAS_GRADER,
    BASIC_GRADER,
    EVAL_MINI_GRADER_RECIPE,
    INSTRUCTION_ENVIRONMENTS,
    LIVECODEBENCH_GRADER,
    LIVECODEBENCH_PRO_GRADER,
    MATH_GRADER,
    MATH_JUDGE_GRADER,
    PYTHON_GRADER,
)
from experiments.post_training.task_curation.datasets.environments import (
    BUILDABLE_ENVIRONMENTS,
    CHIP_SYNTHESIS_BUILD_ENVIRONMENT,
)
from experiments.post_training.task_curation.environment import Environment
from experiments.post_training.task_curation.images.build import (
    DEFAULT_REPOSITORY,
    environment_artifact,
    identity_digest,
    publish_image,
)
from experiments.post_training.task_curation.images.cua_desktop.recipes import (
    CUA_DESKTOP_RECIPES,
    validate_recipe_image,
)

IMAGE_RECIPES: dict[str, Environment] = {
    "eval-mini-grader": EVAL_MINI_GRADER_RECIPE,
    **{name: recipe.environment for name, recipe in CUA_DESKTOP_RECIPES.items()},
    # The chip-synthesis family buildable environment, published by the same workflow so its size
    # is measured from a CI build and the digest can be pinned when a task needs a stable image.
    "chip-synthesis": CHIP_SYNTHESIS_BUILD_ENVIRONMENT,
}
"""Named image recipes published directly to GHCR for digest-pinned Placement.IMAGE graders."""


def declared_environments() -> dict[str, Environment]:
    """Explicitly registered buildable environments, keyed by identity."""
    return {
        identity_digest(environment): environment
        for environment in (
            *BUILDABLE_ENVIRONMENTS,
            BASIC_GRADER,
            ALIAS_GRADER,
            MATH_GRADER,
            MATH_JUDGE_GRADER,
            PYTHON_GRADER,
            LIVECODEBENCH_GRADER,
            LIVECODEBENCH_PRO_GRADER,
            *INSTRUCTION_ENVIRONMENTS,
        )
    }


def _publish_recipe(recipe_name: str, repository: str, output_file: Path | None) -> None:
    environment = IMAGE_RECIPES[recipe_name]
    tag = f"{recipe_name}-{identity_digest(environment)[:IDENTITY_CHARS]}"
    validate = partial(validate_recipe_image, recipe_name) if recipe_name in CUA_DESKTOP_RECIPES else None
    image_ref = publish_image(environment, tag=tag, repository=repository, validate=validate)
    if output_file is not None:
        output_file.write_text(f"{image_ref}\n")
    click.echo(image_ref)


def _build_artifacts(build_all: bool, identities: tuple[str, ...], repository: str) -> None:
    declared = declared_environments()
    selected = list(declared.values()) if build_all else []
    for prefix in identities:
        matches = [environment for identity, environment in declared.items() if identity.startswith(prefix)]
        if len(matches) != 1:
            raise click.UsageError(f"{len(matches)} registered environments have identity prefix {prefix}")
        selected.extend(matches)
    # A workstation reaches the CoreWeave artifact prefix through its ambient CW_KEY_* pair.
    configure_coreweave_s3()
    for built in run(*(environment_artifact(environment, repository) for environment in selected)):
        click.echo(f"{built.path}: {built.image or built.lock_url}")


@click.command(help=__doc__)
@click.option("--all", "build_all", is_flag=True, help="Build every registered environment.")
@click.option(
    "--identity",
    "identities",
    multiple=True,
    help="Identity prefix of a registered environment, as in images/env-<identity>; repeat to select several.",
)
@click.option(
    "--publish-image",
    "recipe_name",
    type=click.Choice(sorted(IMAGE_RECIPES)),
    default=None,
    help="Build, secret-scan, and push a named grader image recipe to the registry without MARIN_PREFIX artifacts.",
)
@click.option(
    "--output-file",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Write the published digest-pinned image reference to this file (requires --publish-image).",
)
@click.option("--repository", default=DEFAULT_REPOSITORY, show_default=True, help="Image repository a build pushes to.")
def main(
    build_all: bool,
    identities: tuple[str, ...],
    recipe_name: str | None,
    output_file: Path | None,
    repository: str,
) -> None:
    if sum((build_all, bool(identities), recipe_name is not None)) != 1:
        raise click.UsageError("Pass exactly one of --all, --identity, or --publish-image")
    if output_file is not None and recipe_name is None:
        raise click.UsageError("--output-file requires --publish-image")
    logging.basicConfig(level=logging.INFO)
    if recipe_name is not None:
        _publish_recipe(recipe_name, repository, output_file)
    else:
        _build_artifacts(build_all, identities, repository)


if __name__ == "__main__":
    main()
