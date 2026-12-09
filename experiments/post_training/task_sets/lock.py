# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a task set from a checked-in definition."""

import json
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal

import click
from marin.execution.lazy import ArtifactStep, run
from pydantic import TypeAdapter
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256

from experiments.post_training import task_sets
from experiments.post_training.task_curation import CANONICAL_ARTIFACT_ROOT, content_version
from experiments.post_training.task_curation.campaign import error_chain
from experiments.post_training.task_curation.driver import corpus_sources, source_key
from experiments.post_training.task_curation.local import artifact_prefix
from experiments.post_training.task_curation.selection import (
    FULL_VALIDATION_FILENAME,
    SELECTION_INPUT_PREFIX,
    SELECTION_PREFIX,
    HeldoutSource,
    PanelFormat,
    SelectionRecipe,
    UnknownSkipIdsError,
    canonical_source_id,
    task_selection_step,
)
from experiments.post_training.task_curation.task_health import SKIP_FILENAME, SKIP_PREFIX, published_skip_lists
from experiments.post_training.task_sets import (
    TASK_SETS_DIRECTORY,
    BuildInputs,
    BuildRows,
    HarborCohort,
    SourcePin,
    TaskSetBuild,
    TaskSetLock,
    read_lock,
    validate_task_set_name,
)

_KIND = TypeAdapter(Literal["selection", "harbor_cohort"])


@dataclass(frozen=True)
class Definition:
    recipe: SelectionRecipe | HarborCohort
    digest: str
    held_out: tuple[str, ...] = ()


def _definition(directory: Path, name: str, version: str) -> Definition:
    try:
        document = TypeAdapter(dict[str, object]).validate_json((directory / f"{name}.json").read_bytes())
    except FileNotFoundError as error:
        raise ValueError(f"{name} has no definition") from error
    if "name" in document or "version" in document:
        raise ValueError(f"{name} definition sets name or version")
    if "kind" not in document:
        raise ValueError(f"{name} definition must declare kind")
    digest = canonical_sha256(document)
    kind = _KIND.validate_python(document["kind"])
    if kind == "harbor_cohort":
        return Definition(HarborCohort.model_validate(document), digest)
    del document["kind"]
    fields = dict(document, name=name, version=version)
    held_out = TypeAdapter(tuple[str, ...]).validate_python(fields.pop("held_out_sets", []))
    if name in held_out or len(set(held_out)) != len(held_out):
        raise ValueError(f"{name} held_out_sets must contain distinct evaluation sets")
    return Definition(SelectionRecipe.model_validate(fields), digest, tuple(sorted(held_out)))


def check_task_set_definition(name: str) -> None:
    """Validate the definition paired with the launch's task set lock."""
    directory = task_sets.TASK_SETS_DIRECTORY
    if (directory / f"{name}.json").is_file():
        lock = read_lock(name, directory=directory)
        if _definition(directory, name, lock.version).digest != lock.definition_sha256:
            raise ValueError(f"{name} definition differs from its lock. Run `lock {name}`.")


def lock_problems(directory: Path) -> list[str]:
    """Return local definition and lock validation failures."""
    definitions = {path.stem for path in directory.glob("*.json") if not path.name.endswith(".lock.json")}
    locks = {path.name.removesuffix(".lock.json") for path in directory.glob("*.lock.json")}
    problems = []
    for name in sorted(locks | definitions):
        try:
            lock = read_lock(name, directory=directory)
            if lock.definition_sha256 is None and lock.build is None:
                if name in definitions:
                    problems.append(f"{name} lock has no build")
                continue
            definition = _definition(directory, name, lock.version)
            if definition.digest != lock.definition_sha256:
                problems.append(f"{name} definition hash differs from the lock")
            recipe = definition.recipe
            if isinstance(recipe, HarborCohort) and lock.build is not None:
                problems.append(f"{name} cohort lock contains a selection build")
            elif isinstance(recipe, SelectionRecipe) and lock.build is None:
                problems.append(f"{name} lock has no build")
            for evaluation, version in (lock.build.held_out if lock.build else {}).items():
                if read_lock(evaluation, directory=directory).version != version:
                    problems.append(f"{name} holds a different version of {evaluation}")
        except (OSError, ValueError) as error:
            problems.append(f"{name}: {error}")
    return problems


def _pins(
    name: str, required: set[str], corpora: tuple[str, ...], previous: TaskSetBuild | None, *, population: str
) -> dict[str, SourcePin]:
    supplied = {}
    for corpus in corpora:
        saved = corpus_sources(corpus)
        if saved.population != population:
            article = "an" if population == "admitted" else "a"
            raise ValueError(f"Training selection requires {article} {population} corpus: {corpus}")
        before = len(supplied)
        for identifier in sorted(saved.roots):
            if (source := canonical_source_id(identifier)) not in required:
                continue
            if source in supplied:
                raise ValueError(f"source {source} is in two corpora or appears twice")
            supplied[source] = SourcePin(root=saved.roots[identifier], source_key=saved.source_keys[identifier])
        if len(supplied) == before:
            raise ValueError(f"Corpus holds no source of {name}: {corpus}")
    for source in sorted(required - supplied.keys()):
        pin = previous.sources.get(source) if previous else None
        if pin is None:
            raise ValueError(f"source {source} has no pin: pass a --corpus that holds it")
        if source_key(pin.root) != pin.source_key:
            raise ValueError(f"source {source} changed since it was pinned")
        supplied[source] = pin
    return supplied


def _held_out_versions(directory: Path, names: tuple[str, ...]) -> dict[str, str]:
    versions = {}
    for name in names:
        try:
            lock = read_lock(name, directory=directory)
        except FileNotFoundError as error:
            raise ValueError(f"held-out set {name} has no lock") from error
        if lock.is_cohort:
            raise ValueError(f"held-out set {name} has kind harbor_cohort. Expected an evaluation set")
        if lock.build is not None:
            raise ValueError(f"held-out set {name} is a training selection. Expected an evaluation set")
        versions[name] = lock.version
    return versions


def _published_skips(root: StoragePath) -> tuple[HeldoutSource, ...]:
    return tuple(
        HeldoutSource(
            uri=str(child / SKIP_FILENAME), rows=manifest["rows"], version=child.name, format=PanelFormat.TASK_DIGEST
        )
        for child, manifest in published_skip_lists(root)
    )


def _evaluation_exclusions(root: StoragePath, versions: dict[str, str]) -> tuple[HeldoutSource, ...]:
    return tuple(
        HeldoutSource(
            uri=str(panel / FULL_VALIDATION_FILENAME),
            rows=json.loads((panel / "summary.json").read_text())["full_validation_rows"],
            version=version,
            format=PanelFormat.TASK_SPEC,
        )
        for name, version in versions.items()
        for panel in (root / name / version,)
    )


def _build(
    recipe: SelectionRecipe,
    inputs: BuildInputs,
    skips: tuple[HeldoutSource, ...],
    root: StoragePath,
) -> dict:
    curated = {
        source: ArtifactStep.adopt(f"{SELECTION_INPUT_PREFIX}/{recipe.name}/{source}", recipe.version, pin.root)
        for source, pin in inputs.sources.items()
    }
    evaluation = _evaluation_exclusions(root / SELECTION_PREFIX, inputs.held_out)
    step = task_selection_step(
        curated, recipe.model_copy(update={"exclusions": (*recipe.exclusions, *evaluation, *skips)})
    )
    with artifact_prefix(str(root)):
        try:
            output = run(replace(step, expected_fingerprint=step.fingerprint()), max_concurrent=1)[0]
        except RuntimeError as error:
            cause = error.__cause__
            while cause is not None and not isinstance(cause, UnknownSkipIdsError):
                cause = cause.__cause__
            if cause is not None:
                raise ValueError(error_chain(error)) from error
            raise
    return json.loads((StoragePath(output.path) / "summary.json").read_text())


def lock_task_set(name: str, corpora: tuple[str, ...], *, directory: Path, artifact_root: str, day: date) -> TaskSetLock:
    """Resolve one definition and write its build lock."""
    validate_task_set_name(name)
    destination = directory / f"{name}.lock.json"
    previous = read_lock(name, directory=directory) if destination.exists() else None
    definition = _definition(directory, name, f"{day:%Y.%m.%d}")
    recipe = definition.recipe
    root = StoragePath(artifact_root)
    inputs = None
    if isinstance(recipe, HarborCohort):
        if corpora:
            raise ValueError("Harbor cohorts use pinned package lists")
    else:
        required = {canonical_source_id(source) for source in recipe.sources}
        pins = _pins(name, required, corpora, previous.build if previous else None, population="admitted")
        held_out = _held_out_versions(directory, definition.held_out)
        skips = _published_skips(root / SKIP_PREFIX / name)
        inputs = BuildInputs(sources=pins, held_out=held_out, skip_lists=tuple(item.version for item in skips))
    serialized = inputs.model_dump(mode="json") if inputs else None
    prior_inputs = previous.build.model_dump(mode="json", exclude={"rows"}) if previous and previous.build else None
    if previous and previous.definition_sha256 == definition.digest and serialized == prior_inputs:
        click.echo(f"{name}@{previous.version} is up to date")
        return previous
    version = content_version({"definition_sha256": definition.digest, **(serialized or {})}, day)
    build = None
    if inputs is not None:
        assert isinstance(recipe, SelectionRecipe)
        summary = _build(recipe.model_copy(update={"version": version}), inputs, skips, root)
        rows = BuildRows(train=summary["training_rows"], skipped=len(summary["skipped_task_ids"]))
        build = TaskSetBuild(**inputs.model_dump(), rows=rows)
    lock = TaskSetLock(version=version, definition_sha256=definition.digest, build=build)
    destination.write_text(json.dumps(lock.model_dump(mode="json"), indent=2, sort_keys=True) + "\n")
    counts = f": {build.rows.train} training rows, {build.rows.skipped} skipped" if build else ""
    click.echo(f"{name}@{version}{counts}")
    if build is not None and isinstance(recipe, SelectionRecipe):
        for task_id in sorted(recipe.skip.keys() - set(summary["skipped_task_ids"])):
            click.echo(f"Skip id was not sampled: {task_id}")
    return lock


@click.command()
@click.argument("name")
@click.option("--corpus", "corpora", multiple=True)
def main(name: str, corpora: tuple[str, ...]) -> None:
    """Build and lock the named RL task set."""
    configure_coreweave_s3()
    lock_task_set(
        name,
        corpora,
        directory=TASK_SETS_DIRECTORY,
        artifact_root=CANONICAL_ARTIFACT_ROOT,
        day=datetime.now(UTC).date(),
    )


if __name__ == "__main__":
    main()
