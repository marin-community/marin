# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a task set from pinned sources and write its lock."""

import json
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated

import click
from marin.execution.artifact import CALVER_RE
from marin.execution.lazy import ArtifactStep, run
from pydantic import Field, TypeAdapter
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation import CANONICAL_ARTIFACT_ROOT, content_version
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
from experiments.post_training.task_curation.task_health import SKIP_FILENAME, SKIP_PREFIX
from experiments.post_training.task_sets import (
    TASK_SETS_DIRECTORY,
    BuildRows,
    HarborCohort,
    SourcePin,
    TaskSetBuild,
    TaskSetLock,
    _validate_name,
    read_lock,
)


def _definition(directory: Path, name: str, version: str) -> tuple[SelectionRecipe | HarborCohort, str, tuple[str, ...]]:
    _validate_name(name)
    try:
        document = json.loads((directory / f"{name}.json").read_text())
    except FileNotFoundError as error:
        raise ValueError(f"{name} has no definition") from error
    if not isinstance(document, dict):
        raise ValueError(f"{name} definition must be a JSON object")
    if "name" in document or "version" in document:
        raise ValueError(f"{name} definition sets name or version")
    digest = canonical_sha256(document)
    if document.get("kind") == "harbor_cohort":
        return HarborCohort.model_validate(document), digest, ()
    if document.pop("kind", None) != "selection":
        raise ValueError(f'{name} definition must declare kind "selection"')
    held_out = TypeAdapter(tuple[Annotated[str, Field(strict=True)], ...]).validate_python(
        document.pop("held_out_sets", [])
    )
    for value in held_out:
        _validate_name(value)
    if name in held_out or len(set(held_out)) != len(held_out):
        raise ValueError(f"{name} held_out_sets must contain distinct evaluation sets")
    return (
        SelectionRecipe.model_validate({**document, "name": name, "version": version}),
        digest,
        tuple(sorted(held_out)),
    )


def lock_problems(directory: Path) -> list[str]:
    """Return local definition and lock validation failures."""
    problems = []
    locks = {path.name.removesuffix(".lock.json") for path in directory.glob("*.lock.json")}
    definitions = {path.stem for path in directory.glob("*.json") if not path.name.endswith(".lock.json")}
    for name in sorted(locks | definitions):
        try:
            lock = read_lock(name, directory=directory)
            if lock.definition_sha256 is None and lock.build is None:
                if name in definitions:
                    problems.append(f"{name} lock has no build")
                continue
            recipe, digest, _ = _definition(directory, name, lock.version)
            if lock.definition_sha256 != digest:
                problems.append(f"{name} definition hash differs from the lock")
            if isinstance(recipe, HarborCohort):
                if lock.build is not None:
                    problems.append(f"{name} cohort lock contains a selection build")
            elif lock.build is None:
                problems.append(f"{name} lock has no build")
            else:
                for evaluation, version in lock.build.held_out.items():
                    if read_lock(evaluation, directory=directory).version != version:
                        problems.append(f"{name} holds a different version of {evaluation}")
        except (OSError, ValueError) as error:
            problems.append(f"{name}: {error}")
    return problems


def _pins(recipe: SelectionRecipe, corpora: tuple[str, ...], previous: TaskSetBuild | None) -> dict[str, SourcePin]:
    required = {canonical_source_id(source) for source in recipe.sources}
    supplied = {}
    for corpus in corpora:
        saved = corpus_sources(corpus)
        if saved.population != "admitted":
            raise ValueError(f"Training selection requires an admitted corpus: {corpus}")
        covered = False
        for identifier, root in sorted(saved.roots.items()):
            source = canonical_source_id(identifier)
            if source not in required:
                continue
            covered = True
            if source in supplied:
                raise ValueError(f"source {source} is in two corpora or appears twice")
            supplied[source] = SourcePin(root=root, source_key=saved.source_keys[identifier])
        if not covered:
            raise ValueError(f"Corpus holds no source of {recipe.name}: {corpus}")
    fallback = previous.sources if previous else {}
    resolved = {}
    for source in sorted(required):
        pin = supplied.get(source) or fallback.get(source)
        if pin is None:
            raise ValueError(f"source {source} has no pin: pass a --corpus that holds it")
        if source not in supplied and source_key(pin.root) != pin.source_key:
            raise ValueError(f"source {source} changed since it was pinned")
        resolved[source] = pin
    return resolved


def _held_out(directory: Path, names: tuple[str, ...]) -> dict[str, str]:
    versions = {}
    for name in names:
        try:
            lock = read_lock(name, directory=directory)
        except FileNotFoundError as error:
            raise ValueError(f"held-out set {name} has no lock") from error
        if lock.definition_sha256 and lock.build is None:
            raise ValueError(f"held-out set {name} has kind harbor_cohort; expected a selection")
        versions[name] = lock.version
    return versions


def _skip_lists(root: StoragePath) -> tuple[list[str], list[HeldoutSource]]:
    versions = []
    exclusions = []
    try:
        children = root.ls()
    except FileNotFoundError:
        return versions, exclusions
    for child in sorted(children, key=lambda path: path.name):
        version = child.name
        if not CALVER_RE.fullmatch(version):
            raise ValueError(f"Invalid skip list version: {version}")
        try:
            manifest = json.loads((child / "manifest.json").read_text())
        except FileNotFoundError as error:
            raise ValueError(f"skip list {version} has no manifest.json") from error
        versions.append(version)
        exclusions.append(
            HeldoutSource(
                uri=str(child / SKIP_FILENAME), rows=manifest["rows"], version=version, format=PanelFormat.TASK_DIGEST
            )
        )
    return versions, exclusions


def _write_lock(directory: Path, name: str, lock: TaskSetLock) -> None:
    destination = directory / f"{name}.lock.json"
    document = json.dumps(lock.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    destination.write_text(document)


def lock_task_set(name: str, corpora: tuple[str, ...], *, directory: Path, artifact_root: str, day: date) -> TaskSetLock:
    """Resolve a definition, build a version, and write the verified lock."""
    try:
        previous = read_lock(name, directory=directory)
    except FileNotFoundError:
        previous = None
    recipe, digest, held_out_names = _definition(directory, name, f"{day:%Y.%m.%d}")
    if isinstance(recipe, HarborCohort):
        if corpora:
            raise ValueError("Harbor cohorts use pinned package lists")
        if previous and previous.definition_sha256 == digest and previous.build is None:
            click.echo(f"{name}@{previous.version} is up to date")
            return previous
        lock = TaskSetLock(version=content_version({"definition_sha256": digest}, day), definition_sha256=digest)
        _write_lock(directory, name, lock)
        click.echo(f"{name}@{lock.version}")
        return lock
    pins = _pins(recipe, corpora, previous.build if previous else None)
    root = StoragePath(artifact_root)
    held_out = _held_out(directory, held_out_names)
    skip_lists, skip_exclusions = _skip_lists(root / SKIP_PREFIX / name)
    inputs = {
        "sources": {source: pin.model_dump(mode="json") for source, pin in pins.items()},
        "held_out": held_out,
        "skip_lists": skip_lists,
    }
    if (
        previous
        and previous.definition_sha256 == digest
        and previous.build
        and previous.build.model_dump(mode="json", exclude={"rows"}) == inputs
    ):
        click.echo(f"{name}@{previous.version} is up to date")
        return previous
    version = content_version({"definition_sha256": digest, **inputs}, day)
    evaluation_exclusions = []
    for evaluation, panel_version in held_out.items():
        panel = root / SELECTION_PREFIX / evaluation / panel_version
        evaluation_exclusions.append(
            HeldoutSource(
                uri=str(panel / FULL_VALIDATION_FILENAME),
                rows=json.loads((panel / "summary.json").read_text())["full_validation_rows"],
                version=panel_version,
                format=PanelFormat.TASK_SPEC,
            )
        )
    recipe = recipe.model_copy(
        update={"version": version, "exclusions": (*recipe.exclusions, *evaluation_exclusions, *skip_exclusions)}
    )
    curated = {
        source: ArtifactStep.adopt(f"{SELECTION_INPUT_PREFIX}/{name}/{source}", version, pin.root)
        for source, pin in pins.items()
    }
    step = task_selection_step(curated, recipe)
    with artifact_prefix(artifact_root):
        try:
            output = run(replace(step, expected_fingerprint=step.fingerprint()), max_concurrent=1)[0]
        except RuntimeError as error:
            cause = error.__cause__
            while cause is not None:
                if isinstance(cause, UnknownSkipIdsError):
                    raise cause from None
                cause = cause.__cause__
            raise
    summary = json.loads((StoragePath(output.path) / "summary.json").read_text())
    rows = BuildRows(train=summary["training_rows"], skipped=len(summary["skipped_task_ids"]))
    lock = TaskSetLock(
        version=version, definition_sha256=digest, build=TaskSetBuild.model_validate({**inputs, "rows": rows})
    )
    _write_lock(directory, name, lock)
    click.echo(f"{name}@{version}: {rows.train} training rows, {rows.skipped} skipped")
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
        name, corpora, directory=TASK_SETS_DIRECTORY, artifact_root=CANONICAL_ARTIFACT_ROOT, day=datetime.now(UTC).date()
    )


if __name__ == "__main__":
    main()
