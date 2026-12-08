# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a task set from pinned sources and write its lock."""

import json
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import click
from marin.execution.artifact import CALVER_RE
from marin.execution.lazy import ArtifactStep, materialized_config, run
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation import CANONICAL_ARTIFACT_ROOT, content_version
from experiments.post_training.task_curation.driver import source_key
from experiments.post_training.task_curation.local import artifact_prefix
from experiments.post_training.task_curation.selection import (
    FULL_VALIDATION_FILENAME,
    SELECTION_INPUT_PREFIX,
    SELECTION_PREFIX,
    TRAIN_FILENAME,
    HeldoutSource,
    PanelFormat,
    SelectionRecipe,
    _canonical_ids,
    canonical_source_id,
    task_selection_step,
)
from experiments.post_training.task_curation.task_health import SKIP_FILENAME
from experiments.post_training.task_sets import (
    TASK_SETS_DIRECTORY,
    BuildRows,
    SourcePin,
    TaskSetBuild,
    TaskSetLock,
    _validate_name,
    read_lock,
)

_SKIP_PREFIX = "rl-data/task-health/skip"


def _definition(directory: Path, name: str, version: str) -> tuple[SelectionRecipe, str, tuple[str, ...]]:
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
    held_out = document.pop("held_out_sets", [])
    if not isinstance(held_out, list) or any(not isinstance(value, str) for value in held_out):
        raise ValueError(f"{name} held_out_sets must contain set names")
    for value in held_out:
        _validate_name(value)
    if name in held_out or len(set(held_out)) != len(held_out):
        raise ValueError(f"{name} held_out_sets must contain distinct evaluation sets")
    return (
        SelectionRecipe.model_validate({**document, "name": name, "version": version}),
        digest,
        tuple(sorted(held_out)),
    )


def _lock_problems(directory: Path) -> list[str]:
    problems = []
    locks = {path.name.removesuffix(".lock.json") for path in directory.glob("*.lock.json")}
    definitions = {path.stem for path in directory.glob("*.json") if not path.name.endswith(".lock.json")}
    for name in sorted(locks | definitions):
        try:
            lock = read_lock(name, directory=directory)
            if lock.build is None:
                if name in definitions:
                    problems.append(f"{name} lock has no build")
                continue
            _, digest, held_out = _definition(directory, name, lock.version)
            if lock.build.definition_sha256 != digest:
                problems.append(f"{name} definition hash differs from the lock")
            if set(held_out) != lock.build.held_out.keys():
                problems.append(f"{name} held_out_sets differ from the lock")
            for evaluation, version in lock.build.held_out.items():
                if read_lock(evaluation, directory=directory).version != version:
                    problems.append(f"{name} holds a different version of {evaluation}")
        except (OSError, ValueError) as error:
            problems.append(f"{name}: {error}")
    return problems


def _pins(recipe: SelectionRecipe, corpora: tuple[str, ...], previous: TaskSetBuild | None) -> dict[str, SourcePin]:
    required = _canonical_ids(recipe.sources)
    supplied = {}
    for corpus in corpora:
        document = json.loads(StoragePath(corpus).read_text())
        if document["population"] != "admitted":
            raise ValueError(f"Training selection requires an admitted corpus: {corpus}")
        for row in document["sources"]:
            source = canonical_source_id(row["source_id"])
            if source not in required:
                continue
            if source in supplied:
                raise ValueError(f"source {source} is in two corpora or appears twice")
            supplied[source] = SourcePin(root=row["root"], source_key=row["source_key"])
    fallback = previous.sources if previous else {}
    resolved = {}
    for source in sorted(required):
        pin = supplied.get(source) or fallback.get(source)
        if pin is None:
            raise ValueError(f"source {source} has no pin: pass a --corpus that holds it")
        if source_key(pin.root) != pin.source_key:
            raise ValueError(f"source {source} changed since it was pinned")
        resolved[source] = pin
    return resolved


def _held_out(
    directory: Path, selection_root: StoragePath, names: tuple[str, ...]
) -> tuple[dict[str, str], list[HeldoutSource]]:
    versions = {}
    exclusions = []
    for name in names:
        try:
            version = read_lock(name, directory=directory).version
        except FileNotFoundError as error:
            raise ValueError(f"held-out set {name} has no lock") from error
        root = selection_root / name / version
        summary = json.loads((root / "summary.json").read_text())
        versions[name] = version
        exclusions.append(
            HeldoutSource(
                uri=str(root / FULL_VALIDATION_FILENAME),
                rows=summary["full_validation_rows"],
                version=version,
                format=PanelFormat.TASK_SPEC,
            )
        )
    return versions, exclusions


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
    with NamedTemporaryFile(mode="w", dir=directory, delete=False) as temporary:
        path = Path(temporary.name)
        try:
            temporary.write(document)
            temporary.close()
            path.replace(destination)
        finally:
            path.unlink(missing_ok=True)


def lock_task_set(name: str, corpora: tuple[str, ...], *, directory: Path, artifact_root: str, day: date) -> TaskSetLock:
    """Resolve a definition, build a version, and write the verified lock."""
    try:
        previous = read_lock(name, directory=directory)
    except FileNotFoundError:
        previous = None
    recipe, digest, held_out_names = _definition(directory, name, f"{day:%Y.%m.%d}")
    pins = _pins(recipe, corpora, previous.build if previous else None)
    root = StoragePath(artifact_root)
    held_out, evaluation_exclusions = _held_out(directory, root / SELECTION_PREFIX, held_out_names)
    skip_lists, skip_exclusions = _skip_lists(root / _SKIP_PREFIX / name)
    inputs = {
        "definition_sha256": digest,
        "sources": {source: pin.model_dump(mode="json") for source, pin in pins.items()},
        "held_out": held_out,
        "skip_lists": skip_lists,
    }
    version = content_version(inputs, day)
    existing = previous if previous and previous.build and previous.version == version else None
    if existing and existing.build and existing.build.model_dump(mode="json", exclude={"rows"}) != inputs:
        raise ValueError(f"{name}@{version} holds a different build")
    recipe = recipe.model_copy(
        update={"version": version, "exclusions": (*recipe.exclusions, *evaluation_exclusions, *skip_exclusions)}
    )
    curated = {
        source: ArtifactStep.adopt(f"{SELECTION_INPUT_PREFIX}/{name}/{source}", version, pin.root)
        for source, pin in pins.items()
    }
    step = task_selection_step(curated, recipe)
    output = StoragePath(step.path(artifact_root))
    if existing is None:
        with artifact_prefix(artifact_root):
            run(step, max_concurrent=1)
    summary = json.loads((output / "summary.json").read_text())
    expected = materialized_config(step, artifact_root)
    expected_recipe = expected.recipe.model_dump(mode="json")
    expected_recipe["admitted_graders"] = sorted(expected.recipe.admitted_graders)
    if summary["recipe"] != expected_recipe or summary["sources"] != [asdict(source) for source in expected.sources]:
        raise ValueError(f"{name}@{version} holds a different build")
    rows = BuildRows(train=summary["training_rows"], skipped=len(summary["skipped_task_ids"]))
    lock = TaskSetLock(version=version, build=TaskSetBuild.model_validate({**inputs, "rows": rows}))
    if existing:
        if existing != lock or not (output / TRAIN_FILENAME).exists():
            raise ValueError(f"{name}@{version} holds a different build")
        return existing
    _write_lock(directory, name, lock)
    return lock


@click.command()
@click.argument("name")
@click.option("--corpus", "corpora", multiple=True)
def main(name: str, corpora: tuple[str, ...]) -> None:
    """Build and lock the named RL task set."""
    configure_coreweave_s3()
    directory = TASK_SETS_DIRECTORY
    try:
        try:
            previous = read_lock(name)
        except FileNotFoundError:
            previous = None
        lock = lock_task_set(
            name, corpora, directory=directory, artifact_root=CANONICAL_ARTIFACT_ROOT, day=datetime.now(UTC).date()
        )
        reference = f"{name}@{lock.version}"
        if previous == lock:
            click.echo(f"{reference} is up to date")
            return
        assert lock.build is not None
        click.echo(f"{reference}: {lock.build.rows.train} training rows, {lock.build.rows.skipped} skipped")
        root = StoragePath(CANONICAL_ARTIFACT_ROOT) / SELECTION_PREFIX / name / lock.version
        summary = json.loads((root / "summary.json").read_text())
        unused = summary["recipe"].get("skip", {}).keys() - set(summary["skipped_task_ids"])
        for task_id in sorted(unused):
            click.echo(f"Skip id was not sampled: {task_id}")
    except (OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error


if __name__ == "__main__":
    main()
