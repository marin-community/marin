# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a task set from a checked-in definition and write its lock."""

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from pathlib import Path

import click
from marin.execution.lazy import ArtifactStep, run
from pydantic import TypeAdapter
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256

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
    canonical_source_id,
    task_selection_step,
)
from experiments.post_training.task_curation.task_health import SKIP_FILENAME, SKIP_PREFIX, published_skip_lists
from experiments.post_training.task_sets import (
    TASK_SETS_DIRECTORY,
    SourcePin,
    TaskSetLock,
    read_lock,
    validate_task_set_name,
)

Resolved = tuple[dict, Callable[[str], dict[str, int]]]


@dataclass(frozen=True)
class LockRequest:
    name: str
    document: dict
    corpora: tuple[str, ...]
    previous: TaskSetLock | None
    directory: Path
    root: StoragePath


def _recipe(name: str, version: str, document: dict) -> SelectionRecipe:
    """Read a selection definition as a recipe. The file name and the lock supply name and version."""
    if document.keys() & {"name", "version"}:
        raise ValueError(f"{name} definition sets name or version")
    fields = {key: value for key, value in document.items() if key not in ("kind", "held_out_sets")}
    return SelectionRecipe.model_validate({**fields, "name": name, "version": version})


def _pins(
    name: str, required: set[str], corpora: tuple[str, ...], previous: dict[str, SourcePin], *, population: str
) -> dict[str, dict[str, str]]:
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
            supplied[source] = {"root": saved.roots[identifier], "source_key": saved.source_keys[identifier]}
        if len(supplied) == before:
            raise ValueError(f"Corpus holds no source of {name}: {corpus}")
    for source in sorted(required - supplied.keys()):
        if (pin := previous.get(source)) is None:
            raise ValueError(f"source {source} has no pin: pass a --corpus that holds it")
        if source_key(pin.root) != pin.source_key:
            raise ValueError(f"source {source} changed since it was pinned")
        supplied[source] = pin.model_dump()
    return supplied


def _curated(name: str, version: str, pins: dict[str, dict[str, str]]) -> dict[str, ArtifactStep]:
    return {
        source: ArtifactStep.adopt(f"{SELECTION_INPUT_PREFIX}/{name}/{source}", version, pin["root"])
        for source, pin in pins.items()
    }


def _build(step: ArtifactStep, root: StoragePath) -> dict:
    """Build once at the step's version and return its summary. A different recorded build is refused."""
    with artifact_prefix(str(root)):
        try:
            output = run(replace(step, expected_fingerprint=step.fingerprint()), max_concurrent=1)[0]
        except RuntimeError as error:
            raise ValueError(error_chain(error)) from error
    return json.loads((StoragePath(output.path) / "summary.json").read_text())


def _selection(request: LockRequest) -> Resolved:
    name, root, previous = request.name, request.root, request.previous
    recipe = _recipe(name, "dev", request.document)
    required = {canonical_source_id(source) for source in recipe.sources}
    pins = _pins(name, required, request.corpora, previous.sources if previous else {}, population="admitted")
    held_out = {}
    evaluations = TypeAdapter(tuple[str, ...]).validate_python(request.document.get("held_out_sets", ()))
    if name in evaluations or len(set(evaluations)) != len(evaluations):
        raise ValueError(f"{name} held_out_sets must contain distinct evaluation sets")
    for evaluation in sorted(evaluations):
        if (lock := read_lock(evaluation, request.directory)).kind != "eval_lite":
            raise ValueError(f"held-out set {evaluation} has kind {lock.kind}. Expected an evaluation set")
        held_out[evaluation] = lock.version
    skips = tuple(
        HeldoutSource(
            uri=str(child / SKIP_FILENAME), rows=manifest["rows"], version=child.name, format=PanelFormat.TASK_DIGEST
        )
        for child, manifest in published_skip_lists(root / SKIP_PREFIX / name)
    )

    def build(version: str) -> dict[str, int]:
        evaluation = tuple(
            HeldoutSource(
                uri=str(panel / FULL_VALIDATION_FILENAME),
                rows=json.loads((panel / "summary.json").read_text())["full_validation_rows"],
                version=pinned,
                format=PanelFormat.TASK_SPEC,
            )
            for held, pinned in held_out.items()
            for panel in (root / SELECTION_PREFIX / held / pinned,)
        )
        update = {"version": version, "exclusions": (*recipe.exclusions, *evaluation, *skips)}
        summary = _build(task_selection_step(_curated(name, version, pins), recipe.model_copy(update=update)), root)
        for task_id in sorted(recipe.skip.keys() - set(summary["skipped_task_ids"])):
            click.echo(f"Skip id was not sampled: {task_id}")
        return {"train": summary["training_rows"], "skipped": len(summary["skipped_task_ids"])}

    return {"sources": pins, "held_out": held_out, "skip_lists": [skip.version for skip in skips]}, build


def _harbor_cohort(request: LockRequest) -> Resolved:
    """A cohort is its package list. The launcher builds the artifact at the locked version."""
    if request.corpora:
        raise ValueError("Harbor cohorts use pinned package lists")
    return {}, lambda version: {}


_KINDS = {"selection": _selection, "harbor_cohort": _harbor_cohort}


def lock_problems(directory: Path) -> list[str]:
    """Return what the definitions and locks in ``directory`` disagree on."""
    problems = []
    for name in sorted({path.name.removesuffix(".json").removesuffix(".lock") for path in directory.glob("*.json")}):
        try:
            lock = read_lock(name, directory)
            if lock.definition_sha256 is not None:
                document = json.loads((directory / f"{name}.json").read_text())
                if document["kind"] != lock.kind:
                    problems.append(f"{name} lock has kind {lock.kind}")
                elif lock.kind == "selection":
                    _recipe(name, lock.version, document)
            for evaluation, version in lock.held_out.items():
                if read_lock(evaluation, directory).version != version:
                    problems.append(f"{name} holds a different version of {evaluation}")
        except (OSError, ValueError, KeyError) as error:
            problems.append(f"{name}: {error}")
    return problems


def lock_task_set(name: str, corpora: tuple[str, ...], *, directory: Path, artifact_root: str, day: date) -> TaskSetLock:
    """Resolve one definition, build it when its inputs changed, and write its lock."""
    validate_task_set_name(name)
    destination = directory / f"{name}.lock.json"
    previous = TaskSetLock.model_validate_json(destination.read_text()) if destination.exists() else None
    try:
        document = json.loads((directory / f"{name}.json").read_text())
    except FileNotFoundError as error:
        raise ValueError(f"{name} has no definition") from error
    if (kind := document.get("kind")) not in _KINDS:
        raise ValueError(f"{name} definition must declare kind as one of {sorted(_KINDS)}")
    request = LockRequest(name, document, corpora, previous, directory, StoragePath(artifact_root))
    inputs, build = _KINDS[kind](request)
    identity = {"definition_sha256": canonical_sha256(document), **inputs}
    if previous and previous.model_dump(mode="json", include=set(identity)) == identity:
        click.echo(f"{name}@{previous.version} is up to date")
        return previous
    version = content_version(identity, day)
    lock = TaskSetLock(kind=kind, version=version, rows=build(version), **identity)
    document = lock.model_dump(mode="json", exclude_defaults=True)
    destination.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    click.echo(f"{name}@{version} {json.dumps(lock.rows)}")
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
