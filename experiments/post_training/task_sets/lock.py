# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from pathlib import Path

import click
from finestore.rl.strata import SelectionParent
from marin.execution.artifact import CALVER_RE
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
    SUMMARY_FILENAME,
    TASK_MANIFEST_FILENAME,
    TRAIN_FILENAME,
    VALIDATION_FILENAME,
    EvalLiteRecipe,
    HeldoutSource,
    PanelFormat,
    SelectionRecipe,
    canonical_recipe,
    canonical_source_id,
    eval_lite_step,
    task_selection_step,
)
from experiments.post_training.task_curation.task_edits import TASK_EDITS_PREFIX, TaskEditsPin, pin_edits
from experiments.post_training.task_curation.task_health import SKIP_FILENAME, SKIP_PREFIX, published_skip_lists
from experiments.post_training.task_sets import (
    TASK_SETS_DIRECTORY,
    SourcePin,
    TaskSetLock,
    content_sha256,
    read_lock,
    validate_task_set_name,
)

Resolved = tuple[dict, Callable[[str], dict], dict]  # Lock inputs, versioned output fields, and version salt.
_FILES = (FULL_VALIDATION_FILENAME, VALIDATION_FILENAME, TASK_MANIFEST_FILENAME)


@dataclass(frozen=True)
class LockRequest:
    name: str
    document: dict
    corpora: tuple[str, ...]
    previous: TaskSetLock | None
    directory: Path
    root: StoragePath
    adopt: str | None


def _recipe[Recipe: SelectionRecipe | EvalLiteRecipe](
    name: str, version: str, document: dict, model: type[Recipe]
) -> Recipe:
    if document.keys() & {"name", "version", "parent", "edits"}:
        raise ValueError(f"{name} definition sets name, version, parent or edits")
    ignored = ("kind", "held_out_sets") if model is SelectionRecipe else ("kind",)
    fields = {key: value for key, value in document.items() if key not in ignored}
    return canonical_recipe(model.model_validate({**fields, "name": name, "version": version}))


def _bind_published_release_ids(saved: dict, recipe: SelectionRecipe | EvalLiteRecipe) -> dict:
    """Name a published recipe's releases, and their quotas, with the canonical IDs.

    A summary written before releases carried ``source_id`` keys each release by its
    URI; the definition supplies the canonical ID for that same pinned file.
    """
    if isinstance(recipe, EvalLiteRecipe) or "released" not in saved:
        return saved
    by_uri = {release.uri: release.source_id for release in recipe.released}
    releases = []
    for row in saved["released"]:
        if "source_id" not in row:
            if row["uri"] not in by_uri:
                raise ValueError(f"Published release is not in the definition: {row['uri']}")
            row = {**row, "source_id": by_uri[row["uri"]]}
        releases.append(row)
    migrated = {**saved, "released": releases}
    if (limits := saved.get("source_limits")) is not None:
        migrated["source_limits"] = {by_uri.get(key, key): value for key, value in limits.items()}
    return migrated


def _stored[Recipe: SelectionRecipe | EvalLiteRecipe](
    root: StoragePath, recipe: Recipe, version: str, files: tuple[str, ...] = _FILES
) -> tuple[dict, Recipe]:
    """Read a published set's summary and recipe after checking that its files exist."""
    panel = root / SELECTION_PREFIX / recipe.name / version
    for filename in files:
        if not (panel / filename).exists():
            raise FileNotFoundError(str(panel / filename))
    summary = json.loads((panel / SUMMARY_FILENAME).read_text())
    saved = _bind_published_release_ids(summary["recipe"], recipe)
    if (saved.get("name"), saved.get("version")) != (recipe.name, version):
        raise ValueError(f"Stored recipe does not describe {recipe.name}@{version}")
    return summary, canonical_recipe(type(recipe).model_validate(saved))


def _same_recipe(expected: SelectionRecipe | EvalLiteRecipe, stored: SelectionRecipe | EvalLiteRecipe) -> None:
    if expected != stored:
        before, after = stored.model_dump(mode="json"), expected.model_dump(mode="json")
        differences = [
            f"{field}: stored {before.get(field)!r}, definition {after.get(field)!r}"
            for field in sorted(before.keys() | after.keys())
            if before.get(field) != after.get(field)
        ]
        raise ValueError("Stored recipe differs from definition:\n" + "\n".join(differences))


def _pins(
    name: str, required: set[str], corpora: tuple[str, ...], previous: dict[str, SourcePin], *, population: str
) -> dict[str, dict[str, str]]:
    supplied = {}
    for corpus in corpora:
        saved = corpus_sources(corpus)
        if saved.population != population:
            article = "an" if population == "admitted" else "a"
            raise ValueError(f"Task set requires {article} {population} corpus: {corpus}")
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


def _build(step: ArtifactStep, recipe: SelectionRecipe | EvalLiteRecipe, root: StoragePath) -> dict:
    """Build once at the step's version and return its summary. A different recorded build is refused."""
    with artifact_prefix(str(root)):
        try:
            run(replace(step, expected_fingerprint=step.fingerprint()), max_concurrent=1)
        except RuntimeError as error:
            raise ValueError(error_chain(error)) from error
    files = _FILES if isinstance(recipe, EvalLiteRecipe) else (*_FILES, TRAIN_FILENAME)
    return _stored(root, recipe, recipe.version, files)[0]


def _edits(root: StoragePath, recipe: SelectionRecipe, previous: TaskSetLock | None) -> TaskEditsPin | None:
    """Pin the sources' current edits, keeping the locked commit while those edits are the same."""
    source_ids = {*recipe.sources, *(release.source_id for release in recipe.released)}
    pin = pin_edits(str(root / TASK_EDITS_PREFIX), source_ids)
    locked = previous.edits if previous is not None else None
    return locked if pin is not None and locked is not None and pin.sha256 == locked.sha256 else pin


def _selection(request: LockRequest) -> Resolved:
    name, root, previous, adopt = request.name, request.root, request.previous, request.adopt
    recipe = _recipe(name, "dev", request.document, SelectionRecipe)
    held_out, adopted_panels = {}, {}
    evaluations = TypeAdapter(tuple[str, ...]).validate_python(request.document.get("held_out_sets", ()))
    if name in evaluations or len(set(evaluations)) != len(evaluations):
        raise ValueError(f"{name} held_out_sets must contain distinct evaluation sets")
    for evaluation in sorted(evaluations):
        if (lock := read_lock(evaluation, request.directory)).kind != "eval_lite":
            raise ValueError(f"held-out set {evaluation} has kind {lock.kind}. Expected an evaluation set")
        held_out[evaluation] = lock.version
    if adopt is None:
        carried = previous.sources if previous else {}
        pins = _pins(name, set(recipe.sources), request.corpora, carried, population="admitted")
        edits = _edits(root, recipe, previous)
        skips = tuple(
            HeldoutSource(
                uri=str(child / SKIP_FILENAME), rows=manifest["rows"], version=child.name, format=PanelFormat.TASK_DIGEST
            )
            for child, manifest in published_skip_lists(root / SKIP_PREFIX / name)
        )
    else:
        summary, stored = _stored(root, recipe, adopt, (*_FILES, TRAIN_FILENAME))
        pins = {
            canonical_source_id(source["source_id"]): {"root": source["root"], "source_key": source_key(source["root"])}
            for source in summary["sources"]
        }
        edits = stored.edits
        if pins.keys() != stored.sources.keys():
            raise ValueError("Stored source pins differ from the recipe's sources")
        panels = {str(root / SELECTION_PREFIX / held): held for held in held_out}
        skip_root = str(root / SKIP_PREFIX / name)
        held_out, skips = {}, ()
        for item in stored.exclusions:
            panel, _, filename = item.uri.rpartition(f"/{item.version}/")
            if item in recipe.exclusions:
                continue
            if item.format == PanelFormat.TASK_SPEC and panel in panels and filename == FULL_VALIDATION_FILENAME:
                held_out[panels.pop(panel)] = item.version
                adopted_panels[panel] = item
            elif item.format == PanelFormat.TASK_DIGEST and panel == skip_root and filename == SKIP_FILENAME:
                skips = (*skips, item)
        if panels:
            raise ValueError(f"Stored recipe lacks exclusions for {sorted(panels.values())}")
        skips = tuple(sorted(skips, key=lambda item: item.version))

    def build(version: str) -> dict:
        evaluation = tuple(
            adopted_panels.get(str(panel.parent))
            or HeldoutSource(
                uri=str(panel / FULL_VALIDATION_FILENAME),
                rows=json.loads((panel / "summary.json").read_text())["full_validation_rows"],
                version=pinned,
                format=PanelFormat.TASK_SPEC,
            )
            for held, pinned in sorted(held_out.items())
            for panel in (root / SELECTION_PREFIX / held / pinned,)
        )
        update = {"version": version, "exclusions": (*recipe.exclusions, *evaluation, *skips), "edits": edits}
        resolved = recipe.model_copy(update=update)
        if adopt is None:
            built = _build(task_selection_step(_curated(name, version, pins), resolved), resolved, root)
        else:
            _same_recipe(resolved, stored)
            built = summary
        skipped = built.get("skipped_task_ids", ())
        for task_id in sorted(recipe.skip.keys() - set(skipped)):
            click.echo(f"Skip id was not sampled: {task_id}")
        for source, outcomes in built.get("task_edits", {}).items():
            counts = ", ".join(f"{len(task_ids)} {outcome}" for outcome, task_ids in sorted(outcomes.items()))
            click.echo(f"Edits of {source}: {counts}")
        rows = {"train": built["training_rows"], "skipped": len(skipped)}
        return {"rows": rows, "content_sha256": content_sha256(root / SELECTION_PREFIX / name / version)}

    inputs = {
        "sources": pins,
        "held_out": held_out,
        "skip_lists": [skip.version for skip in skips],
        "edits": edits.model_dump() if edits is not None else None,
    }
    return inputs, build, {}


def _eval_lite(request: LockRequest) -> Resolved:
    name, root, previous, adopt = request.name, request.root, request.previous, request.adopt
    recipe = _recipe(name, "dev", request.document, EvalLiteRecipe)
    required = {part.source_id for part in recipe.sources}
    if not required and request.corpora:
        raise ValueError("A parent-only EvalLite definition does not take a corpus")
    if adopt is None:
        pins = _pins(name, required, request.corpora, previous.sources if previous else {}, population="converted")
        parent = previous and SelectionParent(
            name=name, version=previous.version, root=str(root / SELECTION_PREFIX / name / previous.version)
        )
    else:
        summary, stored = _stored(root, recipe, adopt)
        if stored.sources:
            raise ValueError("Cannot adopt EvalLite with sources. Rebuild it with --corpus.")
        _same_recipe(recipe.model_copy(update={"version": adopt, "parent": stored.parent}), stored)
        pins, parent = {}, stored.parent

    def build(version: str) -> dict:
        resolved = recipe.model_copy(update={"version": version, "parent": parent})
        built = summary if adopt else _build(eval_lite_step(_curated(name, version, pins), resolved), resolved, root)
        rows = {"full_validation": built["full_validation_rows"], "validation": built["validation_rows"]}
        return {"rows": rows, "content_sha256": content_sha256(root / SELECTION_PREFIX / name / version)}

    return {"sources": pins, "held_out": {}, "skip_lists": []}, build, {"parent": parent.version} if parent else {}


def _harbor_cohort(request: LockRequest) -> Resolved:
    if request.corpora or request.adopt:
        raise ValueError("Harbor cohorts are locked by their package lists")
    return {}, lambda version: {}, {}


_KINDS = {"selection": _selection, "eval_lite": _eval_lite, "harbor_cohort": _harbor_cohort}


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
                elif lock.kind != "harbor_cohort":
                    if lock.content_sha256 is None:
                        problems.append(f"{name} lock has no content hash. Run `lock {name} --adopt {lock.version}`.")
                    _recipe(
                        name, lock.version, document, SelectionRecipe if lock.kind == "selection" else EvalLiteRecipe
                    )
            for evaluation, version in lock.held_out.items():
                if read_lock(evaluation, directory).version != version:
                    problems.append(f"{name} holds a different version of {evaluation}")
        except (OSError, ValueError, KeyError) as error:
            problems.append(f"{name}: {error}")
    return problems


def lock_task_set(
    name: str, corpora: tuple[str, ...], *, directory: Path, artifact_root: str, day: date, adopt: str | None = None
) -> TaskSetLock:
    """Resolve one definition, build it when its inputs changed or adopt a stored build, and write its lock."""
    validate_task_set_name(name)
    destination = directory / f"{name}.lock.json"
    previous = TaskSetLock.model_validate_json(destination.read_text()) if destination.exists() else None
    try:
        document = json.loads((directory / f"{name}.json").read_text())
    except FileNotFoundError as error:
        raise ValueError(f"{name} has no definition") from error
    if (kind := document.get("kind")) not in _KINDS:
        raise ValueError(f"{name} definition must declare kind as one of {sorted(_KINDS)}")
    if adopt is not None and (corpora or (previous is not None and previous.version != adopt)):
        raise ValueError("Adopt requires no corpus and cannot replace a different locked version")
    request = LockRequest(name, document, corpora, previous, directory, StoragePath(artifact_root), adopt)
    inputs, build, salt = _KINDS[kind](request)
    identity = {"definition_sha256": canonical_sha256(document), **inputs}
    if adopt is None and previous and previous.model_dump(mode="json", include=set(identity)) == identity:
        click.echo(f"{name}@{previous.version} is up to date")
        return previous
    version = adopt or content_version({**identity, **salt}, day)
    lock = TaskSetLock(kind=kind, version=version, **build(version), **identity)
    document = lock.model_dump(mode="json", exclude_defaults=True)
    destination.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    click.echo(f"{name}@{version} {json.dumps(lock.rows)}")
    return lock


@click.command()
@click.argument("name")
@click.option("--corpus", "corpora", multiple=True)
@click.option("--adopt", metavar="VERSION", help="Lock an existing stored set after checking its recipe.")
def main(name: str, corpora: tuple[str, ...], adopt: str | None) -> None:
    """Build and lock the named RL task set."""
    configure_coreweave_s3()
    if adopt is not None and not CALVER_RE.fullmatch(adopt):
        raise click.BadParameter("expected an immutable calendar version", param_hint="--adopt")
    lock_task_set(
        name,
        corpora,
        directory=TASK_SETS_DIRECTORY,
        artifact_root=CANONICAL_ARTIFACT_ROOT,
        day=datetime.now(UTC).date(),
        adopt=adopt,
    )


if __name__ == "__main__":
    main()
