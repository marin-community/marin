# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build or adopt a task set from a checked-in definition."""

import json
import re
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal

import click
from finestore.rl.strata import SelectionParent
from marin.execution.artifact import CALVER_RE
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
    TASK_MANIFEST_FILENAME,
    TRAIN_FILENAME,
    VALIDATION_FILENAME,
    EvalLiteRecipe,
    HeldoutSource,
    PanelFormat,
    SelectionRecipe,
    UnknownSkipIdsError,
    canonical_recipe,
    canonical_source_id,
    eval_lite_step,
    task_selection_step,
)
from experiments.post_training.task_curation.task_health import SKIP_FILENAME, SKIP_PREFIX, published_skip_lists
from experiments.post_training.task_sets import (
    TASK_SETS_DIRECTORY,
    BuildInputs,
    BuildRows,
    EvalLiteRows,
    HarborCohort,
    SourcePin,
    TaskSetBuild,
    TaskSetLock,
    read_lock,
    validate_task_set_name,
)

_KIND = TypeAdapter(Literal["selection", "eval_lite", "harbor_cohort"])


@dataclass(frozen=True)
class Definition:
    recipe: SelectionRecipe | EvalLiteRecipe | HarborCohort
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
    if kind == "eval_lite":
        if "parent" in fields:
            raise ValueError(f"{name} takes its parent from the current lock")
        return Definition(canonical_recipe(EvalLiteRecipe.model_validate(fields)), digest)
    held_out = TypeAdapter(tuple[str, ...]).validate_python(fields.pop("held_out_sets", []))
    if name in held_out or len(set(held_out)) != len(held_out):
        raise ValueError(f"{name} held_out_sets must contain distinct evaluation sets")
    for value in held_out:
        validate_task_set_name(value)
    return Definition(canonical_recipe(SelectionRecipe.model_validate(fields)), digest, tuple(sorted(held_out)))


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
            if isinstance(recipe, HarborCohort):
                if lock.build is not None:
                    problems.append(f"{name} cohort lock contains a selection build")
            elif lock.build is None:
                problems.append(f"{name} lock has no build")
            elif not isinstance(lock.build.rows, EvalLiteRows if isinstance(recipe, EvalLiteRecipe) else BuildRows):
                problems.append(f"{name} lock has incorrect row counts for its kind")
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
            raise ValueError(f"Task set requires {article} {population} corpus: {corpus}")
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
        if lock.build is not None and isinstance(lock.build.rows, BuildRows):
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


def _summary(root: StoragePath, recipe: SelectionRecipe | EvalLiteRecipe) -> dict:
    files = (FULL_VALIDATION_FILENAME, VALIDATION_FILENAME, TASK_MANIFEST_FILENAME)
    if isinstance(recipe, SelectionRecipe):
        files += (TRAIN_FILENAME,)
    for filename in files:
        if not (path := root / filename).exists():
            raise FileNotFoundError(str(path))
    return json.loads((root / "summary.json").read_text())


def _row_counts(recipe: SelectionRecipe | EvalLiteRecipe, summary: dict) -> BuildRows | EvalLiteRows:
    if isinstance(recipe, EvalLiteRecipe):
        return EvalLiteRows(full_validation=summary["full_validation_rows"], validation=summary["validation_rows"])
    return BuildRows(train=summary["training_rows"], skipped=len(summary.get("skipped_task_ids", ())))


def _compare_recipes(expected: SelectionRecipe | EvalLiteRecipe, stored: SelectionRecipe | EvalLiteRecipe) -> None:
    expected, stored = canonical_recipe(expected), canonical_recipe(stored)
    if expected != stored:
        before = stored.model_dump(mode="json")
        after = expected.model_dump(mode="json")
        differences = [
            f"{field}: stored {before.get(field)!r}, definition {after.get(field)!r}"
            for field in sorted(before.keys() | after.keys())
            if before.get(field) != after.get(field)
        ]
        raise ValueError("Stored recipe differs from definition:\n" + "\n".join(differences))


def _adopt_exclusions(
    recipe: SelectionRecipe, names: tuple[str, ...], exclusions: tuple[HeldoutSource, ...], root: StoragePath
) -> tuple[dict[str, str], tuple[str, ...], tuple[HeldoutSource, ...]]:
    selections = re.escape(str(root / SELECTION_PREFIX))
    skip_root = re.escape(str(root / SKIP_PREFIX / recipe.name))
    panel_uri = re.compile(rf"{selections}/([^/]+)/([^/]+)/{re.escape(FULL_VALIDATION_FILENAME)}")
    skip_uri = re.compile(rf"{skip_root}/([^/]+)/{re.escape(SKIP_FILENAME)}")
    evaluation, skips = {}, []
    for item in exclusions:
        if item in recipe.exclusions:
            continue
        if (
            item.format == PanelFormat.TASK_SPEC
            and (match := panel_uri.fullmatch(item.uri))
            and match[2] == item.version
            and (name := match[1]) in names
        ):
            if name in evaluation:
                raise ValueError(f"Stored recipe has multiple exclusions for {name}")
            evaluation[name] = item
        elif (
            item.format == PanelFormat.TASK_DIGEST
            and (match := skip_uri.fullmatch(item.uri))
            and match[1] == item.version
        ):
            skips.append(item)
    if missing := set(names) - evaluation.keys():
        raise ValueError(f"Stored recipe lacks exclusions for {sorted(missing)}")
    skips.sort(key=lambda item: item.version)
    return (
        {name: evaluation[name].version for name in names},
        tuple(item.version for item in skips),
        (*recipe.exclusions, *(evaluation[name] for name in names), *skips),
    )


def _adopt(
    recipe: SelectionRecipe | EvalLiteRecipe, names: tuple[str, ...], root: StoragePath
) -> tuple[BuildInputs, dict]:
    summary = _summary(root / SELECTION_PREFIX / recipe.name / recipe.version, recipe)
    saved = summary["recipe"]
    if (saved.get("name"), saved.get("version")) != (recipe.name, recipe.version):
        raise ValueError(f"Stored recipe does not describe {recipe.name}@{recipe.version}")
    if isinstance(recipe, EvalLiteRecipe):
        stored_eval = EvalLiteRecipe.model_validate(saved)
        if stored_eval.sources:
            raise ValueError("Cannot adopt EvalLite with sources. Rebuild it with --corpus.")
        _compare_recipes(recipe.model_copy(update={"parent": stored_eval.parent}), stored_eval)
        return BuildInputs(sources={}, held_out={}, skip_lists=()), summary
    stored = SelectionRecipe.model_validate(saved)
    held_out, skips, exclusions = _adopt_exclusions(recipe, names, stored.exclusions, root)
    _compare_recipes(recipe.model_copy(update={"exclusions": exclusions}), stored)
    pins = {
        canonical_source_id(source["source_id"]): SourcePin(root=source["root"], source_key=source_key(source["root"]))
        for source in summary["sources"]
    }
    if pins.keys() != canonical_recipe(stored).sources.keys():
        raise ValueError("Stored source pins differ from the recipe's sources")
    return BuildInputs(sources=pins, held_out=held_out, skip_lists=skips), summary


def _resolve_inputs(
    definition: Definition, corpora: tuple[str, ...], previous: TaskSetLock | None, directory: Path, root: StoragePath
) -> tuple[BuildInputs | None, tuple[HeldoutSource, ...]]:
    recipe = definition.recipe
    if isinstance(recipe, HarborCohort):
        if corpora:
            raise ValueError("Harbor cohorts use pinned package lists")
        return None, ()
    if isinstance(recipe, EvalLiteRecipe):
        required = {part.source_id for part in recipe.sources}
        if not required and corpora:
            raise ValueError("A parent-only EvalLite definition does not take a corpus")
        population, held_out, skips = "converted", {}, ()
    else:
        required = set(recipe.sources)
        population = "admitted"
        held_out = _held_out_versions(directory, definition.held_out)
        skips = _published_skips(root / SKIP_PREFIX / recipe.name)
    pins = _pins(recipe.name, required, corpora, previous.build if previous else None, population=population)
    return BuildInputs(sources=pins, held_out=held_out, skip_lists=tuple(item.version for item in skips)), skips


def _build(
    recipe: SelectionRecipe | EvalLiteRecipe,
    inputs: BuildInputs,
    skips: tuple[HeldoutSource, ...],
    parent: SelectionParent | None,
    root: StoragePath,
) -> dict:
    curated = {
        source: ArtifactStep.adopt(f"{SELECTION_INPUT_PREFIX}/{recipe.name}/{source}", recipe.version, pin.root)
        for source, pin in inputs.sources.items()
    }
    if isinstance(recipe, EvalLiteRecipe):
        step = eval_lite_step(curated, recipe.model_copy(update={"parent": parent}))
    else:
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
    return _summary(StoragePath(output.path), recipe)


def lock_task_set(
    name: str, corpora: tuple[str, ...], *, directory: Path, artifact_root: str, day: date, adopt: str | None = None
) -> TaskSetLock:
    """Resolve one definition and write its build or adoption lock."""
    validate_task_set_name(name)
    destination = directory / f"{name}.lock.json"
    previous = read_lock(name, directory=directory) if destination.exists() else None
    if adopt is not None and (corpora or (previous is not None and previous.version != adopt)):
        raise ValueError("Adopt requires no corpus and cannot replace a different locked version")
    definition = _definition(directory, name, adopt or f"{day:%Y.%m.%d}")
    recipe = definition.recipe
    root = StoragePath(artifact_root)
    build = None
    if adopt is not None:
        if isinstance(recipe, HarborCohort):
            raise ValueError("Harbor cohorts are locked by their package lists")
        inputs, summary = _adopt(recipe, definition.held_out, root)
        version = adopt
    else:
        inputs, skips = _resolve_inputs(definition, corpora, previous, directory, root)
        serialized = inputs.model_dump(mode="json") if inputs else None
        prior_inputs = previous.build.model_dump(mode="json", exclude={"rows"}) if previous and previous.build else None
        if previous and previous.definition_sha256 == definition.digest and serialized == prior_inputs:
            click.echo(f"{name}@{previous.version} is up to date")
            return previous
        version_inputs = {"definition_sha256": definition.digest, **(serialized or {})}
        parent = None
        if isinstance(recipe, EvalLiteRecipe) and previous:
            parent = SelectionParent(
                name=name, version=previous.version, root=str(root / SELECTION_PREFIX / name / previous.version)
            )
            version_inputs["parent"] = parent.version
        version = content_version(version_inputs, day)
        if not isinstance(recipe, HarborCohort):
            assert inputs is not None
            summary = _build(recipe.model_copy(update={"version": version}), inputs, skips, parent, root)
    if not isinstance(recipe, HarborCohort):
        assert inputs is not None
        build = TaskSetBuild(**inputs.model_dump(), rows=_row_counts(recipe, summary))
    lock = TaskSetLock(version=version, definition_sha256=definition.digest, build=build)
    destination.write_text(json.dumps(lock.model_dump(mode="json"), indent=2, sort_keys=True) + "\n")
    click.echo(f"{name}@{version}")
    if build is not None:
        click.echo(json.dumps(build.rows.model_dump()))
        if isinstance(recipe, SelectionRecipe):
            for task_id in sorted(recipe.skip.keys() - set(summary.get("skipped_task_ids", ()))):
                click.echo(f"Skip id was not sampled: {task_id}")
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
