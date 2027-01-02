# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind a completed Marin SFT export and a frozen chat mix to offline DSpark."""

import json
import os
import re
from dataclasses import replace
from pathlib import Path

import click
import draccus
from marin.execution.artifact import is_mutable_version
from marin.execution.lazy import OUT, ArtifactStep, apply, artifact_identity, lower, resolve
from marin.execution.step_runner import StepRunner
from marin.training.drafting.dspark_data import inspect_mix, inspect_teacher, prepare_data
from marin.training.drafting.dspark_distillation import DSparkExport, require_supported_vllm_release, train_and_export
from rigging.filesystem.cluster_config import marin_prefix
from rigging.filesystem.cross_region import is_cross_region_url
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.models import ModelConfig, download_model
from experiments.post_training.drafting import mochi
from experiments.post_training.drafting.dspark_presets import PRESETS
from experiments.post_training.drafting.dspark_recipe import CompletedSFT, OfflineDSpark, TeacherFamily

_RECIPE_VERSION = "2026.11.24"
_MOCHI_CHECKPOINT_VERSION = "2026.11.25"


def _adopt_input(source: str, *, version: str | None = None) -> ArtifactStep:
    path = StoragePath(source)
    if path.scheme not in ("gs", "s3") and not Path(source).is_absolute():
        raise ValueError(f"Expected a gs:// or s3:// artifact root or an absolute local path, got {source}")
    if is_mutable_version(path.name) or (version is not None and is_mutable_version(version)):
        raise ValueError(f"Use a completed artifact from a fixed-version directory, got {source}")
    key = path.key if version is not None else path.parent.key
    name = "/".join(filter(None, ("dspark/inputs", path.scheme or "local", path.bucket, key)))
    return ArtifactStep.adopt(name, version or path.name, str(path))


def _teacher_artifact(teacher: CompletedSFT) -> ArtifactStep:
    if ".." in Path(teacher.relative_path).parts or Path(teacher.relative_path).is_absolute():
        raise ValueError("The HF export must be below its artifact root")
    if teacher.source.startswith("hf://"):
        return download_model(_hub_model(teacher.source))
    return _adopt_input(teacher.source, version=teacher.artifact_version)


def _hub_model(source: str) -> ModelConfig:
    repo, _, revision = source.removeprefix("hf://").partition("@")
    if not source.startswith("hf://") or not re.fullmatch(r"[0-9a-f]{40}", revision) or repo.count("/") != 1:
        raise ValueError("Specify the Hub model or tokenizer as hf://org/repo@<full commit>")
    return ModelConfig(hf_repo_id=repo, hf_revision=revision)


def artifacts(
    config: OfflineDSpark, *, teacher: ArtifactStep, mix: ArtifactStep
) -> tuple[ArtifactStep, ArtifactStep[DSparkExport]]:
    """Bind the prepared dataset and published DSpark draft artifact."""

    require_supported_vllm_release()
    family = config.teacher.family.value
    recipe = config.training_recipe()
    tokenizer = download_model(_hub_model(config.teacher.tokenizer_source)) if config.teacher.tokenizer_source else None
    prepared = apply(
        f"dspark/data/{family}",
        prepare_data,
        version=_RECIPE_VERSION,
        output=OUT,
        teacher=teacher,
        teacher_subdirectory=config.teacher.relative_path,
        tokenizer_source=tokenizer,
        mix=mix,
        config=recipe.data,
    )
    fingerprint = prepared.fingerprint()
    prepared = replace(prepared, name=f"{prepared.name}/{fingerprint}", expected_fingerprint=fingerprint)

    if config.teacher.family is TeacherFamily.MOCHI:
        draft = mochi.checkpoint_step(
            teacher,
            config.teacher.relative_path,
            prepared,
            mochi.cached_recipe(recipe, config.mochi_sample),
            _MOCHI_CHECKPOINT_VERSION,
            config.mochi_sample,
        )
    else:
        draft = apply(
            f"checkpoints/dspark/{family}",
            train_and_export,
            version=_RECIPE_VERSION,
            artifact_type=DSparkExport,
            output=OUT,
            teacher=teacher,
            teacher_subdirectory=config.teacher.relative_path,
            tokenizer_source=tokenizer,
            teacher_identity=artifact_identity(teacher),
            prepared=prepared,
            recipe=recipe,
        )
    fingerprint = draft.fingerprint()
    return prepared, replace(draft, name=f"{draft.name}/{fingerprint}", expected_fingerprint=fingerprint)


def _mix(data: str, prefix: str) -> ArtifactStep:
    """Bind the mix a JSON recipe trains on.

    A recipe on a preset's mix binds that preset's mix step, so it shares the preset's prepared data and Mochi
    activation cache; any other mix is adopted from its path. A cache built through a JSON recipe before a preset
    existed for its mix is keyed on the adopted name, so the preset does not reuse it.
    """
    for preset in PRESETS.values():
        _, mix = preset(prefix)
        if data.rstrip("/") == mix.path(prefix).rstrip("/"):
            return mix
    return _adopt_input(data)


def _resolve_recipe(config: str | None, preset: str | None, prefix: str) -> tuple[OfflineDSpark, ArtifactStep]:
    if (config is None) == (preset is None):
        raise click.UsageError("Specify exactly one of --config and --preset")
    if preset is not None:
        return PRESETS[preset](prefix)
    assert config is not None
    recipe = draccus.decode(OfflineDSpark, json.loads(StoragePath(config).read_text()))
    return recipe, _mix(recipe.data, prefix)


def _preflight(recipe: OfflineDSpark, teacher: ArtifactStep, prefix: str) -> dict:
    settings = recipe.training_recipe()
    teacher_root = StoragePath(teacher.path(prefix)) / recipe.teacher.relative_path
    if recipe.teacher.source.startswith("hf://") and not teacher_root.isdir():
        raise click.UsageError("Run the prepare stage to stage the pinned Hub teacher in Marin storage")
    tokenizer = _hub_model(recipe.teacher.tokenizer_source) if recipe.teacher.tokenizer_source else None
    tokenizer_ref = f"{tokenizer.hf_repo_id}@{tokenizer.hf_revision}" if tokenizer else None
    decoder = inspect_teacher(
        teacher_root,
        settings.data,
        layers=settings.draft_layers,
        intermediate_size=settings.intermediate_size,
        tokenizer_source=tokenizer_ref,
    )
    train, validation = inspect_mix(StoragePath(recipe.data))
    resources = {"gpus": settings.trainer_ranks}
    if recipe.teacher.family is TeacherFamily.SNOWBALL:
        resources["gpus"] += settings.teacher_replicas
    else:
        resources["prefill_gpus"] = settings.teacher_replicas
    return {
        "decoder": decoder,
        "extraction_taps": settings.extraction_taps,
        "train_shards": len(train),
        "validation_shards": len(validation),
        **resources,
        "trainer_ranks": settings.trainer_ranks,
    }


def _validate_training_locations(recipe: OfflineDSpark, prefix: str) -> None:
    locations = [recipe.data, prefix]
    if not recipe.teacher.source.startswith("hf://"):
        locations.append(recipe.teacher.source)
    for location in locations:
        if StoragePath(location).scheme not in ("gs", "s3"):
            raise click.UsageError(f"Iris training requires a shared gs:// or s3:// location, got {location}")
        if is_cross_region_url(location):
            raise click.UsageError(f"Iris training requires regional inputs and output, got {location}")


def _prefill(recipe: OfflineDSpark, teacher: ArtifactStep, prepared: ArtifactStep, prefix: str) -> None:
    if recipe.teacher.family is not TeacherFamily.MOCHI:
        raise click.UsageError("The prefill stage is available only for Mochi")
    cache = mochi.prefill_mochi(
        teacher=str(StoragePath(teacher.path(prefix)) / recipe.teacher.relative_path),
        teacher_identity=artifact_identity(teacher),
        prepared=prepared,
        recipe=mochi.cached_recipe(recipe.training_recipe(), recipe.mochi_sample),
        prefix=prefix,
        sample=recipe.mochi_sample,
    )
    if cache is not None:
        click.echo(str(cache))


@click.command()
@click.option("--config", help="Path or object storage URI of the DSpark JSON recipe.")
@click.option("--preset", type=click.Choice(tuple(PRESETS)), help="A named Mochi recipe.")
@click.option("--stage", type=click.Choice(("plan", "preflight", "prepare", "prefill", "train")), default="plan")
def main(
    config: str | None,
    preset: str | None,
    stage: str,
) -> None:
    """Plan, prepare, and run offline DSpark training on Iris."""

    requires_iris = stage in ("prefill", "train")
    if requires_iris and "IRIS_TASK_ID" not in os.environ:
        raise click.UsageError(f"Submit the {stage} stage through Iris")
    configure_coreweave_s3()
    prefix = marin_prefix()
    recipe, mix = _resolve_recipe(config, preset, prefix)
    if requires_iris:
        _validate_training_locations(recipe, prefix)
    teacher = _teacher_artifact(recipe.teacher)
    prepared, draft = artifacts(recipe, teacher=teacher, mix=mix)
    if stage == "preflight":
        click.echo(json.dumps(_preflight(recipe, teacher, prefix), indent=2))
        return
    if stage == "prefill":
        _prefill(recipe, teacher, prepared, prefix)
        return
    if stage == "train":
        result = resolve(draft)
        source_uri = str(StoragePath(result.path) / result.hf_subdirectory)
        if result.source_identity is not None:
            click.echo(json.dumps({"source_uri": source_uri, "source_identity": result.source_identity}))
        else:
            click.echo(source_uri)
        return
    terminal = prepared if stage == "prepare" else draft
    StepRunner().run([lower(terminal)], dry_run=stage == "plan")


if __name__ == "__main__":
    main()
