# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Dataset declarations and the artifact steps that ingest them.

A ``CurationRecipe`` names one pinned source, the converter that turns each row into a
``TaskSpec`` with its grader fixed, what its graders' environment must
provide, an optional review rubric and optional grader controls. ``process_rows`` constructs a graph
for ``taskcompendium.pipeline.source_processing.run_source_pipeline``. SAMPLE/FULL cache a
``data/rl/<name>-<hash>`` artifact; QUICK converts at the explicit local output path.
"""

import hashlib
import json
import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field, replace
from functools import cached_property, partial
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

import click
import requests
from finestore.rl.curation import huggingface_dataset_url
from fray.types import ResourceConfig
from marin.datakit.download.huggingface import (
    DownloadConfig,
    finish_download,
    plan_download,
    stream_file_to_fsspec,
)
from marin.execution.artifact import Artifact
from marin.execution.fingerprint import canonical_json
from marin.execution.lazy import ArtifactStep, StepContext
from marin.inference.openai_batch import OpenAIBatchClient
from marin.inference.openai_chat import OpenAIChatClient
from rigging.filesystem.storage_path import StoragePath
from shellbox.image import RegistryImage
from shellbox.machine import (
    Backend,
    MachineFactory,
    MachineSpec,
    NetworkPolicy,
    PackageSpec,
    UnsupportedMachineSpec,
)
from taskcompendium.models import CommandSemantics, EnvironmentRequirements
from taskcompendium.pipeline.controls import GradingMachines, controls_identity
from taskcompendium.pipeline.fingerprints import callable_identity, recipe_code_identity
from taskcompendium.pipeline.inputs import ConversionContext, FileParts, SourceFileOverride, SourceFiles, SourceFormat
from taskcompendium.pipeline.lexical import DecontaminationEngine
from taskcompendium.pipeline.models import (
    RESOURCE_BUDGET_BYTES,
    Controls,
    Converter,
    FilterPolicy,
    IntendedUse,
    ReviewRubric,
    SourceRecipe,
    SourceStatus,
)
from taskcompendium.pipeline.review import BatchReviewer, ChatReviewer, Reviewer
from taskcompendium.pipeline.source_processing import (
    SOURCE_PIPELINE_REVISION,
    ConversionResult,
    SourcePipelineConfig,
    SourcePipelineResult,
    SourceProcessingMode,
    run_source_pipeline,
)
from taskcompendium.pipeline.source_quality import SOURCE_QUALITY_REVISION, SourceQualityPolicy
from taskcompendium.pipeline.source_verification import SOURCE_VERIFICATION_REVISION, SourceVerificationPolicy
from taskcompendium.pipeline.sources import conversion_shards, source_files_identity, staged_files
from taskcompendium.pipeline.stages import AuditExecution, ReviewConfig, ReviewMode
from taskcompendium.runtime.local import LOCK_FILE, LocalGraderMachines
from verifyit.modes.grade_judge import JudgeConnection
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset
from zephyr.runners import SubprocessRunner

from experiments.post_training.glm import GLM_REQUEST_ATTEMPTS, GLM_REQUEST_TIMEOUT, resolve_glm_base_url
from experiments.post_training.task_curation.campaign import CampaignArtifact, CampaignRuntime, PipelineResult
from experiments.post_training.task_curation.config import InputOverrides, PipelineOptions, RecipeSettings
from experiments.post_training.task_curation.environment import Environment, Placement, placement
from experiments.post_training.task_curation.harbor_hub import REGISTRY_HOST, acquire_release
from experiments.post_training.task_curation.harbor_packages import (
    PACKAGE_ARCHIVE_REVISION,
    PACKAGE_ARCHIVES,
    stage_archive_packages,
    stage_repository_packages,
)
from experiments.post_training.task_curation.images.build import (
    EnvironmentArtifact,
    built_environment,
    environment_artifact,
)
from experiments.post_training.task_curation.source import RlDataSource

PIPELINE_VERSION = "2026.10.07.1"
CURATION_VERSION = "2026.10.12.1"
QUICK_VERSION = "2026.10.14.1"
URL_CHUNK_BYTES = 1024 * 1024
URL_TIMEOUT = 60
WEB_SCHEMES = frozenset({"http", "https"})
IMAGE_MACHINE_CPUS = 4
INPUT_OVERRIDES_REVISION = "2"


type RowSelector = Callable[[dict[str, Any], ConversionContext], bool]
type RowDecoder = Callable[[dict[str, Any], ConversionContext], dict[str, Any]]
type FileReader = Callable[[StoragePath, ConversionContext], Iterator[dict[str, Any]]]


@dataclass(frozen=True)
class HfSource:
    """Files from a Hugging Face dataset repository at a pinned revision.

    ``select`` drops rows before raw sampling (for example, one component of a blend). ``decode``
    rewrites a selected row before conversion (for example, unpacking an archive). ``read`` replaces
    the format reader for files that need a custom parser; ``parts`` replaces it for a file several
    workers read in parts, such as a slow generator. Each receives the ``ConversionContext``: the
    staged auxiliary inputs and the grader's environment.

    ``prepare`` normalizes each downloaded file once in the shared acquisition artifact;
    ``prepared_component`` selects its component-homogeneous Parquet row groups.
    """

    repo: str
    revision: str
    files: tuple[str, ...]
    format: SourceFormat
    select: RowSelector | None = None
    decode: RowDecoder | None = None
    read: FileReader | None = None
    parts: FileParts | None = None
    prepare: Callable[[str, ZephyrContext], Any] | None = None
    prepared_component: str | None = None

    @property
    def name(self) -> str:
        return self.repo

    @property
    def url(self) -> str:
        return huggingface_dataset_url(self.repo, self.revision)


@dataclass(frozen=True)
class UrlSource:
    """One file fetched from ``url`` and checked against ``sha256``, staged as ``filename``."""

    url: str
    sha256: str
    filename: str
    format: SourceFormat
    select: RowSelector | None = None
    decode: RowDecoder | None = None
    read: FileReader | None = None
    parts: FileParts | None = None

    def __post_init__(self) -> None:
        if re.fullmatch(r"[0-9a-f]{64}", self.sha256) is None:
            raise ValueError(f"URL source requires a lowercase SHA-256 digest: {self.url}")

    @property
    def name(self) -> str:
        return self.filename

    @property
    def revision(self) -> str:
        return self.sha256

    @property
    def files(self) -> tuple[str, ...]:
        return (self.filename,)


@dataclass(frozen=True)
class HarborHubSource:
    """Native archives from a pinned Harbor Hub release, parsed by the recipe reader."""

    name: str
    revision: str
    read: FileReader

    def __post_init__(self) -> None:
        if re.fullmatch(r"sha256:[0-9a-f]{64}", self.revision) is None:
            raise ValueError("Harbor Hub sources require a content digest")

    @property
    def url(self) -> str:
        return f"https://hub.harborframework.com/datasets/{self.name}"

    @property
    def files(self) -> tuple[str, ...]:
        return (PACKAGE_ARCHIVES,)

    @property
    def format(self) -> SourceFormat:
        return SourceFormat.GENERATED


@dataclass(frozen=True)
class HarborRepoSource:
    """Harbor task packages directly under ``root`` of a pinned Hugging Face dataset repository.

    Acquisition stages each package as a reproducible archive in Harbor Hub's layout, so ``read`` sees
    the same files as for a ``HarborHubSource``.
    """

    repo: str
    revision: str
    read: FileReader
    root: str = field(default="", metadata={"fingerprint_omit_value": ""})

    def __post_init__(self) -> None:
        if re.fullmatch(r"[0-9a-f]{40}", self.revision) is None:
            raise ValueError(f"Harbor repository sources require a full commit: {self.repo}")

    @property
    def name(self) -> str:
        return self.repo

    @property
    def url(self) -> str:
        return huggingface_dataset_url(self.repo, self.revision)

    @property
    def files(self) -> tuple[str, ...]:
        return (PACKAGE_ARCHIVES,)

    @property
    def format(self) -> SourceFormat:
        return SourceFormat.GENERATED


@dataclass(frozen=True)
class HarborArchiveSource:
    """Harbor task packages under ``root`` of a repository archive fetched from ``url`` and checked against ``sha256``.

    The archive holds the repository under one top-level directory, as a GitHub commit archive does.
    Each directory directly under ``root`` that holds ``task.toml`` is a package, as Harbor's
    registry addresses them; ``root=""`` is the repository's top level. ``packages``, when set, names
    the selected packages, as a registry dataset lists a subset of a directory. Acquisition stages each
    package as a reproducible archive in Harbor Hub's layout, so ``read`` sees the same files as for
    a ``HarborHubSource``.
    """

    url: str
    sha256: str
    root: str
    read: FileReader
    packages: frozenset[str] | None = None

    def __post_init__(self) -> None:
        if re.fullmatch(r"[0-9a-f]{64}", self.sha256) is None:
            raise ValueError(f"Harbor archive sources require a lowercase SHA-256 digest: {self.url}")

    @property
    def name(self) -> str:
        return self.url

    @property
    def revision(self) -> str:
        return self.sha256

    @property
    def files(self) -> tuple[str, ...]:
        return (PACKAGE_ARCHIVES,)

    @property
    def format(self) -> SourceFormat:
        return SourceFormat.GENERATED


type RecipeSource = HfSource | UrlSource | HarborHubSource | HarborRepoSource | HarborArchiveSource


def environment_requirements(
    environment: Environment, built: EnvironmentArtifact | None = None
) -> EnvironmentRequirements:
    """Record the image or package lock a task needs for Linux process execution.

    A declared image runs in a sandbox of that image, and an environment that needs apt packages the
    worker image lacks runs in a sandbox of the image built for it. Any other environment runs in the
    Zephyr worker, which builds a uv environment from the lock its artifact stores. ``built`` is that
    artifact, which every environment without a declared image requires.
    """
    where = placement(environment)
    if where == Placement.IMAGE:
        assert environment.image is not None
        return EnvironmentRequirements(docker_image=environment.image, command_semantics=CommandSemantics.LINUX_PROCESS)
    if built is None:
        raise ValueError("An environment without a declared image runs from its built artifact")
    if where == Placement.BUILT_IMAGE:
        assert built.image is not None
        return EnvironmentRequirements(docker_image=built.image, command_semantics=CommandSemantics.LINUX_PROCESS)
    return EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock=built.lock_url)


def planned_lock_url(environment: Environment) -> str:
    """Where ``environment``'s artifact stores its lock under the active artifact prefix, built or not."""
    return str(StoragePath(environment_artifact(environment).path()) / LOCK_FILE)


def environment_record(environment: Environment, built: EnvironmentArtifact | None) -> dict[str, Any]:
    """What a source artifact's identity records of an environment: its image, or its build and built image."""
    if environment.image is not None:
        return {"image": environment.image}
    assert built is not None
    return {"identity": built.identity, "image": built.image}


@dataclass(frozen=True)
class CurationRecipe:
    """One RL data source and how its rows become tasks.

    ``name`` is the catalog key and artifact name. ``version`` is the converter revision; bump it
    whenever conversion or bundled grader code changes. ``rubric=None`` skips model
    review and ``controls=None`` skips grader verification. ``inputs`` are auxiliary pinned files
    staged before conversion; the source callables and converter find them in ``context.inputs``.

    Converters record each task's agent requirements. ``grader`` is what the source's grader
    scripts need; the pipeline builds it and passes the requirements to the
    converter as ``context.grader_environment``. A task whose decoded resources exceed
    ``resource_budget_bytes`` is deferred as ``resources_over_budget``.
    """

    name: str
    source: RecipeSource
    convert: Converter
    version: str
    intended_use: IntendedUse
    rubric: str | None = None
    controls: Controls | None = None
    inputs: Mapping[str, RecipeSource] = field(default_factory=dict)
    grader: Environment | None = None
    resource_budget_bytes: int = RESOURCE_BUDGET_BYTES

    @property
    def dataset(self) -> RecipeSource:
        return self.source

    @property
    def files(self) -> tuple[str, ...]:
        return self.source.files


@dataclass(frozen=True)
class CampaignMachines:
    """Bind declared software and semantics to caller-selected Shellbox factories."""

    image_factory: MachineFactory | None = None
    image_cpus: int = IMAGE_MACHINE_CPUS
    local: LocalGraderMachines = field(default_factory=LocalGraderMachines)
    simulator_catalog: str | None = None

    @cached_property
    def _simulator_factory(self) -> MachineFactory:
        try:
            import shellsim  # noqa: PLC0415
            from shellbox.backends.shellsim.machine import ShellSimMachineFactory  # noqa: PLC0415
        except ImportError as error:
            raise UnsupportedMachineSpec("Simulator controls require the Shellbox shellsim extra") from error
        return ShellSimMachineFactory(
            context=shellsim.Context(
                pypi_catalog=self.simulator_catalog,
                trusted_precompiled=self.simulator_catalog in (None, shellsim.DEFAULT_PYPI_CATALOG),
            )
        )

    def identity(self) -> dict[str, Any]:
        factory = self.image_factory
        return {
            "image": (
                {
                    "backend": factory.backend.value,
                    "factory": f"{type(factory).__module__}.{type(factory).__qualname__}",
                    "cpus": self.image_cpus,
                }
                if factory is not None
                else None
            ),
            "local": self.local.identity(),
            "simulator": {
                "backend": Backend.SHELLSIM.value,
                "factory": "shellbox.backends.shellsim.machine.ShellSimMachineFactory",
                "catalog": self.simulator_catalog,
            },
            "network": NetworkPolicy.DENY.value,
        }

    def machine(self, environment: EnvironmentRequirements, memory_mb: int) -> tuple[MachineFactory, MachineSpec]:
        if environment.command_semantics == CommandSemantics.SHELL_SIMULATOR:
            packages = environment.package_spec or PackageSpec()
            return self._simulator_factory, MachineSpec(packages, network=NetworkPolicy.DENY, memory_mb=memory_mb)
        if environment.packages_lock is not None or environment.package_spec is not None:
            return self.local.machine(environment, memory_mb)
        if environment.docker_image is None:
            raise UnsupportedMachineSpec("Native campaign execution requires a pinned image or package lock")
        if self.image_factory is None:
            raise UnsupportedMachineSpec("Image controls require a supplied image factory or --image-backend")
        return self.image_factory, MachineSpec(
            RegistryImage(environment.docker_image),
            network=NetworkPolicy.DENY,
            memory_mb=memory_mb,
            cpus=self.image_cpus,
        )


def _reviewer(
    review: ReviewConfig,
    base_url: str,
    api_key: str,
    *,
    review_cache: str,
    review_concurrency: int,
) -> Reviewer:
    if review.mode == ReviewMode.CHAT:
        return ChatReviewer(
            OpenAIChatClient(base_url, api_key, timeout=GLM_REQUEST_TIMEOUT),
            review.model,
            review.model_revision,
            query_cache_root=review_cache,
            max_concurrent=review_concurrency,
            max_batch_bytes=review.max_batch_bytes,
        )
    return BatchReviewer(
        OpenAIBatchClient(base_url, api_key, timeout=GLM_REQUEST_TIMEOUT, request_attempts=GLM_REQUEST_ATTEMPTS),
        review.model,
        review.model_revision,
        query_cache_root=review_cache,
        max_batch_bytes=review.max_batch_bytes,
    )


def _pipeline_config(
    mode: SourceProcessingMode,
    review: ReviewConfig | None,
    reviewer: Reviewer | None,
    machines: GradingMachines | None,
    *,
    seed: int,
    quality_sample_size: int,
    verification_sample_size: int,
    max_workers: int,
    worker_resources: ResourceConfig,
    normalized_shards: int,
    decontamination: DecontaminationEngine | None = None,
) -> SourcePipelineConfig:
    return SourcePipelineConfig(
        mode=mode,
        quality_policy=SourceQualityPolicy(sample_size=quality_sample_size, seed=seed),
        verification_policy=SourceVerificationPolicy(verification_sample_size, seed, 1, 0.95),
        review=review,
        execution=AuditExecution(
            max_workers=max_workers,
            review_batch_size=64,
            reviewer=reviewer,
            worker_resources=worker_resources,
            # Iris isolates each shard in a process. Admit one review process per
            # worker so its request semaphore enforces the worker's provider cap.
            review_task_resources=worker_resources,
        ),
        filter_policy=FilterPolicy(),
        normalized_shards=normalized_shards,
        machines=machines,
        decontamination=decontamination,
    )


def _source_config(
    settings: RecipeSettings, mode: SourceProcessingMode, controls: Controls | None, rubric: str | None
) -> SourcePipelineConfig:
    review = settings.config.review if settings.config is not None else settings.review
    if rubric is not None and review is None:
        raise click.UsageError("Recipe review configuration requires --model-revision and --review-mode")
    if settings.config is not None:
        return replace(settings.config, mode=mode)
    if settings.normalized_shards is None:
        raise click.UsageError("Recipe conversion requires --normalized-shards")
    if settings.execution.worker_resources is None:
        raise ValueError("Recipe execution requires worker resources")
    return _pipeline_config(
        mode,
        review,
        None,
        settings.machines if controls is not None else None,
        seed=settings.seed,
        quality_sample_size=settings.quality_sample_size,
        verification_sample_size=settings.verification_sample_size,
        max_workers=settings.execution.max_workers,
        worker_resources=settings.execution.worker_resources,
        normalized_shards=settings.normalized_shards,
        decontamination=settings.decontamination,
    )


def _execution_config(
    settings: RecipeSettings, config: SourcePipelineConfig, rubric: str | None, controls: Controls | None
) -> SourcePipelineConfig:
    needs_reviewer = rubric is not None and config.execution.reviewer is None
    needs_judge = controls is not None and settings.api_key is not None and config.judge_connection is None
    if not needs_reviewer and not needs_judge:
        return config
    if settings.api_key is None:
        raise click.UsageError("Recipe review and judge controls require an API key")
    base_url = settings.base_url if settings.base_url is not None else resolve_glm_base_url(settings.relay_job)
    if needs_reviewer:
        if settings.review_cache is None:
            raise click.UsageError("Recipe review requires --review-cache")
        reviewer = _reviewer(
            cast(ReviewConfig, config.review),
            base_url,
            settings.api_key,
            review_cache=settings.review_cache,
            review_concurrency=settings.review_concurrency,
        )
        config = replace(config, execution=replace(config.execution, reviewer=reviewer))
    if needs_judge:
        config = replace(config, judge_connection=JudgeConnection(base_url, settings.api_key))
    return config


def process_rows(source: RlDataSource[CurationRecipe], options: PipelineOptions) -> ArtifactStep[CampaignArtifact]:
    """Construct the reusable source processor's graph from this dataset's recipe."""
    recipe = source.config
    assert recipe is not None
    if options.mode == SourceProcessingMode.QUICK:
        return _quick_step(recipe, options)
    if options.recipe_settings is None:
        raise ValueError(f"Source processing requires recipe settings: {source.name}")
    config = _source_config(options.recipe_settings, options.mode, recipe.controls, recipe.rubric)
    if recipe.controls is None:
        config = replace(config, machines=None)
    return cast(ArtifactStep[CampaignArtifact], _reviewed_step(recipe, config, options))


def _pipeline_result(result: ConversionResult | SourcePipelineResult) -> PipelineResult:
    if isinstance(result, ConversionResult):
        return PipelineResult(
            SourceStatus.COMPLETED,
            {"normalize": result.normalized_path},
            {"manifest": result.manifest_path},
            ("normalize",),
        )
    review_manifest = json.loads((StoragePath(result.review_path) / "manifest.json").read_text())
    manifest = json.loads(StoragePath(result.manifest_path).read_text())
    telemetry = json.loads(StoragePath(manifest["telemetry"]).read_text())
    stages = ["download", "normalize"]
    if review_manifest["rubric"] is not None:
        stages.append("review")
    if manifest.get("lexical") is not None:
        stages.append("lexical")
    if any(phase["phase"] == "verification" for phase in telemetry["phases"]):
        stages.append("verify")
    stages.append("final")
    outputs = {"normalize": result.normalize_path, "final": result.final_path}
    evidence = {
        "download": result.download_path,
        "review": result.review_path,
        "verify": result.verify_path,
        "manifest": result.manifest_path,
    }
    if result.lexical_path is not None:
        evidence["lexical"] = result.lexical_path
    return PipelineResult(result.status, outputs, evidence, tuple(stages))


class RlDataArtifact(CampaignArtifact):
    manifest: dict[str, Any]


def review_rubric(pipeline: CurationRecipe) -> ReviewRubric | None:
    """Split a rubric string into criteria at blank lines."""
    if pipeline.rubric is None:
        return None
    criteria = tuple(" ".join(part.split()) for part in pipeline.rubric.strip().split("\n\n"))
    if not all(criteria):
        raise ValueError(f"Rubric criteria must be nonempty: {pipeline.name}")
    return ReviewRubric(id=pipeline.name, version=pipeline.version, criteria=criteria)


def source_files(source: RecipeSource) -> SourceFiles:
    if isinstance(source, HarborHubSource | HarborRepoSource | HarborArchiveSource):
        return SourceFiles(source.name, source.revision, source.files, source.format, read=source.read)
    if isinstance(source, HfSource):
        return SourceFiles(
            source.repo,
            source.revision,
            source.files,
            source.format,
            source.select,
            source.decode,
            source.read,
            source.parts,
            source.prepared_component,
        )
    return SourceFiles(
        source.url,
        source.sha256,
        (source.filename,),
        source.format,
        source.select,
        source.decode,
        source.read,
        source.parts,
    )


def source_recipe(
    pipeline: CurationRecipe, inputs: Mapping[str, str], grader_environment: EnvironmentRequirements | None
) -> SourceRecipe:
    return SourceRecipe(
        name=pipeline.name,
        version=pipeline.version,
        source=source_files(pipeline.source),
        convert=pipeline.convert,
        rubric=review_rubric(pipeline),
        controls=pipeline.controls,
        intended_use=pipeline.intended_use,
        inputs=dict(inputs),
        grader_environment=grader_environment,
        resource_budget_bytes=pipeline.resource_budget_bytes,
    )


def _run_curation(
    pipeline: CurationRecipe,
    *,
    mode: SourceProcessingMode,
    context: ZephyrContext,
    source_input: str,
    output_path: str,
    inputs: Mapping[str, str],
    config: SourcePipelineConfig | None = None,
    grader_environment: EnvironmentRequirements | None = None,
    source_overrides: Mapping[str, SourceFileOverride] | None = None,
) -> ConversionResult | SourcePipelineResult:
    """Run a declared source against staged inputs in quick, sample, or full mode.

    QUICK records the lock the grader's environment artifact stores under the active artifact prefix
    without building or running it. SAMPLE and FULL use the invocation mode and the campaign's
    resolved settings.
    """
    missing = pipeline.inputs.keys() - inputs.keys()
    if missing:
        raise ValueError(f"Missing staged auxiliary inputs for {pipeline.name}: {sorted(missing)}")
    if mode == SourceProcessingMode.QUICK:
        if config is not None:
            raise ValueError("QUICK conversion does not take review or verification settings")
        if grader_environment is None and pipeline.grader is not None:
            environment = pipeline.grader
            if environment.image is not None:
                grader_environment = environment_requirements(environment)
            else:
                grader_environment = EnvironmentRequirements(
                    command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock=planned_lock_url(environment)
                )
    return run_source_pipeline(
        source_recipe(pipeline, inputs, grader_environment),
        context,
        source_input,
        output_path,
        config,
        mode=mode,
        source_overrides=source_overrides,
        canonical_source=pipeline.name,
    )


def download_identity(source: RecipeSource) -> dict[str, Any]:
    """The pinned bytes and shared preparation staged by a source download."""
    if isinstance(source, HfSource):
        return {
            "repo": source.repo,
            "revision": source.revision,
            "files": sorted(source.files),
            **(
                {"prepare": callable_identity(source.prepare), "preparation_revision": "2"}
                if source.prepare is not None
                else {}
            ),
        }
    if isinstance(source, HarborHubSource):
        return {
            "harbor_hub": source.name,
            "revision": source.revision,
        }
    if isinstance(source, HarborRepoSource):
        return {
            "harbor_repository": source.repo,
            "revision": source.revision,
            "archive_revision": PACKAGE_ARCHIVE_REVISION,
            **({"root": source.root} if source.root else {}),
        }
    if isinstance(source, HarborArchiveSource):
        return {
            "harbor_archive": source.url,
            "sha256": source.sha256,
            "root": source.root,
            "archive_revision": PACKAGE_ARCHIVE_REVISION,
            # Added only for a selection so the identities of whole-directory sources stay unchanged.
            **({"packages": sorted(source.packages)} if source.packages is not None else {}),
        }
    return {"url": source.url, "sha256": source.sha256, "filename": source.filename}


def download_hosts(recipe: CurationRecipe) -> tuple[str, ...]:
    """Web hosts to grant in addition to Iris's default Hugging Face access; object storage needs no egress rule."""
    hosts: set[str] = set()
    for source in (recipe.source, *recipe.inputs.values()):
        if isinstance(source, HarborHubSource):
            hosts.add(REGISTRY_HOST)
        elif isinstance(source, UrlSource | HarborArchiveSource):
            url = urlsplit(source.url)
            if url.scheme in WEB_SCHEMES and url.hostname:
                hosts.add(url.hostname)
    return tuple(sorted(hosts))


def pipeline_identity(
    pipeline: CurationRecipe, config: SourcePipelineConfig, grader: EnvironmentArtifact | None
) -> dict[str, Any]:
    """Everything that can change a source artifact's contents; ``grader`` is the grader's built environment."""
    recipe = source_recipe(pipeline, {}, None)
    execution = config.execution
    identity: dict[str, Any] = {
        "name": pipeline.name,
        "version": pipeline.version,
        "intended_use": pipeline.intended_use,
        "source": {**download_identity(pipeline.source), "files": source_files_identity(recipe.source)},
        "inputs": {name: download_identity(source) for name, source in sorted(pipeline.inputs.items())},
        "code": recipe_code_identity(recipe),
        "converter": callable_identity(pipeline.convert),
        "grader": environment_record(pipeline.grader, grader) if pipeline.grader is not None else None,
        "resource_budget_bytes": pipeline.resource_budget_bytes,
        "rubric": pipeline.rubric,
        "review": asdict(config.review) if pipeline.rubric is not None else None,
        "controls": controls_identity(pipeline.controls) if pipeline.controls is not None else None,
        "machines": (
            config.machines.identity() if pipeline.controls is not None and config.machines is not None else None
        ),
        "mode": config.mode,
        "review_batch_size": execution.review_batch_size,
        "review_input_bytes": execution.review_input_bytes,
        "worker_image": execution.worker_resources.image if execution.worker_resources else None,
        "normalized_shards": config.normalized_shards,
        "quality_policy": asdict(config.quality_policy),
        "verification_policy": asdict(config.verification_policy),
        "filter_policy": asdict(config.filter_policy),
        "revisions": {
            "procedure": SOURCE_PIPELINE_REVISION,
            "quality": SOURCE_QUALITY_REVISION,
            "verification": SOURCE_VERIFICATION_REVISION,
        },
    }
    if config.decontamination is not None:
        # Key the artifact on the frozen corpus state this source's marks depend
        # on: the engine identity, with only this source's adopted drop set.
        # Absent entirely without an engine, so existing artifact digests keep
        # their pre-field values.
        engine_identity = asdict(config.decontamination.identity)
        frozen = engine_identity.pop("frozen_source_drop_sets") or {}
        engine_identity["frozen_source_drop_set"] = frozen.get(pipeline.name)
        identity["lexical"] = engine_identity
    return identity


@dataclass(frozen=True)
class DownloadRequest:
    source: RecipeSource
    output_path: str


def download_source(request: DownloadRequest, *, campaign: CampaignRuntime) -> None:
    """Stage a source's pinned files; a URL download must match its declared digest."""
    source = request.source
    if isinstance(source, HfSource):
        download = DownloadConfig(
            hf_dataset_id=source.repo,
            revision=source.revision,
            hf_urls_glob=list(source.files),
            gcs_output_path=request.output_path,
            wait_for_completion=True,
        )
        plan = plan_download(download)
        campaign.context.execute(
            Dataset.from_list(list(plan.tasks))
            .map(stream_file_to_fsspec)
            .write_jsonl(plan.metrics_path, skip_existing=True)
        )
        finish_download(plan)
        if source.prepare is not None:
            for task in plan.tasks:
                source.prepare(task.destination_path, campaign.context)
        return
    if isinstance(source, HarborRepoSource):
        stage_repository_packages(source.repo, source.revision, StoragePath(request.output_path), root=source.root)
        return
    if isinstance(source, HarborHubSource):
        acquire_release(f"{source.name}@{source.revision}", StoragePath(request.output_path), ())
        return
    if isinstance(source, HarborArchiveSource):
        with requests.get(source.url, stream=True, timeout=URL_TIMEOUT) as response:
            response.raise_for_status()
            # Hash and unpack the same bytes ``iter_content`` would yield.
            response.raw.decode_content = True
            stage_archive_packages(
                response.raw, source.sha256, source.root, StoragePath(request.output_path), source.packages
            )
        return
    download_verified(source.url, source.sha256, StoragePath(request.output_path) / source.filename)


def download_verified(url: str, sha256: str, destination: StoragePath) -> None:
    """Stream ``url`` to ``destination``, removing it unless its SHA-256 is ``sha256``."""
    digest = hashlib.sha256()
    with ExitStack() as stack:
        if url.startswith(("http://", "https://")):
            response = stack.enter_context(requests.get(url, stream=True, timeout=URL_TIMEOUT))
            response.raise_for_status()
            chunks = response.iter_content(URL_CHUNK_BYTES)
        else:
            reader = stack.enter_context(StoragePath(url).open("rb"))
            chunks = iter(lambda: reader.read(URL_CHUNK_BYTES), b"")
        with destination.open("wb", auto_mkdir=True) as stream:
            for chunk in chunks:
                digest.update(chunk)
                stream.write(chunk)
    if digest.hexdigest() != sha256:
        destination.rm()
        raise ValueError(f"{url} has SHA-256 {digest.hexdigest()}; expected {sha256}")


def _download_request(source: RecipeSource, ctx: StepContext) -> DownloadRequest:
    return DownloadRequest(source, ctx.output_path)


def download_step(source: RecipeSource, campaign: CampaignRuntime) -> ArtifactStep[Artifact]:
    """One shared artifact per distinct set of pinned bytes."""
    identity = hashlib.sha256(canonical_json(download_identity(source)).encode()).hexdigest()[:16]
    return ArtifactStep(
        name=f"task-curation/download/{identity}",
        version=PIPELINE_VERSION,
        artifact_type=Artifact,
        run=partial(download_source, campaign=campaign),
        build_config=partial(_download_request, source),
    )


def source_downloads(
    pipeline: CurationRecipe, options: PipelineOptions
) -> tuple[ArtifactStep[Artifact] | None, dict[str, ArtifactStep[Artifact]]]:
    """Download pinned inputs unless the invocation supplies their local replacements."""
    primary = None
    if options.inputs.root is None and not options.inputs.files:
        primary = download_step(pipeline.source, options.runtime)
    return primary, {
        name: download_step(source, options.runtime)
        for name, source in sorted(pipeline.inputs.items())
        if name not in options.inputs.auxiliary
    }


def input_file_overrides(files: Mapping[str, Path]) -> dict[str, SourceFileOverride]:
    """Bind logical source filenames to the exact bytes supplied by a local invocation."""
    overrides = {}
    for logical, file in sorted(files.items()):
        with file.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        overrides[logical] = SourceFileOverride(str(file.resolve()), checksum)
    return overrides


def _staged_file_overrides(root: str, hashes: Mapping[str, str]) -> dict[str, SourceFileOverride]:
    return {name: SourceFileOverride(str(StoragePath(root) / name), checksum) for name, checksum in hashes.items()}


def _staged_input_identity(path: str, source: RecipeSource) -> dict[str, Any]:
    files = {}
    for logical in staged_files(path, source_files(source)):
        with (StoragePath(path) / logical).open("rb") as stream:
            files[logical] = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": path, "files": files}


def input_overrides_identity(pipeline: CurationRecipe, overrides: InputOverrides) -> dict[str, Any]:
    """Fingerprint local replacements independently of conversion and review policy."""
    root = {"path": overrides.root} if overrides.root is not None else None
    if overrides.root is not None and not overrides.files:
        root = _staged_input_identity(overrides.root, pipeline.source)
    return {
        "revision": INPUT_OVERRIDES_REVISION,
        "root": root,
        "files": {name: asdict(file) for name, file in input_file_overrides(overrides.files).items()},
        "auxiliary": {
            name: _staged_input_identity(path, pipeline.inputs[name])
            for name, path in sorted(overrides.auxiliary.items())
        },
    }


def validate_input_identity(pipeline: CurationRecipe, overrides: InputOverrides, identity: dict[str, Any]) -> None:
    recorded = identity.get("input_overrides")
    if recorded is not None and input_overrides_identity(pipeline, overrides) != recorded:
        raise ValueError(f"Input overrides changed after planning: {pipeline.name}")


@dataclass(frozen=True)
class SourceRun:
    identity: dict[str, Any]
    source_input: str
    inputs: dict[str, str]
    output_path: str
    grader_artifact: str | None


def _source_run(
    identity: dict[str, Any],
    overrides: InputOverrides,
    downloaded: ArtifactStep[Artifact] | None,
    inputs: Mapping[str, ArtifactStep[Artifact]],
    grader: ArtifactStep[EnvironmentArtifact] | None,
    ctx: StepContext,
) -> SourceRun:
    return SourceRun(
        identity=identity,
        source_input=ctx.artifact_path(downloaded) if downloaded is not None else overrides.root or ctx.output_path,
        inputs={**overrides.auxiliary, **{name: ctx.artifact_path(step) for name, step in inputs.items()}},
        output_path=ctx.output_path,
        grader_artifact=ctx.artifact_path(grader) if grader is not None else None,
    )


def _run_source(
    pipeline: CurationRecipe,
    config: SourcePipelineConfig,
    options: PipelineOptions,
    run: SourceRun,
) -> RlDataArtifact:
    (StoragePath(run.output_path) / "identity.json").write_text(canonical_json(run.identity))
    grader_environment = None
    if pipeline.grader is not None:
        built = EnvironmentArtifact.raw_load(run.grader_artifact) if run.grader_artifact is not None else None
        grader_environment = environment_requirements(pipeline.grader, built)
    assert options.recipe_settings is not None
    config = _execution_config(options.recipe_settings, config, pipeline.rubric, pipeline.controls)
    validate_input_identity(pipeline, options.inputs, run.identity)
    file_overrides = (
        {name: SourceFileOverride(**file) for name, file in run.identity["input_overrides"]["files"].items()}
        if options.inputs.files
        else {}
    )
    if options.inputs.root is not None and not options.inputs.files:
        file_overrides = _staged_file_overrides(run.source_input, run.identity["input_overrides"]["root"]["files"])
    result = _run_curation(
        pipeline,
        mode=options.mode,
        context=options.runtime.context,
        source_input=run.source_input,
        output_path=run.output_path,
        inputs=run.inputs,
        config=config,
        grader_environment=grader_environment,
        source_overrides=file_overrides,
    )
    validate_input_identity(pipeline, options.inputs, run.identity)
    envelope = _pipeline_result(result)
    return RlDataArtifact(path=run.output_path, status=envelope.status, manifest=asdict(result), result=envelope)


def _reviewed_step(
    pipeline: CurationRecipe,
    config: SourcePipelineConfig,
    options: PipelineOptions,
) -> ArtifactStep[RlDataArtifact]:
    downloaded, inputs = source_downloads(pipeline, options)
    grader_step = None
    grader_built = None
    if pipeline.grader is not None and placement(pipeline.grader) != Placement.IMAGE:
        grader_built = built_environment(pipeline.grader)
        grader_step = environment_artifact(pipeline.grader)
    identity = pipeline_identity(pipeline, config, grader_built)
    assert options.recipe_settings is not None
    identity["curation_attempt"] = options.recipe_settings.curation_attempt
    overrides = options.inputs
    if overrides.root is not None or overrides.files or overrides.auxiliary:
        identity["input_overrides"] = input_overrides_identity(pipeline, overrides)
    digest = hashlib.sha256(canonical_json(identity).encode()).hexdigest()[:16]
    return ArtifactStep(
        name=f"data/rl/{pipeline.name}-{digest}",
        version=CURATION_VERSION,
        artifact_type=RlDataArtifact,
        run=partial(_run_source, pipeline, config, options),
        build_config=partial(_source_run, identity, overrides, downloaded, inputs, grader_step),
        deps=(
            *((downloaded,) if downloaded is not None else ()),
            *inputs.values(),
            *((grader_step,) if grader_step is not None else ()),
        ),
    )


@dataclass(frozen=True)
class QuickRun:
    source_input: str
    inputs: dict[str, str]
    output_path: str


def _quick_run(
    options: PipelineOptions,
    downloaded: ArtifactStep[Artifact] | None,
    auxiliary: Mapping[str, ArtifactStep[Artifact]],
    ctx: StepContext,
) -> QuickRun:
    return QuickRun(
        source_input=ctx.artifact_path(downloaded) if downloaded is not None else options.inputs.root or ctx.output_path,
        inputs={**options.inputs.auxiliary, **{name: ctx.artifact_path(step) for name, step in auxiliary.items()}},
        output_path=ctx.output_path,
    )


@contextmanager
def _conversion_context(context: ZephyrContext, pipeline: CurationRecipe, run: QuickRun, overrides):
    shards = conversion_shards(run.source_input, source_files(pipeline.source), overrides=overrides)
    assert context.max_workers is not None
    if context.max_workers <= 1 or not any(shard.row_end is not None and shard.parts > 1 for shard in shards):
        yield context
        return
    # Split Parquet conversion benefits from processes; small conversions keep the local runner.
    with ZephyrContext(
        client=context.client,
        max_workers=context.max_workers,
        resources=context.resources,
        chunk_storage_prefix=str(StoragePath(run.output_path).parent / ".zephyr-process"),
        name="task-curation-quick-process",
        stage_runner_factory=SubprocessRunner,
    ) as process_context:
        yield process_context


def _run_quick_source(pipeline: CurationRecipe, options: PipelineOptions, run: QuickRun) -> CampaignArtifact:
    overrides = input_file_overrides(options.inputs.files)
    if options.inputs.root is not None and not options.inputs.files:
        overrides = _staged_file_overrides(
            run.source_input, _staged_input_identity(run.source_input, pipeline.source)["files"]
        )
    with _conversion_context(options.runtime.context, pipeline, run, overrides) as context:
        result = _run_curation(
            pipeline,
            mode=options.mode,
            context=context,
            source_input=run.source_input,
            output_path=run.output_path,
            inputs=run.inputs,
            source_overrides=overrides,
        )
    envelope = _pipeline_result(result)
    return CampaignArtifact(path=run.output_path, status=envelope.status, result=envelope)


def _quick_step(pipeline: CurationRecipe, options: PipelineOptions) -> ArtifactStep[CampaignArtifact]:
    primary, auxiliary = source_downloads(pipeline, options)
    return ArtifactStep(
        name=pipeline.name,
        version=QUICK_VERSION,
        artifact_type=CampaignArtifact,
        run=partial(_run_quick_source, pipeline, options),
        build_config=partial(_quick_run, options, primary, auxiliary),
        deps=(*((primary,) if primary is not None else ()), *auxiliary.values()),
    )
