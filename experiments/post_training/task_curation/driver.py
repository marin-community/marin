# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Plan RL curation, then run source pipelines locally or on Iris."""

import json
import os
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import cast

import click
from finestore.rl.curation import LexicalContaminationEvidence, QualifiedSourceDeclaration, SourceDeclaration, SourceUse
from fray.current_client import set_current_client
from fray.local_backend import LocalClient
from fray.types import ResourceConfig
from iris.cluster.client.job_info import get_job_info
from marin.execution.lazy import ArtifactStep, run
from marin.processing.embeddings.harrier import HARRIER_DIM, HARRIER_REPO, HARRIER_REVISION, HarrierConfig, load_harrier
from rigging.filesystem.cluster_config import marin_prefix
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from shellbox.backends.iris.machine import IrisMachineFactory
from shellbox.machine import Backend, MachineFactory
from taskcompendium.identity import canonical_sha256
from taskcompendium.pipeline.assessment import AssessmentSampling
from taskcompendium.pipeline.assessment_review import ASSESSMENT_RUBRIC
from taskcompendium.pipeline.chat_requests import MAX_DIRECT_CONCURRENT_REQUESTS
from taskcompendium.pipeline.curriculum.models import EmbeddingSpec
from taskcompendium.pipeline.query_cache import compact_query_cache
from taskcompendium.pipeline.semantics import DescriptionModel
from taskcompendium.pipeline.source_processing import SourceProcessingMode
from taskcompendium.pipeline.source_quality import MAX_SOURCE_QUALITY_SAMPLE_SIZE, SOURCE_QUALITY_SAMPLE_SIZE
from taskcompendium.pipeline.stages import AuditExecution, ReviewConfig, ReviewMode
from zephyr.context import ZephyrContext

from experiments.post_training.glm import DEFAULT_GLM_RELAY_JOB, GLM_BULK_TOKEN_ENV, GLM_MODEL
from experiments.post_training.task_curation.assessment import (
    AssessmentSettings,
    assessment_paths,
    assessment_pipeline,
)
from experiments.post_training.task_curation.campaign import (
    CampaignArtifact,
    CampaignFailed,
    CampaignPool,
    CampaignRuntime,
    campaign_plan,
    run_campaign,
)
from experiments.post_training.task_curation.catalog_identity import canonical_declaration
from experiments.post_training.task_curation.catalog_snapshot import publish_catalog
from experiments.post_training.task_curation.config import (
    InputOverrides,
    PipelineOptions,
    RecipeSettings,
)
from experiments.post_training.task_curation.curation_catalog import CATALOG_DIRECTORY
from experiments.post_training.task_curation.embedding import (
    INPUTS_VERSION,
    DescriptionEndpoint,
    curation_embedding_pipeline,
)
from experiments.post_training.task_curation.inventory import (
    SELECTION_INPUT_PREFIX,
    EvalLiteRecipe,
    SelectionRecipe,
    eval_lite_step,
    task_selection_step,
)
from experiments.post_training.task_curation.judges import JUDGE_TIERS, JudgeTier
from experiments.post_training.task_curation.license_binding import (
    bind_license_receipt,
    licensed_source,
    read_license_receipts,
)
from experiments.post_training.task_curation.local import artifact_prefix, run_local_steps
from experiments.post_training.task_curation.pipeline import CampaignMachines, CurationRecipe
from experiments.post_training.task_curation.source import CurationPipeline, RlDataSource
from experiments.post_training.task_curation.sources import (
    all_sources,
    measured_pending_sources,
    pending_measurement_sources,
    runnable_sources,
)
from experiments.post_training.task_curriculum.catalog_artifact import TASK_CURRICULUM
from infra.marina.apps.rl_data_catalog.server.source_identity import canonical_source_id

LOCAL_MAX_WORKERS = 4
LOCAL_MEMORY = "4g"
LOCAL_NORMALIZED_SHARDS = 4
IRIS_MAX_WORKERS = 64
IRIS_COORDINATOR_MEMORY = "16g"
IRIS_NORMALIZED_SHARDS = 32
REVIEW_CACHE_DIRECTORY = "rl-data/review-cache"
"""Shared model-request cache under the artifact root; request keys carry the model, revision and prompt."""
WORKER_CONTAINER_PROFILE = "CONTAINER_PROFILE_PRIVILEGED"
IRIS_JOB_TTL = 1800
CORPUS_CONVERSION_VERSION = "2026.11.12.1"
CANONICAL_ARTIFACT_ROOT = "s3://marin-us-east-02a/marin"
TASK_SELECTION_KEY = "task_selection"
EMBEDDING_STAGES = (
    "inputs",
    "descriptions",
    "task_embeddings",
    "curriculum_embeddings",
    "assignments",
    "publication",
    "coverage",
)


def _selected_sources(sources: tuple[str, ...], mode: SourceProcessingMode) -> dict[str, RlDataSource]:
    """Select named sources, or training sources when no names are supplied."""
    catalog = runnable_sources()
    if sources or mode is SourceProcessingMode.QUICK:
        registered = {
            source.name: source
            for source in all_sources().values()
            if source.pipeline is not None and not {"deprecated", "excluded"}.intersection(source.info.tags)
        }
        pending = {source.name: source for source in pending_measurement_sources() if source.name in sources}
        catalog = {**registered, **pending, **catalog}
        # An explicit "<name>-retained" selection runs the pending source's measured
        # retained cohort, whose population and decontamination receipt share one pin.
        catalog.update(measured_pending_sources(set(sources)))
    unknown = set(sources) - catalog.keys()
    if unknown:
        raise click.UsageError(f"Unknown source: {', '.join(sorted(unknown))}")
    return {
        name: pipeline
        for name, pipeline in catalog.items()
        if (name in sources if sources else pipeline.intended_use is not SourceUse.EVAL)
    }


def _image_factory(backend: Backend | None, controller_url: str | None) -> MachineFactory | None:
    if backend is None:
        return None
    if backend == Backend.IRIS:
        if controller_url is None:
            job = get_job_info()
            controller_url = job.controller_address if job is not None else None
        if controller_url is None:
            raise click.UsageError("--image-backend gvisor requires --controller-url outside an Iris job")
        return IrisMachineFactory(controller_url=controller_url, job_ttl=IRIS_JOB_TTL, secret_env=None)
    if backend != Backend.DAYTONA:
        raise ValueError(f"Unsupported image backend: {backend}")
    # Daytona is an optional Shellbox dependency; local and Iris campaigns do not import its SDK.
    try:
        from shellbox.backends.daytona.machine import DaytonaMachineFactory  # noqa: PLC0415
    except ImportError as error:
        raise click.UsageError("--image-backend daytona requires the Shellbox daytona extra") from error
    return DaytonaMachineFactory()


def _publish_campaign(report_path: str, selected: dict[str, RlDataSource], catalog_root: str) -> None:
    path = StoragePath(report_path)
    report = json.loads(path.read_text())
    # Snapshot merging preserves earlier sources without selecting unrelated current pins.
    publish_catalog(
        catalog_root,
        report["run_id"],
        (source for source in selected.values() if source.catalog_declaration is not None),
    )


def _conversion_steps(
    sources: dict[str, RlDataSource], options: PipelineOptions
) -> dict[str, ArtifactStep[CampaignArtifact]]:
    steps = {}
    for source in sources.values():
        step = cast(CurationPipeline, source.pipeline)(source, options)
        reference = source.pipeline_reference
        identity = canonical_sha256(
            {
                "pipeline": reference.model_dump(),
                "step": f"{step.name}@{step.version}",
                "dependencies": step.fingerprint(),
            }
        )
        steps[source.name] = replace(
            step, name=f"rl-semantics/converted/{source.name}-{identity[:16]}", version=CORPUS_CONVERSION_VERSION
        )
    return steps


def _quick_conversion(
    steps: dict[str, ArtifactStep[CampaignArtifact]],
    selected: dict[str, RlDataSource],
    *,
    options: PipelineOptions,
    output_root: str,
    cache_dir: Path | None,
    pool: CampaignPool,
    stage: str | None,
    do_run: bool,
) -> dict[str, str] | None:
    local = not StoragePath(output_root).is_remote
    report_path = str(StoragePath(output_root) / "campaign.json")
    if not do_run:
        plan = {
            "mode": options.mode,
            "sources": [
                {"name": name, "fingerprint": step.fingerprint(), "dependencies": [dep.name for dep in step.deps]}
                for name, step in steps.items()
            ],
            "input_root": options.inputs.root,
            "input_files": {name: str(file) for name, file in options.inputs.files.items()},
            "inputs": dict(options.inputs.auxiliary),
            "output_root": str(output_root),
            "cache_dir": str(cache_dir),
            "max_workers": pool.max_workers,
            "embedding_stage": stage,
        }
        if not local:
            plan.update(campaign_plan(list(steps.values()), pool))
        click.echo(json.dumps(plan, indent=2))
        return None
    if local:
        assert cache_dir is not None
        outcomes = run_local_steps(
            steps,
            Path(output_root),
            runtime=options.runtime,
            max_workers=pool.max_workers,
            worker_resources=pool.worker_resources,
            cache_dir=cache_dir,
            source_ids={name: source.info.id for name, source in selected.items()},
        )
    else:
        outcomes = run_campaign(
            list(steps.values()),
            pool=pool,
            runtime=options.runtime,
            report_path=report_path,
            catalog_root=str(StoragePath(report_path).parent / CATALOG_DIRECTORY),
            source_ids={steps[name].name: source.info.id for name, source in selected.items()},
            mode=options.mode,
        )
    identifiers = {name if local else steps[name].name: source.info.id for name, source in selected.items()}
    roots = {identifiers[outcome.name]: outcome.path for outcome in outcomes}
    return roots


def _write_corpus(roots: dict[str, str], inventory: list[SourceDeclaration], report_path: str, population: str) -> None:
    sources = []
    for identifier, root in roots.items():
        manifest = json.loads((StoragePath(root) / "manifest.json").read_text())
        row = {
            "source_id": identifier,
            "root": root,
            "source_key": canonical_sha256(manifest),
            "intended_use": manifest["intended_use"],
        }
        if population == "converted":
            duplicates = manifest["within_source_dedup"]["within_source_duplicates"]
            if manifest["input_rows"] != manifest["converted_rows"] + duplicates + sum(manifest["rejections"].values()):
                raise ValueError(f"Conversion does not account for all input rows: {identifier}")
            row.update(
                {key: manifest[key] for key in ("input_rows", "converted_rows", "rejections", "within_source_dedup")}
            )
        sources.append(row)
    result = {
        "version": CORPUS_CONVERSION_VERSION,
        "population": population,
        "sources": sources,
        "inventory": [source.model_dump(mode="json") for source in inventory],
        "campaign": report_path,
    }
    (StoragePath(report_path).parent / "corpus.json").write_text(json.dumps(result, indent=2))


@dataclass(frozen=True)
class _CorpusSources:
    roots: dict[str, str]
    inventory: list[SourceDeclaration]
    population: str


def _corpus_sources(corpus: str) -> _CorpusSources:
    document = json.loads(StoragePath(corpus).read_text())
    inventory = [canonical_declaration(QualifiedSourceDeclaration.model_validate(row)) for row in document["inventory"]]
    roots = {}
    for row in document["sources"]:
        manifest = json.loads((StoragePath(row["root"]) / "manifest.json").read_text())
        if canonical_sha256(manifest) != row["source_key"]:
            raise ValueError(f"Corpus source manifest changed: {row['source_id']}")
        source_id = canonical_source_id(row["source_id"])
        if source_id in roots:
            raise ValueError(f"Duplicate corpus source: {source_id}")
        roots[source_id] = row["root"]
    return _CorpusSources(roots, inventory, document["population"])


def _corpus_inputs(corpus: _CorpusSources, population: str, name: str, version: str) -> dict[str, ArtifactStep]:
    if corpus.population != population:
        raise click.UsageError("EvalLite requires a converted corpus; training selection requires an admitted corpus")
    return {
        source_id: ArtifactStep.adopt(f"{SELECTION_INPUT_PREFIX}/{name}/{source_id}", version, root)
        for source_id, root in sorted(corpus.roots.items())
    }


def _selection_pass(step: ArtifactStep, *, cache_dir: Path | None, do_run: bool) -> None:
    with ExitStack() as scope:
        if cache_dir is not None:
            scope.enter_context(artifact_prefix(str(cache_dir)))
        if do_run:
            result = run(step, max_concurrent=1)[0]
            click.echo(json.dumps({TASK_SELECTION_KEY: result.path}, indent=2))
        else:
            click.echo(json.dumps({TASK_SELECTION_KEY: _selection_plan(step)}, indent=2))


def _selection_plan(step: ArtifactStep) -> dict[str, object]:
    return {
        "name": step.name,
        "version": step.version,
        "path": step.path(),
        "dependencies": [dep.name for dep in step.deps],
    }


def _embedding_pass(
    roots: dict[str, str],
    *,
    inventory: list[SourceDeclaration],
    population: str,
    catalog_root: str | None,
    runtime: CampaignRuntime,
    model: DescriptionModel | None,
    endpoint: DescriptionEndpoint,
    cache_root: str,
    cache_dir: Path | None,
    sample_size: int | None,
    seed: int,
    pool: CampaignPool,
    stage: str,
    do_run: bool,
) -> None:
    curated = {}
    for source_id, root in roots.items():
        manifest = json.loads((StoragePath(root) / "manifest.json").read_text())
        digest = canonical_sha256(manifest)
        curated[source_id] = ArtifactStep.adopt(f"rl-semantics/source-{digest[:16]}", INPUTS_VERSION, source=root)
    curriculum = TASK_CURRICULUM
    if catalog_root is not None:
        catalog = json.loads((StoragePath(catalog_root) / "curriculum.json").read_text())
        curriculum = ArtifactStep.adopt(
            f"rl-semantics/curriculum-{canonical_sha256(catalog)[:16]}", INPUTS_VERSION, source=catalog_root
        )
    spec = EmbeddingSpec(
        model=HARRIER_REPO,
        revision=HARRIER_REVISION,
        tokenizer_revision=HARRIER_REVISION,
        dimensions=HARRIER_DIM,
        max_tokens=16384 if model is None else 512,
        compute_dtype="bfloat16",
    )
    embedder = HarrierConfig(
        model=spec.model,
        revision=spec.revision,
        tokenizer_revision=spec.tokenizer_revision,
        dimensions=spec.dimensions,
        max_tokens=spec.max_tokens,
        compute_dtype=spec.compute_dtype,
        device="cpu",
        cpu_threads=max(1, int(pool.worker_resources.cpu)),
    )
    stages = curation_embedding_pipeline(
        curated=curated,
        curriculum=curriculum,
        runtime=runtime,
        description_model=model,
        endpoint=endpoint,
        spec=spec,
        embedder_factory=partial(load_harrier, embedder),
        cache_root=cache_root,
        population=population,
        sample_size=sample_size,
        seed=seed,
        inventory=inventory,
    )
    with ExitStack() as scope:
        if cache_dir is not None:
            scope.enter_context(artifact_prefix(str(cache_dir)))
        click.echo(json.dumps({"stages": {name: getattr(stages, name).path() for name in EMBEDDING_STAGES}}, indent=2))
        if not do_run:
            return
        if cache_dir is not None:
            client = LocalClient()
            scope.callback(client.shutdown)
            scope.enter_context(set_current_client(client))
        context = scope.enter_context(
            ZephyrContext(
                max_workers=pool.max_workers,
                resources=pool.worker_resources,
                coordinator_resources=pool.coordinator_resources,
                chunk_storage_prefix=pool.chunk_storage_prefix,
                name="rl-task-embeddings",
            )
        )
        scope.enter_context(runtime.activate(context))
        result = run(getattr(stages, stage), max_concurrent=1)[0]
        click.echo(json.dumps({"stage": stage, "root": result.path, "paths": result.paths}, indent=2))


@click.command(help=__doc__)
@click.option("--description-model", "model", default=GLM_MODEL, show_default=True)
@click.option("--description-model-revision", "model_revision", help="Required for description rewrites.")
@click.option("--description-base-url", "base_url", help="OpenAI-compatible description rewrite endpoint.")
@click.option("--description-relay-job", "relay_job", default=DEFAULT_GLM_RELAY_JOB, show_default=True)
@click.option(
    "--review-cache",
    help=f"Model-request cache; defaults to CACHE_DIR/review-cache locally or ARTIFACT_ROOT/{REVIEW_CACHE_DIRECTORY}.",
)
@click.option(
    "--reviewer-tier", type=click.Choice([tier.value for tier in JudgeTier]), default="HEAVY", show_default=True
)
@click.option(
    "--review-concurrency",
    type=click.IntRange(min=1, max=MAX_DIRECT_CONCURRENT_REQUESTS),
    default=MAX_DIRECT_CONCURRENT_REQUESTS,
    show_default=True,
)
@click.option(
    "--mode", type=click.Choice([mode.value for mode in SourceProcessingMode]), help="Required without --corpus."
)
@click.option("--corpus", help="Run embedding or selection from a completed corpus.json without rerunning curation.")
@click.option("--embed", type=click.Choice(EMBEDDING_STAGES), help="Run this embedding stage after curation.")
@click.option("--selection", help="Selection recipe JSON: append task-selection after FULL or an admitted --corpus.")
@click.option("--eval-lite", help="EvalLite recipe JSON: select from a completed converted --corpus.")
@click.option("--representation", type=click.Choice(["direct", "rewrite"]), default="direct", show_default=True)
@click.option("--embedding-sample-size", type=click.IntRange(min=1), help="Seeded embedding sample per source.")
@click.option("--catalog-root", help="Immutable directory containing curriculum.json; defaults to TASK_CURRICULUM.")
@click.option(
    "--max-workers",
    type=click.IntRange(min=1),
    help=f"Default: {LOCAL_MAX_WORKERS} locally, {IRIS_MAX_WORKERS} on Iris.",
)
@click.option("--worker-cpu", type=click.FloatRange(min=0, min_open=True), help="CPU cores per Zephyr worker.")
@click.option("--worker-memory", help="RAM per Zephyr worker; defaults to 8g for embeddings.")
@click.option("--coordinator-memory", help=f"Iris coordinator RAM; default {IRIS_COORDINATOR_MEMORY}.")
@click.option(
    "--normalized-shards",
    type=click.IntRange(min=1),
    help=f"Default: {LOCAL_NORMALIZED_SHARDS} locally, {IRIS_NORMALIZED_SHARDS} on Iris.",
)
@click.option("--concurrent-sources", type=click.IntRange(min=1), default=10, show_default=True)
@click.option("--worker-image", help="Zephyr worker image override; defaults to the cluster's task image.")
@click.option(
    "--container-profile",
    default=None,
    help="Iris worker profile; defaults to CONTAINER_PROFILE_PRIVILEGED for in-pod sandbox graders.",
)
@click.option(
    "--image-backend",
    type=click.Choice([Backend.IRIS.value, Backend.DAYTONA.value]),
    help="Image controls: gvisor via Iris or daytona. Omit for local and simulator controls only.",
)
@click.option(
    "--controller-url",
    help="Controller for --image-backend gvisor; defaults to the current Iris job's controller.",
)
@click.option(
    "--simulator-catalog",
    help="Portable software catalog URL or path; use an immutable snapshot for cached campaign results.",
)
@click.option("--seed", type=int, default=0)
@click.option(
    "--quality-sample-size",
    type=click.IntRange(min=1, max=MAX_SOURCE_QUALITY_SAMPLE_SIZE),
    default=SOURCE_QUALITY_SAMPLE_SIZE,
    show_default=True,
)
@click.option("--verification-sample-size", type=click.IntRange(min=1), default=20)
@click.option("--oracle-filter-receipt", type=str)
@click.option("--decontamination-receipt", type=str)
@click.option(
    "--curation-attempt",
    type=click.IntRange(min=0),
    default=0,
    help="New curation key for retrying incomplete controls; successful review requests remain cached.",
)
@click.option("--assess/--skip-assessment", default=None, help="Automatic for FULL; opt in for SAMPLE. QUICK skips it.")
@click.option(
    "--assessment-sample-size", type=click.IntRange(min=1), default=AssessmentSampling.admitted, show_default=True
)
@click.option(
    "--excluded-sample-size", type=click.IntRange(min=0), default=AssessmentSampling.excluded, show_default=True
)
@click.option(
    "--assessment-rubric", type=click.Path(exists=True, dir_okay=False, path_type=Path), help="Extra rubric criteria."
)
@click.option("--report-path", help="SAMPLE/FULL report; defaults under --cache-dir. QUICK writes under --output-root.")
@click.option(
    "--publish-catalog",
    "publication_catalog",
    help="Shared catalog for remote FULL campaigns; otherwise publish beside the report.",
)
@click.option("--source", "sources", multiple=True, help="Catalog source name to execute; repeat to select multiple.")
@click.option(
    "--input-root",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Local runs: staged primary inputs instead of downloading the pinned source.",
)
@click.option(
    "--input-file",
    "local_files",
    type=(str, click.Path(exists=True, dir_okay=False, path_type=Path)),
    multiple=True,
    help="Local runs: primary file under its declared logical filename; repeat as needed.",
)
@click.option(
    "--input",
    "auxiliary",
    type=(str, click.Path(exists=True, file_okay=False)),
    multiple=True,
    help="Local runs: override a named auxiliary input with a local directory.",
)
@click.option(
    "--output-root",
    help="Required for QUICK outputs; a local directory or region-local storage URL.",
)
@click.option(
    "--cache-dir",
    type=click.Path(file_okay=False, path_type=Path),
    help="Local artifact cache. Enables local SAMPLE/FULL execution; QUICK defaults to ~/.cache/marin.",
)
@click.option(
    "--artifact-root",
    default=CANONICAL_ARTIFACT_ROOT,
    show_default=True,
    help="Remote artifact root; overrides MARIN_PREFIX. Local --cache-dir takes precedence.",
)
@click.option(
    "--license-receipts",
    type=click.Path(exists=True, path_type=Path),
    help="Reviewed exact-pin license receipts: a shard directory, a staged receipts file, or the reference index.",
)
@click.option("--run", "do_run", is_flag=True)
def main(
    license_receipts: Path | None,
    model: str,
    model_revision: str | None,
    base_url: str | None,
    relay_job: str,
    review_cache: str | None,
    reviewer_tier: str,
    review_concurrency: int,
    mode: str | None,
    corpus: str | None,
    embed: str | None,
    selection: str | None,
    eval_lite: str | None,
    representation: str,
    embedding_sample_size: int | None,
    catalog_root: str | None,
    max_workers: int | None,
    worker_cpu: float | None,
    worker_memory: str | None,
    coordinator_memory: str | None,
    normalized_shards: int | None,
    concurrent_sources: int,
    worker_image: str | None,
    container_profile: str | None,
    image_backend: str | None,
    controller_url: str | None,
    simulator_catalog: str | None,
    seed: int,
    quality_sample_size: int,
    verification_sample_size: int,
    oracle_filter_receipt: str | None,
    decontamination_receipt: str | None,
    curation_attempt: int,
    assess: bool | None,
    assessment_sample_size: int,
    excluded_sample_size: int,
    assessment_rubric: Path | None,
    report_path: str | None,
    publication_catalog: str | None,
    sources: tuple[str, ...],
    input_root: Path | None,
    local_files: tuple[tuple[str, Path], ...],
    auxiliary: tuple[tuple[str, str], ...],
    output_root: str | None,
    cache_dir: Path | None,
    artifact_root: str,
    do_run: bool,
) -> None:
    if corpus is not None and (mode is not None or sources or output_root is not None):
        raise click.UsageError(
            "--corpus selects its own sources and population; omit --mode, --source and --output-root"
        )
    if mode is None and corpus is None:
        raise click.UsageError("Supply --mode or --corpus")
    if corpus is not None and embed is None and selection is None and eval_lite is None:
        raise click.UsageError("--corpus requires --embed, --selection or --eval-lite")
    if eval_lite is not None and (corpus is None or selection is not None or embed is not None):
        raise click.UsageError("--eval-lite requires --corpus and cannot combine with --selection or --embed")
    if corpus is not None and (input_root is not None or local_files or auxiliary):
        raise click.UsageError("--corpus uses completed conversions; omit local input overrides")
    configure_coreweave_s3()
    click.get_current_context().with_resource(artifact_prefix(artifact_root))
    processing_mode = SourceProcessingMode(mode) if mode else SourceProcessingMode.QUICK
    if selection is not None and corpus is None and processing_mode != SourceProcessingMode.FULL:
        raise click.UsageError("--selection requires --mode full or an admitted --corpus")
    selection_recipe = (
        SelectionRecipe.model_validate_json(StoragePath(selection).read_text()) if selection is not None else None
    )
    selected = _selected_sources(sources, processing_mode) if corpus is None else {}
    if license_receipts is not None:
        receipts = read_license_receipts(license_receipts)
        selected = {
            name: bind_license_receipt(source, receipts.get(source.info.id)) for name, source in selected.items()
        }
    selected = {name: licensed_source(source) for name, source in selected.items()}
    if decontamination_receipt is not None:
        decontamination = LexicalContaminationEvidence.model_validate_json(
            StoragePath(decontamination_receipt).read_text()
        )
        selected = {
            name: replace(source, info=replace(source.info, lexical_contamination=decontamination))
            for name, source in selected.items()
        }
    if processing_mode != SourceProcessingMode.QUICK and any(
        source.intended_use is SourceUse.EVAL for source in selected.values()
    ):
        raise click.UsageError("Evaluation sources use --mode quick to publish their full benchmark population")
    runtime = CampaignRuntime()
    assess = assess if assess is not None else processing_mode == SourceProcessingMode.FULL
    if publication_catalog is not None and (
        processing_mode != SourceProcessingMode.FULL or cache_dir is not None or not assess
    ):
        raise click.UsageError("--publish-catalog requires FULL with assessment and without --cache-dir")
    if curation_attempt and processing_mode == SourceProcessingMode.QUICK:
        raise click.UsageError("--curation-attempt requires a SAMPLE/FULL curation run")
    if cache_dir is not None:
        cache_dir = cache_dir.expanduser().resolve()
    if output_root is not None and not StoragePath(output_root).is_remote and cache_dir is None:
        cache_dir = Path.home() / ".cache/marin"
    if cache_dir is None and (input_root is not None or local_files or auxiliary):
        raise click.UsageError("Local input options require local execution")
    if review_cache is None:
        review_cache = (
            str(cache_dir / "review-cache") if cache_dir else str(StoragePath(artifact_root) / REVIEW_CACHE_DIRECTORY)
        )
    if corpus is not None and embed is None:
        if eval_lite is not None:
            panel = EvalLiteRecipe.model_validate_json(StoragePath(eval_lite).read_text())
            inputs = _corpus_inputs(_corpus_sources(corpus), "converted", panel.name, panel.version)
            step = eval_lite_step(inputs, panel)
        else:
            assert selection_recipe is not None
            inputs = _corpus_inputs(_corpus_sources(corpus), "admitted", selection_recipe.name, selection_recipe.version)
            step = task_selection_step(inputs, selection_recipe)
        _selection_pass(step, cache_dir=cache_dir, do_run=do_run)
        return
    if embed is not None and representation == "rewrite" and model_revision is None:
        raise click.UsageError("Rewrites require --description-model-revision")
    description_model = (
        DescriptionModel(model, model_revision) if representation == "rewrite" and model_revision else None
    )
    worker_resources = ResourceConfig(
        cpu=worker_cpu if worker_cpu is not None else (4 if embed else (1 if cache_dir else 2)),
        ram=worker_memory or ("8g" if embed or cache_dir is None else LOCAL_MEMORY),
        image=worker_image,
        container_profile=(
            (
                container_profile
                or (
                    WORKER_CONTAINER_PROFILE
                    if processing_mode != SourceProcessingMode.QUICK and corpus is None
                    else None
                )
            )
            if cache_dir is None
            else None
        ),
    )
    max_workers = max_workers if max_workers is not None else (LOCAL_MAX_WORKERS if cache_dir else IRIS_MAX_WORKERS)
    pool = CampaignPool(
        max_workers,
        concurrent_sources,
        worker_resources=worker_resources,
        # Iris authorizes an elevated worker profile only when the launching parent
        # task carries the same profile; the coordinator job is that parent, so it
        # must request the profile the workers will run under.
        coordinator_resources=ResourceConfig(
            cpu=1,
            ram=coordinator_memory or (LOCAL_MEMORY if cache_dir else IRIS_COORDINATOR_MEMORY),
            preemptible=False,
            container_profile=worker_resources.container_profile,
        ),
        chunk_storage_prefix=(
            str(cache_dir / ".zephyr")
            if cache_dir is not None
            else str(StoragePath(marin_prefix()) / ".zephyr/rl-data-campaign")
        ),
    )
    embedding = None
    if embed is not None:
        embedding = partial(
            _embedding_pass,
            catalog_root=catalog_root,
            runtime=runtime,
            model=description_model,
            endpoint=DescriptionEndpoint(base_url, relay_job, review_concurrency),
            cache_root=review_cache,
            cache_dir=cache_dir,
            sample_size=embedding_sample_size,
            seed=seed,
            pool=pool,
            stage=embed,
        )
    declarations = {
        declaration.id: declaration
        for source in {**all_sources(), **selected}.values()
        if (declaration := source.catalog_declaration) is not None
    }
    inventory = list(declarations.values())
    if corpus is not None:
        restored = _corpus_sources(corpus)
        assert embedding is not None
        # Refresh recorded inventory entries by ID while retaining entries no longer in the catalog.
        corpus_inventory = {row.id: row for row in restored.inventory}
        corpus_inventory.update({row.id: row for row in inventory})
        embedding(
            restored.roots,
            inventory=list(corpus_inventory.values()),
            population=restored.population,
            do_run=do_run,
        )
        if selection_recipe is not None:
            _selection_pass(restored, selection_recipe, cache_dir=cache_dir, do_run=do_run)
        return
    if input_root is not None and local_files:
        raise click.UsageError("Choose either --input-root or --input-file")
    inputs = InputOverrides(
        str(input_root.resolve()) if input_root is not None else None,
        {name: file.resolve() for name, file in local_files},
        {name: str(Path(path).resolve()) for name, path in auxiliary},
    )
    if processing_mode == SourceProcessingMode.QUICK:
        if assess:
            raise click.UsageError("Assessment requires SAMPLE or FULL")
        if output_root is None:
            raise click.UsageError("QUICK requires --output-root")
        local = not StoragePath(output_root).is_remote
        if not local and cache_dir is not None:
            raise click.UsageError("Remote QUICK outputs do not accept --cache-dir")
        if local and sources:
            selected = {name: selected[name] for name in dict.fromkeys(sources)}
        options = PipelineOptions(processing_mode, runtime, inputs=inputs)
        if local:
            assert cache_dir is not None
            with artifact_prefix(str(cache_dir)):
                steps = {
                    name: cast(CurationPipeline, source.pipeline)(source, options) for name, source in selected.items()
                }
        else:
            steps = _conversion_steps(selected, options)
        roots = _quick_conversion(
            steps,
            selected,
            options=options,
            output_root=output_root,
            cache_dir=cache_dir,
            pool=pool,
            stage=embed,
            do_run=do_run,
        )
        if roots is None:
            return
        report_path = str(StoragePath(output_root) / "campaign.json")
        if not local or embed is not None:
            _write_corpus(roots, inventory, report_path, "converted")
        if embedding is not None:
            embedding(roots, inventory=inventory, population="converted", do_run=True)
        return
    if output_root is not None:
        raise click.UsageError("--output-root requires --mode quick; use --report-path for SAMPLE/FULL")
    if cache_dir is None and (input_root is not None or local_files or auxiliary):
        raise click.UsageError("Local input options require --cache-dir for SAMPLE/FULL")
    if cache_dir is not None and (
        worker_image is not None or container_profile is not None or coordinator_memory is not None
    ):
        raise click.UsageError(
            "Local execution does not accept --worker-image, --container-profile or --coordinator-memory"
        )
    if report_path is None and cache_dir is None:
        raise click.UsageError("SAMPLE/FULL requires --report-path")
    reviewer_spec = JUDGE_TIERS[JudgeTier(reviewer_tier)].qa_reviewer
    if reviewer_spec is None:
        raise click.UsageError(f"No QA ReviewerSpec is pinned for tier {reviewer_tier}")
    review = ReviewConfig(reviewer_spec, mode=ReviewMode.CHAT)
    recipe_settings = RecipeSettings(
        review=review,
        review_cache=review_cache,
        api_key=os.environ.get(GLM_BULK_TOKEN_ENV),
        review_concurrency=review_concurrency,
        normalized_shards=(
            normalized_shards
            if normalized_shards is not None
            else (LOCAL_NORMALIZED_SHARDS if cache_dir else IRIS_NORMALIZED_SHARDS)
        ),
        machines=CampaignMachines(
            image_factory=_image_factory(Backend(image_backend) if image_backend is not None else None, controller_url),
            simulator_catalog=simulator_catalog,
        ),
        seed=seed,
        quality_sample_size=quality_sample_size,
        verification_sample_size=verification_sample_size,
        oracle_filter_receipt=oracle_filter_receipt,
        decontamination_receipt=decontamination_receipt,
        curation_attempt=curation_attempt,
        execution=AuditExecution(max_workers=max_workers, worker_resources=worker_resources),
    )
    options = PipelineOptions(processing_mode, runtime, inputs=inputs, recipe_settings=recipe_settings)
    assessment = None
    if assess:
        if recipe_settings.review_cache is None:
            raise click.UsageError(
                "Assessment requires a ReviewerSpec and a review cache; use --skip-assessment to skip"
            )
        rubric = ASSESSMENT_RUBRIC
        if assessment_rubric is not None:
            rubric += "\nAdditional criteria:\n" + assessment_rubric.read_text()
        assessment = AssessmentSettings(
            AssessmentSampling(assessment_sample_size, excluded_sample_size, seed),
            review.spec,
            rubric,
        )
    needs_review = assess or any(
        isinstance(source.config, CurationRecipe) and source.config.rubric is not None for source in selected.values()
    )
    if do_run and needs_review and recipe_settings.api_key is None:
        raise click.UsageError("QA review requires an API key")
    if do_run and needs_review and recipe_settings.review_cache is None:
        raise click.UsageError("QA review requires --review-cache")
    with ExitStack() as scope:
        if cache_dir is not None:
            scope.enter_context(artifact_prefix(str(cache_dir)))
            if report_path is None:
                report_path = str(cache_dir / "campaigns/campaign.json")
        assert report_path is not None
        publication_root = publication_catalog or str(StoragePath(report_path).parent / CATALOG_DIRECTORY)
        steps = [cast(CurationPipeline, source.pipeline)(source, options) for source in selected.values()]
        curation_steps = steps
        selection_step = (
            task_selection_step(
                {source.info.id: step for source, step in zip(selected.values(), curation_steps, strict=True)},
                selection_recipe,
            )
            if selection_recipe is not None
            else None
        )
        assessments = {}
        if assessment is not None:
            stages = [
                assessment_pipeline(
                    step,
                    source=source.name,
                    settings=assessment,
                    runtime=runtime,
                    recipe_settings=recipe_settings,
                )
                for step, source in zip(steps, selected.values(), strict=True)
            ]
            steps = [stage.judgments for stage in stages]
            assessments = {stage.judgments.name: assessment_paths(stage) for stage in stages}
        if not do_run:
            plan = campaign_plan(steps, pool)
            plan["cache_dir"] = str(cache_dir) if cache_dir else None
            plan["report_path"] = report_path
            plan["review_cache"] = review_cache
            plan["publication_catalog"] = publication_root
            plan["quality_policy"] = {"sample_size": quality_sample_size, "seed": seed}
            plan["embedding_stage"] = embed
            plan[TASK_SELECTION_KEY] = _selection_plan(selection_step) if selection_step is not None else None
            click.echo(json.dumps(plan, indent=2))
            return
        if cache_dir is not None:
            client = LocalClient()
            scope.callback(client.shutdown)
            scope.enter_context(set_current_client(client))
        if assessment is not None:
            assert recipe_settings.review_cache is not None
            compact_query_cache(recipe_settings.review_cache)
        try:
            run_campaign(
                steps,
                runtime=runtime,
                pool=pool,
                report_path=report_path,
                catalog_root=publication_root,
                mode=processing_mode,
                source_ids={step.name: source.info.id for step, source in zip(steps, selected.values(), strict=True)},
                assessments=assessments,
            )
        except CampaignFailed:
            _publish_campaign(report_path, selected, publication_root)
            raise
        else:
            _publish_campaign(report_path, selected, publication_root)
        if selection_step is not None or embedding is not None:
            roots = {
                source.info.id: str(
                    StoragePath(step.artifact_type.raw_load(step.path()).result.evidence["manifest"]).parent
                )
                for source, step in zip(selected.values(), curation_steps, strict=True)
            }
            _write_corpus(roots, inventory, report_path, "admitted")
        if selection_step is not None:
            result = run(selection_step, max_concurrent=1)[0]
            click.echo(json.dumps({TASK_SELECTION_KEY: result.path}, indent=2))
        if embedding is not None:
            embedding(roots, inventory=inventory, population="admitted", do_run=True)


if __name__ == "__main__":
    main()
