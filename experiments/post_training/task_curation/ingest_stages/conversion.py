# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind sealed upstream files to maintained TaskSpec conversion and its drop evidence."""

import importlib
import io
import json
from collections.abc import Mapping
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import uuid4

import pyarrow.parquet as pq
from iris.cluster.client.job_info import get_job_info
from marin.execution.artifact import RECORD_FILENAME
from marin.execution.lazy import run as run_artifacts
from pydantic import BaseModel, ConfigDict, Field
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.secrets import require_secret
from taskcompendium.evaluation.corpus import file_sha256
from taskcompendium.models import CommandSemantics, EnvironmentRequirements
from taskcompendium.pipeline.inputs import SourceFileOverride, SourceFiles
from taskcompendium.pipeline.models import SourceRecipe
from taskcompendium.pipeline.source_processing import ConversionResult, SourceProcessingMode, run_source_pipeline
from taskcompendium.runtime.local import ENVIRONMENT_MANIFEST, FILES_ARCHIVE, LOCK_FILE, RUNTIME_PACKAGES
from taskforge.sandbox.image_builder import REGISTRY_CREDENTIAL_ENV, RegistryCredential
from zephyr.context import ZephyrContext

from experiments.post_training.task_curation.atlas_deployment import region_deployment
from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.environment import Environment, Placement, placement
from experiments.post_training.task_curation.images.build import environment_artifact, write_context
from experiments.post_training.task_curation.ingest_stages.converter_binding import RowConverterBinding, load_converter
from experiments.post_training.task_curation.ingest_stages.eligibility import require_starting_state
from experiments.post_training.task_curation.ingest_stages.environment_build import (
    ROLLOUT_REPOSITORY,
    publish_with_builder,
)
from experiments.post_training.task_curation.ingest_stages.graph import StageJob, parent_receipt
from experiments.post_training.task_curation.ingest_stages.improve_diff import (
    RowChange,
    assert_allowed_fields,
    partition,
    release_rows,
    ruled_survivors,
    served_rows,
)
from experiments.post_training.task_curation.ingest_stages.ingest_config import (
    ImprovementChange,
    IngestMode,
    IngestStage,
)
from experiments.post_training.task_curation.ingest_stages.placement import regional_worker
from experiments.post_training.task_curation.ingest_stages.receipts import SHA256, verify_evidence
from experiments.post_training.task_curation.ingest_stages.ruled_exclusions import load_ruled_exclusions
from experiments.post_training.task_curation.ingest_stages.upstream import StagedUpstream, UpstreamInventory
from experiments.post_training.task_curation.local import artifact_prefix, local_client
from experiments.post_training.task_curation.pipeline import environment_requirements
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref


class ConvertedPopulation(BaseModel):
    """Only completed, SHA-bound QUICK outputs can enter the population writer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_sha256: str = Field(pattern=SHA256)
    manifest: ArtifactRef
    normalized: dict[str, ArtifactRef] = Field(min_length=1)
    drops: dict[str, ArtifactRef]
    grader: dict[str, ArtifactRef]

    def artifacts(self) -> dict[str, ArtifactRef]:
        return {"manifest": self.manifest, **self.normalized, **self.drops, **self.grader}


def staged_conversion_inputs(job: StageJob) -> dict[str, SourceFileOverride]:
    """Use precisely the dependency's sealed file map, without staging-directory globbing."""
    parent = parent_receipt(
        job.execution, IngestStage.STAGE_UPSTREAM, job.inputs.dependencies[IngestStage.STAGE_UPSTREAM]
    )
    reference = job.inputs.artifacts["stage-upstream/staged"]
    if parent.outputs["staged"] != reference:
        raise ValueError("conversion input differs from the staged upstream dependency")
    staged = StagedUpstream.model_validate(read_ref(reference))
    inventory = UpstreamInventory.model_validate(read_ref(staged.inventory))
    if (
        inventory.input_sha256 != parent.inputs.digest()
        or inventory.source_id != job.execution.policy.source_id
        or inventory.upstream != job.execution.policy.upstream
        or set(staged.files) != {file.path for file in inventory.files}
        or any(parent.outputs[f"raw/{name}"] != ref for name, ref in staged.files.items())
    ):
        raise ValueError("staged file map differs from its source pin or receipt")
    return {name: SourceFileOverride(path=ref.uri, sha256=ref.sha256) for name, ref in staged.files.items()}


def flat_builder_context(environment: Environment, directory: Path) -> None:
    """The environment's build context with the named runtime packages materialized into it.

    ``dockerfile()`` copies each runtime package from a named build context; the Iris image
    builder carries one flat context of bytes and modes, so the packages' files land in the
    context and the named copies become plain ones.
    """
    write_context(environment, directory)
    for package in RUNTIME_PACKAGES:
        package_directory = directory / package.name
        package_directory.mkdir()
        for path in sorted(package.rglob("*")):
            if path.is_file():
                target = package_directory / path.relative_to(package)
                target.parent.mkdir(parents=True, exist_ok=True)
                copyfile(path, target)
    dockerfile = directory / "Dockerfile"
    lines = []
    for line in dockerfile.read_text().splitlines():
        for package in RUNTIME_PACKAGES:
            named = f"COPY --from={package.name} . /opt/task-curation/runtime/{package.name}"
            if named in line:
                line = line.replace(named, f"COPY {package.name}/ /opt/task-curation/runtime/{package.name}")
        lines.append(line)
    dockerfile.write_text("\n".join(lines) + "\n")


def built_image_grader(
    environment: Environment, *, controller_url: str, credential: "RegistryCredential"
) -> EnvironmentRequirements:
    """Build a dockerfile grader environment through the maintained Iris image builder.

    The environment-artifact route builds with a local docker CLI, which an Iris worker
    does not have; the builder route publishes the flat context through the maintained
    Iris image builder in-region, and the pushed digest-pinned reference is the grader
    environment.
    """
    with TemporaryDirectory(prefix="grader-image-build-") as directory:
        context = Path(directory)
        flat_builder_context(environment, context)
        reference = publish_with_builder(
            context, ROLLOUT_REPOSITORY, controller_url=controller_url, credential=credential
        )
    return EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, docker_image=reference)


def resolved_grader(
    job: StageJob, binding: RowConverterBinding
) -> tuple[EnvironmentRequirements | None, dict[str, ArtifactRef]]:
    """Build or reuse the maintained content-addressed grader environment in-region."""
    environment = binding.grader
    if environment is None:
        return None, {}
    if environment.image is not None:
        return environment_requirements(environment), {}
    if placement(environment) == Placement.BUILT_IMAGE:
        job_info = get_job_info()
        if job_info is None or job_info.controller_address is None:
            raise ValueError(
                "A dockerfile grader environment builds through the Iris image builder; the stage runs outside Iris"
            )
        credential = RegistryCredential.from_json(require_secret(REGISTRY_CREDENTIAL_ENV))
        return (
            built_image_grader(environment, controller_url=job_info.controller_address, credential=credential),
            {},
        )
    prefix = region_deployment(job.execution.policy.cluster).region_prefix
    with artifact_prefix(prefix):
        built = run_artifacts(environment_artifact(environment), max_concurrent=1)[0]
    references = {}
    names = [LOCK_FILE]
    if environment.files:
        names.append(FILES_ARCHIVE)
    if environment.files or environment.env:
        names.append(ENVIRONMENT_MANIFEST)
    for name in names:
        path = StoragePath(built.path) / name
        references[f"grader/{name}"] = ArtifactRef(uri=str(path), sha256=file_sha256(path))
    record = StoragePath(built.path) / RECORD_FILENAME
    references["grader/record"] = ArtifactRef(uri=str(record), sha256=file_sha256(record))
    return environment_requirements(environment, built), references


def converted_outputs(
    job: StageJob, result: ConversionResult, grader: dict[str, ArtifactRef], binding: RowConverterBinding
) -> ConvertedPopulation:
    manifest = StoragePath(result.manifest_path)
    normalized = {
        f"normalized/{path.name}": ArtifactRef(uri=str(path), sha256=file_sha256(path))
        for path in sorted((StoragePath(result.normalized_path) / "*.parquet").glob(), key=str)
    }
    drops = {
        f"drops/{path.name}": ArtifactRef(uri=str(path), sha256=file_sha256(path))
        for path in sorted(StoragePath(result.within_source_dedup["drop_manifest_uri"]).glob(), key=str)
    }
    if result.converted_rows == 0:
        raise ValueError("conversion contains no tasks")
    if job.execution.policy.mode is IngestMode.REPAIR and binding.expected_rejections is not None:
        # A population-deriving repair declares its family's reviewed rejection census;
        # the conversion must reproduce it exactly — a missing key, a novel key or a
        # different count means the repair no longer re-derives the measured population.
        declared = dict(binding.expected_rejections)
        if result.rejections != declared:
            raise ValueError(
                f"repair conversion rejections differ from the declared reviewed census: got {result.rejections}, "
                f"declared {declared}"
            )
    elif any(not reason.startswith("source_defect:") for reason in result.rejections):
        raise ValueError("conversion contains unresolved unsupported/converter failures")
    return ConvertedPopulation(
        input_sha256=job.inputs.digest(),
        manifest=ArtifactRef(uri=str(manifest), sha256=file_sha256(manifest)),
        normalized=normalized,
        drops=drops,
        grader=grader,
    )


def improve_conversion_diff(job: StageJob, converted: ConvertedPopulation) -> dict[str, ArtifactRef]:
    """The improve CONVERT branch: partition the pins' rows; fail closed.

    The served release is staged as ``initial_artifacts['served-release']`` (a normalized
    population shard bound by URI + sha256); the candidate pin's bytes are the staged
    release documents themselves (DESIGN section 2.1 step 1). Rows key by the stable
    TaskSpec identity both pins carry — never the positional parquet locator, which shifts
    at any dropped row. The ruled document's positional locators translate through the
    served side. Every improved row must be claimed by exactly one of the converter's
    ``IMPROVE_ROW_CLAIMS`` change classes and stay inside that class's allowed changed
    fields, claimed rows must actually change, every ruled row must drop, and the
    conversion must have reproduced every candidate row.
    """
    policy = job.execution.policy
    if policy.mode is not IngestMode.IMPROVE or policy.improvement is None:
        raise ValueError("the improve diff requires an improve policy with a typed improvement block")
    served_ref = job.execution.initial_artifacts.get("served-release")
    if served_ref is None:
        raise ValueError(
            "the improve execution requires the served release staged as initial_artifacts['served-release']"
        )
    verify_evidence([served_ref])
    served = served_rows(served_ref)
    staged_ref = job.inputs.artifacts.get("stage-upstream/staged")
    if staged_ref is None:
        raise ValueError("the improve diff requires the staged candidate release (stage-upstream/staged)")
    staged = StagedUpstream.model_validate(read_ref(staged_ref))
    release_ref = staged.files.get(policy.upstream.path)
    if release_ref is None:
        raise ValueError(f"the improve diff requires the staged candidate release file {policy.upstream.path}")
    verify_evidence([release_ref])
    candidate = release_rows(release_ref.uri)
    ruled_locators = {entry.task_id for entry in load_ruled_exclusions(policy.source_id)}
    # A ruled locator the served release lacks is inert at this pin (the row was already
    # dropped or never existed here); any real drop it meant to cover still refuses
    # through the partition's unruled-drop check. A drop-class execution with nothing to
    # drop at this pin is vacuous and refuses.
    ruled = {served.locator_identities[locator] for locator in ruled_locators if locator in served.locator_identities}
    if ImprovementChange.RULED_ROW_EXCLUSION in policy.improvement.changes and not ruled:
        raise ValueError(
            "RULED_EXCLUSION_MISMATCH: the ruled document names no row the served release carries; "
            "the ruling does not apply at this pin"
        )
    manifest = partition(served.by_identity, candidate, ruled)
    # The conversion must reproduce every candidate row: the conversion manifest's
    # post-dedupulation converted count binds the candidate release's row count (the
    # converted shards carry the pipeline's own task_json/source_row columns, not the
    # diff's identity keys, so the count parity is the conversion-side check).
    converted_count = read_ref(converted.manifest)["converted_rows"]
    if converted_count != manifest.candidate_count:
        raise ValueError(
            f"CONSERVATION_VIOLATION: the conversion produced {converted_count} rows, not the "
            f"candidate release's {manifest.candidate_count}"
        )
    survivors = ruled_survivors(manifest, ruled)
    if survivors:
        raise ValueError(f"CONSERVATION_VIOLATION: ruled rows survive in the candidate: {survivors}")
    if policy.improvement.changes == (ImprovementChange.BINDING_RECONCILIATION,):
        # The reconciliation class changes zero TaskSpec bytes (DESIGN section 2.5): any
        # measured byte difference leaves the class — the gap re-routes to the class
        # matching the measured change, or to exclusion. No converter claims apply.
        if manifest.improved_count or manifest.dropped_count:
            raise ValueError(
                f"CHANGE_CLASS_REFUSED: binding-reconciliation changes no TaskSpec bytes, but the "
                f"measured partition shows {manifest.improved_count} improved and "
                f"{manifest.dropped_count} dropped rows — the gap re-routes to the class matching "
                "the measured change, or to exclusion"
            )
        reference = seal_manifest(manifest.model_dump(mode="json"), prefix_join(job.output_root, "improve-diff.json"))
        return {"improve-diff": reference}
    module = importlib.import_module(policy.converter_module)
    claims = getattr(module, "IMPROVE_ROW_CLAIMS", None)
    if not isinstance(claims, Mapping):
        raise ValueError("the improve converter must claim its rows: IMPROVE_ROW_CLAIMS is missing")
    claimed: dict[str, ImprovementChange] = {}
    for change_value, locators in claims.items():
        change = ImprovementChange(change_value)
        for locator in locators:
            previous = claimed.setdefault(locator, change)
            if previous is not change:
                raise ValueError(f"DISJOINT_CLAIMS_REFUSED: {locator} is claimed by two change classes")
    improved_locators = {row.row_locator for row in manifest.rows if row.change is RowChange.IMPROVED}
    for row in manifest.rows:
        if row.change is not RowChange.IMPROVED:
            continue
        change = claimed.get(row.row_locator)
        if change is None:
            raise ValueError(
                f"CHANGE_CLASS_REFUSED: improved row {row.row_locator} is not claimed by the improve converter"
            )
        assert_allowed_fields(change, row.changed_paths)
    unclaimed = sorted(locator for locator in claimed if locator not in improved_locators)
    if unclaimed:
        raise ValueError(f"CONSERVATION_VIOLATION: the improve converter claims rows that did not change: {unclaimed}")
    reference = seal_manifest(manifest.model_dump(mode="json"), prefix_join(job.output_root, "improve-diff.json"))
    return {"improve-diff": reference}


# Prefix form: the templates carry ${VAR} or ${VAR:-default}, so the marker
# is the "${" + name prefix and the declared variable is marker[2:].
JUDGE_SUBSTITUTION_MARKERS = ("${OPENAI_API_KEY", "${OPENAI_BASE_URL", "${JUDGE_MODEL", "${REWARDKIT_JUDGE")


def _staged_task_specs(override: SourceFileOverride):
    """The staged file's serialized TaskSpecs, by the staged file's format."""
    name = override.path.rsplit("/", 1)[-1].lower()
    if name.endswith(".parquet"):
        payload = StoragePath(override.path).read_bytes()
        try:
            table = pq.read_table(io.BytesIO(payload), columns=["task_spec"])
        except Exception:
            return
        for row in table.column("task_spec").to_pylist():
            if row:
                yield row
    elif name.endswith(".jsonl"):
        for line in StoragePath(override.path).read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            spec = row.get("task_spec")
            if isinstance(spec, str):
                yield spec


def judge_substitution_marker(job: StageJob) -> dict[str, ArtifactRef]:
    """The declared OpenAI judge env templates in the staged tasks, when present.

    The source-judge-substitution ruling routes a task-declared OpenAI-compatible
    judge to the served Together route at the grading environment; the marker
    records which declared variables the staged tasks template, so the published
    declaration records the protocol difference.
    """
    detected: list[str] = []
    for override in staged_conversion_inputs(job).values():
        for spec in _staged_task_specs(override):
            for marker in JUDGE_SUBSTITUTION_MARKERS:
                if marker in spec and marker[2:] not in detected:
                    detected.append(marker[2:])
    if not detected:
        return {}
    reference = seal_manifest(
        {"source_id": job.execution.policy.source_id, "declared_env_vars": detected},
        prefix_join(job.output_root, "judge-substitution.json"),
    )
    return {"judge-substitution": reference}


def convert_stage(job: StageJob) -> dict[str, ArtifactRef]:
    """Convert staged bytes through QUICK; unsealed attempts cannot mix partial shards."""
    regional_worker(job.execution.policy.cluster, job.execution.artifact_root, job.output_root)
    if job.execution.policy.mode is not IngestMode.INGEST:
        require_starting_state(job.execution.policy, read_ref(job.inputs.artifacts["starting-declarations"]))
    output = prefix_join(job.output_root, "converted.json")
    target = StoragePath(output)
    if target.exists():
        converted = ConvertedPopulation.model_validate_json(target.read_bytes())
        if converted.input_sha256 != job.inputs.digest():
            raise ValueError("cached conversion belongs to another ingest execution")
        verify_evidence(list(converted.artifacts().values()))
    else:
        policy = job.execution.policy
        inputs = staged_conversion_inputs(job)
        binding = load_converter(policy.converter_module)
        grader, references = resolved_grader(job, binding)
        recipe = SourceRecipe(
            name=policy.source_id,
            version=job.execution.source_revision,
            source=SourceFiles(
                policy.upstream.repository,
                policy.upstream.revision,
                tuple(sorted(inputs)),
                binding.source_format,
                select=binding.select,
            ),
            convert=binding.convert,
            rubric=None,
            controls=None,
            # QUICK uses this scalar only as metadata; the stage receipt binds all policy uses.
            intended_use=policy.intended_use[0],
            grader_environment=grader,
        )
        attempt = prefix_join(job.output_root, f"attempts/{uuid4().hex}")
        with local_client() as client:
            with ZephyrContext(
                client=client, max_workers=1, chunk_storage_prefix=prefix_join(attempt, "chunks")
            ) as context:
                result = run_source_pipeline(
                    recipe,
                    context,
                    attempt,
                    attempt,
                    mode=SourceProcessingMode.QUICK,
                    canonical_source=policy.source_id,
                    declared_task_format=binding.task_format,
                    source_overrides=inputs,
                )
        if not isinstance(result, ConversionResult):
            raise ValueError("QUICK did not return completed conversion evidence")
        converted = converted_outputs(job, result, references, binding)
    reference = seal_manifest(converted.model_dump(mode="json"), output)
    outputs = {"converted": reference, **converted.artifacts()}
    outputs.update(judge_substitution_marker(job))
    if job.execution.policy.mode is IngestMode.IMPROVE:
        outputs.update(improve_conversion_diff(job, converted))
    return outputs
