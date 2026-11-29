# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Seal small reviewed code/context artifacts without creating any Iris job."""

import subprocess
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from finestore.atlas.types import CodeIdentity, Record
from iris.client import IrisClient
from iris.cluster.client.bundle import collect_workspace_files, create_workspace_zip
from rigging.filesystem.conditional_object import VersionedBytes, conditional_object
from rigging.telemetry.serialization import json_bytes
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.atlas_recovery.context_equivalence import prove_runtime_equivalence
from experiments.post_training.task_curation.atlas_recovery.desktop import (
    capture_recovery_history,
    completed_build_metering,
    controller,
    prior_build_window,
)
from experiments.post_training.task_curation.atlas_recovery.manifest import (
    ABSOLUTE_TIMEOUT,
    CLUSTER,
    CPU_BUDGET_MILLISECONDS,
    REGION,
    GateManifest,
    RuntimeBuildBinding,
    Workspace,
    build_and_recovery_cpu_milliseconds,
)
from experiments.post_training.task_curation.atlas_recovery.runtime_allocation import read_runtime_allocation
from experiments.post_training.task_curation.atlas_recovery.runtime_contract import ImageBuildSpec, RuntimePublished
from experiments.post_training.task_curation.atlas_recovery.runtime_image import write_context
from experiments.post_training.task_curation.atlas_recovery.sealed_objects import ROOT, read_versioned
from experiments.post_training.task_curation.release_stages.guard import (
    atlas_landed_tip,
    sha_in_landing_log,
    sha_is_ancestor,
)

BUILD_IMAGE = "ghcr.io/marin-community/iris-task@sha256:c646ef8b571571edfc96c75fd9c8cc712ad286b61b33781070bdc29ab9f9a6ab"


class BuildPlan(Record):
    code: CodeIdentity
    workspace: Workspace
    spec: RuntimeBuildBinding
    receipt_uri: str
    deadline: datetime


def reviewed_code(repository: Path) -> CodeIdentity:
    """Bind the code identity to the exact maintained workspace file contents."""
    repository = repository.resolve()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=repository):
        raise ValueError("preparation requires a clean reviewed checkout")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip()
    if not sha_in_landing_log(revision) and not sha_is_ancestor(revision, atlas_landed_tip(repository), repository):
        raise ValueError("recovery code must land through atlas-push before artifact preparation")
    files = collect_workspace_files(repository)
    included = set(files)
    if any(path.resolve() not in included for path in files):
        raise ValueError("workspace links must resolve to included files within the checkout")
    digest = canonical_sha256(
        {path.relative_to(repository).as_posix(): sha256(path.read_bytes()).hexdigest() for path in files}
    )
    return CodeIdentity(revision=revision, tree_sha256=digest, clean=True)


def immutable_upload(uri: str, data: bytes) -> str:
    """Reuse only byte-identical immutable small metadata or code objects."""
    if not uri.startswith(ROOT + "/") or len(data) > 25 * 1024**2:
        raise ValueError("recovery preparation uploads only bounded regional code and metadata")
    obj = conditional_object(uri)
    prior_version = obj.version()
    if prior_version is None:
        return obj.write(data, expected_version=None)
    old = read_versioned(uri, maximum_bytes=len(data), expected_version=prior_version)
    if old.data != data:
        raise ValueError("an immutable preparation object already contains different bytes")
    return old.version


def read_small(ref: RuntimeBuildBinding) -> VersionedBytes:
    value = read_versioned(ref.uri, maximum_bytes=64 * 1024, expected_version=ref.object_version)
    if sha256(value.data).hexdigest() != ref.sha256:
        raise ValueError("sealed preparation metadata is missing or differs")
    return value


def seal_workspace(repository: Path) -> Workspace:
    bundle = create_workspace_zip(repository, max_size_bytes=25 * 1024**2)
    bundle_sha = sha256(bundle).hexdigest()
    bundle_uri = f"{ROOT}/workspace/{bundle_sha}"
    version = immutable_upload(bundle_uri, bundle)
    return Workspace(uri=bundle_uri, object_version=version, sha256=bundle_sha, bytes=len(bundle))


def prepare_build(repository: Path, destination: Path) -> BuildPlan:
    """Prepare the separately approved outer build root; this function never submits."""
    code = reviewed_code(repository)
    prior = prior_build_window()
    completed = completed_build_metering()
    history = capture_recovery_history()
    if build_and_recovery_cpu_milliseconds(prior, completed, history) > CPU_BUDGET_MILLISECONDS:
        raise ValueError("prior native allocation bounds and this build exceed the CPU-hour cap")
    destination.mkdir(parents=True, exist_ok=False)
    workspace = seal_workspace(repository)
    context = write_context(repository, destination / "context", destination / "context.tar.gz")
    archive = (destination / "context.tar.gz").read_bytes()
    archive_uri = f"{ROOT}/runtime-context/{context.archive_sha256}"
    context_version = immutable_upload(archive_uri, archive)
    now = datetime.now(UTC)
    receipt_uri = f"{ROOT}/runtime-build/{code.revision}/{uuid4().hex}/receipt.json"
    spec = ImageBuildSpec(
        contract_version=4,
        code=code,
        context=context,
        context_uri=archive_uri,
        context_version=context_version,
        receipt_uri=receipt_uri,
        repository="marin-community/rollout-images",
        deadline=now + timedelta(seconds=ABSOLUTE_TIMEOUT),
        prior_build=prior,
        completed_build=completed,
        history=history,
    )
    data = json_bytes(spec.model_dump(mode="json"))
    digest = sha256(data).hexdigest()
    uri = f"{ROOT}/runtime-build/spec/{digest}"
    plan = BuildPlan(
        code=code,
        workspace=workspace,
        spec=RuntimeBuildBinding(uri=uri, object_version=immutable_upload(uri, data), sha256=digest),
        receipt_uri=receipt_uri,
        deadline=spec.deadline,
    )
    (destination / "build-plan.json").write_bytes(json_bytes(plan.model_dump(mode="json")))
    return plan


def runtime_receipt_binding(plan: BuildPlan) -> RuntimeBuildBinding:
    value = read_versioned(plan.receipt_uri, maximum_bytes=64 * 1024, expected_version=None)
    return RuntimeBuildBinding(uri=plan.receipt_uri, object_version=value.version, sha256=sha256(value.data).hexdigest())


def prepare_gate(repository: Path, plan: BuildPlan, receipt_ref: RuntimeBuildBinding, destination: Path) -> GateManifest:
    """Seal the exact runtime image after the separately approved build has finished."""
    receipt = RuntimePublished.model_validate_json(read_small(receipt_ref).data)
    spec = ImageBuildSpec.model_validate_json(read_small(plan.spec).data)
    if receipt.code != plan.code or receipt.context.code_revision != plan.code.revision:
        raise ValueError("runtime image build differs from the reviewed harness")
    if (
        receipt.context != spec.context
        or receipt.prior_build != spec.prior_build
        or receipt.completed_build != spec.completed_build
        or receipt.history != spec.history
    ):
        raise ValueError("runtime receipt differs from its sealed context or prior allocation bound")
    if receipt_ref.uri != plan.receipt_uri or spec.code != plan.code:
        raise ValueError("producer receipt must belong to its sealed build plan")
    code = reviewed_code(repository)
    equivalence = prove_runtime_equivalence(repository, spec)
    workspace = seal_workspace(repository)
    with controller() as endpoint:
        with IrisClient.remote(endpoint.url, workspace=None, credentials=endpoint.credentials) as client:
            current_runtime = read_runtime_allocation(client, receipt)
    now = datetime.now(UTC)
    run_id = uuid4()
    manifest = GateManifest(
        contract_version=6,
        id=run_id,
        code=code,
        image_producer=receipt.code,
        runtime_equivalence=equivalence,
        history=receipt.history,
        current_runtime=current_runtime,
        runtime_image=receipt.image,
        workspace=workspace,
        runtime_build=receipt_ref,
        prior_build=receipt.prior_build,
        completed_build=receipt.completed_build,
        payload_root=f"{ROOT}/runs/{run_id}/payloads",
        database_name="atlas_recovery_r1",
        started_at=now,
        deadline=now + timedelta(seconds=ABSOLUTE_TIMEOUT),
        cluster=CLUSTER,
        region=REGION,
    )
    data = json_bytes(manifest.model_dump(mode="json"))
    digest = sha256(data).hexdigest()
    uri = f"{ROOT}/manifests/{digest}"
    ref = RuntimeBuildBinding(uri=uri, object_version=immutable_upload(uri, data), sha256=digest)
    destination.write_bytes(json_bytes(ref.model_dump(mode="json")))
    return manifest
