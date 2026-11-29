# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run a separately approved image build under the maintained Taskforge publisher."""

import argparse
import tarfile
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from iris.cluster.client import get_job_info
from iris.rpc import job_pb2
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.conditional_object import conditional_object
from rigging.secrets import require_secret
from rigging.telemetry.serialization import json_bytes
from rigging.timing import Duration
from taskforge.sandbox.image_builder import (
    REGISTRY_CREDENTIAL_ENV,
    ImageJobPolicy,
    IrisImageBuilder,
    RegistryCredential,
)
from taskforge.sandbox.images import BUILD_LIMITS, build_digest, docker_build_from_directory

from experiments.post_training.task_curation.atlas_recovery.bindings import iris_client
from experiments.post_training.task_curation.atlas_recovery.deadline import absolute_deadline
from experiments.post_training.task_curation.atlas_recovery.manifest import BUILD_ROOT, PUBLISHER_TIMEOUT, REGION
from experiments.post_training.task_curation.atlas_recovery.metering import read_metering
from experiments.post_training.task_curation.atlas_recovery.runtime_contract import ImageBuildSpec, RuntimePublished

BUILD_MEMORY_BYTES = 8 * 1024**3
BUILD_DISK_BYTES = 40 * 1024**3
MAX_CONTEXT_BYTES = 16 * 1024**2


def unpack_context(spec: ImageBuildSpec, directory: Path) -> None:
    """Verify immutable context bytes before giving them to the maintained builder."""
    obj = conditional_object(spec.context_uri)
    if obj.version() != spec.context_version:
        raise ValueError("build context object version differs")
    filesystem, path = filesystem_for(spec.context_uri)
    with filesystem.open(path, "rb") as stream:
        data = stream.read(MAX_CONTEXT_BYTES + 1)
    if (len(data), sha256(data).hexdigest()) != (spec.context.archive_bytes, spec.context.archive_sha256):
        raise ValueError("build context size or digest differs")
    if len(data) > MAX_CONTEXT_BYTES or obj.version() != spec.context_version:
        raise ValueError("build context changed or exceeds its bound")
    with tarfile.open(fileobj=BytesIO(data), mode="r:gz") as archive:
        members = archive.getmembers()
        if any(not member.isfile() for member in members):
            raise ValueError("only regular context files are accepted")
        if sum(member.size for member in members) > BUILD_LIMITS.max_total_bytes:
            raise ValueError("expanded image context exceeds maintained build limits")
        archive.extractall(directory, filter="data")
    build = docker_build_from_directory(directory, BUILD_LIMITS)
    if len(build.files) != spec.context.file_count or build_digest(build) != spec.context.build_digest:
        raise ValueError("context files differ from the reviewed build definition")
    if sha256((directory / "uv.lock").read_bytes()).hexdigest() != spec.context.uv_lock_sha256:
        raise ValueError("runtime lockfile differs from the reviewed lock")


def publish_runtime(spec: ImageBuildSpec) -> None:
    """Build and push in-region; this operation requires separate exact-root approval."""
    with absolute_deadline(spec.deadline):
        _publish_runtime(spec)


def _publish_runtime(spec: ImageBuildSpec) -> None:
    info = get_job_info()
    if (
        info is None
        or str(info.job_id) != BUILD_ROOT
        or info.worker_region != REGION
        or not info.controller_address
        or info.credentials is None
    ):
        raise ValueError("runtime publication requires the approved in-region build root")
    if (spec.deadline - datetime.now(UTC)).total_seconds() <= 0:
        raise ValueError("the build's absolute deadline has expired")
    credential = RegistryCredential.from_json(require_secret(REGISTRY_CREDENTIAL_ENV))
    policy = ImageJobPolicy(
        priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE,
        timeout=Duration.from_seconds(PUBLISHER_TIMEOUT),
        scheduling_timeout=Duration.from_seconds(120),
    )
    with TemporaryDirectory(prefix="atlas-runtime-context-") as directory:
        root = Path(directory)
        unpack_context(spec, root)
        builder = IrisImageBuilder(
            controller_url=info.controller_address,
            target_cluster=None,
            credential=credential,
            policy=policy,
        )
        published = builder.publish_with_timings(
            docker_build_from_directory(root, BUILD_LIMITS),
            spec.repository,
            memory_bytes=BUILD_MEMORY_BYTES,
            disk_bytes=BUILD_DISK_BYTES,
        )
    with iris_client("cw-us-east-02a") as client:
        build_metering = read_metering(client, job_name=published.build_job_id, cpu_millicores=2000)
        push_metering = read_metering(client, job_name=published.push_job_id, cpu_millicores=2000)
        root_metering = read_metering(client, job_name=BUILD_ROOT, cpu_millicores=1000)
    receipt = RuntimePublished(
        contract_version=4,
        code=spec.code,
        context=spec.context,
        image=published.image,
        build_job_id=published.build_job_id,
        push_job_id=published.push_job_id,
        seconds_to_built=published.seconds_to_built,
        seconds_total=published.seconds_total,
        build_metering=build_metering,
        push_metering=push_metering,
        root_metering=root_metering,
        prior_build=spec.prior_build,
        completed_build=spec.completed_build,
        history=spec.history,
    )
    conditional_object(spec.receipt_uri).write(json_bytes(receipt.model_dump(mode="json")), expected_version=None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    filesystem, path = filesystem_for(args.spec)
    with filesystem.open(path, "rb") as stream:
        data = stream.read(64 * 1024 + 1)
    if len(data) > 64 * 1024 or sha256(data).hexdigest() != args.sha256:
        raise ValueError("runtime build spec differs from its reviewed digest")
    publish_runtime(ImageBuildSpec.model_validate_json(data))


if __name__ == "__main__":
    main()
