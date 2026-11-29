# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Import image provenance and allocated CPU observations as typed database facts."""

from hashlib import sha256

from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.conditional_object import VersionedBytes, conditional_object
from sqlalchemy import Connection, text

from experiments.post_training.task_curation.atlas_recovery.manifest import (
    ABSOLUTE_TIMEOUT,
    BUILD_ROOT,
    PUBLISHER_TIMEOUT,
    GateManifest,
)
from experiments.post_training.task_curation.atlas_recovery.runtime_allocation import verify_runtime_allocation
from experiments.post_training.task_curation.atlas_recovery.runtime_contract import RuntimePublished


def read_build_evidence(manifest: GateManifest) -> RuntimePublished:
    ref = manifest.runtime_build
    obj = conditional_object(ref.uri)
    if obj.version() != ref.object_version:
        raise ValueError("the pinned runtime-build evidence is missing or changed")
    filesystem, path = filesystem_for(ref.uri)
    with filesystem.open(path, "rb") as stream:
        data = stream.read(64 * 1024 + 1)
    if obj.version() != ref.object_version:
        raise ValueError("the pinned runtime-build evidence changed while reading")
    return verify_build_evidence(manifest, VersionedBytes(data, ref.object_version))


def verify_build_evidence(manifest: GateManifest, value: VersionedBytes) -> RuntimePublished:
    ref = manifest.runtime_build
    if (
        value.version != ref.object_version
        or sha256(value.data).hexdigest() != ref.sha256
        or len(value.data) > 64 * 1024
    ):
        raise ValueError("the immutable runtime-build evidence differs")
    receipt = RuntimePublished.model_validate_json(value.data)
    if receipt.code != manifest.image_producer or receipt.context != manifest.runtime_equivalence.producer_context:
        raise ValueError("runtime build does not belong to the sealed image producer identity")
    if receipt.image != manifest.runtime_image:
        raise ValueError("runtime image differs from its sealed build provenance")
    if (
        receipt.prior_build != manifest.prior_build
        or receipt.completed_build != manifest.completed_build
        or receipt.history != manifest.history
    ):
        raise ValueError("runtime provenance differs from the reserved prior-build window")
    if receipt.build_job_id == receipt.push_job_id or any(
        not name.startswith(BUILD_ROOT + "/") for name in (receipt.build_job_id, receipt.push_job_id)
    ):
        raise ValueError("runtime child identities escape the registered build root")
    for metering, job_name, cpu, maximum in (
        (receipt.build_metering, receipt.build_job_id, 2000, 2000 * PUBLISHER_TIMEOUT),
        (receipt.push_metering, receipt.push_job_id, 2000, 2000 * PUBLISHER_TIMEOUT),
        (receipt.root_metering, BUILD_ROOT, 1000, 1000 * ABSOLUTE_TIMEOUT),
    ):
        if metering.job_name != job_name or any(
            attempt.job_name != job_name or attempt.cpu_millicores != cpu for attempt in metering.attempts
        ):
            raise ValueError("runtime CPU observations differ from their exact registered allocation")
        measured = metering.allocated_cpu_milliseconds
        if measured is not None and measured > maximum:
            raise ValueError("observed runtime preparation exceeded its reserved CPU-hours")
    verify_runtime_allocation(receipt, manifest.current_runtime)
    return receipt


def seed_runtime_evidence(connection: Connection, manifest: GateManifest, receipt: RuntimePublished) -> None:
    """Keep all build/metering evidence in pg_dump, with unknown lifetimes preserved."""
    fields = {
        "run_id": manifest.id,
        "code_revision": receipt.code.revision,
        "code_tree_sha256": receipt.code.tree_sha256,
        "image": receipt.image,
        "consumer_code_revision": manifest.code.revision,
        "consumer_code_tree_sha256": manifest.code.tree_sha256,
        "consumer_context_archive_sha256": manifest.runtime_equivalence.consumer_context.archive_sha256,
        "producer_normalized_sha256": manifest.runtime_equivalence.producer_normalized_sha256,
        "consumer_normalized_sha256": manifest.runtime_equivalence.consumer_normalized_sha256,
        "context_archive_sha256": receipt.context.archive_sha256,
        "context_archive_bytes": receipt.context.archive_bytes,
        "context_file_count": receipt.context.file_count,
        "context_build_digest": receipt.context.build_digest,
        "uv_lock_sha256": receipt.context.uv_lock_sha256,
        "build_job_name": receipt.build_job_id,
        "push_job_name": receipt.push_job_id,
        "root_job_name": BUILD_ROOT,
        "seconds_to_built": receipt.seconds_to_built,
        "seconds_total": receipt.seconds_total,
    }
    _insert(connection, "atlas_recovery.runtime_build", fields)
    for kind, metering, cpu in (
        ("build", receipt.build_metering, 2000),
        ("push", receipt.push_metering, 2000),
        ("root", receipt.root_metering, 1000),
    ):
        _insert(
            connection,
            "atlas_recovery.runtime_metering",
            {
                "run_id": manifest.id,
                "kind": kind,
                "job_name": metering.job_name,
                "state": metering.state.value,
                "cpu_millicores": cpu,
                "allocated_cpu_milliseconds": metering.allocated_cpu_milliseconds,
            },
        )
        for attempt in metering.attempts:
            _insert(connection, "atlas_recovery.runtime_attempt", {"run_id": manifest.id, **attempt.model_dump()})


def _insert(connection: Connection, table: str, fields: dict[str, object]) -> None:
    # insert_row intentionally only targets atlas_ledger; scratch facts live in
    # their separate experiment schema and are never production ledger tables.
    columns = ",".join(fields)
    values = ",".join(f":{name}" for name in fields)
    from_uuid = {name: str(value) if name == "run_id" else value for name, value in fields.items()}
    connection.execute(text(f"INSERT INTO {table} ({columns}) VALUES ({values})"), from_uuid)
