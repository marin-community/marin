# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind the scratch gate to native Iris identity and the dedicated regional database."""

from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from urllib.parse import urlsplit

from finestore.atlas.execution_reconciliation import ProviderReconciliation
from finestore.atlas.execution_service import ExecutionService
from iris.client import IrisClient
from iris.client.client import iris_ctx
from iris.cluster.client import get_job_info
from iris.cluster.types import JobName
from iris.rpc.controller_connect import ControllerServiceClientSync
from rigging.filesystem.buckets import filesystem_for
from rigging.secrets import require_secret
from rigging.timing import Duration, ExponentialBackoff
from sqlalchemy import Engine

from experiments.post_training.task_curation.atlas_dispatch import IrisCpuSubmitter
from experiments.post_training.task_curation.atlas_iris import IrisDispatchScheduler
from experiments.post_training.task_curation.atlas_payloads import AtlasPayloadVerifier
from experiments.post_training.task_curation.atlas_recovery.control import check_manifest
from experiments.post_training.task_curation.atlas_recovery.credentials import (
    COMMAND_PASSWORD,
    COMMAND_ROLE,
    READER_PASSWORD,
    READER_ROLE,
    TLS_CERTIFICATE,
    database_engine,
)
from experiments.post_training.task_curation.atlas_recovery.manifest import GateManifest, JobKind, jobs
from experiments.post_training.task_curation.atlas_recovery.subjects import ACTOR, GateIntake
from experiments.post_training.task_curation.atlas_workspace import workspace_from_ledger


def read_manifest(uri: str, digest: str) -> GateManifest:
    if not uri.startswith("s3://marin-us-east-02a/atlas-db-recovery/"):
        raise ValueError("the gate manifest must use its dedicated regional prefix")
    filesystem, path = filesystem_for(uri)
    with filesystem.open(path, "rb") as stream:
        content = stream.read(64 * 1024 + 1)
    if len(content) > 64 * 1024 or sha256(content).hexdigest() != digest:
        raise ValueError("the gate manifest exceeds its bound or differs from its sealed digest")
    return GateManifest.model_validate_json(content)


@contextmanager
def iris_client(cluster: str) -> Iterator[IrisClient]:
    info = get_job_info()
    if (
        cluster != "cw-us-east-02a"
        or info is None
        or info.worker_region != "US-EAST-02A"
        or not info.controller_address
        or info.credentials is None
    ):
        raise ValueError("the recovery client requires the existing 02a task controller and identity")
    with IrisClient.in_cluster(
        controller_address=info.controller_address,
        bundle_id=info.bundle_id,
    ) as client:
        yield client


@contextmanager
def iris_rpc_client(cluster: str) -> Iterator[ControllerServiceClientSync]:
    info = get_job_info()
    if (
        cluster != "cw-us-east-02a"
        or info is None
        or info.worker_region != "US-EAST-02A"
        or not info.controller_address
        or info.credentials is None
    ):
        raise ValueError("the recovery RPC binding cannot target another cluster or strip task identity")
    with ControllerServiceClientSync(
        address=info.controller_address, interceptors=info.credentials.interceptors()
    ) as client:
        yield client


def scratch_engine(manifest: GateManifest, *, role: str) -> Engine:
    context = iris_ctx()
    if context.client is None:
        raise ValueError("scratch discovery requires the maintained task client")
    postgres = next(job for job in jobs() if job.kind == JobKind.POSTGRES)
    resolver = context.client.resolver_for_job(JobName.from_wire(postgres.name))
    expected_tls = sha256(require_secret(TLS_CERTIFICATE).encode()).hexdigest()
    found = []

    def ready() -> bool:
        result = resolver.resolve("postgres")
        if not result.endpoints:
            return False
        if len(result.endpoints) != 1:
            raise ValueError("scratch discovery returned multiple PostgreSQL identities")
        endpoint = result.endpoints[0]
        if (
            endpoint.metadata.get("manifest_id") != str(manifest.id)
            or endpoint.metadata.get("tls_sha256") != expected_tls
        ):
            raise ValueError("scratch database discovery differs from the frozen run or TLS identity")
        found.append(endpoint)
        return True

    ExponentialBackoff().wait_until_or_raise(
        ready,
        timeout=Duration.from_seconds(120),
        error_message="the private PostgreSQL endpoint did not become ready",
    )
    endpoint = urlsplit(f"postgresql://{found[0].url}")
    if endpoint.hostname is None or endpoint.port is None:
        raise ValueError("the scratch PostgreSQL address is not host:port")
    if role not in (COMMAND_ROLE, READER_ROLE):
        raise ValueError("the workflow cannot request scratch bootstrap credentials")
    engine = database_engine(
        manifest,
        host=endpoint.hostname,
        port=endpoint.port,
        role=role,
        password=require_secret(COMMAND_PASSWORD if role == COMMAND_ROLE else READER_PASSWORD),
        certificate=require_secret(TLS_CERTIFICATE),
    )
    try:
        with engine.connect() as connection:
            check_manifest(connection, manifest)
    except BaseException:
        engine.dispose()
        raise
    return engine


def service(engine: Engine, manifest: GateManifest) -> ExecutionService:
    return ExecutionService(
        engine=engine,
        reconciler=ProviderReconciliation(engine, IrisDispatchScheduler(engine, iris_client), ACTOR),
        verifier=AtlasPayloadVerifier(engine, manifest.payload_root, manifest.region),
        intake_authority=GateIntake(engine, manifest),
        authenticated_actor=ACTOR,
    )


def submitter(engine: Engine, manifest: GateManifest) -> IrisCpuSubmitter:
    @contextmanager
    def workspace(artifact):
        with workspace_from_ledger(engine, artifact, region=manifest.region) as path:
            yield path

    return IrisCpuSubmitter(engine, iris_rpc_client, workspace, rpc_timeout_ms=180_000)
