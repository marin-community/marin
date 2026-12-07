# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Disposable scratch authority and explicit synthetic recovery manifests."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256
from uuid import uuid4

import pytest
from finestore.atlas.schema import apply_migrations
from finestore.atlas.types import CodeIdentity
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url

from experiments.post_training.task_curation.atlas_recovery.history import (
    FAILED_IDENTITIES,
    METERED_FAILURE_IDENTITIES,
    RUNTIME_IDENTITIES,
    FailedRootWindow,
    RecoveryHistory,
)
from experiments.post_training.task_curation.atlas_recovery.manifest import (
    ABSOLUTE_TIMEOUT,
    BUILD_ROOT,
    COMPLETED_BUILD_CHILD,
    COMPLETED_BUILD_ROOT,
    COMPLETED_CHILD_UID,
    COMPLETED_ROOT_UID,
    PRIOR_BUILD_ATTEMPT_UID,
    PRIOR_BUILD_ROOT,
    GateManifest,
    RuntimeBuildBinding,
    Workspace,
)
from experiments.post_training.task_curation.atlas_recovery.metering import (
    AllocatedAttempt,
    CompletedBuild,
    JobMetering,
    PriorBuildWindow,
    RuntimeAllocation,
)
from experiments.post_training.task_curation.atlas_recovery.runtime_identity import RuntimeContext, RuntimeEquivalence


def metering_fixture(name: str, uids: tuple[str, ...], cpu: int, now: datetime) -> JobMetering:
    return JobMetering(
        job_name=name,
        state="complete",
        attempts=tuple(
            AllocatedAttempt(
                job_name=name,
                task_name=name + "/0",
                attempt_uid=uid,
                cpu_millicores=cpu,
                started_at=now - timedelta(seconds=4 - i),
                finished_at=now - timedelta(seconds=3 - i),
                observed_at=now,
            )
            for i, uid in enumerate(uids)
        ),
    )


def completed_build_fixture(now: datetime) -> CompletedBuild:
    return CompletedBuild(
        root=metering_fixture(COMPLETED_BUILD_ROOT, (COMPLETED_ROOT_UID,), 1000, now),
        build=metering_fixture(COMPLETED_BUILD_CHILD, (COMPLETED_CHILD_UID,), 2000, now),
    )


def current_runtime_fixture(now: datetime) -> RuntimeAllocation:
    return RuntimeAllocation(
        root=metering_fixture(BUILD_ROOT, ("fixture-1000",), 1000, now),
        build=metering_fixture(BUILD_ROOT + "/taskforge-image-build-fixture", ("fixture-2000",), 2000, now),
        push=metering_fixture(BUILD_ROOT + "/taskforge-image-push-fixture", ("fixture-2000",), 2000, now),
    )


def history_fixture(now: datetime) -> RecoveryHistory:
    return RecoveryHistory(
        runtime=tuple(metering_fixture(*identity, now=now) for identity in RUNTIME_IDENTITIES),
        metered_failures=tuple(metering_fixture(*identity, now=now) for identity in METERED_FAILURE_IDENTITIES),
        failed_roots=tuple(
            FailedRootWindow(
                metering=metering_fixture(*identity, now=now),
                submitted_at=now - timedelta(seconds=5),
                terminal_at=now - timedelta(seconds=1),
                observed_at=now,
            )
            for identity in FAILED_IDENTITIES
        ),
    )


def equivalence_fixture():
    context = RuntimeContext(
        code_revision="a" * 40,
        uv_lock_sha256="a" * 64,
        build_digest="taskforge-image-build-fixture",
        archive_sha256="b" * 64,
        archive_bytes=100,
        file_count=1,
    )
    return RuntimeEquivalence(
        producer_context=context,
        consumer_context=context,
        producer_normalized_sha256="c" * 64,
        consumer_normalized_sha256="c" * 64,
        file_count=1,
    )


@pytest.fixture
def gate_manifest():
    now = datetime.now(UTC)
    digest = sha256(b"code fixture").hexdigest()
    return GateManifest(
        contract_version=6,
        id=uuid4(),
        code=CodeIdentity(revision="a" * 40, tree_sha256="b" * 64, clean=True),
        image_producer=CodeIdentity(revision="a" * 40, tree_sha256="b" * 64, clean=True),
        runtime_equivalence=equivalence_fixture(),
        history=history_fixture(now),
        current_runtime=current_runtime_fixture(now),
        runtime_image="example.invalid/runtime@sha256:" + "c" * 64,
        workspace=Workspace(
            uri=f"s3://marin-us-east-02a/atlas-db-recovery/workspace/{digest}",
            object_version="fixture",
            sha256=digest,
            bytes=len(b"code fixture"),
        ),
        payload_root="s3://marin-us-east-02a/atlas-db-recovery/fixture/payloads",
        runtime_build=RuntimeBuildBinding(
            uri="s3://marin-us-east-02a/atlas-db-recovery/fixture/runtime-build-receipt",
            object_version="fixture",
            sha256="d" * 64,
        ),
        prior_build=PriorBuildWindow(
            job_name=PRIOR_BUILD_ROOT,
            attempt_uid=PRIOR_BUILD_ATTEMPT_UID,
            submitted_at=now - timedelta(minutes=2),
            terminal_at=now - timedelta(minutes=1),
            observed_at=now,
            cpu_millicores=1000,
            terminal_reason="Init:Error stage-workdir: synthetic transport fixture, not a provider observation",
            metering_state="unavailable",
        ),
        completed_build=completed_build_fixture(now),
        database_name="atlas_recovery_r1",
        started_at=now,
        deadline=now + timedelta(seconds=ABSOLUTE_TIMEOUT),
        cluster="cw-us-east-02a",
        region="US-EAST-02A",
    )


@pytest.fixture
def recovery_empty_engine(adapter_postgres):
    admin = create_engine(adapter_postgres, isolation_level="AUTOCOMMIT")
    with admin.connect() as connection:
        connection.exec_driver_sql("CREATE DATABASE atlas_recovery_r1")
    engine = create_engine(make_url(adapter_postgres).set(database="atlas_recovery_r1"))
    try:
        yield engine
    finally:
        engine.dispose()
        with admin.connect() as connection:
            connection.exec_driver_sql("DROP DATABASE atlas_recovery_r1 WITH (FORCE)")
        admin.dispose()


@pytest.fixture
def recovery_engine(recovery_empty_engine):
    with recovery_empty_engine.begin() as connection:
        apply_migrations(connection)
    return recovery_empty_engine
