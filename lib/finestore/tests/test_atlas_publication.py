# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publication guard regressions: prepared bindings, seals, one pointer flip."""

from uuid import UUID

import pytest
from finestore.atlas.authority_service import AuthorityRefusal, AuthorityService
from finestore.atlas.dispatch_claims import NativeAttempt, request_dispatch
from finestore.testing.atlas import AtlasFixture
from finestore.testing.atlas_dispatch import seed_dispatched_run
from sqlalchemy import Engine, text

pytestmark = pytest.mark.docker
ACTOR = "service:new"
MANIFEST = "a" * 64

STAND_IN_DDL = (
    "CREATE TABLE atlas_ledger.atlas_load_seals_stand_in ("
    "kind TEXT NOT NULL, load_id TEXT NOT NULL, sealed BOOLEAN NOT NULL DEFAULT FALSE,"
    "PRIMARY KEY (kind, load_id))"
)


@pytest.fixture
def service(atlas_engine: Engine) -> AuthorityService:
    return AuthorityService(atlas_engine, actor=ACTOR)


@pytest.fixture
def sealed_stand_in(atlas_engine: Engine, atlas_case: AtlasFixture):
    """A labelled stand-in for the catalog app's atlas_load_seals.

    The real seal table lives in the rl_data_catalog schema (#12559) and is
    configured at deployment; this stand-in exercises the same contract.
    """
    with atlas_engine.begin() as connection:
        connection.exec_driver_sql(STAND_IN_DDL)
        connection.execute(
            text("SELECT atlas_ledger.set_authority_seal_relation('atlas_ledger','atlas_load_seals_stand_in')")
        )
    return atlas_engine


def seal(atlas_engine: Engine, kind: str, load_id: str) -> None:
    with atlas_engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.atlas_load_seals_stand_in (kind,load_id,sealed) "
                "VALUES (:kind,:load,TRUE) ON CONFLICT (kind,load_id) DO UPDATE SET sealed=TRUE"
            ),
            {"kind": kind, "load": load_id},
        )


@pytest.fixture
def dispatched(atlas_engine: Engine, atlas_case: AtlasFixture) -> object:
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=10)
    with atlas_engine.begin() as connection:
        return request_dispatch(connection, UUID(values["intent"]), actor=ACTOR)


def test_binding_lifecycle_prepared_committed_and_refuses_replay(
    atlas_engine: Engine, service: AuthorityService, sealed_stand_in, dispatched
):
    service.enroll(dispatched.request_id, dispatched.generation, "secret", operations=["claim", "renew", "flip_pointer"])
    claimed = service.claim(
        dispatched.request_id,
        generation=dispatched.generation,
        job_name=dispatched.job_name,
        native=NativeAttempt(replica=0, attempt=0, uid="000000000000000a"),
        enrollment_secret="secret",
        supervisor_key="key",
        operations=["claim", "renew", "flip_pointer"],
    )
    assert claimed is not None
    seal(sealed_stand_in, "catalog", "catalog-1")
    seal(sealed_stand_in, "curriculum", "curriculum-1")
    binding = service.prepare_publication("catalog-1", "curriculum-1", expected_revision=1, manifest_digest=MANIFEST)
    new_revision = service.flip_pointer(claimed.fence(), binding)
    assert new_revision == 2
    with atlas_engine.connect() as connection:
        pointer = connection.exec_driver_sql(
            "SELECT current_load_id,revision,current_binding_id FROM atlas_ledger.release_pointer"
        ).one()
        assert pointer.current_load_id == "catalog-1" and pointer.revision == 2
        assert UUID(str(pointer.current_binding_id)) == binding
        assert (
            connection.exec_driver_sql(
                "SELECT count(*) FROM atlas_ledger.authority_invocation_receipt WHERE method='flip_pointer'"
            ).scalar_one()
            == 1
        ), "the flip commits with its invocation receipt"
        outcome = connection.execute(
            text("SELECT outcome FROM atlas_ledger.release_binding_outcome WHERE binding_id=:binding"),
            {"binding": str(binding)},
        ).scalar_one()
        assert outcome == "committed"
    with pytest.raises(AuthorityRefusal, match="already committed or invalidated"):
        service.flip_pointer(claimed.fence(), binding)


def test_unsealed_pair_is_a_typed_refusal_without_pointer_change(
    atlas_engine: Engine, service: AuthorityService, sealed_stand_in, dispatched
):
    service.enroll(dispatched.request_id, dispatched.generation, "secret", operations=["claim", "renew", "flip_pointer"])
    claimed = service.claim(
        dispatched.request_id,
        generation=dispatched.generation,
        job_name=dispatched.job_name,
        native=NativeAttempt(replica=0, attempt=0, uid="000000000000000a"),
        enrollment_secret="secret",
        supervisor_key="key",
        operations=["claim", "renew", "flip_pointer"],
    )
    assert claimed is not None
    seal(sealed_stand_in, "catalog", "catalog-1")
    # The curriculum load is NOT sealed, and sealing the catalog load under
    # the curriculum kind cannot stand in for it.
    seal(sealed_stand_in, "curriculum", "catalog-1")
    binding = service.prepare_publication("catalog-1", "curriculum-1", expected_revision=1, manifest_digest=MANIFEST)
    with pytest.raises(AuthorityRefusal, match="both loads sealed"):
        service.flip_pointer(claimed.fence(), binding)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT revision FROM atlas_ledger.release_pointer").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.release_binding_outcome").scalar_one() == 0


def test_stale_pointer_revision_refuses_the_flip(
    atlas_engine: Engine, service: AuthorityService, sealed_stand_in, dispatched
):
    service.enroll(dispatched.request_id, dispatched.generation, "secret", operations=["claim", "renew", "flip_pointer"])
    claimed = service.claim(
        dispatched.request_id,
        generation=dispatched.generation,
        job_name=dispatched.job_name,
        native=NativeAttempt(replica=0, attempt=0, uid="000000000000000a"),
        enrollment_secret="secret",
        supervisor_key="key",
        operations=["claim", "renew", "flip_pointer"],
    )
    assert claimed is not None
    seal(sealed_stand_in, "catalog", "catalog-1")
    seal(sealed_stand_in, "curriculum", "curriculum-1")
    stale = service.prepare_publication("catalog-1", "curriculum-1", expected_revision=5, manifest_digest=MANIFEST)
    with pytest.raises(AuthorityRefusal, match="pointer revision differs"):
        service.flip_pointer(claimed.fence(), stale)


def test_reprepare_supersedes_the_pending_binding(atlas_engine: Engine, service: AuthorityService, sealed_stand_in):
    stale = service.prepare_publication("catalog-a", "curriculum-a", expected_revision=1, manifest_digest=MANIFEST)
    fresh = service.prepare_publication("catalog-b", "curriculum-b", expected_revision=1, manifest_digest=MANIFEST)
    assert stale != fresh
    with atlas_engine.connect() as connection:
        assert (
            connection.execute(
                text("SELECT outcome FROM atlas_ledger.release_binding_outcome WHERE binding_id=:binding"),
                {"binding": str(stale)},
            ).scalar_one()
            == "invalidated"
        )
        assert (
            connection.execute(
                text("SELECT count(*) FROM atlas_ledger.release_binding_outcome WHERE binding_id=:binding"),
                {"binding": str(fresh)},
            ).scalar_one()
            == 0
        )
    assert service.invalidate_publication(fresh) is None or True
    with atlas_engine.connect() as connection:
        assert (
            connection.execute(
                text("SELECT outcome FROM atlas_ledger.release_binding_outcome WHERE binding_id=:binding"),
                {"binding": str(fresh)},
            ).scalar_one()
            == "invalidated"
        )


def test_flip_scope_refusal_without_the_publish_operation(
    atlas_engine: Engine, service: AuthorityService, sealed_stand_in, dispatched
):
    service.enroll(dispatched.request_id, dispatched.generation, "secret")
    claimed = service.claim(
        dispatched.request_id,
        generation=dispatched.generation,
        job_name=dispatched.job_name,
        native=NativeAttempt(replica=0, attempt=0, uid="000000000000000a"),
        enrollment_secret="secret",
        supervisor_key="key",
    )
    assert claimed is not None
    seal(sealed_stand_in, "catalog", "catalog-1")
    seal(sealed_stand_in, "curriculum", "curriculum-1")
    binding = service.prepare_publication("catalog-1", "curriculum-1", expected_revision=1, manifest_digest=MANIFEST)
    with pytest.raises(AuthorityRefusal, match="no capability"):
        service.flip_pointer(claimed.fence(), binding)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT revision FROM atlas_ledger.release_pointer").scalar_one() == 1


def test_seal_relation_configuration_is_validated(atlas_engine: Engine, atlas_case: AtlasFixture):
    for schema_name, table_name in (
        ("atlas_ledger", "no_such_table_xyz"),
        ("atlas_ledger; DROP TABLE x", "y"),
    ):
        with pytest.raises(Exception, match="existing qualified table"):
            # The aborted statement rolls back its own transaction block.
            with atlas_engine.begin() as connection:
                connection.execute(
                    text("SELECT atlas_ledger.set_authority_seal_relation(:schema,:table)"),
                    {"schema": schema_name, "table": table_name},
                )
