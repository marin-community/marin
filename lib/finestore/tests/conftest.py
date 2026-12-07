# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterator

import pytest
from finestore.atlas.schema import apply_migrations
from finestore.testing.atlas import seed_atlas
from finestore.testing.simulated_s3 import simulated_s3
from marina.testing import isolated_database
from marina.testing import test_database as postgres_database
from sqlalchemy import Engine, create_engine, text


@pytest.fixture
def simulated_bucket():
    """A zero-latency simulated S3 bucket set routed for every ``s3://`` path."""
    with simulated_s3(latency=0.0) as fs:
        yield fs


@pytest.fixture(params=["local", "simulated-s3"])
def archive_root(request, tmp_path) -> Iterator[str]:
    """An empty archive root on local disk or on the simulated S3 backend."""
    if request.param == "local":
        yield str(tmp_path / "run")
        return
    with simulated_s3(latency=0.0):
        yield "s3://finestore-tests/run"


@pytest.fixture(scope="module")
def postgres_url() -> Iterator[str]:
    with postgres_database() as url:
        yield url


@pytest.fixture
def atlas_engine(postgres_url: str) -> Iterator[Engine]:
    with isolated_database(postgres_url) as url:
        engine = create_engine(url)
        try:
            yield engine
        finally:
            engine.dispose()


@pytest.fixture
def atlas_case(atlas_engine: Engine):
    with atlas_engine.begin() as connection:
        apply_migrations(connection)
        case = seed_atlas(connection)
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.output_role_requirement "
                "(definition_id,role,kind,minimum_count,maximum_count) VALUES (:id,'tasks','artifact',0,1)"
            ),
            {"id": case.contract},
        )
        return case
