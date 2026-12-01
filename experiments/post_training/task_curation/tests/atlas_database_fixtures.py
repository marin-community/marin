# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Disposable real PostgreSQL for the experiment's Atlas adapter tests."""

import pytest
from finestore.atlas.schema import apply_migrations
from finestore.testing.atlas import seed_atlas
from marina.testing import isolated_database, test_database
from sqlalchemy import create_engine, text


@pytest.fixture(scope="module")
def adapter_postgres():
    with test_database() as url:
        yield url


@pytest.fixture
def adapter_case(adapter_postgres):
    with isolated_database(adapter_postgres) as url:
        engine = create_engine(url)
        try:
            with engine.begin() as connection:
                apply_migrations(connection)
                case = seed_atlas(connection)
                connection.execute(
                    text(
                        "INSERT INTO atlas_ledger.output_role_requirement "
                        "(definition_id,role,kind,minimum_count,maximum_count) VALUES (:id,'tasks','artifact',0,1)"
                    ),
                    {"id": case.contract},
                )
            yield engine, case
        finally:
            engine.dispose()
