# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A migrated disposable Postgres for DB-first source ingestion."""

import pytest
from marina.db import UrlDatabase, engine_for
from marina.testing import test_database
from sqlalchemy import create_engine

from experiments.post_training.task_curation.atlas_db_store import AtlasDbStore
from infra.marina.apps.rl_data_catalog.migrate import apply_migrations


@pytest.fixture
def atlas_registry_store():
    with test_database() as url:
        engine = create_engine(url)
        try:
            with engine.begin() as connection:
                apply_migrations(connection)
                yield AtlasDbStore(connection)
        finally:
            engine.dispose()


@pytest.fixture
def ingest_registry_database(monkeypatch):
    with test_database() as url:
        engine = engine_for(UrlDatabase(url), "rl-data-catalog")
        try:
            with engine.begin() as connection:
                apply_migrations(connection)
            monkeypatch.setenv("MARINA_DATABASE_URL", url)
            monkeypatch.setenv("ATLAS_DATABASE_SCHEMA", "rl_data_catalog")
            yield url
        finally:
            engine.dispose()
