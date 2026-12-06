# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pytest fixtures for Atlas v2 tests."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from tests.post_training.atlas_v2.support import FakeClock


@pytest.fixture
def fake_clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def atlas_db(fake_clock: FakeClock) -> Iterator[LocalAtlasDb]:
    db = LocalAtlasDb(":memory:", now_fn=fake_clock)
    yield db
    db.close()


@pytest.fixture
def object_store(tmp_path: Path) -> LocalObjectStore:
    return LocalObjectStore(tmp_path / "object_store")
