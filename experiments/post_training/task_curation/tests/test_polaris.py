# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import dataclass
from pathlib import Path

from experiments.post_training.task_curation.datasets import campaign_releases
from experiments.post_training.task_curation.datasets.polaris import tasks as polaris
from experiments.post_training.task_curation.source import RlDataSource
from experiments.post_training.task_curation.sources import all_sources

TASK_SETS = Path(__file__).parents[2] / "task_sets"
POLARIS = "POLARIS-Project:Polaris-Dataset-53K"


@dataclass(frozen=True)
class Pin:
    """A published release pin: where the tasks live and how many there are."""

    repo: str
    revision: str
    rows: int


def declared_pin(source: RlDataSource) -> Pin:
    config = source.config
    assert config is not None
    return Pin(repo=config.dataset.name, revision=config.dataset.revision, rows=config.expected_rows)


def released_pin(task_set: str, source_id: str) -> Pin:
    """Read a task set's pinned release for one source, as the selection reads it."""
    released = {row["source_id"]: row for row in json.loads((TASK_SETS / task_set).read_text())["released"]}
    row = released[source_id]
    repo, _, tail = row["uri"].removeprefix("hf://datasets/").partition("@")
    return Pin(repo=repo, revision=tail.split("/")[0], rows=row["rows"])


def test_polaris_declares_the_drop_release_its_task_sets_pin():
    catalog = all_sources()
    source = catalog[POLARIS]
    assert [s.info.id for s in polaris.sources()] == [POLARIS]
    assert all(s.info.id != POLARIS for s in campaign_releases.sources())
    for task_set in ("big-mochi.json", "arm-a-rlvr.json"):
        assert declared_pin(source) == released_pin(task_set, POLARIS)
