# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A landed repair supersedes the row's previous lineage at registration.

The registration pin check refused a repair admission whenever the legacy row's binding
had drifted from the declared pin — after the websearch_mcqa repair landing, the legacy
row kept the pre-repair taskcompendium lineage while the admission's declared input was
the retained release, and the whole source assembly crashed. The check now accepts the
same superseded-by-repair-admission relation the declaration audit accepts: the sealed
receipt binds the policy's declared conversion input. A receipt that does not, still
fails unless the registered row really is at the declared pin.
"""

from dataclasses import replace

import pytest
from finestore.rl.curation import SourceOrigin
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.pipeline.task_format import TaskFormat

from experiments.post_training.task_curation.ingest_registration import require_repair_lineage
from experiments.post_training.task_curation.ingest_stages.ingest_config import UpstreamPin
from experiments.post_training.task_curation.source import SourceInfo
from experiments.post_training.task_curation.tests.prebuilt_fixtures import prebuilt_source

DECLARED_REPO = "open-athena/task-trove-laion-mix-h8-retained-20261116-v1"
DECLARED_REVISION = "b" * 40
OLD_REPO = "open-athena/task-trove-laion-mix-h8-taskcompendium-20261112"
OLD_REVISION = "f" * 40


def declared_upstream() -> UpstreamPin:
    return UpstreamPin(repository=DECLARED_REPO, revision=DECLARED_REVISION, path="tasks.parquet")


def legacy_row(repo: str, revision: str):
    """A registered source bound to a specific dataset pin."""
    source = prebuilt_source(
        SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.MARIN,
            upstream_dataset="fixture",
            upstream_name="Fixture",
            build_path="Fixture",
            task_format=TaskFormat.TASKSPEC,
            count=1,
        )
    )
    return replace(source, config=replace(source.config, repo=repo, revision=revision))


def test_a_drifted_legacy_lineage_does_not_refuse_the_landed_repair():
    """The sweep's crash: the legacy row kept the pre-repair lineage while the
    admission's declared input is the retained release — the sealed receipt supersedes
    it, so registration proceeds."""
    previous = legacy_row(OLD_REPO, OLD_REVISION)
    require_repair_lineage(
        previous,
        upstream=declared_upstream(),
        plan_source_dataset_id=DECLARED_REPO,
        plan_source_revision=DECLARED_REVISION,
    )


def test_an_unregistered_source_takes_the_landed_repair():
    require_repair_lineage(
        None,
        upstream=declared_upstream(),
        plan_source_dataset_id=DECLARED_REPO,
        plan_source_revision=DECLARED_REVISION,
    )


def test_a_row_at_the_declared_pin_is_unchanged():
    previous = legacy_row(DECLARED_REPO, DECLARED_REVISION)
    require_repair_lineage(
        previous,
        upstream=declared_upstream(),
        plan_source_dataset_id="open-athena/some/other-input",
        plan_source_revision="a" * 40,
    )


def test_a_receipt_that_binds_another_input_and_a_drifted_row_fails():
    """Neither the receipt's conversion input nor the row's pin is the declared one: a
    real mismatch fails."""
    previous = legacy_row(OLD_REPO, OLD_REVISION)
    with pytest.raises(ValueError, match="no longer matches"):
        require_repair_lineage(
            previous,
            upstream=declared_upstream(),
            plan_source_dataset_id=OLD_REPO,
            plan_source_revision=OLD_REVISION,
        )
