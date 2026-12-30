# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""ScienceCUA's declared ScienceBoard-Verified benchmark."""

from finestore.rl.curation import DaytonaSafety
from finestore.rl.licenses import LicenseCheckVerdict, LicenseClass, check_license

from experiments.post_training.task_curation.datasets import unconverted
from experiments.post_training.task_curation.source import EXCLUDED_TAG
from experiments.post_training.task_curation.sources import all_sources, runnable_sources


def _sciencecua():
    return all_sources()[unconverted.SCIENCECUA_SOURCE_ID]


def test_the_pinned_revision_carries_a_permissive_licence():
    """The MIT grant at the task-definition pin and on the guest card admits the population."""
    receipt = _sciencecua().info.license_receipt
    assert receipt is not None
    assert receipt.revision == unconverted.SCIENCECUA_REVISION
    assert receipt.classification is LicenseClass.PERMISSIVE
    assert receipt.license_ids == ("mit",)
    assert check_license(receipt).verdict is LicenseCheckVerdict.PASS


def test_the_population_is_declared_pending_its_guest_environment_repair():
    """The appliance's absence is an infrastructure repair, so the source is declared and never excluded."""
    source = _sciencecua()
    declaration = source.declaration
    assert EXCLUDED_TAG not in declaration.tags
    assert declaration.status == "Inventory"
    assert declaration.pipeline is None
    assert source.name not in runnable_sources()
    assert source.dataset is not None
    assert source.dataset.revision == unconverted.SCIENCECUA_REVISION
    assert unconverted.SCIENCECUA_ENVIRONMENT_REPO in declaration.notes
    assert "Pending environment repair" in declaration.notes


def test_the_source_claims_no_format_count_or_snapshot_identity_it_has_not_measured():
    """Nothing about the unlowered payload is inferred: no task format, row count or snapshot count."""
    source = _sciencecua()
    assert source.info.task_format is None
    assert source.info.daytona_snapshot_count is None
    assert source.declaration.daytona_safety is DaytonaSafety.UNASSESSED
