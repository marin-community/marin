# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""AgentWorldModel-1K inventory declaration and dataset-level license gate."""

from finestore.rl.licenses import LicenseCheckVerdict, LicenseClass, check_license
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.datasets import agent_world_model


def test_the_inventory_declaration_pins_the_release_and_passes_the_license_gate():
    source = agent_world_model.source()
    assert source.info.id == "Snowflake:AgentWorldModel-1K"
    assert source.info.dataset is not None
    assert source.info.dataset.name == agent_world_model.REPO
    assert source.info.dataset.revision == agent_world_model.REVISION
    assert source.intended_use is IntendedUse.TRAIN or source.intended_use.value == "train"
    assert source.declaration.type == "RLVR"
    assert source.declaration.status == "Inventory"
    assert source.pipeline is None
    source.require_license()
    receipt = source.info.license_receipt
    assert receipt is not None
    assert receipt.classification is LicenseClass.PERMISSIVE
    assert check_license(receipt).verdict is LicenseCheckVerdict.PASS
