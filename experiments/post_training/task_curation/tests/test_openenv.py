# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""OpenEnv environment declarations, license gates and duplicate disposition."""

from finestore.rl.licenses import LicenseCheckVerdict, LicenseClass, check_license
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.datasets import openenv
from experiments.post_training.task_curation.source import EXCLUDED_TAG
from experiments.post_training.task_curation.sources import all_sources, runnable_sources


def test_openenv_sources_pin_the_commit_and_carry_canonical_use_and_types():
    sources = {source.info.id: source for source in openenv.sources()}
    assert set(sources) == {
        "OpenEnv:calendar_env",
        "OpenEnv:llm_capacity_env",
        "OpenEnv:qed_math_env",
    }
    for source in sources.values():
        assert source.pipeline is None
        assert source.info.dataset is not None
        assert source.info.dataset.name == openenv.REPO
        assert source.info.dataset.revision == openenv.REVISION
        assert source.intended_use.value == IntendedUse.TRAIN.value
        assert source.declaration.type == "RLVR"
        source.require_license()
        receipt = source.info.license_receipt
        assert receipt is not None
        assert (receipt.dataset_id, receipt.revision) == (openenv.REPO, openenv.REVISION)
        assert receipt.classification is LicenseClass.PERMISSIVE
        assert check_license(receipt).verdict is LicenseCheckVerdict.PASS


def test_calendar_and_capacity_are_inventory_while_qed_is_excluded_duplicate():
    sources = {source.info.id: source for source in openenv.sources()}
    for source_id in ("OpenEnv:calendar_env", "OpenEnv:llm_capacity_env"):
        declaration = sources[source_id].declaration
        assert declaration.status == "Inventory"
        assert EXCLUDED_TAG not in declaration.tags
    qed = sources["OpenEnv:qed_math_env"]
    assert qed.declaration.status == "Excluded"
    assert EXCLUDED_TAG in qed.info.tags
    assert openenv.DUPLICATE_OF in qed.info.notes
    declared = all_sources()
    assert openenv.DUPLICATE_OF in declared
    assert declared[openenv.DUPLICATE_OF].name in runnable_sources()
    assert "OpenEnv:qed_math_env" not in runnable_sources()
