# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# Copyright The Authors
# SPDX-License-Identifier: Apache-2.0

"""A registered repair admission supersedes the original-admission receipt chains."""

import pytest

from experiments.post_training.task_curation.ingest_registration import repair_admission_source_ids
from experiments.post_training.task_curation.sources import oracle_admitted_release_receipts


@pytest.mark.data_integration
def test_registered_repair_admissions_are_the_superseded_set():
    """The accessor reads the registered REPAIR admissions' source ids: the qualified
    retained binding is the live population, so the legacy oracle-admission binding
    no longer applies (its population is the pre-repair one, and a ruled drop or
    re-pin legitimately moves the measured state away from it)."""
    superseded = repair_admission_source_ids()
    # This lane's requalifications are registered repair admissions.
    assert "TaskTrove:tasktrove-pymethods2test-rebuilt-v1" in superseded
    assert "TaskTrove:tasktrove-curriculum-easy-rebuilt-v1" in superseded
    assert "TaskTrove:tasktrove-nl2bash-rebuilt-v1" in superseded
    assert "TaskTrove:tasktrove-e2egit-v2-rebuilt" in superseded


@pytest.mark.data_integration
def test_the_supersession_skip_applies_to_a_receipt_holder():
    """A repaired source that also holds an original-admission receipt is exactly
    the supersession case: the pymethods2test ruled drop family legitimately moves
    the dedup census away from the pre-repair receipt's, which the strict oracle
    binding refuses. The already-landed requalifications prove the shape."""
    superseded = repair_admission_source_ids()
    holders = set(oracle_admitted_release_receipts())
    assert "TaskTrove:tasktrove-pymethods2test-rebuilt-v1" in (holders & superseded)
    assert "TaskTrove:tasktrove-nl2bash-rebuilt-v1" in (holders & superseded)
