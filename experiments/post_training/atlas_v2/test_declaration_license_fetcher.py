# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A source with no pinned receipt records the pin stage 1 examined, so its exclusion has a referent."""

from uuid import uuid4

import pytest

from experiments.post_training.atlas_v2.adapters.source_specs import (
    DeclarationLicenseFetcher,
    convert_rl_data_source,
)
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import RunVerb, SourceStatus, StageName
from experiments.post_training.atlas_v2.stages.license_check import run_license_check
from experiments.post_training.task_curation.datasets.license_receipts import PINNED_LICENSE_RECEIPTS
from experiments.post_training.task_curation.sources import all_sources

NO_RECEIPT_SOURCE = "lm-eval:bbh_cot_fewshot-boolean_expressions"


@pytest.fixture(scope="module")
def spec():
    declared = all_sources()
    assert NO_RECEIPT_SOURCE not in PINNED_LICENSE_RECEIPTS
    return convert_rl_data_source(declared[NO_RECEIPT_SOURCE], spec_commit_sha="HEAD")


def test_the_fetched_evidence_names_the_pin_it_examined(spec):
    evidence = DeclarationLicenseFetcher({NO_RECEIPT_SOURCE: all_sources()[NO_RECEIPT_SOURCE]}).fetch(
        spec.upstream, source_id=NO_RECEIPT_SOURCE
    )

    assert evidence.pinned_receipt is None
    assert evidence.spdx_ids == ()
    assert evidence.evidence_uri == f"{spec.upstream.host.value}://{spec.upstream.repo}@{spec.upstream.revision}"


def test_an_unreceipted_source_is_excluded_recording_the_pin_and_a_reason(tmp_path, spec):
    db = LocalAtlasDb(str(tmp_path / "atlas_v2.db"))
    receipt = run_license_check(
        db=db,
        fetcher=DeclarationLicenseFetcher({NO_RECEIPT_SOURCE: all_sources()[NO_RECEIPT_SOURCE]}),
        source=spec,
        verb=RunVerb.INGEST,
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha="HEAD",
    )

    assert receipt.stage is StageName.LICENSE_CHECK
    assert receipt.output_ref["disposition"] == "unresolved"
    assert receipt.output_ref["reason"] == "Pinned license evidence is missing"
    assert receipt.output_ref["evidence_uri"] == f"hf://{spec.upstream.repo}@{spec.upstream.revision}"
    row = db.get_registry_row(NO_RECEIPT_SOURCE)
    assert row.status is SourceStatus.EXCLUDED
    assert row.exclusion_reason == "license-missing"
