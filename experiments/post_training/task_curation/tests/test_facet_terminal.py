# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The FACET-Terminal declaration reads its consolidated shared-base canonical cohort."""

from finestore.rl.licenses import LicenseCheckVerdict, check_license

from experiments.post_training.task_curation.datasets import facet_terminal
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.sources import all_sources


def test_facet_terminal_declares_the_consolidated_shared_base_cohort():
    source = facet_terminal.sources()[0]

    assert isinstance(source.config, PrebuiltCohort)
    assert source.info.id == "FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k"
    assert source.pipeline is import_canonical_prebuilt
    assert (source.config.repo, source.config.revision, source.config.expected_rows) == (
        "open-athena/facet-terminal-tasks-6k-prepared-images-20261224-shared-base-v1",
        "9819ae58eaf128a048c761818e1d6a1c03e387ab",
        6010,
    )
    assert source.config.files == ("tasks.parquet",)
    assert source.dataset.name == source.config.repo
    assert source.dataset.revision == source.config.revision
    assert "cr.hf.co/open-athena/facet-terminal-base" in source.info.notes
    assert source.info.license_receipt is not None
    assert check_license(source.info.license_receipt).verdict is LicenseCheckVerdict.PASS
    served = all_sources()[source.info.id]
    assert (served.config.repo, served.config.revision) == (source.config.repo, source.config.revision)
