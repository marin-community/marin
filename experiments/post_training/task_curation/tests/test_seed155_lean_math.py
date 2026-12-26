# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re
from collections import Counter

from finestore.rl.licenses import LicenseCheckRule, check_license

from experiments.post_training.task_curation.datasets import seed155_lean_math
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort
from experiments.post_training.task_curation.sources import all_sources


def test_lean_math_sources_bind_pinned_full_releases_and_license_receipts():
    declared = all_sources()
    sources = seed155_lean_math.sources()
    assert len(sources) == 7
    assert len({source.info.id for source in sources}) == len(sources)
    rules = Counter()
    for source in sources:
        assert declared[source.info.id].config == source.config
        assert declared[source.info.id].info.license_receipt == source.info.license_receipt
        cohort = source.config
        dataset = source.dataset
        assert isinstance(cohort, PrebuiltCohort)
        assert dataset is not None
        assert cohort.repo.startswith("open-athena/seed155-")
        assert re.fullmatch(r"[0-9a-f]{40}", cohort.revision)
        assert cohort.expected_rows > 0
        receipt = source.info.license_receipt
        assert receipt is not None
        assert (receipt.dataset_id, receipt.revision) == (cohort.repo, cohort.revision)
        assert receipt.evidence[0].url.endswith(f"/{cohort.revision}/README.md")
        rules[check_license(receipt).rule_id] += 1
    assert rules == Counter({LicenseCheckRule.PERMISSIVE: 7})


def test_goedel_v3_repaired_release_pins_recovered_deduped_theorems():
    by_id = {source.info.id: source for source in seed155_lean_math.sources()}
    source = by_id["PrincetonPLI:Goedel-Prover-V3-train/v3-repaired"]
    assert source.config.repo == "open-athena/seed155-goedel-v3"
    assert source.config.revision == "05977ddb5c486a4c4f62e01be14852a51afe85a9"
    assert source.config.expected_rows == 1040
    receipt = source.info.license_receipt
    assert receipt is not None
    assert receipt.evidence[0].sha256 == "78a75df169281fa401fcc255bb647355ddae4e2af2de56dd414da15102eeeb87"
    assert "Recovered 207 distinct theorems" in source.info.notes
