# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import re

from experiments.post_training.task_curation.datasets import seed155_lean_math
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort
from experiments.post_training.task_curation.sources import all_sources

EXPECTED_ROWS = {
    "ByteDance-Seed:BeyondAIME@fuzzed": 56,
    "GoedelLM:RL_dataset_V2/lean4_completion": 19969,
    "GoedelLM:RL_dataset_V2/lean4_revision": 19971,
    "PrincetonPLI:Goedel-Prover-V3-train/v3-repaired": 209,
    "Tiger-lab:WebInstruct-verified": 19881,
    "marcusm117:ProofNet-Verified@fuzzed": 69,
    "project-numina:Kimina-Prover-Promptset": 19789,
}


def test_lean_math_sources_bind_pinned_canonical_releases():
    declared = all_sources()
    sources = seed155_lean_math.sources()
    assert {source.info.id for source in sources} == set(EXPECTED_ROWS)
    for source in sources:
        assert source.info.id in declared
        assert isinstance(source.config, PrebuiltCohort)
        assert source.config.repo.startswith("open-athena/seed155-")
        assert re.fullmatch(r"[0-9a-f]{40}", source.config.revision)
        assert source.config.expected_rows == EXPECTED_ROWS[source.info.id]
        receipt = source.info.license_receipt
        assert receipt is not None
        assert (receipt.dataset_id, receipt.revision) == (source.config.repo, source.config.revision)
        assert receipt.evidence[0].url.endswith(f"/{source.config.revision}/README.md")
