# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The served CrossCode Python population, imported at its oracle-filtered pin.

The Atlas serves the 500-task oracle-filtered release of
`laion__exp_rpt_crosscodeeval-python-v2`, evaluated only: the native tests carry the
Terminal-Bench canary. The served row is Available, so the declaration imports the
published TaskSpec cohort and carries no exclusion tag; the evaluation-only ruling
travels in the notes.
"""

from finestore.rl.curation import OracleValidation, OversightEvidence, OversightLevel
from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.datasets.served_license import served_license_receipt
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

SOURCE_ID = "TaskTrove:laion__exp_rpt_crosscodeeval-python-v2"
TASKTROVE_UPSTREAM_URL = (
    "https://huggingface.co/datasets/open-thoughts/TaskTrove/tree/02923004846e4e73862c20962f823a6d05100e7a"
)
COHORT = PrebuiltCohort(
    name="laion__exp_rpt_crosscodeeval-python-v2-oracle-filtered",
    version="2026.11.15.1-code-final-qualification",
    repo="open-athena/crosscode-python-b3fb68e4-oracle-filter-20261114-v1",
    revision="5c1270d7d2ec851e65d360e8efe752c556fe14ea",
    expected_rows=500,
)
DAYTONA_COUNT_BASIS = (
    "Complete 500-TaskSpec census from "
    "open-athena/crosscode-python-b3fb68e4-oracle-filter-20261114-v1@5c1270d7d2ec851e65d360e8efe752c556fe14ea; "
    "native Harbor task.toml or published runtime allocations; actor only on Daytona, grader roles separate; "
    "no provider calls; "
    "s3://marin-us-east-02a/marin/rl-data/atlas/oracle-filter-code/2026.11.15.162-six-final-pin-populations/"
    "b3fb68e474a864d2f59c/population"
)
NOTES = (
    "Qualification retained 500/500. Typed exclusions: {}. Original source and prior retention evidence remain "
    "archived in the release receipt. 0.25 for any non-empty output; instruction discloses the tiers. "
    "Evaluation only for CrossCodeEval-derived sources: Python's native tests contain the Terminal-Bench canary. "
    "An inspected Python tests/test_state.py marker is preserved at private pin "
    "a953f93bc830704525ff2cce0b296dd262009662, file SHA-256 "
    "335184f930fd957094b86f8f5402465766c40674de9044e2feb6faf21d904789. Within-source dedup applies; lexical "
    "contamination is measured only. Native Harbor package bytes are preserved in a private TaskCompendium QUICK "
    "release. QUICK supplies no oracle or admission claim. Native Dockerfile base tags and build downloads may "
    "remain mutable. Source defects remain recorded. Consumer advisory: CONSUMER_EXECUTION_UNSUPPORTED"
)


def source() -> RlDataSource[PrebuiltCohort]:
    info = SourceInfo(
        origin=SourceOrigin.TASKTROVE,
        upstream_dataset="laion__exp_rpt_crosscodeeval-python-v2",
        upstream_name="laion/exp_rpt_crosscodeeval-python-v2",
        build_path="Native Harbor QUICK conversion",
        data_restriction=DataRestriction.OPEN,
        upstream_url=TASKTROVE_UPSTREAM_URL,
        family="code-completion",
        tags=("agentic", "single-turn", "eval"),
        task_format=TaskFormat.TASKCOMPENDIUM,
        license_receipt=served_license_receipt(SOURCE_ID, COHORT.dataset),
        daytona_snapshot_count=1,
        daytona_execution_failures=0,
        daytona_count_basis=DAYTONA_COUNT_BASIS,
        oracle_validation=OracleValidation.EXECUTED,
        oversight=OversightEvidence(
            level=OversightLevel.FULL,
            reviewed=500,
            verification=(
                "Evidence-derived from the current-pin FULL content Result binding; "
                "identical to the Atlas main-table Quality."
            ),
            receipt_uri=(
                "s3://marin-us-east-02a/marin/rl-data/atlas/full-qc/consolidated-reviews/2026.11.15.2/"
                "b5d2abe06afc8a793318/attempts/consolidated-v1/.artifact.json"
            ),
        ),
        notes=NOTES,
    )
    return RlDataSource(info=info, config=COHORT, pipeline=import_canonical_prebuilt)


def sources() -> list[RlDataSource[PrebuiltCohort]]:
    return [source()]
