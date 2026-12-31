# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The LiteCoder Terminal RL preview file-state execution scope, as canonical task specs.

Only the 48-task file-state scope is selected; the cohort is imported at its published pin."""

from dataclasses import replace

from finestore.rl.curation import DatasetRelease
from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

COHORT = PrebuiltCohort(
    name="litecoder-file-state-execution",
    version="2026.11.13.1",
    repo="open-athena/litecoder-file-state-execution-20261123-b-v1",
    revision="7d187a84d2c1ed62f2fba7fa1815e580d192b1dc",
    expected_rows=48,
)


def source() -> RlDataSource[PrebuiltCohort]:
    info = SourceInfo(
        origin=SourceOrigin.LITE_CODER,
        upstream_dataset="LiteCoder-Terminal-RL-preview",
        upstream_name="LiteCoder Terminal RL preview",
        build_path="Native file-state task controls with RootDeliveryContract quiescence",
        family="terminal",
        data_restriction=DataRestriction.OPEN,
        tags=(),
        task_format=TaskFormat.TASKCOMPENDIUM,
        upstream_url="https://huggingface.co/datasets/Lite-Coder/LiteCoder-Terminal-RL-preview",
        current_release=DatasetRelease(
            repo="open-athena/litecoder-file-state-execution-20261123-b-v1",
            revision="7d187a84d2c1ed62f2fba7fa1815e580d192b1dc",
            url=(
                "https://huggingface.co/datasets/open-athena/litecoder-file-state-execution-20261123-b-v1/tree"
                "/7d187a84d2c1ed62f2fba7fa1815e580d192b1dc"
            ),
        ),
        daytona_snapshot_count=0,
        daytona_execution_failures=0,
        daytona_count_basis=(
            "Complete 48-task census with physical declarative execution; zero named snapshots required by "
            "shellbox.backends.daytona.machine.DaytonaDeclarativeMachineFactory. Exact task/runtime and owned-ID "
            "evidence: "
            "s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/litecoder-terminalworld/2026.11.22.1"
            "/file-state-admission-v1/declarative-v2/execution/qualification.json SHA256 "
            "563ba6fbe625c508debde5dfe65be9cfa14068b7f0027a289e354e5bfa5b3ca0; original image identities: "
            "s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/litecoder-terminalworld/2026.11.22.1"
            "/file-state-admission-v1/execution-census/actor/.artifact.json SHA256 "
            "8f6487c1909d6e4a7d6b6c58c1a337c3f98d5756d135660281ca79f744446daa."
        ),
        notes=(
            "Only the 48-task file-state execution scope is selected before filtration. Native prompts, archived "
            "task files and declared role budgets are preserved. RootDeliveryContract kills agent processes "
            "before verification; service-dependent rows are outside this population. Fresh original-oracle and "
            "physical NoP controls retain 25 tasks and record 23 oracle failures. The other 554 source rows "
            "remain held and uncounted, including service rows without a declared verifier-side restart command. "
            "All 25 final tasks received content review: GOOD with one recorded concern about an exact-match DSA "
            "reference. The finding remains visible; no task or grader repair is claimed."
        ),
    )
    return RlDataSource(
        info=replace(info, dataset=COHORT.dataset),
        config=COHORT,
        pipeline=import_canonical_prebuilt,
    )
