# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The TerminalWorld native execution scope, published as canonical task specs.

TRAIN use per the 2026-11-22 ruling; the upstream ``split=test`` directory is source naming.
The four-task execution scope is imported at its published pin."""

from dataclasses import replace

from finestore.rl.curation import DatasetRelease
from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

COHORT = PrebuiltCohort(
    name="terminalworld-seven-native-execution",
    version="2026.11.13.1",
    repo="open-athena/terminalworld-seven-execution-20261124-b-v1",
    revision="e4decbb45593a4f0ce3ceb22f7eaf2590a8fe0f1",
    expected_rows=4,
)


def source() -> RlDataSource[PrebuiltCohort]:
    info = SourceInfo(
        origin=SourceOrigin.TERMINALWORLD,
        upstream_dataset="TerminalWorld",
        upstream_name="TerminalWorld full",
        build_path="Native Harbor files with root-delivery transport and current-pin oracle filtration",
        family="terminal",
        data_restriction=DataRestriction.OPEN,
        tags=(),
        task_format=TaskFormat.TASKCOMPENDIUM,
        upstream_url=(
            "https://huggingface.co/datasets/terminalworld/TerminalWorld/tree/364549435c0fc130eaf0ccfc047a8a698c72643c"
        ),
        current_release=DatasetRelease(
            repo="open-athena/terminalworld-seven-execution-20261124-b-v1",
            revision="e4decbb45593a4f0ce3ceb22f7eaf2590a8fe0f1",
            url=(
                "https://huggingface.co/datasets/open-athena/terminalworld-seven-execution-20261124-b-v1/tree"
                "/e4decbb45593a4f0ce3ceb22f7eaf2590a8fe0f1"
            ),
        ),
        daytona_snapshot_count=4,
        daytona_execution_failures=4,
        daytona_count_basis=(
            "Complete 4-TaskSpec census from "
            "open-athena/terminalworld-seven-execution-20261124-b-v1@e4decbb45593a4f0ce3ceb22f7eaf2590a8fe0f1; "
            "native Harbor task.toml or published runtime allocations; actor only on Daytona, grader roles "
            "separate; no provider calls; "
            "s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/litecoder-terminalworld/2026.11.22.1"
            "/terminalworld-seven-admission-evidence-v1/coupled-admission-v1/execution/population"
        ),
        notes=(
            "TRAIN per user ruling2026-11-22; upstream split=test is source naming. This four-task native "
            "execution scope preserves original task files, oracle, grader, allocations and RootDeliveryContract "
            "quiescence. Canonical filtration retains2; one oracle failure and one infrastructure hold remain "
            "uncounted, alongside the other incomplete DATA and LOCAL20GiB rows. Seed-zero SAMPLE reviews both "
            "retained tasks: BAD with one issue and zero missing. The git-nomad invocation-order/purge concern "
            "remains recorded verbatim; BAD alone never rejects under task-curation.md499\u2013503/624. Ten "
            "nearest-source pairs are distinct. No source repair, budget increase or new oracle trial is claimed."
        ),
    )
    return RlDataSource(
        info=replace(info, dataset=COHORT.dataset),
        config=COHORT,
        pipeline=import_canonical_prebuilt,
    )
