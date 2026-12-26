# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Terminal-Lego 15k root-delivery execution population, as canonical task specs.

The cohort carries the maintained root-delivery verifier transport and is imported at its pin."""

from dataclasses import replace

from finestore.rl.curation import DatasetRelease
from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

COHORT = PrebuiltCohort(
    name="terminal-lego-root-delivery",
    version="2026.11.13.1",
    repo="open-athena/terminal-lego-root-delivery-20261122-b-v1",
    revision="cf2932b3e27a8a40cbd1717983cbfa0ae22acefe",
    expected_rows=1241,
)


def source() -> RlDataSource[PrebuiltCohort]:
    info = SourceInfo(
        origin=SourceOrigin.LEGO_X,
        upstream_dataset="Terminal-Lego-15k",
        upstream_name="Terminal-Lego-15k",
        build_path="Native task scripts and budgets with versioned root-delivery verifier transport",
        family="terminal",
        data_restriction=DataRestriction.OPEN,
        tags=(),
        task_format=TaskFormat.TASKCOMPENDIUM,
        upstream_url="https://huggingface.co/datasets/Lego-X/Terminal-Lego-15k",
        current_release=DatasetRelease(
            repo="open-athena/terminal-lego-root-delivery-20261122-b-v1",
            revision="cf2932b3e27a8a40cbd1717983cbfa0ae22acefe",
            url=(
                "https://huggingface.co/datasets/open-athena/terminal-lego-root-delivery-20261122-b-v1/tree"
                "/cf2932b3e27a8a40cbd1717983cbfa0ae22acefe"
            ),
        ),
        daytona_snapshot_count=1241,
        daytona_execution_failures=1241,
        daytona_count_basis=(
            "Complete 1241-TaskSpec census from "
            "open-athena/terminal-lego-root-delivery-20261122-b-v1@cf2932b3e27a8a40cbd1717983cbfa0ae22acefe; "
            "native Harbor task.toml or published runtime allocations; actor only on Daytona, grader roles "
            "separate; no provider calls; "
            "s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/terminal-lego/2026.11.20.1"
            "/root-delivery-census-correction-v1/execution/census/population"
        ),
        notes=(
            "Transport version 2026.11.22.root-delivery.1 preserves public prompts, archived source files and "
            "role budgets. Private verifier delivery and actor quiescence use the maintained root-delivery "
            "contract. Fresh DATA oracle and NoP filtration retains 1,216 of 1,241 tasks; all 25 typed "
            "exclusions remain archived. Legacy repaired, unprocessed and policy-gap tasks remain outside this "
            "population and uncounted. All ten SAMPLE issues and the unavailable observation remain recorded."
        ),
    )
    return RlDataSource(
        info=replace(info, dataset=COHORT.dataset),
        config=COHORT,
        pipeline=import_canonical_prebuilt,
    )
