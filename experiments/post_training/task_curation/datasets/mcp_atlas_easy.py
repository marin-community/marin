# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The MCP-Atlas Easy evaluation population, published as canonical task specs.

A 220-task completion-only evaluation of one JSON tool call without live tools; the cohort is
imported at its published pin."""

from dataclasses import replace

from finestore.rl.curation import DatasetRelease, IndependentQC, OracleValidation, OversightEvidence
from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

COHORT = PrebuiltCohort(
    name="mcp-atlas-easy-eval",
    version="mcp-atlas-easy-raw-json-stop-v1",
    repo="open-athena/mcp-atlas-easy-eval-20261123-b-v1",
    revision="2ddca029a76af5b509105f9910066f822c711b98",
    expected_rows=220,
)


def source() -> RlDataSource[PrebuiltCohort]:
    info = SourceInfo(
        origin=SourceOrigin.MARIN_COMMUNITY,
        upstream_dataset="mcp-atlas-easy",
        upstream_name="MCP-Atlas Easy",
        build_path="Raw-completion JSON tool-call evaluation with host-recorded natural-stop status",
        family="tool-call",
        data_restriction=DataRestriction.OPEN,
        tags=("eval", "tool-use", "single-turn", "answer-graded"),
        task_format=TaskFormat.TASKCOMPENDIUM,
        upstream_url="https://huggingface.co/datasets/marin-community/mcp-atlas-easy",
        current_release=DatasetRelease(
            repo="open-athena/mcp-atlas-easy-eval-20261123-b-v1",
            revision="2ddca029a76af5b509105f9910066f822c711b98",
            url=(
                "https://huggingface.co/datasets/open-athena/mcp-atlas-easy-eval-20261123-b-v1/tree"
                "/2ddca029a76af5b509105f9910066f822c711b98"
            ),
        ),
        daytona_snapshot_count=0,
        daytona_execution_failures=0,
        daytona_count_basis=(
            "Complete 220-TaskSpec census from "
            "open-athena/mcp-atlas-easy-eval-20261123-b-v1@2ddca029a76af5b509105f9910066f822c711b98; native "
            "Harbor task.toml or published runtime allocations; actor only on Daytona, grader roles separate; no "
            "provider calls; "
            "s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/mcp-atlas/2026.11.23.1"
            "/easy-eval-private-publication-census-v1/final-census/population"
        ),
        oracle_validation=OracleValidation.VERIFIER_EXECUTED,
        oversight=OversightEvidence(
            level="sample",
            verification=(
                "Evidence-derived from the current-pin SAMPLE content Result receipt; identical to the Atlas "
                "main-table Quality."
            ),
            receipt_uri=(
                "s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/mcp-atlas/2026.11.23.1/easy-final-pin-sample-v2"
                "/sample-v4/reviews/0217bcacbe5b4342587d/attempts/743d410deaa0420cb64c08f875162d53"
            ),
        ),
        independent_qc=IndependentQC(
            verdict="good",
            method=(
                "SAMPLE content panel: seed 0, 100 selected / 220 current tasks; pinned GLM-5.3 v3; execution "
                "qualification pending"
            ),
            reviewed=100,
            evidence_url=(
                "s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/mcp-atlas/2026.11.23.1/easy-final-pin-sample-v2"
                "/sample-v4/reviews/0217bcacbe5b4342587d/attempts/743d410deaa0420cb64c08f875162d53"
            ),
            panel_currency="current-pin",
        ),
        notes=(
            "EVAL-only completion population: all 220 tasks retained, including measured overlap. Feed the "
            "source prompt without a chat template; bind tokenizer/model EOS and host-recorded ReplyStatus, and "
            "grade one JSON tool call without live tools. The upstream card records inferred schemas for 103 "
            "tasks. SAMPLE reviewed 100/100: GOOD, with six strict single-witness matching issues preserved. "
            "Nine packaged-grader/status fixtures on DATA establish checker execution, not original-oracle or "
            "candidate-model accuracy. Source resource budgets remain undeclared; grader qualification uses "
            "canonical deployment defaults. The 500-row live-service MCP-Atlas parent is a separate population."
        ),
    )
    return RlDataSource(
        info=replace(info, dataset=COHORT.dataset),
        config=COHORT,
        pipeline=import_canonical_prebuilt,
    )
