# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Canonical releases from the sealed, eval and tool-free qualification campaigns.

Each entry pins the immutable revision a qualification campaign published, admitting
the canonical TaskSpec cohort through ``import_taskcompendium_prebuilt`` without
lowering its tasks again. The declarations, pins and qualification notes are carried
from the audit branch, which owns their qualification.
"""

from finestore.rl.curation import DatasetRelease
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_taskcompendium_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat


def _swe_rebench_sealed_release() -> RlDataSource[PrebuiltCohort]:
    """The ibragim-bad/SWE-rebench-V2.1 release over its qualified private pin."""
    config = PrebuiltCohort(
        intended_use=IntendedUse.TRAIN,
        name="swe-rebench-v2-1-repaired-release-20261126-v1-oracle-filtered",
        version="2026.11.20.2",
        repo="open-athena/swe-rebench-v2-1-repaired-release-20261126-v1",
        revision="adaba5629b54ca31f8e6055ae2ae680d5555fd49",
        expected_rows=7207,
    )
    return RlDataSource(
        pipeline=import_taskcompendium_prebuilt,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.SWE_REBENCH,
            upstream_dataset="ibragim-bad/SWE-rebench-V2.1",
            upstream_name="ibragim-bad/SWE-rebench-V2.1",
            upstream_url="https://huggingface.co/datasets/open-athena/swe-rebench-v2-1-repaired-release-20261124-v1/tree/937f71c7e245d8f80223c23f40b16a47423a656c",
            build_path="Repair Lane",
            variant="sealed-20261124",
            current_release=DatasetRelease(
                repo="open-athena/swe-rebench-v2-1-repaired-release-20261126-v1",
                revision="adaba5629b54ca31f8e6055ae2ae680d5555fd49",
                url="https://huggingface.co/datasets/open-athena/swe-rebench-v2-1-repaired-release-20261126-v1/tree/adaba5629b54ca31f8e6055ae2ae680d5555fd49",
            ),
            family="swe-repo",
            tags=(
                "agentic",
                "single-turn",
                "license:cc-by-4.0",
                "repair-release",
                "converted",
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
            notes="Qualification retained 7207/7484. Typed exclusions: {'negative_control_pending': 210, 'oracle_failed': 42, 'resource_calibration:infrastructure': 9, 'resource_calibration:oom': 14, 'resource_calibration:verifier_timeout': 2}. Original source and prior retention evidence remain archived in the release receipt. Sealed sub-population of SWE-rebench:ibragim-bad/SWE-rebench-V2.1@repaired-20261119: the 7,484 rows the wave campaign validated (nop 0.0 + oracle 1.0), cut at the canonical filtration's 7,207 admitted (decision c, 2026-11-26). The tracked repaired source itself is unchanged; the cohort's own oracle/control evidence lives in the merged receipt. Receipt-binding admission (coordinator ruling 2026-11-29): the declaration binds the six sealed s3 receipts by uri + sha256 through the reviewed carry-forward config (ingest_stages/configs/swe-rebench-sealed-receipt-binding.json, mirroring the pymethods selection-manifest field structure); the structured receipt fields are pinned from the verified bytes. Actor census pending: input or converter mismatch: expected ('SWE-rebench:ibragim-bad/SWE-rebench-V2.1@sealed-20261124', 'open-athena/swe-rebench-v2-1-repaired-release-20261124-v1', '937f71c7e245d8f80223c23f40b16a47423a656c', '2026.11.20.2'), measured ('SWE-rebench:ibragim-bad/SWE-rebench-V2.1@sealed-20261124', 'open-athena/swe-rebench-v2-1-repaired-release-20261126-v1', 'adaba5629b54ca31f8e6055ae2ae680d5555fd49', '2026.11.20.2').",
        ),
    )


def _crosscodeeval_release() -> RlDataSource[PrebuiltCohort]:
    """The laion/exp_rpt_crosscodeeval-python-v2 release over its qualified private pin."""
    config = PrebuiltCohort(
        intended_use=IntendedUse.EVAL,
        name="laion__exp_rpt_crosscodeeval-python-v2-oracle-filtered",
        version="2026.11.15.1-code-final-qualification",
        repo="open-athena/crosscode-python-b3fb68e4-oracle-filter-20261114-v1",
        revision="5c1270d7d2ec851e65d360e8efe752c556fe14ea",
        expected_rows=500,
    )
    return RlDataSource(
        pipeline=import_taskcompendium_prebuilt,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.TASKTROVE,
            upstream_dataset="laion__exp_rpt_crosscodeeval-python-v2",
            upstream_name="laion/exp_rpt_crosscodeeval-python-v2",
            upstream_url="https://huggingface.co/datasets/open-thoughts/TaskTrove/tree/02923004846e4e73862c20962f823a6d05100e7a",
            build_path="Native Harbor QUICK conversion",
            current_release=DatasetRelease(
                repo="open-athena/crosscode-python-b3fb68e4-oracle-filter-20261114-v1",
                revision="5c1270d7d2ec851e65d360e8efe752c556fe14ea",
                url="https://huggingface.co/datasets/open-athena/crosscode-python-b3fb68e4-oracle-filter-20261114-v1/tree/5c1270d7d2ec851e65d360e8efe752c556fe14ea",
            ),
            family="code-completion",
            tags=(
                "agentic",
                "single-turn",
                "eval",
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
            notes="Qualification retained 500/500. Typed exclusions: {}. Original source and prior retention evidence remain archived in the release receipt. 0.25 for any non-empty output; instruction discloses the tiers. Evaluation only for CrossCodeEval-derived sources: Python's native tests contain the Terminal-Bench canary. An inspected Python tests/test_state.py marker is preserved at private pin a953f93bc830704525ff2cce0b296dd262009662, file SHA-256 335184f930fd957094b86f8f5402465766c40674de9044e2feb6faf21d904789. Within-source dedup applies; lexical contamination is measured only. Native Harbor package bytes are preserved in a private TaskCompendium QUICK release. QUICK supplies no oracle or admission claim. Native Dockerfile base tags and build downloads may remain mutable. Source defects remain recorded.",
        ),
    )


def _mcp_atlas_easy_release() -> RlDataSource[PrebuiltCohort]:
    """The MCP-Atlas Easy release over its qualified private pin."""
    config = PrebuiltCohort(
        intended_use=IntendedUse.EVAL,
        name="mcp-atlas-easy-eval",
        version="mcp-atlas-easy-raw-json-stop-v1",
        repo="open-athena/mcp-atlas-easy-eval-20261123-b-v1",
        revision="2ddca029a76af5b509105f9910066f822c711b98",
        expected_rows=220,
    )
    return RlDataSource(
        pipeline=import_taskcompendium_prebuilt,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.MARIN_COMMUNITY,
            upstream_dataset="mcp-atlas-easy",
            upstream_name="MCP-Atlas Easy",
            upstream_url="https://huggingface.co/datasets/marin-community/mcp-atlas-easy",
            build_path="Raw-completion JSON tool-call evaluation with host-recorded natural-stop status",
            current_release=DatasetRelease(
                repo="open-athena/mcp-atlas-easy-eval-20261123-b-v1",
                revision="2ddca029a76af5b509105f9910066f822c711b98",
                url="https://huggingface.co/datasets/open-athena/mcp-atlas-easy-eval-20261123-b-v1/tree/2ddca029a76af5b509105f9910066f822c711b98",
            ),
            family="tool-call",
            tags=(
                "eval",
                "tool-use",
                "single-turn",
                "answer-graded",
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
            notes="EVAL-only completion population: all 220 tasks retained, including measured overlap. Feed the source prompt without a chat template; bind tokenizer/model EOS and host-recorded ReplyStatus, and grade one JSON tool call without live tools. The upstream card records inferred schemas for 103 tasks. SAMPLE reviewed 100/100: GOOD, with six strict single-witness matching issues preserved. Nine packaged-grader/status fixtures on DATA establish checker execution, not original-oracle or candidate-model accuracy. Source resource budgets remain undeclared; grader qualification uses canonical deployment defaults. The 500-row live-service MCP-Atlas parent is a separate population.",
        ),
    )


def _pdbthink_release() -> RlDataSource[PrebuiltCohort]:
    """The PDBThink v1.3.0 coordinate tasks release over its qualified private pin."""
    config = PrebuiltCohort(
        intended_use=IntendedUse.TRAIN,
        name="pdbthink-coordinate-train-daytona-retained-oracle-filtered",
        version="2026.11.13.1",
        repo="open-athena/pdbthink-coordinate-tasks-oracle-qualified-20261122-b-v1",
        revision="25265b8ecb2155015eae283fa383452d1a439ffa",
        expected_rows=46805,
    )
    return RlDataSource(
        pipeline=import_taskcompendium_prebuilt,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.OPENATHENA,
            upstream_dataset="pdbthink-coordinate-tasks",
            upstream_name="PDBThink v1.3.0 coordinate tasks",
            upstream_url="https://huggingface.co/datasets/open-athena/pdbthink-coordinate-tasks",
            build_path="Original tool-free coordinate tasks",
            current_release=DatasetRelease(
                repo="open-athena/pdbthink-coordinate-tasks-oracle-qualified-20261122-b-v1",
                revision="25265b8ecb2155015eae283fa383452d1a439ffa",
                url="https://huggingface.co/datasets/open-athena/pdbthink-coordinate-tasks-oracle-qualified-20261122-b-v1/tree/25265b8ecb2155015eae283fa383452d1a439ffa",
            ),
            family="protein-coordinate",
            tags=(
                "single-turn",
                "tool-free",
                "license:apache-2.0",
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
            notes="Qualification retained 46805/80460. Typed exclusions: {'resource_calibration:infrastructure': 33651, 'resource_calibration:verifier_timeout': 4}. Original source and prior retention evidence remain archived in the release receipt. remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/pdbthink/2026.11.16.1/daytona-retention-publication-v1/publication/5066941295e4fe5409cc/result.json. Original train split only; exact native budgets and provider status required; original verifiers and oracles preserved. User ruling 2026-11-17 versions grader allocation to 1 CPU/1024 MiB/1024 MiB with network deny; task allocation, prompt, grader logic and payload unchanged. Ruling: /Users/benfeuer/Documents/experiments/active/atlas-rulings/pdbthink-daytona-limits-20261117.md. Infrastructure-held rows remain uncounted (33651 total, including 32794 legacy-held); 4 source verifier timeouts excluded. NoP is not applicable to answer-graded tasks.",
        ),
    )


def sources() -> list[RlDataSource[PrebuiltCohort]]:
    return [
        _swe_rebench_sealed_release(),
        _crosscodeeval_release(),
        _mcp_atlas_easy_release(),
        _pdbthink_release(),
    ]
