# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repaired TaskTrove MultiChallenge releases, pinned to their private open-athena datasets.

Both sources are published once by ``multichallenge.scripts.release`` and read back as canonical task
specs, so the Atlas and a run consume the exact artifact the repair produced. The conversion drops the
criteria the final user turn contradicts or that cannot be graded consistently, and discards a task that
depends on absent history or keeps too few criteria; the repair model, checkpoint, per-task decisions and
the post-repair SAMPLE QC are recorded in the release receipt and the QC evidence.
"""

from dataclasses import replace

from finestore.rl.curation import IndependentQC, Verdict, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.datasets.tasktrove.archives import TASKTROVE_REVISION
from experiments.post_training.task_curation.datasets.tasktrove.multichallenge.artifacts import EAST_08A_EVIDENCE_ROOT
from experiments.post_training.task_curation.datasets.tasktrove.multichallenge.qc import (
    QC_JUDGE_SPEC_ID,
    QC_MODEL,
    QC_REVISION,
)
from experiments.post_training.task_curation.datasets.tasktrove.multichallenge.sources import CONFIG, VANILLA_CONFIG
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import (
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    TaskFormat,
)
from taskcompendium.pipeline.models import IntendedUse

RECIPE_VERSION = "2026.12.27.1"
ADVANCED_REPO = "open-athena/tasktrove-multichallenge-advanced-v4-repaired-20261227-v1"
ADVANCED_REVISION = "675258c156d9ad6d73cd4b36035b4f7663450ac3"
ADVANCED_ROWS = 818
VANILLA_REPO = "open-athena/tasktrove-multichallenge-vanilla-v3-repaired-20261227-v1"
VANILLA_REVISION = "59773d08f7df51639f962d9e570a7e641f6bcf23"
VANILLA_ROWS = 783
ADVANCED_README_SHA256 = "234b0f321df0d6e341318bec417efeee71d4f711dc8df210b9ecc7b4d6777593"
VANILLA_README_SHA256 = "a857c8d6465ed6e32f90bef1c036ee1967b991dab3378fc267ce56a6e107e61e"
LICENSE_RESOLVED_AT = "2026-12-29T18:00:00+00:00"


def _license(config: str, repo: str, revision: str, readme_sha256: str) -> LicenseReceipt:
    """The release card's own Apache-2.0 declaration at the pinned revision.

    Both releases publish ``README.md`` with a ``license: apache-2.0`` front matter and an
    ``Upstream source license: apache-2.0`` line, so the receipt cites the card the release ships
    rather than a tag on the source declaration.
    """
    return LicenseReceipt(
        source_id=source_identifier(SourceOrigin.TASKTROVE, config, None, "repaired-20261227"),
        dataset_id=repo,
        revision=revision,
        resolved_at=LICENSE_RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{repo}/blob/{revision}/README.md",
                kind="readme_license",
                sha256=readme_sha256,
                license_ids=["apache-2.0"],
                quoted_lines=["license: apache-2.0", "Upstream source license: apache-2.0"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def _qc(verdict: Verdict, counts: str, evidence: str) -> IndependentQC:
    return IndependentQC(
        verdict=verdict,
        method=(
            f"Multichallenge repair SAMPLE QC ({QC_MODEL}, {QC_REVISION}, {QC_JUDGE_SPEC_ID}): {counts}. "
            "No reviewer outside the pinned JudgeSpec contract is accepted."
        ),
        reviewed=100,
        evidence_url=evidence,
    )


def _source(
    config: str,
    upstream_name: str,
    name: str,
    repo: str,
    revision: str,
    rows: int,
    notes: str,
    qc: IndependentQC,
    readme_sha256: str,
) -> RlDataSource[PrebuiltCohort]:
    # The repaired release supersedes an upstream pin declared IntendedUse.TRAIN, and a locator
    # carries no use of its own, so the use travels with the cohort declaration.
    cohort = PrebuiltCohort(
        name=name,
        version=RECIPE_VERSION,
        repo=repo,
        revision=revision,
        expected_rows=rows,
        intended_use=IntendedUse.TRAIN,
    )
    info = SourceInfo(
        data_restriction=DataRestriction.OPEN,
        upstream_dataset=config,
        upstream_name=upstream_name,
        subset=None,
        variant="repaired-20261227",
        build_path="Repair Lane",
        origin=SourceOrigin.TASKTROVE,
        upstream_url=f"https://huggingface.co/datasets/open-thoughts/TaskTrove/tree/{TASKTROVE_REVISION}",
        family="llm-judge-freeform",
        tags=("agentic", "multi-turn", "repair-release", "converted"),
        notes=notes,
        task_format=TaskFormat.TASKCOMPENDIUM,
        independent_qc=qc,
        license_receipt=_license(config, repo, revision, readme_sha256),
    )
    return RlDataSource(
        pipeline=import_canonical_prebuilt,
        config=cohort,
        info=replace(info, dataset=cohort.dataset),
    )


def sources() -> list[RlDataSource[PrebuiltCohort]]:
    return [
        _source(
            CONFIG,
            "laion/nemotron-gym-multichallenge-advanced-v4",
            "tasktrove-multichallenge-repaired",
            ADVANCED_REPO,
            ADVANCED_REVISION,
            ADVANCED_ROWS,
            (
                "Repaired advanced MultiChallenge cohort: criteria the final user turn contradicts or "
                "that cannot be graded consistently are dropped, and tasks that depend on absent history "
                "or keep too few criteria are discarded. Supersedes the upstream TaskTrove pin."
            ),
            _qc(
                Verdict.GOOD,
                "99 good, 1 some_issues, 0 bad, 0 unknown (issue_count=1; " "1 rubric_contradicts_user finding)",
                f"{EAST_08A_EVIDENCE_ROOT}/qc-sample.json",
            ),
            ADVANCED_README_SHA256,
        ),
        _source(
            VANILLA_CONFIG,
            "laion/nemotron-gym-multichallenge-vanilla-v3",
            "tasktrove-multichallenge-vanilla-repaired",
            VANILLA_REPO,
            VANILLA_REVISION,
            VANILLA_ROWS,
            (
                "Repaired vanilla MultiChallenge cohort: single-checklist tasks whose only criterion is "
                "contradicted by the final user turn or cannot be graded consistently are discarded, as "
                "are tasks that depend on absent history. Supersedes the upstream TaskTrove pin."
            ),
            _qc(
                Verdict.GOOD,
                "99 good, 1 some_issues, 0 bad, 0 unknown (issue_count=1; " "1 wrong_or_ambiguous_criterion finding)",
                f"{EAST_08A_EVIDENCE_ROOT}/qc-sample.json",
            ),
            VANILLA_README_SHA256,
        ),
    ]
