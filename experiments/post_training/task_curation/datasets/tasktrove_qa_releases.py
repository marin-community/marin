# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The TaskTrove QA-format campaign cohorts, imported at their published canonical pins.

Each cohort re-converts one TaskTrove source into conversation-only tasks and publishes the
canonical task specs; the declaration imports that published cohort rather than re-converting
the upstream rows. Each cohort's recipe-QA evidence is carried as a comment above its
declaration: the catalog row has no recipe-QA history field, and the notes stay as served.
"""

from dataclasses import replace

from finestore.rl.curation import OracleValidation
from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

TASKTROVE_UPSTREAM_URL = (
    "https://huggingface.co/datasets/open-thoughts/TaskTrove/tree/02923004846e4e73862c20962f823a6d05100e7a"
)
CAMPAIGN_SUFFIX = "taskcompendium-20261112"
VERSION = "2026.11.12.1"
TAGS = ("rlvr", "campaign-release", "converted")

NOTES_MATH_GYM = (
    "Strict trailing boxed compare with no oracle. 155 rows whose typed references the production "
    "math-verify parser rejects are excluded at admission. Private release; conversation-only tasks "
    "import canonical task specs. The pinned cohort revision was downloaded back and every task hash "
    "re-validated. Content-quality finding 2026-11-18 (SAMPLE receipt fb053f6439\u2026, pinned GLM-5.3 v3, "
    "seed-0 panel at the r23 pin): 91 of 3,941 current-population rows (2.3%) carry LaTeX-wrapped "
    "expected-answer strings (\\(\\displaystyle \u2026\\)) in grader parameters.expected with math_type=scalar, "
    "which the scalar comparison path cannot parse; the SAMPLE review flags 1 of its 8 issues naming "
    "that symptom (tasktrove-math_gym-bb15c01fe058e37e\u2026). Grader and scorer stay unchanged (faithful "
    "environment). A private remediated version normalizing ONLY those expected-answer strings remains "
    "available as data repair if ruled material; it would need its own SAMPLE QA and admission, and this "
    "original stays as is."
)

NOTES_SAFETY = (
    "Judge-only against a per-prompt two-line safety principle. No endpoint is hard-coded in any task "
    "spec; the MEDIUM JUDGE_TIERS definition pins model and completion settings. Private release; "
    "conversation-only tasks import canonical task specs. The pinned cohort revision was downloaded back "
    "and every task hash re-validated."
)

NOTES_KNOWLEDGE_OPENQA = (
    "Exact gate then reference-based judge. No endpoint is hard-coded in any task spec; the MEDIUM "
    "JUDGE_TIERS definition pins model and completion settings. Private release; conversation-only tasks "
    "import canonical task specs. The pinned cohort revision was downloaded back and every task hash "
    "re-validated."
)

NOTES_SCIENCE_OPENQA = (
    "Reference answer plus scientific-equivalence judge. The tier is chosen for the source (the archive "
    "demonstrably contains operator-algebra equivalence items a MEDIUM judge would mis-grade). No "
    "endpoint is hard-coded in any task spec; the HEAVY JUDGE_TIERS definition pins model and completion "
    "settings. Private release; conversation-only tasks import canonical task specs. The pinned cohort "
    "revision was downloaded back and every task hash re-validated."
)


def cohort(name: str, revision: str, expected_rows: int) -> PrebuiltCohort:
    """The published canonical cohort of one QA-format campaign release."""
    return PrebuiltCohort(
        name=f"{name}-qa",
        version=VERSION,
        repo=f"open-athena/tasktrove-{name}-{CAMPAIGN_SUFFIX}",
        revision=revision,
        expected_rows=expected_rows,
    )


def release(config: PrebuiltCohort, family: str, notes: str) -> RlDataSource[PrebuiltCohort]:
    """One QA-format cohort declared under its served source identity."""
    info = SourceInfo(
        origin=SourceOrigin.TASKTROVE,
        upstream_dataset=f"tasktrove-{config.name}",
        upstream_name=config.name.removesuffix("-qa"),
        build_path="Campaign Release",
        data_restriction=DataRestriction.OPEN,
        family=family,
        tags=TAGS,
        task_format=TaskFormat.TASKCOMPENDIUM,
        upstream_url=TASKTROVE_UPSTREAM_URL,
        oracle_validation=OracleValidation.VERIFIER_EXECUTED,
        notes=notes,
    )
    return RlDataSource(info=replace(info, dataset=config.dataset), config=config, pipeline=import_canonical_prebuilt)


def sources() -> list[RlDataSource[PrebuiltCohort]]:
    return [
        # Recipe-QA evidence (reviewed 24 of the seeded sample, admitted 3941):
        # All 4,096 rows re-converted and compared row-by-row against the archive with zero discrepancies; 155
        # unparsable-reference rows rejected at conversion. Contained grader controls on the 24-task seeded sample:
        # 72/72. Blinded review: 7/7 solved cases agree (35% of cases solvable within the review's budget; the rest
        # excluded as competition-difficulty with coverage reported).
        release(
            cohort("math_gym", "8b9af73ebed3b62f5a73dacf6c238cf2d82391ef", 3941),
            "math-answer",
            NOTES_MATH_GYM,
        ),
        # Recipe-QA evidence (reviewed 10 of the seeded sample, admitted 44939):
        # All 89,066 rows re-converted and compared row-by-row against the archive with zero discrepancies; 44,127 exact
        # duplicates collapse under the pipeline dedup key, 44,939 retained. MEDIUM-tier checklist judge e2e on the
        # 10-task seeded sample through the production grading boundary at temperature 0.7: 29/30 as expected (one
        # conservative 0.5 on a wrong submission expected to score 0.0). Self-judged verdicts recorded before any judge
        # run.
        release(
            cohort("safety", "b4f15e07796b5bea1f311892583ecce129efe0fa", 44939),
            "llm-judge-freeform",
            NOTES_SAFETY,
        ),
        # Recipe-QA evidence (reviewed 10 of the seeded sample, admitted 122314):
        # All 122,357 rows re-converted and compared row-by-row against the archive with zero discrepancies; 43 exact
        # duplicates collapse under the pipeline dedup key, 122,314 retained. MEDIUM-tier reference judge e2e on the
        # 10-task seeded sample through the production grading boundary at temperature 0.7: 30/30 as expected.
        release(
            cohort("knowledge-openqa", "f8f83ffcc9779f8314f381a095de2d29525e48dc", 122314),
            "qa-short-answer",
            NOTES_KNOWLEDGE_OPENQA,
        ),
        # Recipe-QA evidence (reviewed 10 of the seeded sample, admitted 150644):
        # All 150,644 rows re-converted and compared row-by-row against the archive with zero discrepancies; no dedup
        # collisions. HEAVY-tier reference judge e2e on the 10-task seeded sample through the production grading
        # boundary against the pinned GLM relay at temperature 0.7: 30/30 as expected, including the small-angle
        # leniency trap flagged before the run.
        release(
            cohort("science-openqa", "e3b624988578da13c523fcc3e39e65f752a781ff", 150644),
            "llm-judge-freeform",
            NOTES_SCIENCE_OPENQA,
        ),
    ]
