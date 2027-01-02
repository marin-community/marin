# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""LegoReview-Task: repository-level code-review tasks with reference findings.

Every row pairs a PR diff (title, body, patch) with the reference findings curated from the PR
history: ``defect`` rows carry the findings, ``clean`` rows carry none. Each task asks the reviewer
to report the concrete defects introduced by the change; the standard judge grades whether the
candidate review reports findings equivalent to each supported reference claim (a clean row scores
1 only when the review reports no blocking defect). The card's Apache-2.0 covers the annotations
and project-owned files; upstream code and PR text retain their own permissive licenses, the same
repo-derived shape the dataset-level license ruling accepts.
"""

import json
from typing import Any

from finestore.rl.curation import OracleValidation, huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import source_defect, unsupported
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.grader import verifyit_package
from taskcompendium.models import GraderMachine, TaskSpec, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.nemotron_ultra.components import standard_judge
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

REPO = "Lego-X/LegoReview-Task"
REVISION = "e9a4f3694d78e68870df2333a5dac2c21a4fe0eb"
SOURCE_ID = source_identifier(SourceOrigin.LEGO_X, "LegoReview-Task", None, None)
VERSION = "2027.01.01.1"
README_SHA256 = "fa7d0c14ef92ad72eff6682a7d0a27eac60bba075345804038d3539bc208c340"
LICENSE_SHA256 = "0332a7ef0a6a0b82a0636b00048d7a8c650c85412723647132dedf7369422931"
RESOLVED_AT = "2027-01-01T15:00:00+00:00"
CARD_URL = huggingface_dataset_url(REPO, REVISION)
TASK_TYPES = ("clean", "defect")
PATCH_CHAR_LIMIT = 60_000
MAX_CRITERIA = 8
JUDGE_MAX_COMPLETION_TOKENS = 8192
JUDGE_PARSE_ATTEMPTS = 3
CONTEXT_FILE = "conversation.json"

INSTRUCTION = (
    "Review this pull request and report the concrete defects the change introduces. For each finding give a "
    "short claim, a priority (P0-P3) and a category. If the change introduces no blocking defect, say so explicitly."
)
QUESTION = "Evaluate the candidate code review against the pull request and its reference findings."
CLEAN_CRITERION = (
    "The candidate review reports no blocking defect introduced by the pull request: it approves the change or "
    "raises only non-blocking observations."
)

NOTES = (
    "167,960 repository-level code-review tasks (140,859 defect, 27,101 clean) across 12,891 repositories, each "
    "pairing a PR diff with reference findings curated from the PR history. The standard judge grades a candidate "
    "review against the row's supported reference findings (clean rows require no blocking defect); the native "
    "precision/recall judge is re-expressed as this checklist, and patches above 60,000 characters are deferred. "
    "The card declares apache-2.0 for the annotations; upstream code and PR text retain their own permissive "
    "licenses, the repo-derived shape the dataset-level license ruling accepts."
)


def license_receipt() -> LicenseReceipt:
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=["license: apache-2.0"],
            ),
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/LICENSE",
                kind="license_file",
                sha256=LICENSE_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=["Apache License", "Version 2.0, January 2004"],
            ),
        ],
        bundled_third_party=True,
        model_generated_outputs=False,
    )


def _reference_criteria(task_type: str, defects_raw: Any) -> tuple[str, ...] | None:
    """Checklist criteria from the row's reference findings; None when the row's defects are unreadable."""
    if task_type == "clean":
        return (CLEAN_CRITERION,)
    try:
        defects = json.loads(defects_raw) if isinstance(defects_raw, str) else defects_raw
    except json.JSONDecodeError:
        return None
    if not isinstance(defects, list) or not defects:
        return None
    supported = [d for d in defects if isinstance(d, dict) and d.get("verdict") == "supported"]
    pool = supported or [d for d in defects if isinstance(d, dict)]
    claims = [str(d.get("claim") or "").strip() for d in pool]
    criteria = tuple(
        f"The candidate review reports a finding equivalent to: {claim}" for claim in dict.fromkeys(claims) if claim
    )
    return criteria[:MAX_CRITERIA] or None


def convert_lego_review(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    task_type = row.data.get("task_type")
    if task_type not in TASK_TYPES:
        return source_defect("unknown_task_type", f"task_type must be one of {TASK_TYPES}, got {task_type!r}")
    repo, patch, pr_number = row.data.get("repo"), row.data.get("patch"), row.data.get("pr_number")
    if not isinstance(repo, str) or not repo.strip() or not isinstance(patch, str) or not patch.strip():
        return source_defect("missing_pr_context", "repo and patch are required")
    task_id = str(row.data.get("instance_id") or "").strip()
    if not task_id:
        return source_defect("missing_instance_id", "instance_id is required")
    criteria = _reference_criteria(task_type, row.data.get("defects"))
    if criteria is None:
        return source_defect("invalid_defects", "defect rows require a nonempty JSON finding list")
    title = str(row.data.get("title") or "")
    body = str(row.data.get("body") or "")
    prompt = (
        f"{INSTRUCTION}\n\nPull request: {repo}#{pr_number}\nTitle: {title}\nDescription: {body}\n\n"
        f"Diff:\n```diff\n{patch}\n```"
    )
    if len(prompt) > PATCH_CHAR_LIMIT:
        return unsupported("oversized_patch", f"PR review prompt is {len(prompt)} characters, over {PATCH_CHAR_LIMIT}")
    events = (TextMessage(role="user", content=prompt),)
    package = verifyit_package(
        standard_judge(
            criteria=criteria,
            context=CONTEXT_FILE,
            question=QUESTION,
            max_completion_tokens=JUDGE_MAX_COMPLETION_TOKENS,
            parse_attempts=JUDGE_PARSE_ATTEMPTS,
        ),
        (inline_resource(CONTEXT_FILE, json.dumps([event.model_dump(mode="json") for event in events]).encode()),),
        placement=GraderMachine(environment=required_grader_environment(context)),
    )
    task = conversation_task(row, events=events, package=package, evidence={"instance_id": task_id, "repo": repo})
    return task.model_copy(
        update={
            "tags": ("rlvr", "judge", "code-review", "single-turn", "license:apache-2.0"),
            "labels": {
                "source_id": SOURCE_ID,
                "task_type": task_type,
                "repo": repo,
                "pr_number": str(pr_number),
            },
        }
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            info=SourceInfo(
                origin=SourceOrigin.LEGO_X,
                upstream_dataset="LegoReview-Task",
                upstream_name="Lego-X/LegoReview-Task",
                build_path="Judge-graded code-review tasks over the pinned PR diff and reference findings",
                data_restriction=DataRestriction.OPEN,
                task_format=TaskFormat.TASKCOMPENDIUM,
                oracle_validation=OracleValidation.SKIPPED,
                family="code-review",
                tags=("rlvr", "judge", "code-review", "single-turn", "license:apache-2.0"),
                notes=NOTES,
                upstream_url=CARD_URL,
                license_receipt=license_receipt(),
            ),
            config=CurationRecipe(
                name="legoreview-task",
                source=HfSource(
                    REPO,
                    REVISION,
                    ("data/clean/*.parquet", "data/defect/*.parquet"),
                    SourceFormat.PARQUET,
                ),
                convert=convert_lego_review,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                grader=GRADER_PACKAGES,
            ),
            pipeline=process_rows,
        )
    ]
