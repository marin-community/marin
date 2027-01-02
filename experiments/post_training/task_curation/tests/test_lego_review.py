# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""LegoReview-Task declaration and converter."""

import json

from finestore.rl.licenses import LicenseCheckRule, LicenseCheckVerdict, check_license
from taskcompendium.models import verifyit_spec
from taskcompendium.pipeline.models import ImportRejection

from experiments.post_training.task_curation.datasets import lego_review
from experiments.post_training.task_curation.tests.conversion import convert_row, converted_task


def _recipe():
    return lego_review.sources()[0].config


def _row(**overrides):
    data = {
        "instance_id": "org__repo__1",
        "repo": "org/repo",
        "pr_number": 1,
        "task_type": "defect",
        "base_commit": "a" * 40,
        "review_commit": "b" * 40,
        "title": "Fix bug",
        "body": "closes #1",
        "patch": "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n",
        "n_defects": 2,
        "n_supported": 1,
        "n_major": 1,
        "defects": json.dumps(
            [
                {
                    "id": "G0",
                    "claim": "Guard the empty list.",
                    "category": "correctness",
                    "verdict": "supported",
                    "priority": "P1",
                    "scope": "introduced",
                },
                {
                    "id": "G1",
                    "claim": "Rename helper.",
                    "category": "style",
                    "verdict": "opposed",
                    "priority": "P3",
                    "scope": "introduced",
                },
            ]
        ),
        "certifier_count": None,
    }
    data.update(overrides)
    return data


def test_the_source_is_a_pinned_permissive_apache_judge_declaration():
    source = lego_review.sources()[0]
    assert source.intended_use.value == "train"
    assert {"rlvr", "judge"} <= set(source.info.tags)
    assert source.declaration.status == "Available"
    receipt = source.info.license_receipt
    check = check_license(receipt)
    assert (check.verdict, check.rule_id) == (LicenseCheckVerdict.PASS, LicenseCheckRule.PERMISSIVE)
    source.require_license()


def test_a_defect_row_is_graded_against_its_supported_reference_claims():
    task = converted_task(_recipe(), _row())
    spec = verifyit_spec(task.grader)
    assert spec.criteria == ("The candidate review reports a finding equivalent to: Guard the empty list.",)
    assert "Pull request: org/repo#1" in task.context.events[0].content
    assert "Guard the empty list" not in task.context.events[0].content
    assert task.labels["task_type"] == "defect"


def test_a_clean_row_requires_no_blocking_defect():
    task = converted_task(_recipe(), _row(task_type="clean", defects=None, n_defects=None))
    spec = verifyit_spec(task.grader)
    assert spec.criteria == (lego_review.CLEAN_CRITERION,)


def test_oversized_and_malformed_rows_are_rejected():
    oversized = convert_row(_recipe(), _row(patch="x" * 70_000))
    assert isinstance(oversized, ImportRejection)
    assert oversized.reason == "oversized_patch"

    bad_defects = convert_row(_recipe(), _row(defects="not json"))
    assert isinstance(bad_defects, ImportRejection)
    assert bad_defects.reason == "invalid_defects"

    bad_type = convert_row(_recipe(), _row(task_type="mystery"))
    assert isinstance(bad_type, ImportRejection)
    assert bad_type.reason == "unknown_task_type"
