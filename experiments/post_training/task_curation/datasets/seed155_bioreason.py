# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repaired #155 bioreason-pro chat TaskSpecs imported at their pinned private release.

The release preserves the 9,161 grader-covered tasks from the approved chat v69
manifest while omitting the 36 empty-go_ids NoGrader rows and replacing the 430
truncated 3,000-character judge questions with the complete task text.
"""

from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.datasets.seed155_pin_release import release
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort
from experiments.post_training.task_curation.source import RlDataSource, SourceOrigin

RELEASE_VERSION = "2026.12.25.2"
RESOLVED_AT = "2026-12-25T18:20:00+00:00"
BUILD_PATH = "Pinned #155 bioreason-pro repaired TaskSpec release"

UPSTREAM_NAME = "wanglab/bioreason-pro-rl-reasoning-data"
UPSTREAM_REVISION = "4afefce8a57f1c4af696bd3c02f8a7cf911d6626"
UPSTREAM_URL = f"https://huggingface.co/datasets/{UPSTREAM_NAME}/tree/{UPSTREAM_REVISION}"

REPO = "open-athena/seed155-wanglab-bioreason-pro-rl-reasoning-data-repair-2fb25f65"
REVISION = "e17100373b9b18826ea0a2c1bca27819fd0883a9"
README_SHA256 = "20cec2968b0277bd35d3f6801f8e446268a872b59568c5b79336d1c65c57e2f5"


def sources() -> list[RlDataSource[PrebuiltCohort]]:
    return [
        release(
            "wanglab:bioreason-pro-rl-reasoning-data",
            SourceOrigin.WANGLAB,
            "bioreason-pro-rl-reasoning-data",
            None,
            None,
            UPSTREAM_NAME,
            "biology-reasoning",
            ("rlvr", "single-turn", "biology", "protein", "judge"),
            (
                f"Biology reasoning tasks for {UPSTREAM_NAME}: 9,197 approved keys from the #155 chat v69"
                " manifest, with the 36 empty-go_ids NoGrader rows omitted and 9,161 grader-covered tasks"
                " published with verifyit judge reference graders whose questions carry the complete repaired"
                f" task text. Upstream pin ['{UPSTREAM_NAME}@{UPSTREAM_REVISION}']."
            ),
            REPO,
            REVISION,
            9161,
            README_SHA256,
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
            release_version=RELEASE_VERSION,
            resolved_at=RESOLVED_AT,
            build_path=BUILD_PATH,
            upstream_url=UPSTREAM_URL,
            intended_use=IntendedUse.TRAIN,
        )
    ]
