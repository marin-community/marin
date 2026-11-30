# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Iris tracking tags for the jobs that evaluation launchers submit."""

from iris.cluster.types import JOB_CATEGORIES, MAX_JOB_DESCRIPTION_CHARS
from iris.rpc import job_pb2

TRACKING_CATEGORY = "evaluation"


def check_description(description: str | None) -> None:
    """Raise ValueError for a description longer than an Iris job description can hold.

    A launcher calls this before it plans anything, so the user hears of it before the controller does.
    """
    if description is not None and len(description) > MAX_JOB_DESCRIPTION_CHARS:
        raise ValueError(
            f"The description has {len(description)} characters; an Iris job description takes at most "
            f"{MAX_JOB_DESCRIPTION_CHARS}. Shorten it."
        )


def evaluation_job_tags(description: str | None = None) -> job_pb2.JobTags:
    """Tags for an evaluation job: the ``evaluation`` category and, when given, the launch's description."""
    check_description(description)
    return job_pb2.JobTags(category=JOB_CATEGORIES[TRACKING_CATEGORY], description=description or None)
