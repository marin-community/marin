# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Iris tags and description limits for the jobs that evaluation launchers submit."""

from fray.iris_backend import convert_job_tags
from iris.cluster.types import MAX_JOB_DESCRIPTION_CHARS
from iris.rpc import job_pb2

from marin.experiment.tracking import TrackingOptions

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


def evaluation_job_tags(tracking: TrackingOptions) -> job_pb2.JobTags:
    """Tags for an evaluation job: ``tracking``'s, with the ``evaluation`` category where it names none."""
    tags = convert_job_tags(tracking.category or TRACKING_CATEGORY, tracking.gh_issue)
    assert tags is not None
    return tags
