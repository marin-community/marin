# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Iris tracking tags for the jobs that evaluation launchers submit."""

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


def launch_tracking(tracking: TrackingOptions, description: str | None) -> TrackingOptions:
    """A launch's tags: the launch's ``--description`` is the description tag unless ``tracking`` has one.

    Raises ValueError when that ``--description`` is longer than an Iris job description can hold.
    """
    if tracking.description is not None or not description:
        return tracking
    check_description(description)
    return TrackingOptions(category=tracking.category, gh_issue=tracking.gh_issue, description=description)


def evaluation_job_tags(tracking: TrackingOptions) -> job_pb2.JobTags:
    """Tags for an evaluation job: ``tracking``, with the ``evaluation`` category where it names none."""
    tags = convert_job_tags(tracking.category or TRACKING_CATEGORY, tracking.gh_issue, tracking.description)
    assert tags is not None
    return tags
