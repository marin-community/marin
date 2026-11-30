# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The tracking categories libraries set are checked only by the Iris backend at submit."""

import inspect

import marin.inference.config
import marin.rl.cli
import zephyr.context
from iris.cluster.types import JOB_CATEGORIES
from marin.experiment.train import train_job


def test_every_library_tracking_category_is_a_job_category():
    library_categories = {
        "zephyr": zephyr.context.TRACKING_CATEGORY,
        "inference": marin.inference.config.TRACKING_CATEGORY,
        "rl": marin.rl.cli.TRACKING_CATEGORY,
        "train_job": inspect.signature(train_job).parameters["tracking_category"].default,
    }
    assert {name: category in JOB_CATEGORIES for name, category in library_categories.items()} == dict.fromkeys(
        library_categories, True
    )
