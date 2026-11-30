# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The mopd safety_en repair binding: the GenRM absolute judge grades its rows."""

from experiments.post_training.task_curation.datasets.nemotron_ultra.components import SAFETY_PREFERENCE
from experiments.post_training.task_curation.datasets.nemotron_ultra.repairs.binding import preference_repair

INGEST_CONVERTER = preference_repair("safety_en", SAFETY_PREFERENCE.convert, SAFETY_PREFERENCE.controls)
